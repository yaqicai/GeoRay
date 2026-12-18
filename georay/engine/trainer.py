"""Step-based RT-DETR training for GeoRay on mixed (or single) X-ray datasets.

The schedule is defined in optimizer updates: linear warm-up followed by linear decay
to ``lr0 * lrf``, validation (and checkpointing) every ``val_interval`` updates, and an
exact resume state (``resume.pt``) written after every validation. Re-running the same
command continues an interrupted run.
"""
from __future__ import annotations

import json
import os
import random
import time
from copy import copy, deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from ultralytics import __version__ as ultralytics_version
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.utils import LOGGER, RANK, TQDM
from ultralytics.utils.torch_utils import de_parallel

from ..data import EdgeTargets, MixedXrayDataset, StepSampler, collate
from ..models import build_detector


class PartialLabelValidator(RTDETRValidator):
    """Drops predictions of classes that the image's source dataset does not annotate."""

    def update_metrics(self, preds, batch):
        if "class_masks" in batch:
            kept = []
            for i, pred in enumerate(preds):
                if pred.numel():
                    mask = batch["class_masks"][i].to(device=pred.device, dtype=torch.bool)
                    pred = pred[mask[pred[:, 5].long().clamp_(0, mask.numel() - 1)]]
                kept.append(pred)
            preds = kept
        return super().update_metrics(preds, batch)


def _atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class GeoRayTrainer(RTDETRTrainer):
    def __init__(self, cfg, project="runs", name=None, device="0"):
        self.cfg = cfg
        t, d = cfg["train"], cfg["data"]
        root = Path(d["root"])
        self.manifest = json.loads((root / "manifest.json").read_text())
        overrides = dict(
            task="detect", mode="train", model="georay", data=str(root / "data.yaml"), epochs=1, patience=0,
            batch=t["batch"], nbs=t["batch"], imgsz=d["imgsz"], workers=t["workers"], device=device,
            project=str(project), name=name or cfg["name"], exist_ok=True, optimizer=t["optimizer"], lr0=t["lr0"],
            lrf=t["lrf"], momentum=t["momentum"], weight_decay=t["weight_decay"],
            warmup_momentum=t["warmup_momentum"], warmup_bias_lr=t["warmup_bias_lr"], cos_lr=False, amp=t["amp"],
            seed=cfg["seed"], deterministic=False, plots=False, val=True)
        super().__init__(overrides=overrides)
        for event, funcs in list(self.callbacks.items()):  # no wandb / tensorboard side effects
            self.callbacks[event] = [f for f in funcs if getattr(f, "__module__", "") not in
                                     ("ultralytics.utils.callbacks.wb", "ultralytics.utils.callbacks.tensorboard")]
        self.resume_path = self.save_dir / "resume.pt"
        self.resume_state = None
        self.start_micro_step = 0

    # ------------------------------------------------------------------ data / model
    @staticmethod
    def get_dataset(data):
        return "train", "val"

    def _split(self, split):
        return Path(self.cfg["data"]["root"]) / Path(self.manifest["splits"][split]).name

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        d, t = self.cfg["data"], self.cfg["train"]
        if mode == "train":
            edges = EdgeTargets(d["edge_targets"]) if self.cfg["model"].get("esr") else None
            dataset = MixedXrayDataset(self._split("train"), d["imgsz"], datasets=d.get("datasets"), edge_targets=edges)
            sampler = StepSampler(len(dataset), t["steps"] + t["max_amp_skips"], batch_size, self.cfg["seed"],
                                  start=self.start_micro_step)
            return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=self.args.workers,
                              pin_memory=True, collate_fn=collate, drop_last=True)
        dataset = MixedXrayDataset(self._split("val"), d["imgsz"], datasets=d.get("datasets"))
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=self.args.workers * 2,
                          pin_memory=True, collate_fn=collate)

    def get_validator(self):
        self.loss_names = "giou_loss", "cls_loss", "l1_loss"
        return PartialLabelValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args))

    def get_model(self, cfg=None, weights=None, verbose=True):
        return build_detector(self.cfg["model"], nc=self.data["nc"])

    def plot_training_labels(self):
        return None

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        for k in ("edge_outline", "edge_outline_valid", "edge_pseudo"):
            if k in batch:
                batch[k] = batch[k].to(self.device, non_blocking=True)
        return batch

    # ------------------------------------------------------------------ optimisation
    def optimizer_step(self):
        """One update; AMP-overflow skips are not counted as updates."""
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=float(self.cfg["train"]["grad_clip"]),
                                                   error_if_nonfinite=False)
        before = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        if self.amp and self.scaler.get_scale() < before:
            self.amp_skips += 1
            if self.amp_skips > int(self.cfg["train"]["max_amp_skips"]):
                raise FloatingPointError(f"AMP skipped {self.amp_skips} updates (grad norm {float(grad_norm)})")
            LOGGER.warning(f"AMP overflow: skipped update {self.amp_skips}")
            return False
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"non-finite gradient norm {float(grad_norm)}")
        if self.ema:
            self.ema.update(self.model)
        return True

    def lr_factor(self, step, steps):
        return (1 - min(max(step / max(steps, 1), 0.0), 1.0)) * (1.0 - self.args.lrf) + self.args.lrf

    def save_model(self):
        """ultralytics checkpoint format, written atomically."""
        import pandas as pd
        ckpt = dict(epoch=self.epoch, best_fitness=self.best_fitness, model=deepcopy(de_parallel(self.model)).half(),
                    ema=deepcopy(self.ema.ema).half(), updates=self.ema.updates, optimizer=self.optimizer.state_dict(),
                    train_args=vars(self.args), train_metrics={**self.metrics, "fitness": self.fitness},
                    train_results={k.strip(): v for k, v in pd.read_csv(self.csv).to_dict(orient="list").items()},
                    georay=self.cfg, date=datetime.now().isoformat(), version=ultralytics_version)
        _atomic_save(ckpt, self.last)
        if self.best_fitness == self.fitness:
            _atomic_save(ckpt, self.best)

    # ------------------------------------------------------------------ resume
    def save_resume(self, update_step, micro_step):
        _atomic_save(dict(update_step=update_step, micro_step=micro_step, amp_skips=self.amp_skips,
                          best_fitness=self.best_fitness, fitness=self.fitness, metrics=self.metrics, tloss=self.tloss,
                          model=self.model.state_dict(), ema=self.ema.ema.state_dict(), ema_updates=self.ema.updates,
                          optimizer=self.optimizer.state_dict(), scaler=self.scaler.state_dict(),
                          rng=dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(),
                                   numpy=np.random.get_state(), python=random.getstate())), self.resume_path)

    def load_resume(self, blob):
        self.model.load_state_dict(blob["model"])
        self.ema.ema.load_state_dict(blob["ema"])
        self.ema.updates = blob["ema_updates"]
        self.optimizer.load_state_dict(blob["optimizer"])
        self.scaler.load_state_dict(blob["scaler"])
        tloss = blob["tloss"]  # the blob is loaded on the CPU
        self.amp_skips, self.tloss = blob["amp_skips"], tloss.to(self.device) if torch.is_tensor(tloss) else tloss
        self.best_fitness, self.fitness, self.metrics = blob["best_fitness"], blob["fitness"], blob["metrics"]
        rng = blob["rng"]
        torch.set_rng_state(rng["torch"].cpu())
        if torch.cuda.is_available() and rng["cuda"]:
            torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])
        return blob["update_step"], blob["micro_step"]

    # ------------------------------------------------------------------ loop
    def _do_train(self, world_size=1):
        if world_size > 1:
            raise NotImplementedError("GeoRay training runs on a single GPU")
        t = self.cfg["train"]
        if (self.save_dir / "training.complete").exists():
            LOGGER.info(f"{self.save_dir} is already complete")
            return
        if self.resume_path.exists():
            self.resume_state = torch.load(self.resume_path, map_location="cpu", weights_only=False)
            self.start_micro_step = self.resume_state["micro_step"]
        self._setup_train(world_size)
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp, init_scale=float(t["amp_init_scale"]))
        self.amp_skips, self.tloss = 0, None
        update_step = micro_start = 0
        if self.resume_state is not None:
            update_step, micro_start = self.load_resume(self.resume_state)
            LOGGER.info(f"resumed at update {update_step} (micro-batch {micro_start})")
            self.resume_state = None
        (self.save_dir / "georay.yaml").write_text(yaml.safe_dump(self.cfg, sort_keys=False))
        steps, warmup = int(t["steps"]), min(int(t["warmup_steps"]), int(t["steps"]))
        val_interval = int(t["val_interval"])
        self.epoch = max(update_step - 1, 0)
        self.optimizer.zero_grad()
        self.run_callbacks("on_train_start")
        pbar = TQDM(total=steps, initial=update_step) if RANK in (-1, 0) else None
        log = (self.save_dir / "edge_losses.jsonl").open("a")
        last = time.monotonic()
        for micro_step, batch in enumerate(self.train_loader, start=micro_start):
            if update_step >= steps:
                break
            self.epoch = update_step
            self.run_callbacks("on_train_batch_start")
            if update_step <= warmup:
                for j, g in enumerate(self.optimizer.param_groups):
                    g["lr"] = np.interp(update_step, [0, warmup], [self.args.warmup_bias_lr if j == 0 else 0.0,
                                                                   g["initial_lr"]])
                    if "momentum" in g:
                        g["momentum"] = np.interp(update_step, [0, warmup], [self.args.warmup_momentum,
                                                                             self.args.momentum])
            else:
                factor = self.lr_factor(update_step, steps)
                for g in self.optimizer.param_groups:
                    g["lr"] = g["initial_lr"] * factor
            with torch.cuda.amp.autocast(self.amp):
                batch = self.preprocess_batch(batch)
                self.loss, self.loss_items = self.model(batch)
                if not (torch.isfinite(self.loss) and torch.isfinite(self.loss_items).all()):
                    raise FloatingPointError(f"non-finite loss at update {update_step}: {self.loss_items.tolist()}")
                self.tloss = ((self.tloss * micro_step + self.loss_items) / (micro_step + 1)
                              if self.tloss is not None else self.loss_items)
            self.scaler.scale(self.loss).backward()
            if not self.optimizer_step():
                self.run_callbacks("on_train_batch_end")
                continue
            update_step += 1
            self.epoch = update_step - 1
            self.lr = {f"lr/pg{i}": g["lr"] for i, g in enumerate(self.optimizer.param_groups)}
            if pbar is not None:
                mem = f"{torch.cuda.memory_reserved() / 1e9 if torch.cuda.is_available() else 0:.3g}G"
                pbar.set_description(("%11s" * 2 + "%11.4g" * len(self.tloss)) % (f"{update_step}/{steps}", mem,
                                                                                   *self.tloss))
                pbar.update(1)
            if update_step % 100 == 0:
                now = time.monotonic()
                log.write(json.dumps(dict(update=update_step, seconds_per_step=(now - last) / 100,
                                          **self.model.edge_metrics)) + "\n")
                log.flush()
                last = now
            final = update_step == steps
            if RANK in (-1, 0) and (final or (val_interval > 0 and update_step % val_interval == 0)):
                self.metrics, self.fitness = self.validate()
                self.save_metrics(metrics={**self.label_loss_items(self.tloss), **self.metrics, **self.lr})
                self.save_model()
                self.run_callbacks("on_model_save")
                if not final:
                    self.save_resume(update_step, micro_step + 1)
            self.run_callbacks("on_train_batch_end")
        log.close()
        if pbar is not None:
            pbar.close()
        (self.save_dir / "training.complete").write_text(json.dumps(dict(updates=update_step, utc=time.time())))
        self.resume_path.unlink(missing_ok=True)
        LOGGER.info(f"{update_step} updates done; weights in {self.wdir}")
        self.run_callbacks("on_train_end")
        torch.cuda.empty_cache()
        self.run_callbacks("teardown")
