"""XSA training loop (single node; ``torchrun --nproc_per_node=N`` for several GPUs).

Stages (global step ranges):
  W  head warm-up, backbone adapters frozen                      (``steps.warmup_heads``)
  M  main stage, 2 x 256 global + 8 x 112 local crops            (``steps.main``)
  H  512 x 512 high-resolution stage, global crops only           (``steps.highres``)

At the end the EMA teacher backbone is exported with the adapters merged, as a
LingBot-Vision-format ``model.pt`` that the detector loads like the released weights.
The run resumes exactly from ``<output>/checkpoint.pt``.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from ..data.xsa_views import StepBatches, XSAViews, collate_views
from ..models.lora import merged_state_dict
from .losses import block_mask, dino_loss, ibot_loss, koleo, sinkhorn_knopp
from .model import build, ema_update, forward_tokens, normalize

PATCH = 16


def stage_of(step, steps):
    w, m = steps["warmup_heads"], steps["main"]
    return "W" if step < w else ("M" if step < w + m else "H")


def cosine(start, end, progress):
    return end + (start - end) * 0.5 * (1 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def schedules(cfg, step):
    """W: heads only (500-step warm-up, constant lr), teacher temperature 0.04, momentum 0.996.
    M + H: linear warm-up then cosine to ``min_lr``; weight decay 0.04 -> 0.2 and momentum
    0.996 -> 1 (cosine); teacher temperature 0.04 -> 0.07 over the first ``teacher_temp_warmup`` steps."""
    o, loss = cfg["optim"], cfg["loss"]
    w, span = o["steps"]["warmup_heads"], o["steps"]["main"] + o["steps"]["highres"]
    if step < w:
        return dict(factor={"lora": 0.0, "mask_token": 0.0, "heads": min(1.0, (step + 1) / 500)},
                    wd=o["weight_decay"][0], momentum=o["momentum"][0], temp=loss["teacher_temp"][0])
    k = step - w
    factor = (k + 1) / o["warmup"] if k < o["warmup"] else cosine(1.0, 0.0, (k - o["warmup"]) / max(span - o["warmup"], 1))
    t0, t1 = loss["teacher_temp"]
    return dict(factor={"lora": factor, "mask_token": factor, "heads": factor},
                wd=cosine(o["weight_decay"][0], o["weight_decay"][1], k / span),
                momentum=cosine(o["momentum"][0], o["momentum"][1], k / span),
                temp=t0 + (t1 - t0) * min(1.0, k / loss["teacher_temp_warmup"]))


def param_groups(student, cfg):
    groups = {"lora": [], "mask_token": [], "heads_decay": [], "heads_plain": []}
    for n, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in n:
            groups["lora"].append(p)
        elif n == "backbone.mask_token":
            groups["mask_token"].append(p)
        elif p.ndim >= 2:
            groups["heads_decay"].append(p)
        else:
            groups["heads_plain"].append(p)
    lr = cfg["optim"]["lr"]
    out = [dict(params=groups["lora"], name="lora", base_lr=lr["lora"], decay=True),
           dict(params=groups["mask_token"], name="mask_token", base_lr=lr["mask_token"], decay=False),
           dict(params=groups["heads_decay"], name="heads", base_lr=lr["heads"], decay=True),
           dict(params=groups["heads_plain"], name="heads", base_lr=lr["heads"], decay=False)]
    return [g for g in out if g["params"]]


def all_reduce_grads(params, world):
    if world == 1:
        return
    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    flat = torch.cat([g.reshape(-1).float() for g in grads])
    dist.all_reduce(flat)
    flat /= world
    offset = 0
    for p, g in zip(params, grads):
        p.grad = flat[offset:offset + g.numel()].view_as(p).to(p.dtype)
        offset += g.numel()


def train_step(batch, student, teacher, cfg, sched, stage, gen, device):
    loss_cfg = cfg["loss"]
    images = batch["globals"].to(device, non_blocking=True)
    b, n_views, size = images.shape[0], images.shape[1], images.shape[-1]
    grid = size // PATCH
    views = [normalize(images[:, v]) for v in range(n_views)]
    local = batch["locals"]  # [B, L, 3, s, s] -> crop-major [L*B, ...]
    local = normalize(local.to(device, non_blocking=True).transpose(0, 1).flatten(0, 1)) if local is not None else None

    tokens = grid * grid
    count = (int(loss_cfg["mask_ratio"][0] * tokens), int(loss_cfg["mask_ratio"][1] * tokens))
    masks = []
    for _ in range(n_views):  # iBOT masks on a random half of the global crops
        m = torch.stack([block_mask(count, gen["cpu"], grid) for _ in range(b)]).to(device).flatten(1)
        chosen = (torch.rand(b, generator=gen["cpu"]) < loss_cfg["mask_probability"]).to(device)
        masks.append(m & chosen[:, None])

    backbone_grad = stage != "W"
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            t_out = forward_tokens(teacher.backbone, views, [None] * n_views, False)
            t_cls = [teacher.dino_head(c) for c, _ in t_out]
            t_patch = torch.cat([p[m] for (_, p), m in zip(t_out, masks)])
            t_ibot = teacher.ibot_head(t_patch) if len(t_patch) else None
        with torch.set_grad_enabled(backbone_grad):
            crops = views + ([local] if local is not None else [])
            s_out = forward_tokens(student.backbone, crops, masks + ([None] if local is not None else []), backbone_grad)
        s_cls = [c for c, _ in s_out]
        student_logits = [student.dino_head(c) for c in s_cls[:n_views]]
        if local is not None:
            student_logits += list(student.dino_head(s_cls[n_views]).chunk(cfg["data"]["local_crops"]))
        s_patch = torch.cat([p[m] for (_, p), m in zip(s_out[:n_views], masks)])
        s_ibot = student.ibot_head(s_patch) if len(s_patch) else None

    losses = {}
    teacher_probs = list(sinkhorn_knopp(torch.cat(t_cls), sched["temp"]).chunk(n_views))
    losses["dino"] = dino_loss(student_logits, teacher_probs, n_views, loss_cfg["student_temp"])
    all_masks = torch.cat(masks)
    if s_ibot is not None:
        t_probs = sinkhorn_knopp(t_ibot, sched["temp"], count=int(all_masks.sum()))
        losses["ibot"] = ibot_loss(s_ibot, t_probs, all_masks, loss_cfg["student_temp"])
    losses["koleo"] = loss_cfg["koleo"] * sum(koleo(c) for c in s_cls[:n_views])
    return sum(losses.values()), losses, dict(mask_ratio=float(all_masks.float().mean()))


def read_pool(path):
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def run(cfg, smoke=False, workers=16):
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if not torch.cuda.is_available():
        raise SystemExit("XSA training needs a CUDA GPU (bfloat16 ViT-L self-distillation)")
    if world > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    o = cfg["optim"]
    if smoke:  # production batch sizes, a few steps per stage
        o.update(steps=dict(warmup_heads=3, main=8, highres=4), warmup=2, freeze_last_layer=2)
        cfg["loss"]["teacher_temp_warmup"] = 4
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])
    torch.manual_seed(seed + rank)

    student, teacher = build(cfg, device)
    groups = param_groups(student, cfg)
    optimizer = torch.optim.AdamW([dict(params=g["params"], lr=0.0, weight_decay=0.0) for g in groups],
                                  betas=(0.9, 0.999))
    params = [p for g in groups for p in g["params"]]
    names = {id(p): n for n, p in student.named_parameters()}
    adapters = [p for p in params if "lora_" in names[id(p)] or names[id(p)] == "backbone.mask_token"]
    prototypes = [p for p in params if names[id(p)].endswith("prototypes")]
    trained = {names[id(p)] for p in params}

    files = read_pool(cfg["pool"])
    st = o["steps"]
    total = st["warmup_heads"] + st["main"] + st["highres"]
    step = 0
    ckpt = out / "checkpoint.pt"
    if ckpt.exists():
        blob = torch.load(ckpt, map_location=device, weights_only=False)
        s_params, t_params = dict(student.named_parameters()), dict(teacher.named_parameters())
        for n, v in blob["student"].items():
            s_params[n].data.copy_(v)
        for n, v in blob["teacher"].items():
            t_params[n].data.copy_(v)
        optimizer.load_state_dict(blob["optimizer"])
        step = blob["step"]
    if rank == 0:
        (out / "run.json").write_text(json.dumps(dict(config=cfg, world=world, pool_images=len(files), trainable={
            g["name"] + ("_decay" if g["decay"] else ""): sum(p.numel() for p in g["params"]) for g in groups}),
            indent=2, default=list))

    gen = dict(cpu=torch.Generator(), cuda=torch.Generator(device=device))
    started = last = time.monotonic()
    while step < total:
        stage = stage_of(step, st)
        stage_end = {"W": st["warmup_heads"], "M": st["warmup_heads"] + st["main"], "H": total}[stage]
        per_gpu = o["highres_batch_per_gpu"] if stage == "H" else o["batch_per_gpu"]
        dataset = XSAViews(files, cfg["data"], seed, highres=stage == "H")
        loader = torch.utils.data.DataLoader(dataset, batch_sampler=StepBatches(step, stage_end, per_gpu, rank),
                                             num_workers=workers, collate_fn=collate_views, pin_memory=True,
                                             prefetch_factor=2 if workers else None)
        for p in adapters:
            p.requires_grad_(stage != "W")
        for batch in loader:
            sched = schedules(cfg, step)
            gen["cpu"].manual_seed(seed * 10**7 + rank * 10**6 + step)  # masks depend only on (seed, rank, step)
            gen["cuda"].manual_seed(seed * 10**7 + rank * 10**6 + step)
            for g, og in zip(groups, optimizer.param_groups):
                f = sched["factor"][g["name"]]
                og["lr"] = g["base_lr"] * f if stage == "W" else o["min_lr"] + (g["base_lr"] - o["min_lr"]) * f
                og["weight_decay"] = sched["wd"] if g["decay"] else 0.0
            loss, losses, info = train_step(batch, student, teacher, cfg, sched, stage, gen, device)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}: { {k: float(v) for k, v in losses.items()} }")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            active = [p for p in params if p.requires_grad]
            all_reduce_grads(active, world)
            if stage == "W" and step < o["freeze_last_layer"]:
                for p in prototypes:
                    p.grad = None
            norm = torch.nn.utils.clip_grad_norm_(active, o["clip_grad"])
            optimizer.step()
            ema_update(student, teacher, sched["momentum"])
            step += 1
            if rank == 0 and (step % 20 == 0 or smoke):
                now = time.monotonic()
                row = dict(step=step, stage=stage, seconds_per_step=(now - last) / (1 if smoke else 20),
                           grad_norm=float(norm), teacher_temp=sched["temp"], momentum=sched["momentum"],
                           lr={g["name"]: og["lr"] for g, og in zip(groups, optimizer.param_groups)},
                           **{k: float(v) for k, v in losses.items()}, **info)
                last = now
                with (out / "log.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
            if rank == 0 and (step % 1000 == 0 or step == stage_end):
                torch.save(dict(step=step, optimizer=optimizer.state_dict(),
                                student={n: p.detach() for n, p in student.named_parameters() if n in trained},
                                teacher={n: p.detach() for n, p in teacher.named_parameters() if n in trained}),
                           out / "checkpoint.tmp.pt")
                (out / "checkpoint.tmp.pt").replace(ckpt)
        del loader
    if world > 1:
        dist.barrier()
    if rank == 0:  # theta* = xi: export the EMA teacher with adapters merged
        torch.save(merged_state_dict(teacher.backbone), out / "model.pt")
        (out / "export.json").write_text(json.dumps(dict(steps=step, smoke=smoke, network="EMA teacher, adapters merged",
                                                         source=str(cfg["backbone"]),
                                                         hours=(time.monotonic() - started) / 3600), indent=2))
    if world > 1:
        dist.destroy_process_group()
