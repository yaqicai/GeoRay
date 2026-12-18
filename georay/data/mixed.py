"""Mixed (multi-dataset) X-ray detection data in the unified 22-class space.

Images are resized to ``imgsz x imgsz`` without any other augmentation. Each item
carries the 0/1 mask of the classes annotated by its source dataset, which the
detector uses to restrict the classification loss (and the validator to filter
predictions).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .taxonomy import CATEGORIES, DATASET_CATEGORIES


class MixedXrayDataset(Dataset):
    """Dataset over a merged COCO file written by ``tools/prepare_datasets.py``.

    Args:
        ann_file: merged COCO json (absolute ``file_name``, per-image ``dataset``).
        imgsz: square network input size.
        datasets: optional subset of source datasets (single-dataset training).
        class_masks: attach per-image annotated-class masks.
        edge_targets: optional ``EdgeTargets`` cache; adds ESR supervision maps.
    """

    def __init__(self, ann_file, imgsz=512, names=CATEGORIES, datasets=None, class_masks=True, edge_targets=None):
        data = json.loads(Path(ann_file).read_text())
        self.imgsz = int(imgsz)
        self.names = list(names)
        index = {n: i for i, n in enumerate(self.names)}
        self.masks = {d: torch.tensor([1.0 if n in set(c) else 0.0 for n in self.names])
                      for d, c in DATASET_CATEGORIES.items()}
        self.class_masks = bool(class_masks)
        self.edge_targets = edge_targets
        cats = {int(c["id"]): c["name"] for c in data["categories"]}
        anns = {int(im["id"]): [] for im in data["images"]}
        for a in data["annotations"]:
            anns[int(a["image_id"])].append(a)
        keep = set(datasets) if datasets else None
        self.records = []
        for im in data["images"]:
            if keep is not None and im["dataset"] not in keep:
                continue
            boxes, labels = [], []
            for a in anns[int(im["id"])]:
                x, y, w, h = [float(v) for v in a["bbox"]]
                if w > 0 and h > 0:
                    boxes.append([x, y, x + w, y + h])
                    labels.append(index[cats[int(a["category_id"])]])
            if boxes:  # images without boxes never enter training / validation
                self.records.append((im["file_name"], im["dataset"], boxes, labels))
        if not self.records:
            raise ValueError(f"no usable images in {ann_file} (datasets={datasets})")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        path, dataset, boxes, labels = self.records[i]
        im = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(path)
        h0, w0 = im.shape[:2]
        im = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        b = np.asarray(boxes, dtype=np.float32)
        b[:, [0, 2]] /= max(float(w0), 1.0)
        b[:, [1, 3]] /= max(float(h0), 1.0)
        xywh = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
        item = dict(img=torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))),
                    cls=torch.tensor(labels, dtype=torch.float32)[:, None],
                    bboxes=torch.from_numpy(np.clip(xywh, 0.0, 1.0)),
                    batch_idx=torch.zeros(len(labels)), im_file=str(path), ori_shape=(h0, w0),
                    resized_shape=(self.imgsz, self.imgsz), dataset=dataset)
        if self.class_masks:
            item["class_mask"] = self.masks[dataset].clone()
        if self.edge_targets is not None:
            outline, has_outline, pseudo = self.edge_targets(path)
            item.update(edge_outline=torch.from_numpy(outline), edge_outline_valid=has_outline,
                        edge_pseudo=torch.from_numpy(pseudo))
        return item


def collate(batch):
    out = dict(img=torch.stack([b["img"] for b in batch]), cls=torch.cat([b["cls"] for b in batch]),
               bboxes=torch.cat([b["bboxes"] for b in batch]),
               batch_idx=torch.cat([torch.full((len(b["cls"]),), i, dtype=torch.float32) for i, b in enumerate(batch)]),
               im_file=[b["im_file"] for b in batch], ori_shape=[b["ori_shape"] for b in batch],
               resized_shape=[b["resized_shape"] for b in batch], dataset=[b["dataset"] for b in batch])
    if "class_mask" in batch[0]:
        out["class_masks"] = torch.stack([b["class_mask"] for b in batch])
    if "edge_outline" in batch[0]:
        out["edge_outline"] = torch.stack([b["edge_outline"] for b in batch])
        out["edge_outline_valid"] = torch.tensor([b["edge_outline_valid"] for b in batch])
        out["edge_pseudo"] = torch.stack([b["edge_pseudo"] for b in batch])
    return out


class StepSampler(Sampler):
    """Draws ``steps * batch_size`` indices with replacement from one ``random.Random(seed)`` stream.

    ``start`` skips the first ``start`` micro-batches of the same stream (exact resume).
    """

    def __init__(self, size, steps, batch_size, seed=42, start=0):
        self.size, self.steps, self.batch_size, self.seed, self.start = int(size), int(steps), int(batch_size), \
            int(seed), int(start)

    def __iter__(self):
        rng = random.Random(self.seed)
        skip = self.start * self.batch_size
        for i in range(self.steps * self.batch_size):
            value = rng.randrange(self.size)
            if i >= skip:
                yield value

    def __len__(self):
        return (self.steps - self.start) * self.batch_size
