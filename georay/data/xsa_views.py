"""Multi-crop views for X-ray semantic adaptation (XSA).

Every scan is first resized to the 512 x 512 detector view. With probability
``mix_prob`` it is multiplied element-wise with a second, independently drawn scan
(mimicking multiplicative X-ray attenuation); the crops below are then taken from the
product, so both scans share them. A random gamma in ``gamma`` is applied, then two
global and ``local_crops`` local crops are taken with random resized crops,
horizontal / vertical flips and 90-degree rotations. No colour
jitter or blur is used, so scanner colour maps and boundaries are kept.

Every random choice is a function of ``(seed, step, slot)``, so a run resumes on
exactly the same data from any step.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

VIEW = 512


def load_view(path, size=VIEW):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_LINEAR)


def random_box(rng, scale, image=VIEW, ratio=(3 / 4, 4 / 3)):
    """RandomResizedCrop box (integer pixel bounds) on the 512 view."""
    for _ in range(10):
        area = image * image * rng.uniform(*scale)
        r = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))
        w, h = int(round(math.sqrt(area * r))), int(round(math.sqrt(area / r)))
        if 0 < w <= image and 0 < h <= image:
            x0, y0 = int(rng.integers(0, image - w + 1)), int(rng.integers(0, image - h + 1))
            return x0, y0, x0 + w, y0 + h
    return 0, 0, image, image


def crop(img, box, size, hflip, vflip, rot):
    x0, y0, x1, y1 = box
    out = cv2.resize(img[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_LINEAR)
    if hflip:
        out = out[:, ::-1]
    if vflip:
        out = out[::-1]
    return np.ascontiguousarray(np.rot90(out, rot))


class XSAViews(Dataset):
    """Items are addressed by ``(step, slot)``; returns uint8 global and local crops.

    Args:
        files: image paths of the unlabeled pool (the order is part of the sampling stream).
        cfg: the ``data`` section of the XSA config.
        highres: high-resolution stage (two ``highres_size`` global crops, no local crops).
    """

    def __init__(self, files, cfg, seed, highres=False):
        self.files, self.cfg, self.seed, self.highres = list(files), cfg, int(seed), bool(highres)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        step, slot = key
        c = self.cfg
        rng = np.random.default_rng([self.seed, int(step), int(slot)])
        img = load_view(self.files[int(rng.integers(len(self.files)))])
        if rng.random() < c["mix_prob"]:  # multiplicative mixed view
            other = load_view(self.files[int(rng.integers(len(self.files)))])
            img = np.rint(img.astype(np.float32) * other.astype(np.float32) / 255).astype(np.uint8)
        gamma = math.exp(rng.uniform(math.log(c["gamma"][0]), math.log(c["gamma"][1])))
        img = np.rint(255 * (img.astype(np.float32) / 255) ** gamma).astype(np.uint8)

        def augmented(scale, size):
            box = random_box(rng, scale)
            hf, vf, rot = bool(rng.random() < .5), bool(rng.random() < .5), int(rng.integers(4))
            return crop(img, box, size, hf, vf, rot)

        size = c["highres_size"] if self.highres else c["global_size"]
        globals_ = [augmented(c["global_scale"], size) for _ in range(2)]
        locals_ = [] if self.highres else [augmented(c["local_scale"], c["local_size"])
                                           for _ in range(c["local_crops"])]
        stack = lambda xs: torch.from_numpy(np.stack(xs).transpose(0, 3, 1, 2).copy())
        return dict(globals=stack(globals_), locals=stack(locals_) if locals_ else None)


def collate_views(items):
    return dict(globals=torch.stack([i["globals"] for i in items]),
                locals=torch.stack([i["locals"] for i in items]) if items[0]["locals"] is not None else None)


class StepBatches(Sampler):
    """Yields this rank's ``(step, slot)`` keys for steps ``[start, stop)``."""

    def __init__(self, start, stop, per_gpu, rank=0):
        self.start, self.stop, self.per_gpu, self.rank = start, stop, per_gpu, rank

    def __iter__(self):
        for step in range(self.start, self.stop):
            base = self.rank * self.per_gpu
            yield [(step, base + i) for i in range(self.per_gpu)]

    def __len__(self):
        return self.stop - self.start
