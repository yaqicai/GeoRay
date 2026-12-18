"""Offline edge targets for ESR supervision.

Two maps are cached per training image on a 128 x 128 grid of the 512 x 512 input view
(written by ``tools/make_edge_targets.py``):

* ``outline/<key>.png``     uint8 {0, 255}, instance-mask outlines (only for images whose
  dataset ships mask/polygon annotations; ``outline/index.json`` maps key -> has_outline);
* ``pseudo_edge/<key>.png`` uint16 soft edge probability of an off-the-shelf edge network
  (SAUGE), available for every training image.

``key`` is the SHA-256 of the resolved absolute image path.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

GRID = 128
OUTLINE, PSEUDO = "outline", "pseudo_edge"


def cache_key(path) -> str:
    return hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()


class EdgeTargets:
    def __init__(self, root):
        self.root = Path(root)
        index = self.root / OUTLINE / "index.json"
        if not index.is_file():
            raise FileNotFoundError(f"{index} not found; run tools/make_edge_targets.py first")
        self.has_outline = json.loads(index.read_text())

    def __call__(self, image_path):
        """(outline [1,128,128] float32 in {0,1}, has_outline float, pseudo_edge [1,128,128] float32 in [0,1])."""
        key = cache_key(image_path)
        if key not in self.has_outline:
            raise KeyError(f"no edge targets cached for {image_path}")
        outline = cv2.imread(str(self.root / OUTLINE / f"{key}.png"), cv2.IMREAD_GRAYSCALE)
        pseudo = cv2.imread(str(self.root / PSEUDO / f"{key}.png"), cv2.IMREAD_UNCHANGED)
        if outline is None or pseudo is None or pseudo.dtype != np.uint16:
            raise FileNotFoundError(f"missing or invalid edge targets for {image_path} ({key})")
        return (outline.astype(np.float32)[None] / 255, float(self.has_outline[key]),
                pseudo.astype(np.float32)[None] / 65535)
