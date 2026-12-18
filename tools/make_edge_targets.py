#!/usr/bin/env python3
"""Cache the ESR edge targets of every training image on a 128 x 128 grid of the 512 input view.

outline      outlines of every training annotation with a polygon / mask (PIDray and PIXray
             instance masks, CLCXray box polygons; other images are marked as having no outline):
             python tools/make_edge_targets.py --kind outline --data data/georay --output data/edge_targets

pseudo_edge  soft edge probabilities of SAUGE (BSDS ViT-B model, SAM ViT-B) for every image; GPU:
             python tools/make_edge_targets.py --kind pseudo_edge --data data/georay --output data/edge_targets \
                 --sauge-root third_party/SAUGE --sam-checkpoint sam_vit_b_01ec64.pth \
                 --sauge-checkpoint third_party/SAUGE/ckpt/bsds/sauge_vitb.pth [--shard I --shards N]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from georay.data.edge_targets import GRID, OUTLINE, PSEUDO, cache_key  # noqa: E402

VIEW = 512


def train_images(data):
    coco = json.loads((Path(data) / "instances_train.json").read_text())
    segs = collections.defaultdict(list)
    for a in coco["annotations"]:
        if a.get("segmentation"):
            segs[a["image_id"]].append(a["segmentation"])
    return [(im, segs[im["id"]]) for im in coco["images"]]


def outline_map(segmentations, height, width):
    """Union of per-instance inner boundaries (mask minus its 3x3 erosion) at 512, max-pooled to 128."""
    from pycocotools import mask as mask_utils
    edge = np.zeros((VIEW, VIEW), np.uint8)
    for seg in segmentations:
        if isinstance(seg, list):
            rle = mask_utils.merge(mask_utils.frPyObjects(seg, height, width))
        elif isinstance(seg["counts"], list):
            rle = mask_utils.frPyObjects(seg, height, width)
        else:
            rle = seg
        binary = mask_utils.decode(rle)
        if binary.ndim == 3:
            binary = binary.max(2)
        binary = cv2.resize(binary.astype(np.uint8), (VIEW, VIEW), interpolation=cv2.INTER_NEAREST)
        eroded = cv2.erode(binary, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=1)
        edge = np.maximum(edge, binary - eroded)
    s = VIEW // GRID
    return edge.reshape(GRID, s, GRID, s).max((1, 3)) * 255


def make_outlines(images, dest):
    index, coverage = {}, collections.Counter()
    for n, (im, segs) in enumerate(images):
        key = cache_key(im["file_name"])
        assert cv2.imwrite(str(dest / f"{key}.png"), outline_map(segs, im["height"], im["width"]))
        index[key] = bool(segs)
        coverage[(im["dataset"], bool(segs))] += 1
        if n % 5000 == 0:
            print("outline", n, len(images), flush=True)
    (dest / "index.json").write_text(json.dumps(index))
    for ds in sorted({d for d, _ in coverage}):
        print(f"{ds:8s} images with outlines: {coverage[(ds, True)]} / {coverage[(ds, True)] + coverage[(ds, False)]}")


def sauge(a):
    import torch
    sys.path.insert(0, str(Path(a.sauge_root).resolve()))
    from model.sauge_vitb import SAUGE
    from segment_anything import SamAutomaticMaskGeneratorForTest, sam_model_registry
    sam = sam_model_registry["vit_b"](checkpoint=str(a.sam_checkpoint)).cuda().eval().requires_grad_(False)
    model = SAUGE(SimpleNamespace(cuda=True), sam_generator=SamAutomaticMaskGeneratorForTest(sam), mode="eval").cuda()
    model.load_state_dict(torch.load(a.sauge_checkpoint, map_location="cpu")["state_dict"], strict=True)
    model.eval().requires_grad_(False)
    return lambda x: model(x)[1]


def make_pseudo_edges(images, dest, a):
    import torch
    import torch.nn.functional as F
    model, started = sauge(a), time.monotonic()
    for n, (im, _) in enumerate(images):
        path = dest / f"{cache_key(im['file_name'])}.png"
        if path.exists():
            saved = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if saved is not None and saved.shape == (GRID, GRID) and saved.dtype == np.uint16:
                continue
        image = cv2.imread(im["file_name"])
        if image is None:
            raise FileNotFoundError(im["file_name"])
        image = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (VIEW, VIEW))
        x = torch.from_numpy(image).permute(2, 0, 1)[None].float().cuda() / 255
        with torch.no_grad():
            prob = model(x).float()
            assert torch.isfinite(prob).all() and prob.min() >= 0 and prob.max() <= 1
            prob = F.interpolate(prob, (GRID, GRID), mode="area")[0, 0].cpu().numpy()
        tmp = path.with_suffix(".tmp.png")  # atomic: a restarted job never trusts a partial file
        assert cv2.imwrite(str(tmp), np.rint(prob * 65535).astype(np.uint16))
        tmp.replace(path)
        if n % 500 == 0:
            print("pseudo_edge", a.shard, n, len(images), f"{time.monotonic() - started:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", choices=[OUTLINE, PSEUDO], required=True)
    p.add_argument("--data", type=Path, default=REPO / "data/georay", help="output of tools/prepare_datasets.py")
    p.add_argument("--output", type=Path, default=REPO / "data/edge_targets")
    p.add_argument("--sauge-root", type=Path, help="official SAUGE code (Liufu et al., AAAI 2025, arXiv:2412.12892)")
    p.add_argument("--sam-checkpoint", type=Path, help="SAM ViT-B weights (sam_vit_b_01ec64.pth)")
    p.add_argument("--sauge-checkpoint", type=Path, help="SAUGE BSDS ViT-B weights (sauge_vitb.pth)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    images = train_images(a.data)
    dest = a.output / a.kind
    dest.mkdir(parents=True, exist_ok=True)
    if a.kind == OUTLINE:
        make_outlines(images, dest)
    else:
        if not (a.sauge_root and a.sam_checkpoint and a.sauge_checkpoint):
            p.error("--sauge-root, --sam-checkpoint and --sauge-checkpoint are required for pseudo_edge")
        make_pseudo_edges(images[a.shard::a.shards], dest, a)
    print("done", dest)


if __name__ == "__main__":
    main()
