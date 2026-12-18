"""Readers for the six public X-ray datasets in their original release layout.

Each reader maps an image path *relative to the dataset folder* to a ``Record`` with
absolute xyxy boxes and source labels. The arithmetic follows the conversion chain
used for the paper (source -> COCO ``[x, y, w, h]`` -> ``[x, y, x + w, y + h]``), so
the generated annotation files are identical to the ones we trained on.

Expected folder layouts (as distributed by the dataset authors)::

    CLCXray/annotations/instances_{train,val,test}2017.json, CLCXray/images/{split}2017/*.png
    DvXray/DvXray_Positive_Samples/{name}.json, {name}_OL.png, {name}_SD.png
    DvXray/DvXray_Negative_Samples/*.png                      (unlabeled, XSA only)
    SIXray/Annotation/*.xml, SIXray/Image/*.jpg, SIXray/ImageSet/10/{train,test}.csv
    HiXray/{train,test}/{train,test}_annotation/*.txt, HiXray/{train,test}/{train,test}_image/*.jpg
    PIDray/pidray/annotations/xray_{train,test_easy,test_hard,test_hidden}.json,
    PIDray/pidray/{train,easy,hard,hidden}/*.png
    PIXray/{name}.png, PIXray/{name}.json
"""
from __future__ import annotations

import csv
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Record:
    dataset: str
    path: Path                      # absolute image path
    width: int
    height: int
    boxes: list = field(default_factory=list)    # [[x1, y1, x2, y2], ...] absolute pixels
    labels: list = field(default_factory=list)   # source labels
    segmentations: list = field(default_factory=list)  # COCO polygons/RLE per object (may be empty)


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def _coco_box(x, y, w, h):
    """COCO box -> xyxy exactly as the original pipeline computed it."""
    x, y, w, h = float(x), float(y), float(w), float(h)
    if w <= 0 or h <= 0:
        return None
    return [x, y, x + w, y + h]


class _CocoReader:
    """Datasets released with COCO json files (CLCXray, PIDray)."""

    def __init__(self, dataset, root, files, basename=False):
        """files: {annotation json: image folder}, both relative to ``root``."""
        self.dataset, self.root = dataset, Path(root)
        self.index = {}
        for ann_file, folder in files.items():
            data = json.loads((self.root / ann_file).read_text())
            cats = {int(c["id"]): c["name"] for c in data["categories"]}
            by_image = {int(im["id"]): (im, []) for im in data["images"]}
            for ann in data["annotations"]:
                by_image[int(ann["image_id"])][1].append(ann)
            for im, anns in by_image.values():
                name = Path(im["file_name"]).name if basename else im["file_name"]
                self.index[f"{folder}/{name}"] = (im, anns, cats)

    def __call__(self, rel):
        im, anns, cats = self.index[rel]
        rec = Record(self.dataset, self.root / rel, int(im.get("width", 0)), int(im.get("height", 0)))
        for ann in anns:
            box = _coco_box(*ann["bbox"])
            if box is None:
                continue
            rec.boxes.append(box)
            rec.labels.append(cats[int(ann["category_id"])])
            rec.segmentations.append(ann.get("segmentation") or [])
        return rec


def clcxray(root):
    return _CocoReader("CLCXray", root, {f"annotations/instances_{s}2017.json": f"images/{s}2017"
                                         for s in ("train", "val", "test")})


def pidray(root):
    parts = {"xray_train.json": "train", "xray_test_easy.json": "easy",
             "xray_test_hard.json": "hard", "xray_test_hidden.json": "hidden"}
    return _CocoReader("PIDray", root, {f"pidray/annotations/{f}": f"pidray/{p}" for f, p in parts.items()},
                       basename=True)


class dvxray:
    """Paired views ``*_OL.png`` / ``*_SD.png``; boxes in ``ol_bb`` / ``sd_bb``."""
    SIZE = (800, 600)  # the size recorded in the converted annotation files

    def __init__(self, root):
        self.root = Path(root)

    def __call__(self, rel):
        stem, view = Path(rel).stem.rsplit("_", 1)
        data = json.loads((self.root / "DvXray_Positive_Samples" / f"{stem}.json").read_text())
        key = {"OL": "ol_bb", "SD": "sd_bb"}[view]
        rec = Record("DvXray", self.root / rel, *self.SIZE)
        for obj in data.get("objects", []):
            raw = obj.get(key)
            if not isinstance(raw, list) or len(raw) != 4:
                continue
            try:
                x1, y1, x2, y2 = [float(v) for v in raw]
            except (TypeError, ValueError):
                continue
            box = _coco_box(x1, y1, max(x2 - x1, 0.0), max(y2 - y1, 0.0))
            if box is not None:
                rec.boxes.append(box)
                rec.labels.append(obj["label"])
                rec.segmentations.append([])
        return rec


class sixray:
    """Positive images of the SIXray10 protocol, Pascal VOC xml boxes."""

    def __init__(self, root):
        self.root = Path(root)

    def __call__(self, rel):
        stem = Path(rel).stem
        xml = ET.parse(self.root / "Annotation" / f"{stem}.xml").getroot()
        rec = Record("SIXray", self.root / rel, int(float(xml.findtext("size/width", "0"))),
                     int(float(xml.findtext("size/height", "0"))))
        for obj in xml.findall("object"):
            label, box = (obj.findtext("name") or "").strip(), obj.find("bndbox")
            if not label or box is None:
                continue
            rec.boxes.append([float(box.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax")])
            rec.labels.append(label)
            rec.segmentations.append([])
        return rec

    def positives(self, split):
        classes = ["Gun", "Knife", "Wrench", "Pliers", "Scissors"]
        with (self.root / "ImageSet" / "10" / f"{split}.csv").open(newline="") as f:
            return [f"Image/{r['name']}.jpg" for r in csv.DictReader(f) if any(r[c].strip() == "1" for c in classes)]


class hixray:
    """One txt per image: ``file class x1 y1 x2 y2`` per line."""

    def __init__(self, root):
        self.root = Path(root)
        self.index = {}
        for split in ("train", "test"):
            for txt in sorted((self.root / split / f"{split}_annotation").glob("*.txt")):
                rows = [line.split() for line in txt.read_text(encoding="utf-8", errors="replace").splitlines()
                        if line.strip()]
                if rows:
                    self.index[f"{split}/{split}_image/{rows[0][0]}"] = rows

    def __call__(self, rel):
        path = self.root / rel
        width, height = _image_size(path)
        rec = Record("HiXray", path, width, height)
        for _, label, *xyxy in self.index[rel]:
            x1, y1, x2, y2 = [float(v) for v in xyxy]
            x1, x2 = max(0.0, min(float(width), x1)), max(0.0, min(float(width), x2))
            y1, y2 = max(0.0, min(float(height), y1)), max(0.0, min(float(height), y2))
            w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
            box = _coco_box(round(x1, 3), round(y1, 3), round(w, 3), round(h, 3)) if w > 0 and h > 0 else None
            if box is not None:
                rec.boxes.append(box)
                rec.labels.append(label)
                rec.segmentations.append([])
        return rec


class pixray:
    """One json per image with labelled polygons; boxes are the polygon extents."""

    def __init__(self, root):
        self.root = Path(root)

    def __call__(self, rel):
        path = self.root / rel
        width, height = _image_size(path)
        data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        rec = Record("PIXray", path, width, height)
        for obj in data.get("objects", []):
            label = str(obj.get("label", "")).strip()
            poly = []
            for p in obj.get("polygon", []):
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    x, y = min(max(float(p[0]), 0.0), float(width)), min(max(float(p[1]), 0.0), float(height))
                    if math.isfinite(x) and math.isfinite(y):
                        poly.append([x, y])
            if not label or len(poly) < 3:
                continue
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            bbox = [min(xs), min(ys), max(0.0, max(xs) - min(xs)), max(0.0, max(ys) - min(ys))]
            box = _coco_box(*[round(v, 3) for v in bbox]) if bbox[2] > 0 and bbox[3] > 0 else None
            if box is None:
                continue
            rec.boxes.append(box)
            rec.labels.append(label)
            rec.segmentations.append([[round(v, 3) for xy in poly for v in xy]])
        return rec


READERS = {"CLCXray": clcxray, "DvXray": dvxray, "SIXray": sixray, "HiXray": hixray, "PIDray": pidray,
           "PIXray": pixray}


def clip_boxes(rec: Record, keep_empty: bool = False) -> Record:
    """Clip boxes to the image and drop degenerate ones (applied to every split)."""
    if rec.width <= 0 or rec.height <= 0:
        raise ValueError(f"invalid image size for {rec.path}")
    boxes, labels, segs = [], [], []
    for box, label, seg in zip(rec.boxes, rec.labels, rec.segmentations):
        if not all(math.isfinite(v) for v in box):
            raise ValueError(f"non-finite box in {rec.path}")
        x1, y1, x2, y2 = [max(0.0, min(v, rec.width if i % 2 == 0 else rec.height)) for i, v in enumerate(box)]
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2, y2])
        labels.append(label)
        segs.append(seg)
    if not boxes and not keep_empty:
        raise ValueError(f"no valid boxes in {rec.path}")
    rec.boxes, rec.labels, rec.segmentations = boxes, labels, segs
    return rec
