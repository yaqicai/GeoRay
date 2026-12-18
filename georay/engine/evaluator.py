"""Per-dataset COCO evaluation in the unified category space.

Each test set is evaluated on its own with COCO box AP (AP50:95, AP50, AP75); only
predictions of the classes annotated by that dataset are kept. The reported score is
the unweighted mean over datasets.
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..data.taxonomy import CATEGORIES, DATASET_CATEGORIES

METRICS = ("mAP50-95", "mAP50", "mAP75")


def load_split(ann_file, datasets=None, keep_empty=True):
    """{dataset: [(path, width, height, [[x1, y1, x2, y2], ...], [label, ...])]}.

    Images without boxes are kept by default (Tab. 4 of the paper); ``keep_empty=False`` drops
    them (Tab. 3, which leaves out the 522 test images without boxes).
    """
    data = json.loads(Path(ann_file).read_text())
    cats = {c["id"]: c["name"] for c in data["categories"]}
    anns = defaultdict(list)
    for a in data["annotations"]:
        anns[a["image_id"]].append(a)
    out = defaultdict(list)
    for im in data["images"]:
        if datasets and im["dataset"] not in datasets:
            continue
        boxes, labels = [], []
        for a in anns[im["id"]]:
            x, y, w, h = a["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(cats[a["category_id"]])
        if not boxes and not keep_empty:
            continue
        out[im["dataset"]].append((im["file_name"], im["width"], im["height"], boxes, labels))
    return dict(out)


def _coco_gt(records, names):
    cat = {n: i + 1 for i, n in enumerate(names)}
    images, annotations = [], []
    for image_id, (path, width, height, boxes, labels) in enumerate(records, 1):
        images.append(dict(id=image_id, file_name=str(path), width=int(width) if width > 0 else 1,
                           height=int(height) if height > 0 else 1))
        for (x1, y1, x2, y2), label in zip(boxes, labels):
            w, h = x2 - x1, y2 - y1
            if label in cat and w > 0 and h > 0:
                annotations.append(dict(id=len(annotations) + 1, image_id=image_id, category_id=cat[label],
                                        bbox=[x1, y1, w, h], area=w * h, iscrowd=0))
    return dict(images=images, annotations=annotations, categories=[dict(id=i, name=n) for n, i in cat.items()])


def predict(model, paths, imgsz=512, batch=64, device="0", conf=0.001, iou=0.7, max_det=300):
    """COCO-style detections (1-based image ids following ``paths``) from an ultralytics RT-DETR model."""
    names = model.model.names
    detections = []
    for start in range(0, len(paths), batch):
        chunk = [str(p) for p in paths[start:start + batch]]
        results = model.predict(source=chunk, imgsz=imgsz, device=device, batch=len(chunk), conf=conf, iou=iou,
                                max_det=max_det, verbose=False, save=False)
        for j, r in enumerate(results):
            if r.boxes is None or not len(r.boxes):
                continue
            for (x1, y1, x2, y2), score, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                                  r.boxes.cls.cpu().numpy().astype(int)):
                if x2 > x1 and y2 > y1:
                    detections.append(dict(image_id=start + j + 1, label=names[int(c)],
                                           bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                                           score=float(score)))
    return detections


def coco_metrics(records, detections, names=CATEGORIES, allowed=None):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = _coco_gt(records, names)
    cat = {n: i + 1 for i, n in enumerate(names)}
    allowed = set(allowed) if allowed is not None else set(names)
    dt = [dict(image_id=d["image_id"], category_id=cat[d["label"]], bbox=d["bbox"], score=d["score"])
          for d in detections if d["label"] in allowed and d["label"] in cat]
    counts = defaultdict(int)
    for a in gt["annotations"]:
        counts[names[a["category_id"] - 1]] += 1
    result = dict(images=len(records), annotations=len(gt["annotations"]), detections=len(dt))
    if not dt:
        return dict(result, **{m: 0.0 for m in METRICS}, per_class={})
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "gt.json").write_text(json.dumps(gt))
        (Path(tmp) / "dt.json").write_text(json.dumps(dt))
        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt = COCO(str(Path(tmp) / "gt.json"))
            ev = COCOeval(coco_gt, coco_gt.loadRes(str(Path(tmp) / "dt.json")), "bbox")
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
    precision = ev.eval["precision"]  # [IoU, recall, class, area, max_dets]
    thr = ev.params.iouThrs
    i50, i75 = int(np.argmin(np.abs(thr - .5))), int(np.argmin(np.abs(thr - .75)))
    mean = lambda v: float(v[v > -1].mean()) if (v > -1).any() else 0.0
    per_class = {n: dict(annotations=counts[n], **{"AP50-95": mean(precision[:, :, k, 0, -1]),
                                                   "AP50": mean(precision[i50, :, k, 0, -1]),
                                                   "AP75": mean(precision[i75, :, k, 0, -1])})
                 for k, n in enumerate(names) if counts[n] > 0}
    return dict(result, **dict(zip(METRICS, map(float, ev.stats[:3]))), per_class=per_class)


def evaluate(model, ann_file, datasets=None, imgsz=512, batch=64, device="0", log=print, keep_empty=True):
    """Per-dataset metrics and their unweighted mean (``macro``)."""
    rows = {}
    for dataset, records in load_split(ann_file, datasets, keep_empty).items():
        detections = predict(model, [r[0] for r in records], imgsz=imgsz, batch=batch, device=device)
        rows[dataset] = coco_metrics(records, detections, allowed=DATASET_CATEGORIES[dataset])
        log(f"{dataset:8s} images={rows[dataset]['images']:6d} " +
            " ".join(f"{m}={rows[dataset][m]:.4f}" for m in METRICS))
    macro = {m: sum(r[m] for r in rows.values()) / len(rows) for m in METRICS}
    log("mean     " + " ".join(f"{m}={v:.4f}" for m, v in macro.items()))
    return dict(datasets=rows, macro=macro)
