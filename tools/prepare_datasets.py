#!/usr/bin/env python3
"""Build the unified-category annotation files used by GeoRay.

Reads the six datasets in their original layout (see ``georay/data/sources.py``) and the
image lists in ``data/splits.json.gz``, maps every label to the 22 unified categories,
clips boxes to the image, and writes to ``--output``:

    instances_{train,val,test}.json   merged COCO files (absolute paths, per-image ``dataset``)
    manifest.json, data.yaml          split / category metadata used by the trainer
    xsa_pool.txt                      unlabeled pool for XSA (train images + DvXray negatives)

Example:
    python tools/prepare_datasets.py --root /data/xray --output data/georay
where /data/xray contains CLCXray/ DvXray/ SIXray/ HiXray/ PIDray/ PIXray/
(use --CLCXray PATH etc. to point at datasets stored elsewhere).
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from georay.data.sources import READERS, clip_boxes  # noqa: E402
from georay.data.taxonomy import CATEGORIES, DATASET_CATEGORIES, DATASETS, EXCLUDED_LABELS, to_unified  # noqa: E402

# image / box counts of the files used in the paper (checked after conversion)
EXPECTED = {"train": (88021, 163152), "val": (3000, 6132), "test": (31914, 49378)}


def to_coco(records, split, with_segmentation):
    cat = {n: i + 1 for i, n in enumerate(CATEGORIES)}
    images, annotations = [], []
    for image_id, rec in enumerate(records, 1):
        images.append(dict(id=image_id, file_name=str(rec.path), width=int(rec.width), height=int(rec.height),
                           dataset=rec.dataset))
        for (x1, y1, x2, y2), label, seg in zip(rec.boxes, rec.labels, rec.segmentations):
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue
            annotations.append(dict(id=len(annotations) + 1, image_id=image_id, category_id=cat[label],
                                    bbox=[x1, y1, w, h], area=w * h, iscrowd=0,
                                    segmentation=seg if with_segmentation else []))
    return dict(info=dict(description=f"GeoRay {split}: six X-ray datasets, 22 unified categories"),
                images=images, annotations=annotations,
                categories=[dict(id=i, name=n) for n, i in cat.items()])


def convert(split, rows, readers):
    records, dropped = [], collections.Counter()
    for dataset, rel in rows:
        rec = readers[dataset](rel)
        labels = [to_unified(l) for l in rec.labels]
        for l, u in zip(rec.labels, labels):
            if u is None:
                if l not in EXCLUDED_LABELS.get(dataset, ()):
                    raise ValueError(f"{dataset} label {l!r} has no unified category ({rec.path})")
                dropped[f"{dataset}/{l}"] += 1
        keep = [i for i, u in enumerate(labels) if u is not None]
        rec.boxes = [rec.boxes[i] for i in keep]
        rec.labels = [labels[i] for i in keep]
        rec.segmentations = [rec.segmentations[i] for i in keep]
        records.append(clip_boxes(rec, keep_empty=split == "test"))
    return records, dropped


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, help="folder containing the six dataset folders")
    for d in DATASETS:
        p.add_argument(f"--{d}", type=Path, default=None, help=f"{d} folder (default: ROOT/{d})")
    p.add_argument("--output", type=Path, default=REPO / "data/georay")
    p.add_argument("--splits", type=Path, default=REPO / "data/splits.json.gz")
    p.add_argument("--pool", type=Path, default=REPO / "data/xsa_pool.json.gz")
    a = p.parse_args()
    roots = {d: (getattr(a, d) or (a.root / d if a.root else None)) for d in DATASETS}
    missing = [d for d, r in roots.items() if r is None or not Path(r).is_dir()]
    if missing:
        p.error(f"dataset folders not found: {missing}")
    roots = {d: Path(r).resolve() for d, r in roots.items()}
    readers = {}
    for d in DATASETS:
        print(f"indexing {d} ({roots[d]})", flush=True)
        readers[d] = READERS[d](roots[d])

    splits = json.loads(gzip.open(a.splits, "rt", encoding="utf-8").read())["splits"]
    a.output.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, rows in splits.items():
        records, dropped = convert(split, rows, readers)
        coco = to_coco(records, split, with_segmentation=split == "train")
        (a.output / f"instances_{split}.json").write_text(json.dumps(coco))
        n_img, n_ann = len(coco["images"]), len(coco["annotations"])
        counts[split] = dict(images=n_img, annotations=n_ann,
                             per_dataset=dict(collections.Counter(r.dataset for r in records)))
        status = "ok" if (n_img, n_ann) == EXPECTED.get(split) else f"EXPECTED {EXPECTED.get(split)}"
        print(f"{split:5s}: {n_img} images, {n_ann} boxes ({status}); dropped labels {dict(dropped)}", flush=True)

    names = list(CATEGORIES)
    (a.output / "data.yaml").write_text("\n".join(
        [f"path: {a.output.resolve()}", "train: instances_train.json", "val: instances_val.json",
         "test: instances_test.json", "names:"] + [f"  {i}: {n}" for i, n in enumerate(names)]) + "\n")
    (a.output / "manifest.json").write_text(json.dumps(dict(
        names=names, nc=len(names), datasets={d: str(r) for d, r in roots.items()},
        dataset_categories=DATASET_CATEGORIES, splits={s: f"instances_{s}.json" for s in splits}, counts=counts),
        indent=2))
    pool = json.loads(gzip.open(a.pool, "rt", encoding="utf-8").read())["images"]
    (a.output / "xsa_pool.txt").write_text("\n".join(str(roots[d] / rel) for d, rel in pool) + "\n")
    absent = [str(roots[d] / rel) for d, rel in pool if not (roots[d] / rel).is_file()]
    print(f"xsa pool: {len(pool)} images ({len(absent)} missing)", flush=True)
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
