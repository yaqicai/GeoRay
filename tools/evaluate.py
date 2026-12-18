#!/usr/bin/env python3
"""Evaluate a GeoRay checkpoint on the six test sets (COCO AP per dataset and their mean).

    python tools/evaluate.py --weights runs/georay_mixed/weights/best.pt --backbone checkpoints/xsa_lingbot_vitl

``--backbone`` points at the backbone weights the detector was trained on (XSA export for
GeoRay, the released LingBot-Vision for the baseline); they are not stored in checkpoints.
By default all test images are scored, as in Tab. 4 of the paper; ``--skip-empty`` leaves out
the images without boxes, as in Tab. 3.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from georay.engine.evaluator import evaluate  # noqa: E402
from georay.models import load_detector  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--backbone", default=None, help="override the backbone weights recorded in the checkpoint")
    p.add_argument("--data", type=Path, default=REPO / "data/georay", help="output of tools/prepare_datasets.py")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--datasets", nargs="*", default=None, help="subset of datasets (default: all six)")
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default="0")
    p.add_argument("--skip-empty", action="store_true",
                   help="leave out test images without boxes (protocol of Tab. 3; default: Tab. 4)")
    p.add_argument("--output", type=Path, default=None, help="JSON report")
    a = p.parse_args()
    model = load_detector(a.weights, backbone=a.backbone, device=None)
    report = evaluate(model, a.data / f"instances_{a.split}.json", a.datasets, a.imgsz, a.batch, a.device,
                      keep_empty=not a.skip_empty)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(dict(weights=str(a.weights), split=a.split, skip_empty=a.skip_empty, **report), indent=2))
