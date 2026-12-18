#!/usr/bin/env python3
"""Run a GeoRay detector on images and save visualisations.

    python tools/predict.py --weights runs/georay_mixed/weights/best.pt --source path/to/images --conf 0.3
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from georay.models import load_detector  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--backbone", default=None)
    p.add_argument("--source", required=True, help="image, folder or glob")
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--device", default="0")
    p.add_argument("--project", default="runs/predict")
    a = p.parse_args()
    model = load_detector(a.weights, backbone=a.backbone, device=None)
    model.predict(source=a.source, imgsz=a.imgsz, conf=a.conf, device=a.device, save=True, project=a.project,
                  name="georay", exist_ok=True)
