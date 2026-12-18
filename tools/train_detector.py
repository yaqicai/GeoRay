#!/usr/bin/env python3
"""Train a GeoRay detector (step 2), or the frozen LingBot-Vision baseline.

    python tools/train_detector.py configs/georay_mixed.yaml
    python tools/train_detector.py configs/georay_single.yaml --set "data.datasets=[PIDray]" --name georay_PIDray

Outputs go to ``runs/<name>/`` (``weights/best.pt`` is selected on the validation split).
Re-running the same command resumes an interrupted run from ``resume.pt``.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from georay.config import load_config  # noqa: E402
from georay.engine import GeoRayTrainer  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides, e.g. train.steps=30")
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default=None, help="run name (default: config name)")
    p.add_argument("--device", default="0")
    a = p.parse_args()
    GeoRayTrainer(load_config(a.config, a.set), project=Path(a.project).resolve(), name=a.name, device=a.device).train()
