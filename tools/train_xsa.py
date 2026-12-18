#!/usr/bin/env python3
"""X-ray semantic adaptation of LingBot-Vision (step 1 of GeoRay).

    python tools/train_xsa.py configs/xsa.yaml                       # one GPU
    torchrun --nproc_per_node=4 tools/train_xsa.py configs/xsa.yaml --set optim.batch_per_gpu=32 \
        optim.highres_batch_per_gpu=8                                # several GPUs, same global batch

Writes ``<output>/model.pt`` (EMA teacher, adapters merged), loadable as the detector backbone.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from georay.config import load_config  # noqa: E402
from georay.xsa.train import run  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides, e.g. output=runs/xsa")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--smoke", action="store_true", help="a few steps per stage (integration test)")
    a = p.parse_args()
    run(load_config(a.config, a.set), smoke=a.smoke, workers=a.workers)
