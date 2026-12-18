# GeoRay

Official implementation of **GeoRay** from "Exploring Geometric Pretraining for X-ray Prohibited
Item Detection".

[Project page](https://yaqicai.github.io/GeoRay/) · [Paper (arXiv)](https://arxiv.org/abs/2612.28437)

GeoRay detects prohibited items on six X-ray datasets (CLCXray, DvXray, SIXray, HiXray, PIDray,
PIXray) with one RT-DETR detector on a frozen LingBot-Vision ViT-L/16 backbone. It adds X-ray
semantic adaptation (XSA) of the backbone and edge-guided structural re-injection (ESR).

## Installation

```bash
conda create -n georay python=3.11 -y && conda activate georay
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
git clone https://github.com/robbyant/lingbot-vision.git
git -C lingbot-vision checkout 151e46321bae4399f8568829f190c7bdec216b49
pip install --no-deps -e lingbot-vision
```

Keep `--no-deps` and `torch<2.6`: Ultralytics 8.0.227 does not work with NumPy 2 or PyTorch 2.6+.
The LingBot-Vision weights (`robbyant/lingbot-vision-vit-large`) are downloaded from Hugging Face
on first use.

## Data

Download the six datasets from their authors, keep their original folder layouts (see
`georay/data/sources.py`), and build the annotation files:

```bash
python tools/prepare_datasets.py --root /path/to/xray --output data/georay
# or per dataset: --CLCXray ... --DvXray ... --SIXray ... --HiXray ... --PIDray ... --PIXray ...
```

The train / val / test image lists of the paper are in `data/splits.json.gz`:

| split | CLCXray | DvXray | SIXray | HiXray | PIDray | PIXray | total |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 7,652 | 6,724 | 6,996 | 34,163 | 28,954 | 3,532 | 88,021 |
| val | 500 | 500 | 500 | 500 | 500 | 500 | 3,000 |
| test | 956 | 1,500 | 1,412 | 9,069 | 18,220 | 757 | 31,914 |

## Training

**1. XSA** (about 27 h on one H100):

```bash
python tools/train_xsa.py configs/xsa.yaml        # -> checkpoints/xsa_lingbot_vitl/model.pt
```

For multi-GPU training with `torchrun`, divide the per-GPU batch sizes by the number of GPUs,
e.g. on four GPUs add `--set optim.batch_per_gpu=32 optim.highres_batch_per_gpu=8`.

**2. Edge targets** for ESR (outlines from the annotations, pseudo-edges from
[SAUGE](https://github.com/Star-xing1/SAUGE)). Run from this folder with `--sauge-root` pointing
to a SAUGE checkout:

```bash
python tools/make_edge_targets.py --kind outline --data data/georay --output data/edge_targets
python tools/make_edge_targets.py --kind pseudo_edge --data data/georay --output data/edge_targets \
    --sauge-root /path/to/SAUGE --sam-checkpoint sam_vit_b_01ec64.pth \
    --sauge-checkpoint /path/to/SAUGE/ckpt/bsds/sauge_vitb.pth            # --shard i --shards n to split
```

**3. Detector** (about 22 h and 37 GB on one H100):

```bash
python tools/train_detector.py configs/georay_mixed.yaml          # GeoRay, mixed training
python tools/train_detector.py configs/georay_single.yaml --set "data.datasets=[HiXray]" --name georay_HiXray
python tools/train_detector.py configs/lingbot_baseline.yaml      # frozen LingBot-Vision baseline
```

Ablations:

```bash
python tools/train_detector.py configs/lingbot_baseline.yaml \
    --set model.backbone=checkpoints/xsa_lingbot_vitl --name xsa_only          # + XSA
python tools/train_detector.py configs/georay_mixed.yaml \
    --set model.backbone=robbyant/lingbot-vision-vit-large --name esr_only     # + ESR
```

Outputs go to `runs/<name>/`. Use a different `--name` for each run; re-running a command resumes
it. Any config value can be changed with `--set key.sub=value`.

## Evaluation and inference

```bash
python tools/evaluate.py --weights runs/georay_mixed/weights/best.pt --output runs/georay_mixed/test.json
python tools/evaluate.py --weights runs/georay_HiXray/weights/best.pt --datasets HiXray --skip-empty
python tools/predict.py --weights runs/georay_mixed/weights/best.pt --source images/
```

`evaluate.py` reports COCO AP for each test set and the mean over the six datasets. Add
`--skip-empty` to leave out test images without boxes, as in Tab. 3 of the paper. If the backbone
path recorded in a checkpoint does not exist on your machine, pass it with `--backbone`.

Expected result of GeoRay (mixed training, AP50:95 %):

| CLCXray | DvXray | SIXray | HiXray | PIDray | PIXray | mean |
|---:|---:|---:|---:|---:|---:|---:|
| 59.1 | 68.0 | 64.6 | 50.7 | 71.9 | 83.1 | 66.2 |

## Acknowledgements

This code builds on [Ultralytics](https://github.com/ultralytics/ultralytics),
[LingBot-Vision](https://github.com/robbyant/lingbot-vision),
[DINOv2](https://github.com/facebookresearch/dinov2) and
[SAUGE](https://github.com/Star-xing1/SAUGE).

## Citation

```bibtex
@article{cai2026georay,
  title   = {Exploring Geometric Pretraining for X-ray Prohibited Item Detection},
  author  = {Cai, Yaqi and Liu, Mingxuan and Ricci, Elisa and Xue, Feng and Vaquero, Lorenzo},
  journal = {arXiv preprint arXiv:2612.28437},
  year    = {2026}
}
```

## License

[AGPL-3.0](LICENSE). Code adapted from DINOv2 keeps its [Apache-2.0](LICENSE-APACHE-2.0) notice.
The datasets and the LingBot-Vision weights keep their own licenses.
