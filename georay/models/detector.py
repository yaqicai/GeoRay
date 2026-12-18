"""GeoRay detector: frozen (XSA-adapted) LingBot-Vision + ESR + RT-DETR-L hybrid encoder / decoder.

The detector reads the last tapped block (block 24): three 1x1 projections with BatchNorm
produce the stride-8/16/32 pyramid P_3..P_5, which ESR enhances with gated edge features
before the RT-DETR hybrid encoder and decoder. Layers 1-3 of the ultralytics model are
placeholders that receive this pyramid, so the RT-DETR modules, loss, trainer, validator
and predictor of ultralytics are used unchanged.
"""
from __future__ import annotations

import copy
import warnings

import torch
import torch.nn.functional as F
from torch import nn
from ultralytics.nn.tasks import RTDETRDetectionModel

from ..data.taxonomy import CATEGORIES
from .esr import ESR, EdgeOutputs
from .lingbot import LINGBOT_LARGE, FrozenLingBot
from .losses import PartialLabelRTDETRLoss, outline_loss, pseudo_edge_loss

STRIDES = (8, 16, 32)

# RT-DETR-L hybrid encoder + decoder on a 256-channel P3/P4/P5 pyramid (layers 1-3).
RTDETR_HEAD = {
    "scale": "l",
    "scales": {"l": [1.00, 1.00, 1024]},
    "backbone": [[-1, 1, "nn.Identity", []]] + [[0, 1, "nn.Identity", []] for _ in STRIDES],
    "head": [
        [3, 1, "Conv", [256, 1, 1, None, 1, 1, False]],
        [-1, 1, "AIFI", [1024, 8]],
        [-1, 1, "Conv", [256, 1, 1]],
        [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
        [2, 1, "Conv", [256, 1, 1, None, 1, 1, False]],
        [[-2, -1], 1, "Concat", [1]],
        [-1, 3, "RepC3", [256]],
        [-1, 1, "Conv", [256, 1, 1]],
        [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
        [1, 1, "Conv", [256, 1, 1, None, 1, 1, False]],
        [[-2, -1], 1, "Concat", [1]],
        [-1, 3, "RepC3", [256]],
        [-1, 1, "Conv", [256, 3, 2]],
        [[-1, 11], 1, "Concat", [1]],
        [-1, 3, "RepC3", [256]],
        [-1, 1, "Conv", [256, 3, 2]],
        [[-1, 6], 1, "Concat", [1]],
        [-1, 3, "RepC3", [256]],
        [[15, 18, 21], 1, "RTDETRDecoder", ["nc"]],
    ],
}


class Readout(nn.Module):
    """P_s = BN(Conv1x1(resize(F_24))) at stride s."""

    def __init__(self, in_dim=1024, out_dim=256, stride=8):
        super().__init__()
        self.stride = int(stride)
        self.proj = nn.Conv2d(in_dim, out_dim, 1, bias=False)
        self.norm = nn.BatchNorm2d(out_dim, eps=1e-3, momentum=0.03)  # ultralytics BatchNorm defaults

    def forward(self, feature, image_hw, dtype):
        size = tuple(max(int(s) // self.stride, 1) for s in image_hw)
        z = F.interpolate(feature, size, mode="bilinear", align_corners=False)
        return self.norm(self.proj(z.to(self.proj.weight.dtype))).to(dtype)


class GeoRayDetector(RTDETRDetectionModel):
    """RT-DETR on a frozen LingBot-Vision backbone, with optional ESR.

    Args:
        nc: number of classes (22 in the unified space).
        backbone: LingBot-Vision weights; GeoRay uses the XSA export, the baseline the released model.
        esr: ESR keyword arguments, or None for the plain frozen-backbone detector.
        taps: 1-based backbone blocks tapped by ESR; the detector reads the last one.
    """

    def __init__(self, nc=len(CATEGORIES), backbone=LINGBOT_LARGE, esr=None, taps=(6, 12, 18, 24), verbose=False):
        cfg = copy.deepcopy(RTDETR_HEAD)
        cfg["nc"] = int(nc)
        cfg["head"][-1][-1] = [int(nc)]
        super().__init__(cfg, ch=256, nc=int(nc), verbose=verbose)
        self.nc = int(nc)
        self.names = {i: n for i, n in enumerate(CATEGORIES)} if nc == len(CATEGORIES) else self.names
        self.backbone = FrozenLingBot(backbone, taps)
        self.readout = nn.ModuleList(Readout(1024, 256, s) for s in STRIDES)
        self.esr = ESR(**esr) if esr is not None else None
        self.edge_metrics = {}
        self._edge_logits = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_edge_logits"] = None
        return state

    # ------------------------------------------------------------------ forward
    def extract(self, x):
        """Backbone tap maps and (with ESR) the edge outputs."""
        if self.esr is None:
            return self.backbone(x), None
        edges = EdgeOutputs()
        taps = self.backbone(x, hook=self.esr.hook(edges))
        return taps, self.esr.finish(edges, taps)

    def pyramid(self, x):
        image_hw, dtype = x.shape[-2:], x.dtype
        if x.shape[1] != 3 or (not x.is_cuda and max(image_hw) <= 64):
            # ultralytics profiling / shape probes: skip the ViT
            return [x.new_zeros(len(x), 256, max(image_hw[0] // s, 1), max(image_hw[1] // s, 1)) for s in STRIDES], None
        taps, edges = self.extract(x)
        pyramid = [r(taps[-1], image_hw, dtype) for r in self.readout]
        if edges is not None:
            pyramid = self.esr.enhance(pyramid, edges)
        return pyramid, edges

    def predict(self, x, profile=False, visualize=False, batch=None, augment=False):
        pyramid, edges = self.pyramid(x)
        self._edge_logits = edges.logits if (self.training and edges is not None) else None
        y = []
        for m in self.model[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = pyramid[m.i - 1] if m.i in (1, 2, 3) else m(x)
            y.append(x if m.i in self.save else None)
        head = self.model[-1]
        return head([y[j] for j in head.f], batch)

    # ------------------------------------------------------------------ loss
    def init_criterion(self):
        return PartialLabelRTDETRLoss(nc=self.nc, use_vfl=True)

    def loss(self, batch, preds=None):
        if not hasattr(self, "criterion"):
            self.criterion = self.init_criterion()
        self.criterion.class_masks = batch.get("class_masks")
        try:
            total, items = super().loss(batch, preds)
        finally:
            self.criterion.class_masks = None
        if self.training and self._edge_logits is not None:
            outline = outline_loss(self._edge_logits, batch["edge_outline"], batch["edge_outline_valid"])
            pseudo = pseudo_edge_loss(self._edge_logits, batch["edge_pseudo"])
            total = total + outline + pseudo
            self.edge_metrics = {"outline_loss": float(outline.detach()), "pseudo_edge_loss": float(pseudo.detach())}
        self._edge_logits = None
        return total, items


def build_detector(cfg, nc=len(CATEGORIES)):
    """Detector from the ``model`` section of a GeoRay config."""
    esr = cfg.get("esr")
    return GeoRayDetector(nc=nc, backbone=cfg["backbone"], esr=esr if esr else None,
                          taps=tuple(cfg.get("taps", (6, 12, 18, 24))))


def load_detector(checkpoint, backbone=None, device="cpu"):
    """An ultralytics ``RTDETR`` wrapper around a GeoRay checkpoint.

    ``backbone`` overrides the backbone weights recorded in the checkpoint (they are not
    stored in it), e.g. a local copy of the XSA export.
    """
    from ultralytics import RTDETR

    model = RTDETR(str(checkpoint))
    if backbone is not None:
        recorded = getattr(model.model.backbone, "weights", None)
        if recorded and str(recorded) != str(backbone):
            warnings.warn(f"using backbone {backbone} instead of {recorded}, recorded in the checkpoint; "
                          "it must hold the weights the detector was trained on", stacklevel=2)
        model.model.backbone.weights = str(backbone)
    return model.to(device) if device else model
