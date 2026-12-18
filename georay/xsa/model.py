"""Student / EMA-teacher networks for XSA (DINOv2-style self-distillation)."""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..models.lingbot import IMAGENET_MEAN, IMAGENET_STD, load_lingbot
from ..models.lora import add_lora

MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


class DINOHead(nn.Module):
    """3-layer MLP -> L2-normalised bottleneck -> weight-normalised prototypes (norm fixed to 1).

    Follows the DINO head of DINOv2 (https://github.com/facebookresearch/dinov2,
    Copyright (c) Meta Platforms, Inc. and affiliates, Apache License 2.0).
    """

    def __init__(self, dim=1024, prototypes=65536, hidden=2048, bottleneck=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, bottleneck))
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=.02)
                nn.init.zeros_(m.bias)
        self.prototypes = nn.Parameter(nn.Linear(bottleneck, prototypes, bias=False).weight.detach().clone())

    def forward(self, x):
        return F.linear(F.normalize(self.mlp(x), dim=-1), F.normalize(self.prototypes, dim=-1))


class Network(nn.Module):
    """One side of the self-distillation: backbone + image-level (DINO) and patch-level (iBOT) heads."""

    def __init__(self, backbone, heads):
        super().__init__()
        self.backbone = backbone
        self.dino_head = DINOHead(**heads)
        self.ibot_head = DINOHead(**heads)


def build(cfg, device):
    """Student f_theta and EMA teacher f_xi, both initialised from LingBot-Vision.

    Only the low-rank adapters, the mask token and the heads are trained.
    """
    backbone = load_lingbot(cfg["backbone"], device, torch.float32)
    lora = cfg["lora"]
    blocks = range(len(backbone.blocks)) if lora["blocks"] == "all" else lora["blocks"]
    add_lora(backbone, blocks, lora["rank"], lora["alpha"], lora["seed"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(lora["seed"] + 1)
        student = Network(backbone, cfg["heads"]).to(device)
    for n, p in student.named_parameters():
        p.requires_grad_("lora_" in n or n == "backbone.mask_token" or not n.startswith("backbone."))
    teacher = copy.deepcopy(student).requires_grad_(False).eval()
    student.backbone.eval()  # LingBot-Vision has no dropout / drop-path; keeps RoPE augmentation off
    return student, teacher


@torch.no_grad()
def ema_update(student, teacher, momentum):
    """xi <- m * xi + (1 - m) * theta for the trained parameters."""
    for (n, s), (m, t) in zip(student.named_parameters(), teacher.named_parameters()):
        assert n == m
        if s.requires_grad:
            t.mul_(momentum).add_(s.detach(), alpha=1 - momentum)


def normalize(x):
    return (x.float() / 255 - MEAN.to(x.device)) / STD.to(x.device)


def forward_tokens(vit, crops, masks, use_checkpoint):
    """Runs a list of crop batches (shared blocks, separate token sequences).

    Returns per crop batch the normalised class token [B, C] and patch tokens [B, N, C].
    """
    xs, ropes = [], []
    for x, m in zip(crops, masks):
        t, (h, w) = vit.prepare_tokens_with_masks(x, m)
        xs.append(t)
        ropes.append(vit.rope_embed(H=h, W=w))
    for block in vit.blocks:
        xs = checkpoint(block, xs, ropes, use_reentrant=False) if use_checkpoint else block(xs, ropes)
    prefix = vit.n_storage_tokens + 1
    return [(y[:, 0], y[:, prefix:]) for y in (vit.norm(x) for x in xs)]
