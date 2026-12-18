"""Low-rank adapters for the linear layers of the LingBot-Vision ViT (used during XSA)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

TARGETS = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) B A x, with B = 0 at initialisation (exact identity wrapper)."""

    def __init__(self, base, rank, alpha, generator):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        a = torch.empty(self.rank, base.in_features)
        bound = 1 / math.sqrt(base.in_features)  # kaiming_uniform_(a=sqrt(5)) bound
        a.uniform_(-bound, bound, generator=generator)
        self.lora_a = nn.Parameter(a.to(base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, self.rank, device=base.weight.device))

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale

    def merged_weight(self):
        return self.base.weight + self.scale * (self.lora_b @ self.lora_a)


def add_lora(vit, blocks, rank, alpha, seed, targets=TARGETS):
    """Wrap ``targets`` of the given blocks; base weights are frozen. Initialisation depends only on ``seed``."""
    generator = torch.Generator().manual_seed(int(seed))
    for i in blocks:
        block = vit.blocks[i]
        for path in targets:
            parent_name, child = path.split(".")
            parent = getattr(block, parent_name)
            base = getattr(parent, child)
            setattr(parent, child, LoRALinear(base, rank, alpha, generator))
            base.requires_grad_(False)


@torch.no_grad()
def merged_state_dict(vit):
    """Backbone weights with LoRA folded in, keys identical to the released LingBot-Vision checkpoint."""
    state = {f"{name}.weight": m.merged_weight().detach().cpu().clone()
             for name, m in vit.named_modules() if isinstance(m, LoRALinear)}
    for k, v in vit.state_dict().items():
        if ".lora_" not in k:
            state.setdefault(k.replace(".base.", "."), v.detach().cpu().clone())
    return state
