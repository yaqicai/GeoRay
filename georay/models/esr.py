"""Edge-guided structural re-injection (ESR).

Notation follows the paper. At each tapped depth k (blocks 6/12/18/24 of the frozen
backbone, features F_k):

    z_k = A_k(F_k)                      edge features            (``adapters[k]``)
    e_k = w_k^T z_k                     edge logits              (``edge_heads[k]``)
    r_k = flatten(V_k(z_k * sigma(e_k)))  re-injected residual   (``reinject_proj[k]``, k < 4)
    T_{k+1} = Phi_{k+1}(T_k + r_k)

The four edge-logit maps are fused by a 1x1 convolution into the gate
g = sigma(CONV{e_1..e_4}) (``gate_conv``), and every detector pyramid level s is enhanced by

    zbar_s = sum_j softmax(alpha_s)_j z_j              (``pyramid_alpha[s]``)
    P~_s   = P_s + U_s(resize_s(zbar_s) * resize_s(g)) (``pyramid_proj[s]``)

V_k and U_s are zero-initialised, so at initialisation the detector equals the same
LingBot-based detector without ESR. As a safety cap, each residual r_k is rescaled per
image so that RMS(r_k) <= ``max_residual_ratio`` * RMS(T_k) (scale computed without gradient).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class EdgeAdapter(nn.Sequential):
    """A_k: 1x1 reduction, 3x3 depth-wise and 1x1 convolutions with GroupNorm and GELU."""

    def __init__(self, in_dim=1024, dim=64):
        super().__init__(nn.Conv2d(in_dim, dim, 1, bias=False), nn.GroupNorm(8, dim), nn.GELU(),
                         nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False), nn.GroupNorm(8, dim), nn.GELU(),
                         nn.Conv2d(dim, dim, 1, bias=False))


def limit_residual(stream, residual, ratio):
    """Per-image rescaling so that RMS(residual) <= ratio * RMS(stream); the scale carries no gradient."""
    with torch.no_grad():
        dims = tuple(range(1, stream.ndim))
        base = stream.float().square().mean(dims, keepdim=True).sqrt()
        res = residual.float().square().mean(dims, keepdim=True).sqrt()
        scale = (ratio * base / res.clamp_min(1e-12)).clamp(max=1)
    return residual * scale.to(residual.dtype)


@dataclass
class EdgeOutputs:
    features: list = field(default_factory=lambda: [None] * 4)   # z_k
    logits: list = field(default_factory=lambda: [None] * 4)     # e_k, then the fused gate logit


class ESR(nn.Module):
    def __init__(self, in_dim=1024, dim=64, num_taps=4, reinject_taps=(0, 1, 2), num_levels=3, pyramid_dim=256,
                 max_residual_ratio=0.10, init_seed=42):
        super().__init__()
        self.num_taps = int(num_taps)
        self.reinject_taps = tuple(int(k) for k in reinject_taps)
        self.max_residual_ratio = float(max_residual_ratio)
        # A fixed CPU seed makes the ESR initialisation independent of the detector's RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(init_seed)
            self.adapters = nn.ModuleList(EdgeAdapter(in_dim, dim) for _ in range(num_taps))
            self.edge_heads = nn.ModuleList(nn.Conv2d(dim, 1, 1) for _ in range(num_taps))
            self.gate_conv = nn.Conv2d(num_taps, 1, 1)
            self.pyramid_proj = nn.ModuleList(nn.Conv2d(dim, pyramid_dim, 1) for _ in range(num_levels))
            self.pyramid_alpha = nn.Parameter(torch.zeros(num_levels, num_taps))
            self.reinject_proj = nn.ModuleList(nn.Conv2d(dim, in_dim, 1) for _ in self.reinject_taps)
        nn.init.constant_(self.gate_conv.weight, 1 / num_taps)
        nn.init.zeros_(self.gate_conv.bias)
        for m in [*self.pyramid_proj, *self.reinject_proj]:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def edge(self, k, feature):
        """(z_k, e_k) of tap k."""
        a = self.adapters[k]
        z = a(feature.to(a[0].weight.dtype))
        return z, self.edge_heads[k](z)

    def hook(self, out: EdgeOutputs):
        """Backbone hook: records (z_k, e_k) and returns the gated residual r_k for re-injected taps."""
        def run(k, feature, stream):
            z, e = self.edge(k, feature)
            out.features[k], out.logits[k] = z, e
            if k not in self.reinject_taps:
                return None
            proj = self.reinject_proj[self.reinject_taps.index(k)]
            r = proj((z * e.sigmoid()).to(proj.weight.dtype)).flatten(2).transpose(1, 2)  # [B, N, C]
            return limit_residual(stream, r, self.max_residual_ratio)
        return run

    def finish(self, out: EdgeOutputs, taps):
        """Edge branch of the last tap (not re-injected) and the fused gate logit at 4x the tap resolution."""
        k = self.num_taps - 1
        out.features[k], out.logits[k] = self.edge(k, taps[k])
        size = (taps[0].shape[-2] * 4, taps[0].shape[-1] * 4)
        out.logits = out.logits[:self.num_taps] + [self.gate_conv(torch.cat([resize(e, size) for e in out.logits], 1))]
        return out

    def enhance(self, pyramid, out: EdgeOutputs):
        """P~_s = P_s + U_s(resize(zbar_s) * resize(g))."""
        gate = out.logits[-1].sigmoid()
        enhanced = []
        for alpha, proj, p in zip(self.pyramid_alpha, self.pyramid_proj, pyramid):
            zbar = sum(w * z for w, z in zip(alpha.softmax(0), out.features))
            f = resize(zbar, p.shape[-2:]) * resize(gate, p.shape[-2:])
            enhanced.append(p + proj(f.to(proj.weight.dtype)).to(p.dtype))
        return enhanced
