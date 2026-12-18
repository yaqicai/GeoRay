# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0
# Modified by the GeoRay authors: adapted from the DINOv2 losses
# (https://github.com/facebookresearch/dinov2) for this code base.
"""XSA objectives (DINOv2 semantics): DINO, iBOT and KoLeo, with Sinkhorn-Knopp teacher targets."""
from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F


@torch.no_grad()
def sinkhorn_knopp(logits, temp, count=None, iterations=3):
    m = logits.float().max().clone()  # a global shift does not change the result; avoids overflow
    if dist.is_initialized():
        dist.all_reduce(m, op=dist.ReduceOp.MAX)
    q = torch.exp((logits.float() - m) / temp).t()
    b = torch.tensor(float(q.shape[1] if count is None else count), device=q.device)
    if dist.is_initialized():
        dist.all_reduce(b)
    k = q.shape[0]
    total = q.sum()
    if dist.is_initialized():
        dist.all_reduce(total)
    q /= total
    for _ in range(iterations):
        rows = q.sum(1, keepdim=True)
        if dist.is_initialized():
            dist.all_reduce(rows)
        q /= rows
        q /= k
        q /= q.sum(0, keepdim=True)
        q /= b
    q *= b
    return q.t()


def dino_loss(student_logits, teacher_probs, n_global, temp):
    """Cross-view distillation; global student crop i is never matched with teacher crop i."""
    total, pairs = 0.0, 0
    for i, s in enumerate(student_logits):
        lsm = F.log_softmax(s.float() / temp, dim=-1)
        for j, t in enumerate(teacher_probs):
            if i < n_global and i == j:
                continue
            total = total - (t * lsm).sum(-1).mean()
            pairs += 1
    return total / pairs


def ibot_loss(student_logits, teacher_probs, masks, temp):
    """Masked-patch distillation with per-image 1 / n_masked weighting."""
    weights = (1 / masks.sum(-1).clamp(min=1)).unsqueeze(-1).expand_as(masks)[masks]
    loss = (teacher_probs * F.log_softmax(student_logits.float() / temp, dim=-1)).sum(-1)
    return -(loss * weights).sum() / masks.shape[0]


def koleo(x, eps=1e-8):
    """Kozachenko-Leonenko entropy regulariser on L2-normalised class tokens."""
    x = F.normalize(x.float(), dim=-1)
    dots = x @ x.t()
    dots.view(-1)[::x.shape[0] + 1].fill_(-1)
    return -torch.log(F.pairwise_distance(x, x[dots.argmax(1)], eps=eps) + eps).mean()


def block_mask(count_range, generator, grid, min_area=4):
    """iBOT-style rectangular block mask on a ``grid x grid`` token map with a random target count."""
    lo, hi = count_range
    target = int(torch.randint(lo, hi + 1, (1,), generator=generator))
    mask = torch.zeros(grid, grid, dtype=torch.bool)
    for _ in range(200):
        if int(mask.sum()) >= target:
            break
        area = float(torch.randint(min_area, max(min_area, target - int(mask.sum())) + 1, (1,), generator=generator))
        aspect = math.exp(float(torch.empty(1).uniform_(math.log(.3), math.log(1 / .3), generator=generator)))
        h = max(1, min(grid, int(round(math.sqrt(area * aspect)))))
        w = max(1, min(grid, int(round(math.sqrt(area / aspect)))))
        top = int(torch.randint(0, grid - h + 1, (1,), generator=generator))
        left = int(torch.randint(0, grid - w + 1, (1,), generator=generator))
        mask[top:top + h, left:left + w] = True
    return mask
