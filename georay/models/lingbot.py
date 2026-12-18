"""Frozen LingBot-Vision ViT-L/16 backbone with multi-depth taps and token re-injection.

The ViT weights are frozen and never part of a detector ``state_dict``, EMA copy or
checkpoint: ``FrozenLingBot`` only stores where the weights come from, and the loaded
network is shared by every module that points at the same weights (training model,
EMA model, evaluation). On CUDA the weights are kept in bfloat16 and run under
bfloat16 autocast.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

LINGBOT_LARGE = "robbyant/lingbot-vision-vit-large"   # released LingBot-Vision ViT-L/16
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_SHARED: dict = {}


def load_lingbot(weights=LINGBOT_LARGE, device="cpu", dtype=torch.float32, verbose=False):
    """Load a LingBot-Vision ViT-L (eval mode, frozen).

    ``weights`` is a Hugging Face repo id, a directory containing ``model.pt`` (the
    released checkpoint or an XSA export), or a ``.pt`` file with the same keys.
    """
    from lingbot_vision import load_pretrained_backbone

    path = Path(str(weights)).expanduser()
    kwargs = {}
    if path.is_file():
        kwargs["checkpoint_file"] = path.name
        path = path.parent
    model, _ = load_pretrained_backbone(repo_id_or_path=str(path) if path.exists() else str(weights),
                                        variant="large", device=device, dtype=dtype,
                                        local_files_only=path.exists(), verbose=verbose, **kwargs)
    return model.eval().requires_grad_(False)


def shared_lingbot(weights, device, dtype):
    key = (str(weights), str(torch.device(device)), dtype)
    if key not in _SHARED:
        _SHARED[key] = load_lingbot(weights, device, dtype)
    return _SHARED[key]


class FrozenLingBot(nn.Module):
    """Returns normalised patch-token maps ``F_k`` of the tap blocks, ``[B, 1024, H/16, W/16]`` (float32).

    Args:
        weights: backbone weights (see ``load_lingbot``); GeoRay uses the XSA export.
        taps: 1-based indices of the tapped transformer blocks.
        input_size: images are resized to ``input_size x input_size`` before the ViT.
    """

    def __init__(self, weights=LINGBOT_LARGE, taps=(6, 12, 18, 24), input_size=512, patch_size=16):
        super().__init__()
        self.weights = str(weights)
        self.taps = tuple(int(t) - 1 for t in taps)
        self.input_size, self.patch_size = int(input_size), int(patch_size)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def vit(self, x):
        return shared_lingbot(self.weights, x.device, torch.bfloat16 if x.is_cuda else torch.float32)

    def prepare(self, x):
        """[0, 1] RGB -> resized, ImageNet-normalised ViT input."""
        y = x
        if self.input_size > 0 and tuple(y.shape[-2:]) != (self.input_size, self.input_size):
            y = F.interpolate(y, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        h = max((y.shape[-2] // self.patch_size) * self.patch_size, self.patch_size)
        w = max((y.shape[-1] // self.patch_size) * self.patch_size, self.patch_size)
        if tuple(y.shape[-2:]) != (h, w):
            y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
        return (y - self.mean.to(y.device, y.dtype)) / self.std.to(y.device, y.dtype)

    def forward(self, x, hook=None):
        """Tap maps of ``x`` (``[B, 3, H, W]`` in [0, 1]).

        ``hook(k, F_k, stream)`` is called after every tap but the last; ``stream`` holds the
        patch tokens ``T_k`` ``[B, N, C]`` and the returned residual ``r_k`` (or None) is added
        to them before block ``k + 1``. Gradients flow through the frozen blocks that follow
        the first trainable residual (with activation checkpointing); the weights stay frozen.
        """
        vit = self.vit(x)
        autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda)
        if hook is None:
            with torch.no_grad(), autocast():
                taps = vit.get_intermediate_layers(self.prepare(x), n=self.taps, reshape=True, norm=True)
            return [t.float() for t in taps]

        y = self.prepare(x)
        b, recording = y.shape[0], torch.is_grad_enabled()
        with torch.no_grad(), autocast():
            t, (h, w) = vit.prepare_tokens_with_masks(y, None)
            rope = vit.rope_embed(H=h, W=w) if vit.rope_embed is not None else None
        prefix = vit.n_storage_tokens + 1
        flowing, out = False, []
        for i, block in enumerate(vit.blocks):
            grad = recording and flowing
            with torch.set_grad_enabled(grad), autocast():
                t = checkpoint(block, t, rope, use_reentrant=False) if grad else block(t, rope)
                normed = vit.norm(t)[:, prefix:] if i in self.taps else None
            if normed is not None:
                fmap = normed.float().transpose(1, 2).reshape(b, normed.shape[-1], h, w)
                out.append(fmap)
                if i != self.taps[-1]:
                    residual = hook(len(out) - 1, fmap, t[:, prefix:])
                    if residual is not None:
                        t = torch.cat([t[:, :prefix], t[:, prefix:] + residual.to(t.dtype)], 1)
                        flowing = flowing or residual.requires_grad
            if i >= self.taps[-1]:
                break
        return out
