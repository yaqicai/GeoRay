"""Losses: ESR edge supervision and dataset-aware (partially labelled) RT-DETR classification.

``PartialLabelRTDETRLoss._get_loss_class`` is adapted from ``RTDETRDetectionLoss`` /
``DETRLoss._get_loss_class`` of Ultralytics 8.0.227 (AGPL-3.0), modified to mask the
classification term per image.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from ultralytics.models.utils.loss import RTDETRDetectionLoss


def outline_loss(logits, target, valid):
    """Focal BCE on instance-mask outlines, normalised by the number of outline pixels.

    Every edge output (the four e_k and the fused gate logit) is supervised at its own
    resolution; the 128 x 128 outline map is max-pooled to it. Images without mask
    annotations (``valid == 0``) do not contribute.
    """
    losses = []
    v = valid.float().view(-1, 1, 1, 1)
    for logit in logits:
        y = F.adaptive_max_pool2d(target.float(), logit.shape[-2:])
        z = logit.float()
        bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
        p = z.sigmoid()
        pt = p * y + (1 - p) * (1 - y)
        at = .75 * y + .25 * (1 - y)
        denominator = (y * v).sum()
        denominator = torch.where(denominator > 0, denominator, v.sum() * y.shape[-1] * y.shape[-2]).clamp_min(1)
        losses.append((bce * at * (1 - pt).pow(2) * v).sum() / denominator)
    return torch.stack(losses).mean()


def pseudo_edge_loss(logits, target):
    """Pixel-averaged BCE against soft pseudo-edge probabilities (area-resized to each output)."""
    losses = []
    for logit in logits:
        y = F.interpolate(target.float(), logit.shape[-2:], mode="area")
        bce = F.binary_cross_entropy_with_logits(logit.float(), y, reduction="none")
        losses.append(bce.sum() / (len(y) * y.shape[-1] * y.shape[-2]))
    return torch.stack(losses).mean()


class PartialLabelRTDETRLoss(RTDETRDetectionLoss):
    """RT-DETR loss whose classification term only covers the classes annotated by each image's dataset.

    Set ``class_masks`` ([B, num_classes], 1 = annotated) before calling; the masked term is
    rescaled by ``num_classes / num_annotated`` per image. Box losses are unchanged. With
    ``class_masks = None`` this is the standard RT-DETR loss.
    """

    class_masks = None

    def _get_loss_class(self, pred_scores, targets, gt_scores, num_gts, postfix="", class_masks=None):
        class_masks = self.class_masks if class_masks is None else class_masks
        if class_masks is None:
            return super()._get_loss_class(pred_scores, targets, gt_scores, num_gts, postfix)
        name_class = f"loss_class{postfix}"
        bs, nq = pred_scores.shape[:2]
        one_hot = torch.zeros((bs, nq, self.nc + 1), dtype=torch.int64, device=targets.device)
        one_hot.scatter_(2, targets.unsqueeze(-1), 1)
        one_hot = one_hot[..., :-1]
        gt_scores = gt_scores.view(bs, nq, 1) * one_hot

        m = class_masks.to(device=pred_scores.device, dtype=pred_scores.dtype).view(bs, 1, self.nc).clamp(0, 1)
        mask = m * (self.nc / m.sum(2, keepdim=True).clamp_min(1.0))
        if self.fl:
            if num_gts and self.vfl:  # varifocal loss
                weight = 0.75 * pred_scores.sigmoid().pow(2.0) * (1 - one_hot) + gt_scores * one_hot
                with torch.cuda.amp.autocast(enabled=False):
                    loss_cls = (F.binary_cross_entropy_with_logits(pred_scores.float(), gt_scores.float(),
                                                                   reduction="none")
                                * weight.float() * mask.float()).mean(1).sum()
            else:  # focal loss
                label = one_hot.float()
                loss = F.binary_cross_entropy_with_logits(pred_scores, label, reduction="none")
                prob = pred_scores.sigmoid()
                p_t = label * prob + (1 - label) * (1 - prob)
                loss *= (1.0 - p_t) ** 1.5
                loss *= label * 0.25 + (1 - label) * (1 - 0.25)
                loss_cls = (loss * mask).mean(1).sum()
            loss_cls /= max(num_gts, 1) / nq
        else:
            loss_cls = (nn.BCEWithLogitsLoss(reduction="none")(pred_scores, gt_scores) * mask).mean(1).sum()
        return {name_class: loss_cls.squeeze() * self.loss_gain["class"]}
