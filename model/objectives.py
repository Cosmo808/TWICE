import math

import numpy as np
import torch
from torch.nn import functional as F


def training_statistics(groups, entropy_threshold):
    means = np.asarray([sum(group[0][3]) / 3 for group in groups], dtype=np.float64)
    lo, hi = np.quantile(means, (0.01, 0.99))
    hi = hi if hi > lo else lo + 1
    return {
        "ell_min": float(lo),
        "ell_max": float(hi),
        "bin_centers": (lo + (np.arange(20) + 0.5) * (hi - lo) / 20).tolist(),
        "entropy_threshold": entropy_threshold,
        "scale": max(float(hi), 1.0),
        "epsilon": math.ceil(float(means.mean()) / 5),
        "lif_parameters": {"gamma": 0.9, "delta": 1.0, "u_th": 1.0, "u_reset": 0.0, "eta": 0.5},
    }


def prediction_loss(model, output, actual, anchor=None):
    batch, draws = actual.shape
    means = actual.mean(1)
    lengths = output.length.reshape(batch, draws, 2)
    logits = output.logits.reshape(batch, draws, 2, -1)
    predicted = torch.cat((lengths[:, 0, :1], lengths[:, :, 1]), dim=1)
    scores = torch.cat((logits[:, 0, :1], logits[:, :, 1]), dim=1)
    target = torch.cat((means[:, None], actual), dim=1)
    bins = scores.shape[-1]
    lo, hi = model.head.bounds.unbind()
    index = ((target - lo) * bins / (hi - lo)).floor().clamp(0, bins - 1)
    labels = (-torch.abs(torch.arange(bins, device=target.device) - index[..., None])).softmax(-1)
    ce = -(scores.log_softmax(-1) * labels).sum(-1)
    cost = 0.95 * ce / math.log(bins) + 0.05 * ((predicted - target) / model.length_scale).square()
    live = actual > model.second_step
    weights = live.float() / live.sum(1, keepdim=True).clamp_min(1)
    second = (cost[:, 1:] * weights).sum(1)
    length = torch.where(live.any(1), (cost[:, 0] + second) / 2, cost[:, 0])
    first = predicted[:, 0]
    correct = ((first.detach() - means).abs() <= model.epsilon).float()
    confidence = F.binary_cross_entropy_with_logits(
        output.confidence_logit.view(batch, draws)[:, 0], correct, reduction="none"
    )
    if anchor is not None:
        initial_error = (first.detach()[:, None] - actual).abs() / model.length_scale
        second_error = (predicted[:, 1:] - actual).abs() / model.length_scale
        regression = F.relu(second_error - initial_error)
        length = length + ((3.0 * second_error + 2.0 * regression) * weights).sum(1)
        drift = F.smooth_l1_loss(first, anchor, reduction="none", beta=5.0)
        length = length + 3.0 * drift / model.length_scale
    return (length + confidence).mean()
