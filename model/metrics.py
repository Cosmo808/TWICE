import numpy as np
from scipy.stats import kendalltau


def length_metrics(actual, predicted):
    truth = np.asarray(actual, dtype=np.float64)
    estimate = np.asarray(predicted, dtype=np.float64)
    if truth.ndim != 1 or not truth.size or truth.shape != estimate.shape:
        raise ValueError("Expected two equally sized vectors of lengths")
    if not np.isfinite(truth).all() or not np.isfinite(estimate).all():
        raise ValueError("Lengths must be finite")
    return float(np.mean(np.abs(estimate - truth))), float(
        kendalltau(estimate, truth, variant="b").statistic
    )
