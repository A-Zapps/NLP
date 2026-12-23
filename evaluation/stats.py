"""Small bootstrap helpers for Layer 7b confidence intervals."""

import numpy as np


def bootstrap_mean_ci(values, iterations=2000, seed=42, alpha=0.05):
    """Return (mean, lower, upper) percentile bootstrap CI for the mean."""
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(iterations, array.size))
    means = array[indices].mean(axis=1)
    return (
        float(array.mean()),
        float(np.percentile(means, 100 * alpha / 2)),
        float(np.percentile(means, 100 * (1 - alpha / 2))),
    )


def bootstrap_proportion_ci(values, iterations=2000, seed=42, alpha=0.05):
    """Percentile bootstrap CI for a 0/1 proportion."""
    return bootstrap_mean_ci(values, iterations, seed, alpha)
