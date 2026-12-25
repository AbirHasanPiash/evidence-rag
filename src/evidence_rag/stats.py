"""How far an average could move if you had happened to draw different questions."""

import numpy as np


def bootstrap_interval(values: np.ndarray, resamples: int = 2000) -> tuple[float, float]:
    """95% interval for the mean: resample the questions with replacement, again and again."""
    rng = np.random.default_rng(0)
    values = np.sort(values)  # so the order of the questions can't change the result
    means = rng.choice(values, (resamples, len(values)), replace=True).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)
