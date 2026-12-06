"""Statistical testing utilities (PLAN_v2 Section 7).

Implements:
- 95% bootstrap confidence intervals (10,000 resamples)
- Interquartile Mean (IQM) for return-like metrics
- Welch's two-sample t-test + bootstrap difference CI
- Holm-Bonferroni multiple-comparison correction
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def bootstrap_ci(values: np.ndarray, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if len(arr) <= 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean, lo, hi


def iqm(values: np.ndarray) -> float:
    """Interquartile Mean (trimmed mean discarding top & bottom 25%)."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    if n < 4:
        return float(np.mean(arr))
    q1 = int(np.floor(0.25 * n))
    q3 = int(np.ceil(0.75 * n))
    return float(np.mean(arr[q1:q3]))


def compare_two_methods(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Welch's t-test + bootstrap CI on (mean(a) - mean(b))."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = float(np.mean(a) - np.mean(b))
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    b_diffs = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    return {
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "diff": diff,
        "ci_lo": float(np.quantile(b_diffs, 0.025)),
        "ci_hi": float(np.quantile(b_diffs, 0.975)),
        "t_stat": float(t_stat) if np.isfinite(t_stat) else 0.0,
        "p_raw": float(p_val) if np.isfinite(p_val) else 1.0,
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return [float(x) for x in adj]
