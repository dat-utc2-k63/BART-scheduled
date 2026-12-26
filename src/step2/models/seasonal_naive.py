"""Baseline 1: Seasonal Naive (same hour last week for P50, 8-week empirical P90)."""
from __future__ import annotations

from typing import Tuple

import numpy as np

from src.step2.dataset import Step1Bundle
from src.step2.losses_and_metrics import postprocess_forecasts


def predict_seasonal_naive(
    bundle: Step1Bundle,
    origins: np.ndarray,
    horizon: int = 24,
    n_weeks_p90: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (p50, p90) arrays of shape (len(origins), horizon, num_edges)."""
    Y = bundle.Y
    N = Y.shape[1]
    t_idx = origins[:, None] + np.arange(horizon, dtype=np.int64)[None, :]  # (M, H)
    closed = bundle.closed_mask[t_idx]

    # P50: exact same hour 1 week ago (t - 168)
    p50 = Y[t_idx - 168].astype(np.float32)

    # P90: empirical 90th percentile of same hour across last n_weeks_p90 weeks (causal!)
    hist_list = []
    for k in range(1, n_weeks_p90 + 1):
        idx_k = t_idx - 168 * k
        valid = idx_k >= 0
        arr_k = np.full((len(origins), horizon, N), np.nan, dtype=np.float32)
        arr_k[valid] = Y[idx_k[valid]]
        hist_list.append(arr_k)
    stack = np.stack(hist_list, axis=0)  # (K, M, H, N)
    with np.errstate(all="ignore"):
        p90 = np.nanpercentile(stack, 90, axis=0).astype(np.float32)
    p90 = np.where(np.isnan(p90), p50, p90)

    return postprocess_forecasts(p50, p90, closed_mask=closed)
