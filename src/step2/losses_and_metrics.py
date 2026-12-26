"""Pinball loss, closed-hour mask, conformal P90 calibration, and evaluation metrics."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


class PinballLoss(nn.Module):
    """Multi-quantile Pinball (Check) loss in original passenger scale."""

    def __init__(self, quantiles: Tuple[float, float] = (0.5, 0.9)):
        super().__init__()
        self.quantiles = quantiles

    def forward(
        self,
        p50: torch.Tensor,
        p90: torch.Tensor,
        target: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q50, q90 = self.quantiles
        e50 = target - p50
        e90 = target - p90
        l50 = torch.maximum(q50 * e50, (q50 - 1.0) * e50)
        l90 = torch.maximum(q90 * e90, (q90 - 1.0) * e90)
        loss = l50 + l90
        if active_mask is not None:
            # active_mask: (B, H) bool -> expand to (B, H, 1)
            m = active_mask.unsqueeze(-1).to(loss.dtype)
            denom = (m.sum() * loss.shape[-1]).clamp(min=1.0)
            return (loss * m).sum() / denom
        return loss.mean()


def strict_closed_hour_mask(day_of_week: np.ndarray, hour: np.ndarray) -> np.ndarray:
    """Data-driven closed-hour mask verified on Train 2023-2024 (does NOT zero hour 1).

    Weekday (0..4): hour == 3 (94.6% zero, mean=1.5)
    Saturday (5):   hour in {3, 4} (91.3-93.3% zero)
    Sunday (6):     hour in {3, 4, 5, 6} (84.8-96.2% zero)
    """
    dow = np.asarray(day_of_week)
    hr = np.asarray(hour)
    wk_closed = (dow < 5) & (hr == 3)
    sat_closed = (dow == 5) & np.isin(hr, [3, 4])
    sun_closed = (dow == 6) & np.isin(hr, [3, 4, 5, 6])
    return wk_closed | sat_closed | sun_closed


def postprocess_forecasts(
    p50: np.ndarray,
    p90: np.ndarray,
    closed_mask: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Enforce non-negativity, non-crossing (p90 >= p50), and zero closed hours."""
    p50_out = np.maximum(0.0, np.asarray(p50, dtype=np.float32))
    p90_out = np.maximum(p50_out, np.asarray(p90, dtype=np.float32))
    if closed_mask is not None:
        m = np.asarray(closed_mask, dtype=bool)
        if m.ndim < p50_out.ndim:
            m = np.broadcast_to(m[..., None], p50_out.shape)
        p50_out = np.where(m, 0.0, p50_out)
        p90_out = np.where(m, 0.0, p90_out)
    return p50_out.astype(np.float32), p90_out.astype(np.float32)


def fit_conformal_p90_scale(
    y_val: np.ndarray,
    p50_val: np.ndarray,
    p90_val: np.ndarray,
    target_cov: float = 0.90,
    active_mask: np.ndarray | None = None,
    eps: float = 1.0,
    min_gamma: float = 0.5,
    max_gamma: float = 4.0,
) -> float:
    """Fit a single Validation-only multiplicative spread scale gamma for P90 calibration.

    y_p90_cal = y_p50 + gamma * (y_p90_raw - y_p50)
    Strictly preserves y_p90_cal >= y_p50 when gamma > 0.
    """
    y = np.asarray(y_val, dtype=np.float64)
    q50 = np.asarray(p50_val, dtype=np.float64)
    q90 = np.maximum(q50, np.asarray(p90_val, dtype=np.float64))

    if active_mask is not None:
        m = np.asarray(active_mask, dtype=bool)
        if m.ndim < y.ndim:
            m = np.broadcast_to(m[..., None], y.shape)
        y = y[m]
        q50 = q50[m]
        q90 = q90[m]

    # Focus on non-trivial active observations (avoid tiny 0-noise blowing up ratio)
    spread = q90 - q50
    valid = (y > 0) & (spread >= eps)
    if valid.sum() < 100:
        # Fallback: additive shift not used here; keep unscaled gamma=1.0
        return 1.0

    # Binary search gamma so overall active empirical coverage hits target_cov
    lo, hi = min_gamma, max_gamma
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        cov = float((y <= q50 + mid * spread).mean())
        if cov < target_cov:
            lo = mid
        else:
            hi = mid
    return round(float(0.5 * (lo + hi)), 4)


def apply_conformal_p90_scale(
    p50: np.ndarray,
    p90: np.ndarray,
    gamma: float,
    closed_mask: np.ndarray | None = None,
) -> np.ndarray:
    spread = np.maximum(0.0, np.asarray(p90, dtype=np.float32) - np.asarray(p50, dtype=np.float32))
    p90_cal = np.asarray(p50, dtype=np.float32) + float(gamma) * spread
    _, p90_cal = postprocess_forecasts(p50, p90_cal, closed_mask=closed_mask)
    return p90_cal


def _pinball_np(y: np.ndarray, pred: np.ndarray, q: float) -> float:
    err = y - pred
    return float(np.maximum(q * err, (q - 1.0) * err).mean())


def compute_metrics(
    y_true: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
    active_mask: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute MAE, RMSE, WAPE (%), Pinball P50/P90, P90 Coverage (%), Width, Crossing count."""
    y = np.asarray(y_true, dtype=np.float64)
    q50 = np.asarray(p50, dtype=np.float64)
    q90 = np.asarray(p90, dtype=np.float64)

    crossing_count = int((q90 < q50 - 1e-5).sum())
    abs_err = np.abs(y - q50)
    mae = float(abs_err.mean())
    rmse = float(np.sqrt(np.mean((y - q50) ** 2)))
    denom = float(np.abs(y).sum())
    wape_pct = float(100.0 * abs_err.sum() / denom) if denom > 0 else 0.0
    pb50 = _pinball_np(y, q50, 0.5)
    pb90 = _pinball_np(y, q90, 0.9)
    cov_all_pct = float(100.0 * (y <= q90 + 1e-6).mean())
    width = float((q90 - q50).mean())

    if active_mask is not None:
        m = np.asarray(active_mask, dtype=bool)
        if m.ndim < y.ndim:
            m = np.broadcast_to(m[..., None], y.shape)
        cov_active_pct = float(100.0 * (y[m] <= q90[m] + 1e-6).mean()) if m.any() else cov_all_pct
        active_mae = float(np.abs(y[m] - q50[m]).mean()) if m.any() else mae
        active_width = float((q90[m] - q50[m]).mean()) if m.any() else width
    else:
        cov_active_pct = cov_all_pct
        active_mae = mae
        active_width = width

    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "wape_pct": round(wape_pct, 3),
        "pinball_p50": round(pb50, 3),
        "pinball_p90": round(pb90, 3),
        "p90_cov_active_pct": round(cov_active_pct, 2),
        "p90_cov_all_pct": round(cov_all_pct, 2),
        "mean_p90_width": round(active_width, 3),
        "active_mae": round(active_mae, 3),
        "crossing_count": crossing_count,
    }
