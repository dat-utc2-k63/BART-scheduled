"""Step 1 data loading, Day-Ahead sliding windows, and LightGBM tabular feature builder."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.step2.config import Step2Config
from src.step2.losses_and_metrics import strict_closed_hour_mask


@dataclass
class Step1Bundle:
    Y: np.ndarray                     # (T, N) float32 raw flows
    Y_scaled: np.ndarray              # (T, N) float32 scaled by Train-only mean/std
    X_dyn: np.ndarray                 # (T, F_dyn) float32 raw dynamic features
    X_dyn_scaled: np.ndarray          # (T, F_dyn) float32 scaled by Train-only mean/std
    X_stat: np.ndarray                # (N, F_stat) float32 raw static edge features
    X_stat_scaled: np.ndarray         # (N, F_stat) float32 standardized across edges
    dynamic_feature_names: List[str]
    static_feature_names: List[str]
    adj_line_graph: np.ndarray        # (N, N) float32
    P_fwd: np.ndarray                 # (N, N) float32
    P_bwd: np.ndarray                 # (N, N) float32
    timestamps: pd.DatetimeIndex      # (T,)
    day_of_week: np.ndarray           # (T,) int8
    hour: np.ndarray                  # (T,) int8
    month: np.ndarray                 # (T,) int8
    closed_mask: np.ndarray           # (T,) bool (strict Train-verified closed hours)
    edge_ids: List[str]               # (N,)
    edge_meta: pd.DataFrame           # (N,)
    yellow_idx: np.ndarray            # (48,) canonical heavy-rail Yellow edges (24 S + 24 N)
    yellow_meta: pd.DataFrame         # (48,) with seq & direction
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    y_mean: np.ndarray                # (N,) float32 Train-only
    y_std: np.ndarray                 # (N,) float32 Train-only
    x_mean: np.ndarray                # (F_dyn,) float32 Train-only
    x_std: np.ndarray                 # (F_dyn,) float32 Train-only
    yellow_baseline: dict


def load_step1_bundle(cfg: Step2Config) -> Step1Bundle:
    """Load Step 1 NPZ and metadata strictly preserving Train-only normalization."""
    g = np.load(cfg.gwn_npz_path, allow_pickle=False)
    Y = g["Y"].astype(np.float32)
    X_dyn = g["X_dynamic"].astype(np.float32)
    X_stat = g["X_edge_static"].astype(np.float32)
    y_mean = g["train_y_mean"].astype(np.float32)
    y_std = np.maximum(g["train_y_std"].astype(np.float32), 1e-6)
    x_mean = g["train_x_mean"].astype(np.float32)
    x_std = np.maximum(g["train_x_std"].astype(np.float32), 1e-6)

    Y_scaled = ((Y - y_mean[None, :]) / y_std[None, :]).astype(np.float32)
    X_dyn_scaled = ((X_dyn - x_mean[None, :]) / x_std[None, :]).astype(np.float32)

    s_mean = X_stat.mean(axis=0, keepdims=True)
    s_std = np.maximum(X_stat.std(axis=0, keepdims=True), 1e-6)
    X_stat_scaled = ((X_stat - s_mean) / s_std).astype(np.float32)

    ts = pd.DatetimeIndex(pd.to_datetime(g["timestamps"].astype(str)))
    dow = ts.dayofweek.to_numpy(dtype=np.int8)
    hr = ts.hour.to_numpy(dtype=np.int8)
    mo = ts.month.to_numpy(dtype=np.int8)
    closed = strict_closed_hour_mask(dow, hr)

    edge_ids = [str(e) for e in g["edge_ids"].tolist()]
    edge_meta = pd.read_csv(cfg.edge_meta_path)
    edge_to_idx = {eid: i for i, eid in enumerate(edge_ids)}

    yellow_baseline = json.loads(cfg.yellow_baseline_path.read_text(encoding="utf-8"))
    seq = yellow_baseline["canonical_stations_southbound"]
    y_rows = []
    for i in range(len(seq) - 1):
        u, v = seq[i], seq[i + 1]
        eid_s = f"{u}->{v}"
        eid_n = f"{v}->{u}"
        idx_s = edge_to_idx[eid_s]
        idx_n = edge_to_idx[eid_n]
        y_rows.append(
            {
                "edge_idx": idx_s,
                "edge_id": eid_s,
                "u": u,
                "v": v,
                "direction": "Yellow-S",
                "seq": i,
                "is_transbay": (u, v) == ("WOAK", "EMBR"),
            }
        )
        y_rows.append(
            {
                "edge_idx": idx_n,
                "edge_id": eid_n,
                "u": v,
                "v": u,
                "direction": "Yellow-N",
                "seq": i,
                "is_transbay": (v, u) == ("EMBR", "WOAK"),
            }
        )
    yellow_meta = pd.DataFrame(y_rows).sort_values(["direction", "seq"]).reset_index(drop=True)
    yellow_idx = yellow_meta["edge_idx"].to_numpy(dtype=np.int64)

    return Step1Bundle(
        Y=Y,
        Y_scaled=Y_scaled,
        X_dyn=X_dyn,
        X_dyn_scaled=X_dyn_scaled,
        X_stat=X_stat,
        X_stat_scaled=X_stat_scaled,
        dynamic_feature_names=[str(c) for c in g["dynamic_feature_names"].tolist()],
        static_feature_names=[str(c) for c in g["static_feature_names"].tolist()],
        adj_line_graph=g["adj_line_graph"].astype(np.float32),
        P_fwd=g["P_fwd"].astype(np.float32),
        P_bwd=g["P_bwd"].astype(np.float32),
        timestamps=ts,
        day_of_week=dow,
        hour=hr,
        month=mo,
        closed_mask=closed,
        edge_ids=edge_ids,
        edge_meta=edge_meta,
        yellow_idx=yellow_idx,
        yellow_meta=yellow_meta,
        train_idx=g["train_idx"].astype(np.int64),
        val_idx=g["val_idx"].astype(np.int64),
        test_idx=g["test_idx"].astype(np.int64),
        y_mean=y_mean,
        y_std=y_std,
        x_mean=x_mean,
        x_std=x_std,
        yellow_baseline=yellow_baseline,
    )


def get_split_origins(
    bundle: Step1Bundle,
    cfg: Step2Config,
    train_stride: int | None = None,
    max_train_days: int | None = None,
    max_val_days: int | None = None,
    max_test_days: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute forecast origin indices t0 (predicting [t0, t0+H)) with zero leakage."""
    L, H = cfg.lookback, cfg.horizon
    tr_start = max(int(bundle.train_idx[0]) + L, L)
    tr_end = int(bundle.train_idx[-1]) - H + 1
    stride = train_stride if train_stride is not None else cfg.train_stride
    train_origins = np.arange(tr_start, tr_end + 1, stride, dtype=np.int64)

    if max_train_days is not None:
        # Take the most recent max_train_days for representative seasonal smoke test
        n_keep = max_train_days * 24 // max(1, stride)
        train_origins = train_origins[-max(1, n_keep):]

    # Exact daily 00:00 non-overlapping horizons for Val and Test
    val_start = int(bundle.val_idx[0])
    val_end = int(bundle.val_idx[-1]) - H + 1
    val_origins = np.arange(val_start, val_end + 1, cfg.eval_stride, dtype=np.int64)
    if max_val_days is not None:
        val_origins = val_origins[:max_val_days]

    test_start = int(bundle.test_idx[0])
    test_end = int(bundle.test_idx[-1]) - H + 1
    test_origins = np.arange(test_start, test_end + 1, cfg.eval_stride, dtype=np.int64)
    if max_test_days is not None:
        test_origins = test_origins[:max_test_days]

    # Safety assertions: exact 00:00 alignment & zero future target overlap
    assert int(train_origins[-1]) + H - 1 <= int(bundle.train_idx[-1]), "Train horizon leaks into Val!"
    assert int(val_origins[-1]) + H - 1 <= int(bundle.val_idx[-1]), "Val horizon leaks into Test!"
    assert (bundle.hour[val_origins] == 0).all(), "Val origins must align to 00:00!"
    assert (bundle.hour[test_origins] == 0).all(), "Test origins must align to 00:00!"
    return train_origins, val_origins, test_origins


def extract_targets(bundle: Step1Bundle, origins: np.ndarray, horizon: int = 24) -> Tuple[np.ndarray, np.ndarray]:
    """Return raw targets y_true (M, H, N) and closed_mask (M, H) for origins."""
    idx_2d = origins[:, None] + np.arange(horizon, dtype=np.int64)[None, :]
    return bundle.Y[idx_2d].astype(np.float32), bundle.closed_mask[idx_2d]


class DayAheadWindowDataset(Dataset):
    """Memory-efficient PyTorch Dataset for Day-Ahead (H=24) edge-flow forecasting."""

    def __init__(self, bundle: Step1Bundle, origins: np.ndarray, lookback: int = 168, horizon: int = 24):
        self.Y_raw = bundle.Y
        self.Y_scaled = bundle.Y_scaled
        self.X_dyn_scaled = bundle.X_dyn_scaled
        self.closed_mask = bundle.closed_mask
        self.origins = np.asarray(origins, dtype=np.int64)
        self.L = lookback
        self.H = horizon
        self.N = bundle.Y.shape[1]

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, idx: int) -> dict:
        t0 = int(self.origins[idx])
        # Historical Y_scaled (L, N, 1) + broadcast X_dyn_scaled (L, N, F_dyn)
        y_hist = self.Y_scaled[t0 - self.L : t0, :, None]
        x_hist_dyn = np.broadcast_to(
            self.X_dyn_scaled[t0 - self.L : t0, None, :],
            (self.L, self.N, self.X_dyn_scaled.shape[1]),
        )
        x_hist = np.concatenate([y_hist, x_hist_dyn], axis=-1).astype(np.float32)
        x_fut = self.X_dyn_scaled[t0 : t0 + self.H].astype(np.float32)
        # Weekly anchor: same hour last week Y[t0 + h - 168] (raw passenger scale)
        y_anchor = self.Y_raw[t0 - 168 : t0 - 168 + self.H].astype(np.float32)
        y_true = self.Y_raw[t0 : t0 + self.H].astype(np.float32)
        c_mask = self.closed_mask[t0 : t0 + self.H]
        return {
            "x_hist": torch.from_numpy(x_hist),
            "x_fut": torch.from_numpy(x_fut),
            "y_anchor": torch.from_numpy(y_anchor),
            "y_true": torch.from_numpy(y_true),
            "closed_mask": torch.from_numpy(c_mask),
        }


def build_lgbm_tabular_features(
    bundle: Step1Bundle,
    origins: np.ndarray,
    horizon: int = 24,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized causal tabular feature matrix for LightGBM across (origin, h, edge).

    Predicts residual over weekly anchor y_res = Y[t0+h, e] - lag_168.
    All lag features strictly satisfy idx <= t0 - 1 (zero data leakage).
    Returns (X_df, y_res, lag_168, y_true).
    """
    M = len(origins)
    H = horizon
    N = bundle.Y.shape[1]
    T = bundle.Y.shape[0]
    Y = bundle.Y

    t_idx = (origins[:, None] + np.arange(H, dtype=np.int64)[None, :]).ravel()  # (M*H,)
    MH = len(t_idx)

    def _safe_lag(offset: int) -> np.ndarray:
        idx = t_idx - offset
        valid = idx >= 0
        out = np.full((MH, N), np.nan, dtype=np.float32)
        out[valid] = Y[idx[valid]]
        return out

    # Strictly causal lags: since h <= 23, offset >= 24 guarantees t0 + h - offset <= t0 - 1
    lag_24 = _safe_lag(24)
    lag_48 = _safe_lag(48)
    lag_72 = _safe_lag(72)
    lag_168 = _safe_lag(168)
    lag_336 = _safe_lag(336)

    # 4-week same-hour rolling stats (1..4 weeks ago)
    wk_stack = np.stack([_safe_lag(168 * k) for k in (1, 2, 3, 4)], axis=0)  # (4, MH, N)
    with np.errstate(all="ignore"):
        roll4w_mean = np.nanmean(wk_stack, axis=0).astype(np.float32)
        roll4w_std = np.nanstd(wk_stack, axis=0).astype(np.float32)
        roll4w_p90 = np.nanpercentile(wk_stack, 90, axis=0).astype(np.float32)

    # Day-level momentum strictly before t0
    prev_day_sum = np.stack([Y[t0 - 24 : t0].sum(axis=0) for t0 in origins], axis=0)      # (M, N)
    prev_wk_sum = np.stack([Y[t0 - 168 : t0 - 144].sum(axis=0) for t0 in origins], axis=0)
    trend_ratio = ((prev_day_sum + 10.0) / (prev_wk_sum + 10.0)).astype(np.float32)

    prev_day_rep = np.repeat(prev_day_sum, H, axis=0)   # (MH, N)
    prev_wk_rep = np.repeat(prev_wk_sum, H, axis=0)
    trend_rep = np.repeat(trend_ratio, H, axis=0)

    # Build flat (MH * N) feature dictionary efficiently
    data: Dict[str, np.ndarray] = {
        "lag_24": lag_24.ravel(),
        "lag_48": lag_48.ravel(),
        "lag_72": lag_72.ravel(),
        "lag_168": lag_168.ravel(),
        "lag_336": lag_336.ravel(),
        "roll4w_mean": roll4w_mean.ravel(),
        "roll4w_std": roll4w_std.ravel(),
        "roll4w_p90": roll4w_p90.ravel(),
        "prev_day_edge_sum": prev_day_rep.ravel(),
        "prev_wk_edge_sum": prev_wk_rep.ravel(),
        "trend_ratio": trend_rep.ravel(),
    }

    # Dynamic future-known features (weather, holiday, calendar) broadcast over N edges
    for fi, fname in enumerate(bundle.dynamic_feature_names):
        data[fname] = np.repeat(bundle.X_dyn[t_idx, fi], N).astype(np.float32)
    data["hour"] = np.repeat(bundle.hour[t_idx], N).astype(np.int8)
    data["day_of_week"] = np.repeat(bundle.day_of_week[t_idx], N).astype(np.int8)
    data["month"] = np.repeat(bundle.month[t_idx], N).astype(np.int8)
    data["horizon_h"] = np.repeat(np.tile(np.arange(H, dtype=np.int8), M), N)

    # Static edge features tiled over MH time steps
    data["edge_idx"] = np.tile(np.arange(N, dtype=np.int16), MH)
    for si, sname in enumerate(bundle.static_feature_names):
        data[sname] = np.tile(bundle.X_stat[:, si], MH).astype(np.float32)

    X_df = pd.DataFrame(data)
    X_df["edge_idx"] = X_df["edge_idx"].astype("category")

    y_true = Y[t_idx].ravel().astype(np.float32)
    anchor = np.nan_to_num(lag_168.ravel(), nan=0.0).astype(np.float32)
    y_res = (y_true - anchor).astype(np.float32)
    return X_df, y_res, anchor, y_true
