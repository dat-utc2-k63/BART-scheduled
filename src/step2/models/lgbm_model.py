"""Baseline 2: LightGBM Quantile Regression (alpha=0.5 & alpha=0.9) on weekly-anchor residuals."""
from __future__ import annotations

import time
from typing import Dict, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.step2.config import Step2Config
from src.step2.dataset import Step1Bundle, build_lgbm_tabular_features
from src.step2.losses_and_metrics import postprocess_forecasts


def _feature_group(name: str) -> str:
    if name in {"is_holiday"}:
        return "Holiday"
    if name in {"temp_c", "precip_mm_mean", "wind_kmh_mean", "is_rainy"}:
        return "Weather"
    if name.startswith("lag_") or name.startswith("roll4w_") or "edge_sum" in name or name == "trend_ratio":
        return "Lags & Trend"
    if name in {"edge_idx", "travel_time_sec", "distance_km", "num_lines", "is_transbay", "is_yellow"}:
        return "Static Edge"
    return "Calendar / Time"


def train_and_predict_lgbm(
    bundle: Step1Bundle,
    cfg: Step2Config,
    train_origins: np.ndarray,
    val_origins: np.ndarray,
    test_origins: np.ndarray,
    n_estimators: int | None = None,
    early_stopping: int | None = None,
    verbose: bool = True,
) -> Dict[str, object]:
    """Train dual quantile LightGBM models (P50 & P90) predicting residual over lag_168."""
    t0 = time.time()
    n_edges = bundle.Y.shape[1]
    H = cfg.horizon

    if verbose:
        print(
            f"[LightGBM] Building tabular features: "
            f"train_days={len(train_origins)}, val_days={len(val_origins)}, test_days={len(test_origins)} ..."
        )
    X_tr, y_tr_res, _, _ = build_lgbm_tabular_features(bundle, train_origins, H)
    X_va, y_va_res, va_anchor, _ = build_lgbm_tabular_features(bundle, val_origins, H)
    X_te, _, te_anchor, _ = build_lgbm_tabular_features(bundle, test_origins, H)

    # Filter out strictly closed rows from training to focus tree splits on active hours
    tr_t_idx = (train_origins[:, None] + np.arange(H, dtype=np.int64)[None, :]).ravel()
    tr_active = np.repeat(~bundle.closed_mask[tr_t_idx], n_edges)
    va_t_idx = (val_origins[:, None] + np.arange(H, dtype=np.int64)[None, :]).ravel()
    va_active = np.repeat(~bundle.closed_mask[va_t_idx], n_edges)

    base_params = dict(
        n_estimators=n_estimators if n_estimators is not None else cfg.lgbm_n_estimators,
        learning_rate=cfg.lgbm_learning_rate,
        num_leaves=cfg.lgbm_num_leaves,
        min_child_samples=cfg.lgbm_min_child_samples,
        subsample=cfg.lgbm_subsample,
        subsample_freq=1,
        colsample_bytree=cfg.lgbm_colsample_bytree,
        random_state=cfg.seed,
        n_jobs=-1,
        verbose=-1,
    )
    es_rounds = early_stopping if early_stopping is not None else cfg.lgbm_early_stopping

    models = {}
    val_preds = {}
    test_preds = {}
    gain_imps = []
    split_imps = []

    for alpha, tag in [(0.5, "p50"), (0.9, "p90")]:
        mt0 = time.time()
        model = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **base_params)
        callbacks = [lgb.early_stopping(stopping_rounds=es_rounds, verbose=False)] if es_rounds > 0 else None
        model.fit(
            X_tr.loc[tr_active],
            y_tr_res[tr_active],
            eval_set=[(X_va.loc[va_active], y_va_res[va_active])],
            categorical_feature=["edge_idx"],
            callbacks=callbacks,
        )
        models[tag] = model
        val_preds[tag] = (va_anchor + model.predict(X_va)).reshape(len(val_origins), H, n_edges)
        test_preds[tag] = (te_anchor + model.predict(X_te)).reshape(len(test_origins), H, n_edges)
        gain_imps.append(model.booster_.feature_importance(importance_type="gain"))
        split_imps.append(model.booster_.feature_importance(importance_type="split"))
        if verbose:
            best_it = getattr(model, "best_iteration_", base_params["n_estimators"])
            print(f"[LightGBM] {tag.upper()} finished in {time.time() - mt0:.1f}s (best_iter={best_it})")

    va_closed = bundle.closed_mask[val_origins[:, None] + np.arange(H, dtype=np.int64)[None, :]]
    te_closed = bundle.closed_mask[test_origins[:, None] + np.arange(H, dtype=np.int64)[None, :]]

    val_p50, val_p90 = postprocess_forecasts(val_preds["p50"], val_preds["p90"], closed_mask=va_closed)
    test_p50, test_p90 = postprocess_forecasts(test_preds["p50"], test_preds["p90"], closed_mask=te_closed)

    feat_names = list(X_tr.columns)
    gain_mean = np.mean(gain_imps, axis=0)
    gain_pct = 100.0 * gain_mean / max(gain_mean.sum(), 1e-9)
    fi_df = pd.DataFrame(
        {
            "feature": feat_names,
            "group": [_feature_group(f) for f in feat_names],
            "gain_p50": gain_imps[0],
            "gain_p90": gain_imps[1],
            "gain_mean": gain_mean,
            "gain_pct": np.round(gain_pct, 3),
            "split_mean": np.mean(split_imps, axis=0),
        }
    ).sort_values("gain_mean", ascending=False).reset_index(drop=True)

    return {
        "val_p50": val_p50,
        "val_p90": val_p90,
        "test_p50": test_p50,
        "test_p90": test_p90,
        "feature_importance": fi_df,
        "models": models,
        "runtime_sec": round(time.time() - t0, 2),
    }
