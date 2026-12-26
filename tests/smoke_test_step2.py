"""Local CPU smoke test for Step 2 (runs mini slice, validates all 4 models, exports, NB & bundle)."""
from __future__ import annotations

import ast
import json
import shutil
import sys
import time
from pathlib import Path

import nbformat as nbf
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_kaggle_notebook import build_notebook
from scripts.prepare_kaggle_bundle import build_bundle
from src.step2.config import Step2Config, set_seed
from src.step2.dataset import extract_targets, get_split_origins, load_step1_bundle
from src.step2.evaluate_and_report import evaluate_and_report
from src.step2.losses_and_metrics import (
    apply_conformal_p90_scale,
    compute_metrics,
    fit_conformal_p90_scale,
)
from src.step2.models.graph_wavenet import GraphWaveNetQuantile
from src.step2.models.lgbm_model import train_and_predict_lgbm
from src.step2.models.lstm_model import MultiHorizonLSTM
from src.step2.models.seasonal_naive import predict_seasonal_naive
from src.step2.models.trainer import count_parameters, train_torch_model


def main() -> None:
    t_all = time.time()
    smoke_root = ROOT / "tests" / "_smoke_out"
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    out_dir = smoke_root / "step2_outputs"
    pred_dir = smoke_root / "predictions"
    ev_dir = smoke_root / "step2_evidence"

    cfg = Step2Config(
        output_dir=out_dir,
        predictions_dir=pred_dir,
        evidence_dir=ev_dir,
        batch_size=16,
        eval_batch_size=16,
        max_epochs=2,
        patience=2,
        use_amp=False,
    )
    set_seed(cfg.seed)
    cfg.ensure_output_dirs()
    device = torch.device("cpu")

    print("=" * 72)
    print("BART Step 2 | Local CPU Smoke Test")
    print("=" * 72)

    # 1. Load Step 1 bundle & verify exact contract
    bundle = load_step1_bundle(cfg)
    assert bundle.Y.shape == (34320, 95), f"Unexpected Y shape {bundle.Y.shape}"
    assert len(bundle.yellow_idx) == 48, f"Expected 48 canonical Yellow edges, got {len(bundle.yellow_idx)}"
    assert np.isfinite(bundle.Y_scaled).all() and np.isfinite(bundle.X_dyn_scaled).all()
    print(f"[PASS] Step 1 bundle loaded: Y={bundle.Y.shape}, X_dyn={bundle.X_dyn.shape}, Yellow={len(bundle.yellow_idx)}")

    # Mini slices for fast CPU smoke verification: 21 train days (stride=12 -> 42 windows), 7 val days, 7 test days
    tr_orig, va_orig, te_orig = get_split_origins(
        bundle, cfg, train_stride=12, max_train_days=21, max_val_days=7, max_test_days=7
    )
    y_val, va_closed = extract_targets(bundle, va_orig, cfg.horizon)
    y_test, te_closed = extract_targets(bundle, te_orig, cfg.horizon)
    print(f"[PASS] Splits verified: tr_win={len(tr_orig)}, va_days={len(va_orig)}, te_days={len(te_orig)}")

    # 2. Seasonal Naive
    nv_va_50, nv_va_90 = predict_seasonal_naive(bundle, va_orig, cfg.horizon)
    nv_te_50, nv_te_90 = predict_seasonal_naive(bundle, te_orig, cfg.horizon)
    assert nv_te_50.shape == (7, 24, 95) and (nv_te_90 >= nv_te_50).all() and (nv_te_50 >= 0).all()
    assert float(nv_te_50[te_closed].max()) == 0.0
    print("[PASS] Seasonal Naive:", compute_metrics(y_test, nv_te_50, nv_te_90, active_mask=~te_closed))

    # 3. LightGBM Quantile (20 trees smoke)
    lgbm_res = train_and_predict_lgbm(
        bundle, cfg, tr_orig[::2], va_orig, te_orig, n_estimators=20, early_stopping=5, verbose=True
    )
    lgbm_res["feature_importance"].to_csv(out_dir / "lgbm_feature_importance.csv", index=False)
    assert lgbm_res["test_p50"].shape == (7, 24, 95)
    assert (lgbm_res["test_p90"] >= lgbm_res["test_p50"]).all() and (lgbm_res["test_p50"] >= 0).all()
    assert float(lgbm_res["test_p50"][te_closed].max()) == 0.0
    print("[PASS] LightGBM:", compute_metrics(y_test, lgbm_res["test_p50"], lgbm_res["test_p90"], active_mask=~te_closed))

    # 4. Multi-Horizon LSTM (2 epochs CPU)
    set_seed(cfg.seed)
    lstm_model = MultiHorizonLSTM(
        num_edges=len(bundle.edge_ids),
        in_features=1 + len(bundle.dynamic_feature_names),
        fut_features=len(bundle.dynamic_feature_names),
        static_features=len(bundle.static_feature_names),
        horizon=cfg.horizon,
        hidden_size=cfg.lstm_hidden,
        num_layers=cfg.lstm_layers,
        edge_emb_dim=cfg.lstm_edge_emb,
        dropout=cfg.lstm_dropout,
    )
    lstm_res = train_torch_model(
        name="LSTM", model=lstm_model, bundle=bundle, cfg=cfg,
        train_origins=tr_orig, val_origins=va_orig, test_origins=te_orig,
        device=device, max_epochs=2, patience=2, batch_size=16,
        checkpoint_path=out_dir / "lstm_best.pt",
    )
    lstm_res["history"].to_csv(out_dir / "lstm_history.csv", index=False)
    assert (lstm_res["test_p90"] >= lstm_res["test_p50"]).all() and (lstm_res["test_p50"] >= 0).all()
    assert float(lstm_res["test_p50"][te_closed].max()) == 0.0
    print(f"[PASS] LSTM params={lstm_res['params']:,}, metrics={compute_metrics(y_test, lstm_res['test_p50'], lstm_res['test_p90'], active_mask=~te_closed)}")

    # 5. Graph WaveNet (2 epochs CPU)
    set_seed(cfg.seed)
    gwn_model = GraphWaveNetQuantile(
        P_fwd=bundle.P_fwd, P_bwd=bundle.P_bwd,
        num_edges=len(bundle.edge_ids),
        in_features=1 + len(bundle.dynamic_feature_names),
        fut_features=len(bundle.dynamic_feature_names),
        static_features=len(bundle.static_feature_names),
        horizon=cfg.horizon,
        residual_channels=cfg.gwn_residual_channels,
        dilation_channels=cfg.gwn_dilation_channels,
        skip_channels=cfg.gwn_skip_channels,
        end_channels=cfg.gwn_end_channels,
        blocks=cfg.gwn_blocks,
        dilations=cfg.gwn_dilations,
        kernel_size=cfg.gwn_kernel_size,
        gcn_order=cfg.gwn_gcn_order,
        adp_dim=cfg.gwn_adp_dim,
        dropout=cfg.gwn_dropout,
        decoder_hidden=cfg.gwn_decoder_hidden,
    )
    assert gwn_model.receptive_field >= cfg.lookback, f"RF {gwn_model.receptive_field} < lookback {cfg.lookback}"
    gwn_res = train_torch_model(
        name="GraphWaveNet", model=gwn_model, bundle=bundle, cfg=cfg,
        train_origins=tr_orig, val_origins=va_orig, test_origins=te_orig,
        device=device, max_epochs=2, patience=2, batch_size=16,
        checkpoint_path=out_dir / "gwn_best.pt",
    )
    gwn_res["history"].to_csv(out_dir / "gwn_history.csv", index=False)
    adj_adp = gwn_res["model"].get_adaptive_adjacency().detach().cpu().numpy()
    assert adj_adp.shape == (95, 95) and np.isfinite(adj_adp).all()
    np.save(out_dir / "gwn_adaptive_adj.npy", adj_adp)
    assert (gwn_res["test_p90"] >= gwn_res["test_p50"]).all() and (gwn_res["test_p50"] >= 0).all()
    assert float(gwn_res["test_p50"][te_closed].max()) == 0.0
    print(f"[PASS] GraphWaveNet RF={gwn_model.receptive_field}, params={gwn_res['params']:,}")

    # 6. Validation-only conformal P90 calibration
    gamma = fit_conformal_p90_scale(y_val, gwn_res["val_p50"], gwn_res["val_p90"], active_mask=~va_closed)
    gwn_te_cal = apply_conformal_p90_scale(gwn_res["test_p50"], gwn_res["test_p90"], gamma, closed_mask=te_closed)
    assert gamma > 0 and (gwn_te_cal >= gwn_res["test_p50"]).all() and float(gwn_te_cal[te_closed].max()) == 0.0
    (out_dir / "calibration_params.json").write_text(
        json.dumps({"conformal_gamma_val": gamma, "lstm_params": lstm_res["params"], "gwn_params": gwn_res["params"]}, indent=2),
        encoding="utf-8",
    )
    np.savez_compressed(
        out_dir / "test_predictions.npz",
        test_origins=te_orig, y_true=y_test,
        naive_p50=nv_te_50, naive_p90=nv_te_90,
        lgbm_p50=lgbm_res["test_p50"], lgbm_p90=lgbm_res["test_p90"],
        lstm_p50=lstm_res["test_p50"], lstm_p90=lstm_res["test_p90"],
        gwn_p50=gwn_res["test_p50"], gwn_p90=gwn_res["test_p90"], gwn_p90_cal=gwn_te_cal,
    )
    print(f"[PASS] Conformal P90 calibration gamma={gamma}")

    # 7. Evaluate & export Step 3 Parquet + 5 charts
    digest = evaluate_and_report(out_dir, cfg)
    pq = pred_dir / "yellow_line_test_forecast.parquet"
    df_pq = pd.read_parquet(pq)
    assert len(df_pq) == 7 * 24 * 48, f"Expected 8064 rows, got {len(df_pq)}"
    assert not df_pq.isna().any().any()
    assert (df_pq["y_p90_cal"] >= df_pq["y_p50"]).all() and (df_pq["y_p50"] >= 0).all()
    req_figs = [
        "fig1_training_curves.png",
        "fig2_yellow_bottleneck_5day_forecast.png",
        "fig3_adaptive_adjacency_heatmap.png",
        "fig4_lgbm_feature_importance.png",
        "fig5_model_comparison_bars.png",
    ]
    for fn in req_figs:
        fp = ev_dir / "figures" / fn
        assert fp.exists() and fp.stat().st_size > 10000, f"Missing/empty chart {fn}"
    print(f"[PASS] evaluate_and_report OK: Parquet={len(df_pq):,} rows, 5/5 PNG charts verified")

    # 8. Build & validate Kaggle Notebook + Dataset Bundle
    nb_path = build_notebook()
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbf.read(f, as_version=4)
    nbf.validate(nb)
    for c in nb.cells:
        if c.cell_type == "code":
            ast.parse(c.source)
    zip_path = build_bundle()
    assert zip_path.exists() and zip_path.stat().st_size > 1024 * 1024
    print(f"[PASS] Notebook & Kaggle bundle verified: {zip_path.name} ({zip_path.stat().st_size/1024**2:.2f} MB)")

    # Rough parameter & memory estimates for Kaggle T4/P100 (bs=32, fp16 AMP)
    gwn_ep_cpu = float(gwn_res["history"]["epoch_sec"].mean())
    lstm_ep_cpu = float(lstm_res["history"]["epoch_sec"].mean())
    print("\n--- Summary for docs/step2_research_and_design.md ---")
    print(json.dumps({
        "lstm_params": lstm_res["params"],
        "gwn_params": gwn_res["params"],
        "gwn_receptive_field": gwn_model.receptive_field,
        "cpu_lstm_epoch_sec_42win": round(lstm_ep_cpu, 2),
        "cpu_gwn_epoch_sec_42win": round(gwn_ep_cpu, 2),
        "est_gwn_full_train_windows": 17353,
        "est_kaggle_t4_vram_gb_bs32_amp": "~0.8 - 1.5 GB (after 168x skip slice optimization, out of 16 GB)",
        "total_smoke_sec": round(time.time() - t_all, 1),
    }, indent=2))

    # Clean up temporary smoke test output directory
    shutil.rmtree(smoke_root, ignore_errors=True)
    print("\nALL STEP 2 SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()
