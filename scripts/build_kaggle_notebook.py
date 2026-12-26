"""Generate validated Jupyter notebook notebooks/step2_kaggle_training.ipynb for Kaggle GPU."""
from __future__ import annotations

import ast
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "step2_kaggle_training.ipynb"


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
    }

    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        """# BART San Francisco — Step 2: Day-Ahead P50/P90 Forecasting (Kaggle GPU)

**Predict-then-Optimize Pipeline:** Train & evaluate 4 models simultaneously predicting **P50** and **P90** for the next 24 hours ($H=24$, lookback $L=168$) across all 95 heavy-rail directed edges:
1. `Seasonal Naive` (same hour last week; 8-week empirical P90)
2. `LightGBM Quantile` (`alpha=0.5`, `alpha=0.9` on weekly-anchor residuals)
3. `Multi-Horizon LSTM` (PyTorch, non-crossing `Softplus` quantile head)
4. `Graph WaveNet` (PyTorch, Line-Graph `[P_fwd, P_bwd]` + learned **Adaptive Adjacency** + non-crossing `Softplus` head)

**Before running:** Attach your uploaded `bart_step2_bundle.zip` Kaggle Dataset and enable **GPU T4 x2 / P100**."""
    ))

    cells.append(nbf.v4.new_code_cell(
        """import json, os, shutil, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

# Auto-locate attached Kaggle dataset containing src/step2 (depth-agnostic)
kaggle_input = Path("/kaggle/input")
if kaggle_input.exists():
    src_matches = sorted(kaggle_input.rglob("graph_wavenet.py"))
    assert src_matches, "Attach bart-step2-dataset containing src/step2 first!"
    # Dataset root is 4 levels above src/step2/models/graph_wavenet.py
    dataset_root = src_matches[0].parents[3]
    sys.path.insert(0, str(dataset_root))
    print(f"Kaggle dataset root: {dataset_root}")
else:
    # Local fallback
    dataset_root = Path(".").resolve()
    if (dataset_root / "src").exists():
        sys.path.insert(0, str(dataset_root))
    else:
        sys.path.insert(0, str(dataset_root.parent))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch:", torch.__version__, "| Device:", device)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} | VRAM: {props.total_memory / 1024**3:.1f} GB")"""
    ))

    cells.append(nbf.v4.new_code_cell(
        """from src.step2.config import Step2Config, set_seed
from src.step2.dataset import load_step1_bundle, get_split_origins, extract_targets
from src.step2.losses_and_metrics import (
    compute_metrics,
    fit_conformal_p90_scale,
    apply_conformal_p90_scale,
)
from src.step2.models.seasonal_naive import predict_seasonal_naive
from src.step2.models.lgbm_model import train_and_predict_lgbm
from src.step2.models.lstm_model import MultiHorizonLSTM
from src.step2.models.graph_wavenet import GraphWaveNetQuantile
from src.step2.models.trainer import train_torch_model, count_parameters
from src.step2.evaluate_and_report import evaluate_and_report

cfg = Step2Config()
set_seed(cfg.seed)
cfg.ensure_output_dirs()
bundle = load_step1_bundle(cfg)

train_origins, val_origins, test_origins = get_split_origins(bundle, cfg)
y_val, va_closed = extract_targets(bundle, val_origins, cfg.horizon)
y_test, te_closed = extract_targets(bundle, test_origins, cfg.horizon)

print(f"Y shape: {bundle.Y.shape} | Yellow edges: {len(bundle.yellow_idx)}")
print(f"Train windows: {len(train_origins):,} | Val days: {len(val_origins)} | Test days: {len(test_origins)}")
print(f"Output dir: {cfg.output_dir}")"""
    ))

    cells.append(nbf.v4.new_markdown_cell("## 1. Baseline 1 — Seasonal Naive"))
    cells.append(nbf.v4.new_code_cell(
        """t0 = time.time()
naive_va_p50, naive_va_p90 = predict_seasonal_naive(bundle, val_origins, cfg.horizon)
naive_te_p50, naive_te_p90 = predict_seasonal_naive(bundle, test_origins, cfg.horizon)
print(f"Seasonal Naive done in {time.time()-t0:.2f}s")
print("Test (All 95 edges):", compute_metrics(y_test, naive_te_p50, naive_te_p90, active_mask=~te_closed))"""
    ))

    cells.append(nbf.v4.new_markdown_cell("## 2. Baseline 2 — LightGBM Quantile (P50 & P90)"))
    cells.append(nbf.v4.new_code_cell(
        """# Use exact daily 00:00 Day-Ahead origins for LightGBM to match Val/Test formulation
# and avoid 24x duplicate target rows (723 days x 24h x 95 edges = ~1.65M unique rows, fast & RAM-safe!)
lgbm_train_origins = train_origins[bundle.hour[train_origins] == 0]
print(f"LightGBM daily 00:00 train origins: {len(lgbm_train_origins)} days")
lgbm_res = train_and_predict_lgbm(bundle, cfg, lgbm_train_origins, val_origins, test_origins, verbose=True)
lgbm_res["feature_importance"].to_csv(cfg.output_dir / "lgbm_feature_importance.csv", index=False)
print(f"LightGBM runtime: {lgbm_res['runtime_sec']}s")
print("Test (All 95 edges):", compute_metrics(y_test, lgbm_res["test_p50"], lgbm_res["test_p90"], active_mask=~te_closed))
lgbm_res["feature_importance"].head(12)"""
    ))

    cells.append(nbf.v4.new_markdown_cell("## 3. Baseline 3 — Multi-Horizon LSTM (PyTorch, Pinball Loss)"))
    cells.append(nbf.v4.new_code_cell(
        """set_seed(cfg.seed)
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
    name="LSTM",
    model=lstm_model,
    bundle=bundle,
    cfg=cfg,
    train_origins=train_origins,
    val_origins=val_origins,
    test_origins=test_origins,
    device=device,
    checkpoint_path=cfg.output_dir / "lstm_best.pt",
)
lstm_res["history"].to_csv(cfg.output_dir / "lstm_history.csv", index=False)
print(f"LSTM peak VRAM: {lstm_res['peak_vram_mb']} MB | runtime: {lstm_res['runtime_sec']}s")
print("Test (All 95 edges):", compute_metrics(y_test, lstm_res["test_p50"], lstm_res["test_p90"], active_mask=~te_closed))"""
    ))

    cells.append(nbf.v4.new_markdown_cell("## 4. Proposed Model — Graph WaveNet (Adaptive Adjacency + Softplus Quantile Head)"))
    cells.append(nbf.v4.new_code_cell(
        """set_seed(cfg.seed)
gwn_model = GraphWaveNetQuantile(
    P_fwd=bundle.P_fwd,
    P_bwd=bundle.P_bwd,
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
print(f"Graph WaveNet receptive field: {gwn_model.receptive_field} (>= lookback {cfg.lookback})")
gwn_res = train_torch_model(
    name="GraphWaveNet",
    model=gwn_model,
    bundle=bundle,
    cfg=cfg,
    train_origins=train_origins,
    val_origins=val_origins,
    test_origins=test_origins,
    device=device,
    checkpoint_path=cfg.output_dir / "gwn_best.pt",
)
gwn_res["history"].to_csv(cfg.output_dir / "gwn_history.csv", index=False)
adj_adp = gwn_res["model"].get_adaptive_adjacency().detach().cpu().numpy()
np.save(cfg.output_dir / "gwn_adaptive_adj.npy", adj_adp)
print(f"GWN peak VRAM: {gwn_res['peak_vram_mb']} MB | runtime: {gwn_res['runtime_sec']}s")
print("Test (Raw P90, All 95 edges):", compute_metrics(y_test, gwn_res["test_p50"], gwn_res["test_p90"], active_mask=~te_closed))"""
    ))

    cells.append(nbf.v4.new_markdown_cell("## 5. Validation-Only Conformal P90 Calibration & Save Outputs"))
    cells.append(nbf.v4.new_code_cell(
        """gamma = fit_conformal_p90_scale(
    y_val, gwn_res["val_p50"], gwn_res["val_p90"],
    target_cov=cfg.target_p90_coverage, active_mask=~va_closed,
)
gwn_va_p90_cal = apply_conformal_p90_scale(gwn_res["val_p50"], gwn_res["val_p90"], gamma, closed_mask=va_closed)
gwn_te_p90_cal = apply_conformal_p90_scale(gwn_res["test_p50"], gwn_res["test_p90"], gamma, closed_mask=te_closed)

cal_info = {
    "target_p90_coverage": cfg.target_p90_coverage,
    "conformal_gamma_val": gamma,
    "val_cov_raw_pct": compute_metrics(y_val, gwn_res["val_p50"], gwn_res["val_p90"], active_mask=~va_closed)["p90_cov_active_pct"],
    "val_cov_cal_pct": compute_metrics(y_val, gwn_res["val_p50"], gwn_va_p90_cal, active_mask=~va_closed)["p90_cov_active_pct"],
    "seed": cfg.seed,
    "device": str(device),
    "lstm_params": lstm_res["params"],
    "lstm_best_epoch": lstm_res["best_epoch"],
    "lstm_peak_vram_mb": lstm_res["peak_vram_mb"],
    "lstm_runtime_sec": lstm_res["runtime_sec"],
    "gwn_params": gwn_res["params"],
    "gwn_best_epoch": gwn_res["best_epoch"],
    "gwn_peak_vram_mb": gwn_res["peak_vram_mb"],
    "gwn_runtime_sec": gwn_res["runtime_sec"],
    "lgbm_runtime_sec": lgbm_res["runtime_sec"],
}
(cfg.output_dir / "calibration_params.json").write_text(json.dumps(cal_info, indent=2), encoding="utf-8")
print("Calibration summary:", json.dumps(cal_info, indent=2))

np.savez_compressed(
    cfg.output_dir / "val_predictions.npz",
    val_origins=val_origins, y_true=y_val,
    naive_p50=naive_va_p50, naive_p90=naive_va_p90,
    lgbm_p50=lgbm_res["val_p50"], lgbm_p90=lgbm_res["val_p90"],
    lstm_p50=lstm_res["val_p50"], lstm_p90=lstm_res["val_p90"],
    gwn_p50=gwn_res["val_p50"], gwn_p90=gwn_res["val_p90"], gwn_p90_cal=gwn_va_p90_cal,
)
np.savez_compressed(
    cfg.output_dir / "test_predictions.npz",
    test_origins=test_origins, y_true=y_test,
    naive_p50=naive_te_p50, naive_p90=naive_te_p90,
    lgbm_p50=lgbm_res["test_p50"], lgbm_p90=lgbm_res["test_p90"],
    lstm_p50=lstm_res["test_p50"], lstm_p90=lstm_res["test_p90"],
    gwn_p50=gwn_res["test_p50"], gwn_p90=gwn_res["test_p90"], gwn_p90_cal=gwn_te_p90_cal,
)
print("Saved val_predictions.npz & test_predictions.npz")"""
    ))

    cells.append(nbf.v4.new_markdown_cell("## 6. Inline Evaluation, Charts & Export Zip for Local Sync"))
    cells.append(nbf.v4.new_code_cell(
        """digest = evaluate_and_report(cfg.output_dir, cfg)
comp_df = pd.read_csv(cfg.evidence_dir / "tables" / "model_comparison.csv")
display(comp_df)

# Display generated charts inline
from IPython.display import Image, display as ipy_display
for p in sorted((cfg.evidence_dir / "figures").glob("*.png")):
    print(p.name)
    ipy_display(Image(filename=str(p), width=900))

# Zip everything for 1-click download back to d:\\BART\\data\\step2_outputs
if cfg.is_kaggle:
    zip_out = shutil.make_archive("/kaggle/working/step2_outputs", "zip", root_dir=str(cfg.output_dir))
    print(f"Download this zip to local machine: {zip_out}")"""
    ))

    nb.cells = cells
    # Validate AST of every code cell
    for i, c in enumerate(nb.cells):
        if c.cell_type == "code":
            ast.parse(c.source)
    nbf.validate(nb)
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"[notebook] Generated and validated: {NB_PATH} ({len(nb.cells)} cells)")
    return NB_PATH


if __name__ == "__main__":
    build_notebook()
