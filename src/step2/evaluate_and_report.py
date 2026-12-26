"""Evaluate Step 2 forecasts, export Yellow Line Test Parquet for Step 3, and generate evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.step2.config import Step2Config
from src.step2.dataset import Step1Bundle, load_step1_bundle
from src.step2.losses_and_metrics import compute_metrics

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#FCFCFD",
        "savefig.dpi": 300,
    }
)


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |"]
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def _export_yellow_forecast_parquet(
    bundle: Step1Bundle,
    test_origins: np.ndarray,
    y_true: np.ndarray,           # (D, H, N)
    preds: Dict[str, tuple],      # name -> (p50, p90)
    gwn_p90_cal: np.ndarray,      # (D, H, N)
    cfg: Step2Config,
    out_path: Path,
) -> pd.DataFrame:
    D, H, _ = y_true.shape
    t_idx = (test_origins[:, None] + np.arange(H, dtype=np.int64)[None, :]).ravel()  # (D*H,)
    DH = len(t_idx)
    ym = bundle.yellow_meta
    y_eidx = ym["edge_idx"].to_numpy(dtype=np.int64)
    NY = len(y_eidx)

    ts = bundle.timestamps[t_idx]
    is_hol_col = bundle.dynamic_feature_names.index("is_holiday")
    is_wkd_col = bundle.dynamic_feature_names.index("is_weekend")
    date_strs = ts.strftime("%Y-%m-%d").to_numpy()
    is_prov = date_strs > cfg.settled_test_end

    def _slice_flat(arr: np.ndarray) -> np.ndarray:
        return arr[:, :, y_eidx].reshape(DH, NY).ravel().astype(np.float32)

    df = pd.DataFrame(
        {
            "timestamp": np.repeat(ts.to_numpy(), NY),
            "date": np.repeat(date_strs, NY),
            "hour": np.repeat(bundle.hour[t_idx], NY).astype(np.int8),
            "day_of_week": np.repeat(bundle.day_of_week[t_idx], NY).astype(np.int8),
            "is_weekend": np.repeat(bundle.X_dyn[t_idx, is_wkd_col].astype(np.int8), NY),
            "is_holiday": np.repeat(bundle.X_dyn[t_idx, is_hol_col].astype(np.int8), NY),
            "is_provisional_2026": np.repeat(is_prov, NY),
            "is_closed_hour": np.repeat(bundle.closed_mask[t_idx], NY),
            "edge_id": np.tile(ym["edge_id"].to_numpy(), DH),
            "u": np.tile(ym["u"].to_numpy(), DH),
            "v": np.tile(ym["v"].to_numpy(), DH),
            "direction": np.tile(ym["direction"].to_numpy(), DH),
            "seq": np.tile(ym["seq"].to_numpy(dtype=np.int8), DH),
            "is_transbay": np.tile(ym["is_transbay"].to_numpy(dtype=bool), DH),
            "y_true": _slice_flat(y_true),
            "y_p50": _slice_flat(preds["Graph WaveNet"][0]),
            "y_p90_raw": _slice_flat(preds["Graph WaveNet"][1]),
            "y_p90_cal": _slice_flat(gwn_p90_cal),
            "lstm_p50": _slice_flat(preds["LSTM"][0]),
            "lstm_p90": _slice_flat(preds["LSTM"][1]),
            "lgbm_p50": _slice_flat(preds["LightGBM"][0]),
            "lgbm_p90": _slice_flat(preds["LightGBM"][1]),
            "naive_p50": _slice_flat(preds["Seasonal Naive"][0]),
            "naive_p90": _slice_flat(preds["Seasonal Naive"][1]),
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df


def _plot_training_curves(lstm_hist: pd.DataFrame, gwn_hist: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), sharey=False)
    for ax, df, title, col_tr, col_va in [
        (axes[0], lstm_hist, "LSTM (không dùng đồ thị)", "#64748B", "#0F766E"),
        (axes[1], gwn_hist, "Graph WaveNet (ST-GNN + Adaptive Adj)", "#F59E0B", "#B45309"),
    ]:
        ep = df["epoch"].to_numpy()
        ax.plot(ep, df["train_loss"], lw=2.2, color=col_tr, linestyle="--", marker="o", ms=3.5, label="Train Pinball Loss")
        ax.plot(ep, df["val_loss"], lw=2.5, color=col_va, marker="s", ms=3.5, label="Val Pinball Loss")
        best_idx = int(df["val_loss"].idxmin())
        b_ep, b_val = df.loc[best_idx, "epoch"], df.loc[best_idx, "val_loss"]
        ax.scatter([b_ep], [b_val], s=95, color="#DC2626", zorder=6, label=f"Best epoch {int(b_ep)} ({b_val:.2f})")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("Epoch", fontsize=10)
        ax.set_ylabel("Pinball Loss (P50 + P90, người/giờ)", fontsize=10)
        ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.8)

    fig.suptitle("Đường cong huấn luyện Train / Validation Loss (Pinball P50 + P90)", fontsize=13.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_5day_bottleneck(
    bundle: Step1Bundle,
    test_origins: np.ndarray,
    y_true: np.ndarray,
    gwn_p50: np.ndarray,
    gwn_p90_cal: np.ndarray,
    out_path: Path,
) -> None:
    """Plot up to 5 consecutive weekdays (Mon-Fri if available) on WOAK->EMBR and ORIN->ROCK."""
    D, H, _ = y_true.shape
    start_d = 0
    if D >= 5:
        for d in range(D - 4):
            dows = bundle.day_of_week[test_origins[d : d + 5]]
            if list(dows) == [0, 1, 2, 3, 4]:
                start_d = d
                break
    n_plot = min(5, D)
    sel_t = (test_origins[start_d : start_d + n_plot, None] + np.arange(H)[None, :]).ravel()
    ts_plot = bundle.timestamps[sel_t]

    e_map = {eid: i for i, eid in enumerate(bundle.edge_ids)}
    pairs = [
        ("WOAK->EMBR", "Transbay Tube: WOAK → EMBR (hướng vào SF, lõi chung)"),
        ("ORIN->ROCK", "Caldecott Tunnel: ORIN → ROCK (độc quyền tuyến Yellow)"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(13.2, 7.6), sharex=True)
    for ax, (eid, title) in zip(axes, pairs):
        ei = e_map[eid]
        yt = y_true[start_d : start_d + n_plot, :, ei].ravel()
        p50 = gwn_p50[start_d : start_d + n_plot, :, ei].ravel()
        p90 = gwn_p90_cal[start_d : start_d + n_plot, :, ei].ravel()
        ax.fill_between(ts_plot, p50, p90, color="#F59E0B", alpha=0.28, label="Dải dự phòng an toàn P50–P90 (Calibrated)")
        ax.plot(ts_plot, yt, color="#111827", lw=2.0, label="Thực tế (Ground Truth)")
        ax.plot(ts_plot, p50, color="#2563EB", lw=1.7, ls="--", label="Dự báo GWN P50")
        cov_seg = 100.0 * float((yt <= p90 + 1e-6).mean())
        ymax = max(1.0, float(yt.max()), float(p90.max()))
        ax.set_ylim(0, ymax * 1.26)
        ax.set_title(f"{title}  |  Độ phủ P90 trong cửa sổ: {cov_seg:.1f}%", fontsize=11.0, fontweight="bold", pad=8)
        ax.set_ylabel("Hành khách / giờ", fontsize=9.8)
        ax.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.6, ncol=3)

    axes[-1].set_xlabel("Thời gian (tập Test)", fontsize=10)
    fig.suptitle(
        f"Dự báo Day-Ahead {n_plot} ngày liên tiếp trên 2 đoạn nút cổ chai tuyến Yellow (Graph WaveNet)",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_adaptive_adj(bundle: Step1Bundle, adj_adp: np.ndarray, out_path: Path) -> List[dict]:
    """Side-by-side Physical Line-Graph vs Learned Adaptive Adjacency (95x95), ordered by Yellow first."""
    y_set = set(bundle.yellow_idx.tolist())
    order = list(bundle.yellow_idx.tolist()) + [i for i in range(len(bundle.edge_ids)) if i not in y_set]
    phys = bundle.adj_line_graph[np.ix_(order, order)]
    adp = adj_adp[np.ix_(order, order)]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6))
    im0 = axes[0].imshow(phys, cmap="Blues", aspect="auto", vmin=0, vmax=max(1e-3, float(phys.max())))
    axes[0].axhline(len(y_set) - 0.5, color="#DC2626", lw=1.0, ls="--")
    axes[0].axvline(len(y_set) - 0.5, color="#DC2626", lw=1.0, ls="--")
    axes[0].set_title("Ma trận kề vật lý Line-Graph (GTFS)\n(khung góc trên trái: 48 cạnh Yellow)", fontsize=10.8, fontweight="bold")
    axes[0].set_xlabel("Chỉ số cạnh đích")
    axes[0].set_ylabel("Chỉ số cạnh nguồn")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(adp, cmap="inferno", aspect="auto", vmin=0, vmax=float(np.percentile(adp, 99.5)))
    axes[1].axhline(len(y_set) - 0.5, color="#38BDF8", lw=1.0, ls="--")
    axes[1].axvline(len(y_set) - 0.5, color="#38BDF8", lw=1.0, ls="--")
    axes[1].set_title("Ma trận kề thích nghi học được (Adaptive Adj)\n(bắt liên kết ẩn ngoài ray liền kề)", fontsize=10.8, fontweight="bold")
    axes[1].set_xlabel("Chỉ số cạnh đích")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    fig.suptitle("So sánh đồ thị vật lý GTFS và Adaptive Adjacency Matrix của Graph WaveNet (95×95)", fontsize=13.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    # Extract top 10 learned non-adjacent hidden edge pairs (phys == 0, i != j)
    n = adj_adp.shape[0]
    mask_hidden = (bundle.adj_line_graph == 0) & (~np.eye(n, dtype=bool))
    scores = np.where(mask_hidden, adj_adp, -1.0)
    flat_top = np.argsort(scores.ravel())[::-1][:10]
    top_pairs = []
    for idx in flat_top:
        i, j = divmod(int(idx), n)
        if scores[i, j] <= 0:
            break
        top_pairs.append(
            {
                "src_edge": bundle.edge_ids[i],
                "dst_edge": bundle.edge_ids[j],
                "weight": round(float(adj_adp[i, j]), 5),
            }
        )
    return top_pairs


def _plot_lgbm_fi(fi_df: pd.DataFrame, out_path: Path) -> None:
    top = fi_df.head(18).copy().sort_values("gain_pct", ascending=True)
    color_map = {
        "Lags & Trend": "#2563EB",
        "Calendar / Time": "#F59E0B",
        "Holiday": "#DC2626",
        "Weather": "#0EA5E9",
        "Static Edge": "#10B981",
    }
    cols = [color_map.get(g, "#6B7280") for g in top["group"].tolist()]
    fig, ax = plt.subplots(figsize=(10.4, 6.2))
    y = np.arange(len(top))
    ax.barh(y, top["gain_pct"], color=cols, edgecolor="#222222", lw=0.6, height=0.72)
    for i, v in enumerate(top["gain_pct"].to_numpy()):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8.2, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(top["feature"].tolist(), fontsize=8.8)
    ax.set_xlabel("Tỷ trọng đóng góp theo Gain trung bình P50/P90 (%)", fontsize=10)
    ax.set_xlim(0, max(1.0, float(top["gain_pct"].max()) * 1.18))
    from matplotlib.patches import Patch

    legend_handles = [Patch(facecolor=c, edgecolor="#222222", label=g) for g, c in color_map.items()]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", fontsize=8.5, title="Nhóm đặc trưng")
    ax.set_title("Độ quan trọng đặc trưng LightGBM (Top 18 — chứng minh vai trò trễ, lịch & ngoại sinh)", fontsize=12.0, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_model_comparison_bars(comp_df: pd.DataFrame, out_path: Path) -> None:
    sub_y = comp_df[comp_df["scope"] == "Yellow_Line_48"].copy()
    sub_p = comp_df[comp_df["scope"] == "Yellow_Peak_AM_PM"].copy()
    models = sub_y["model"].tolist()
    x = np.arange(len(models))
    w = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.2))
    metrics_cfg = [
        (axes[0], "wape_pct", "WAPE (%) — thấp hơn tốt hơn", False),
        (axes[1], "pinball_p90", "Pinball Loss P90 — thấp hơn tốt hơn", False),
        (axes[2], "p90_cov_active_pct", "Độ phủ P90 giờ mở cửa (%) — mục tiêu 90%", True),
    ]
    for ax, col, title, show_90 in metrics_cfg:
        vy = sub_y[col].to_numpy(dtype=float)
        vp = sub_p[col].to_numpy(dtype=float)
        ax.bar(x - w / 2, vy, width=w, color="#F59E0B", edgecolor="#222222", lw=0.7, label="Tuyến Yellow (24h)")
        ax.bar(x + w / 2, vp, width=w, color="#1D4ED8", edgecolor="#222222", lw=0.7, label="Yellow Peak (AM/PM)")
        if show_90:
            ax.axhline(90.0, color="#DC2626", ls="--", lw=1.6, zorder=2, label="Mục tiêu 90%")
            ax.set_ylim(0, max(108.0, max(vy.max(), vp.max()) * 1.15))
            label_bbox = dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.92)
            for i in range(len(models)):
                ax.text(x[i] - w / 2, vy[i] + max(vy.max(), vp.max()) * 0.018, f"{vy[i]:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", bbox=label_bbox, zorder=5)
                ax.text(x[i] + w / 2, vp[i] + max(vy.max(), vp.max()) * 0.018, f"{vp[i]:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", bbox=label_bbox, zorder=5)
        else:
            for i in range(len(models)):
                ax.text(x[i] - w / 2, vy[i] + max(vy.max(), vp.max()) * 0.018, f"{vy[i]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
                ax.text(x[i] + w / 2, vp[i] + max(vy.max(), vp.max()) * 0.018, f"{vp[i]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
            ax.set_ylim(0, max(1.0, max(vy.max(), vp.max()) * 1.24))
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace(" ", "\n") for m in models], fontsize=8.0, fontweight="bold")
        ax.set_title(title, fontsize=10.3, fontweight="bold", pad=10)

    h0, l0 = axes[2].get_legend_handles_labels()
    fig.legend(h0, l0, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=3, frameon=True, facecolor="white", fontsize=9.0)
    fig.suptitle("So sánh 4 mô hình (kèm GWN hiệu chỉnh Conformal) trên tuyến Yellow & cao điểm (tập Test)", fontsize=12.8, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def evaluate_and_report(outputs_dir: Path, cfg: Step2Config | None = None) -> dict:
    """Load saved Step 2 outputs, write Step 3 forecast Parquet, tables, and 300-DPI charts."""
    cfg = cfg or Step2Config()
    cfg.ensure_output_dirs()
    bundle = load_step1_bundle(cfg)

    te = np.load(outputs_dir / "test_predictions.npz", allow_pickle=False)
    test_origins = te["test_origins"].astype(np.int64)
    y_true = te["y_true"].astype(np.float32)

    preds = {
        "Seasonal Naive": (te["naive_p50"], te["naive_p90"]),
        "LightGBM": (te["lgbm_p50"], te["lgbm_p90"]),
        "LSTM": (te["lstm_p50"], te["lstm_p90"]),
        "Graph WaveNet": (te["gwn_p50"], te["gwn_p90"]),
        "Graph WaveNet (Cal)": (te["gwn_p50"], te["gwn_p90_cal"]),
    }

    D, H, N = y_true.shape
    t_idx_2d = test_origins[:, None] + np.arange(H, dtype=np.int64)[None, :]
    active_2d = ~bundle.closed_mask[t_idx_2d]
    peak_hrs = list(cfg.am_peak_hours) + list(cfg.pm_peak_hours)
    peak_2d = np.isin(bundle.hour[t_idx_2d], peak_hrs) & active_2d
    y_idx = bundle.yellow_idx

    # Build 3-scope comparison table
    scopes = [
        ("All_Network_95", slice(None), active_2d),
        ("Yellow_Line_48", y_idx, active_2d),
        ("Yellow_Peak_AM_PM", y_idx, peak_2d),
    ]
    rows = []
    for scope_name, e_sel, t_mask in scopes:
        for mname, (p50, p90) in preds.items():
            if scope_name == "Yellow_Peak_AM_PM":
                # Slice strictly peak hours for MAE/RMSE/WAPE/Pinball too
                yt_s = y_true[:, :, e_sel][t_mask]
                q50_s = p50[:, :, e_sel][t_mask]
                q90_s = p90[:, :, e_sel][t_mask]
                met = compute_metrics(yt_s, q50_s, q90_s, active_mask=None)
            else:
                yt_s = y_true[:, :, e_sel]
                q50_s = p50[:, :, e_sel]
                q90_s = p90[:, :, e_sel]
                met = compute_metrics(yt_s, q50_s, q90_s, active_mask=t_mask)
            rows.append({"scope": scope_name, "model": mname, **met})

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(cfg.evidence_dir / "tables" / "model_comparison.csv", index=False, encoding="utf-8")
    (cfg.evidence_dir / "tables" / "model_comparison.md").write_text(_df_to_md(comp_df), encoding="utf-8")

    # Settled-only (2025-07..2026-08) vs Full Test (incl. Sep-Nov 2026 provisional) check
    date_per_day = bundle.timestamps[test_origins].strftime("%Y-%m-%d").to_numpy()
    settled_day_mask = date_per_day <= cfg.settled_test_end
    s_rows = []
    for tag, dm in [("Full_Test", np.ones(D, dtype=bool)), ("Settled_Only_2025_07_to_2026_08", settled_day_mask)]:
        if not dm.any():
            continue
        for mname in ["Seasonal Naive", "LightGBM", "LSTM", "Graph WaveNet (Cal)"]:
            p50, p90 = preds[mname]
            met = compute_metrics(
                y_true[dm][:, :, y_idx],
                p50[dm][:, :, y_idx],
                p90[dm][:, :, y_idx],
                active_mask=active_2d[dm],
            )
            s_rows.append({"subset": tag, "n_days": int(dm.sum()), "model": mname, **met})
    settled_df = pd.DataFrame(s_rows)
    settled_df.to_csv(cfg.evidence_dir / "tables" / "settled_vs_full_test.csv", index=False, encoding="utf-8")

    # Export clean Step 3 input parquet
    pq_path = cfg.predictions_dir / "yellow_line_test_forecast.parquet"
    y_df = _export_yellow_forecast_parquet(bundle, test_origins, y_true, preds, te["gwn_p90_cal"], cfg, pq_path)

    # Generate 5 publication-grade 300-DPI charts
    fig_dir = cfg.evidence_dir / "figures"
    lstm_hist = pd.read_csv(outputs_dir / "lstm_history.csv")
    gwn_hist = pd.read_csv(outputs_dir / "gwn_history.csv")
    fi_df = pd.read_csv(outputs_dir / "lgbm_feature_importance.csv")
    adj_adp = np.load(outputs_dir / "gwn_adaptive_adj.npy")

    _plot_training_curves(lstm_hist, gwn_hist, fig_dir / "fig1_training_curves.png")
    _plot_5day_bottleneck(bundle, test_origins, y_true, te["gwn_p50"], te["gwn_p90_cal"], fig_dir / "fig2_yellow_bottleneck_5day_forecast.png")
    top_hidden = _plot_adaptive_adj(bundle, adj_adp, fig_dir / "fig3_adaptive_adjacency_heatmap.png")
    _plot_lgbm_fi(fi_df, fig_dir / "fig4_lgbm_feature_importance.png")
    _plot_model_comparison_bars(comp_df, fig_dir / "fig5_model_comparison_bars.png")

    cal_path = outputs_dir / "calibration_params.json"
    cal_params = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}

    digest = {
        "outputs_dir": str(outputs_dir),
        "yellow_forecast_parquet": str(pq_path),
        "yellow_forecast_rows": int(len(y_df)),
        "test_days": int(D),
        "calibration_params": cal_params,
        "model_comparison": rows,
        "settled_vs_full_test": s_rows,
        "top_hidden_adaptive_pairs": top_hidden,
        "lgbm_group_gain_pct": fi_df.groupby("group")["gain_pct"].sum().round(2).to_dict(),
    }
    (cfg.evidence_dir / "step2_metrics_digest.json").write_text(json.dumps(digest, indent=2), encoding="utf-8")
    print(f"[eval] Exported Yellow Line forecast: {pq_path} ({len(y_df):,} rows)")
    print(f"[eval] Tables & 5 charts (300 DPI) saved to {cfg.evidence_dir}")
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Step 2 outputs and generate evidence.")
    parser.add_argument("--outputs-dir", type=Path, default=None, help="Directory with saved Kaggle step2_outputs")
    args = parser.parse_args()
    cfg = Step2Config()
    out_dir = args.outputs_dir or cfg.output_dir
    evaluate_and_report(out_dir, cfg)


if __name__ == "__main__":
    main()
