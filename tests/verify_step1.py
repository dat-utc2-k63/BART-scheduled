"""Automated integrity & quality verification suite for BART Step 1 outputs.

Can be executed directly (`python tests/verify_step1.py`) to write
`reports/step1_evidence/verification_report.txt`, or via `pytest tests/verify_step1.py`.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    EVIDENCE_DIR,
    EVIDENCE_FIGURES_DIR,
    EVIDENCE_TABLES_DIR,
    PROCESSED_META_DIR,
    PROCESSED_PARQUET_DIR,
    PROCESSED_TENSORS_DIR,
    ensure_dirs,
)


def run_all_checks() -> Tuple[bool, List[str]]:
    ensure_dirs()
    lines: List[str] = []
    all_ok = True

    def record(name: str, ok: bool, detail: str) -> None:
        nonlocal all_ok
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_ok = False
        lines.append(f"[{status}] {name}: {detail}")

    lines.append("BART Predict-then-Optimize | Step 1 Automated Verification Report")
    lines.append(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
    lines.append("=" * 76)

    # 1. Required processed files exist
    req_processed = [
        PROCESSED_META_DIR / "station_metadata.csv",
        PROCESSED_META_DIR / "edge_metadata_full.csv",
        PROCESSED_META_DIR / "edge_metadata_heavy_rail.csv",
        PROCESSED_PARQUET_DIR / "od_hourly_2023_2026.parquet",
        PROCESSED_PARQUET_DIR / "hourly_totals_2023_2026.parquet",
        PROCESSED_PARQUET_DIR / "exogenous_hourly.parquet",
        PROCESSED_PARQUET_DIR / "edge_flow_full.parquet",
        PROCESSED_PARQUET_DIR / "edge_flow_heavy_rail.parquet",
        PROCESSED_TENSORS_DIR / "gwn_dataset.npz",
        PROCESSED_META_DIR / "yellow_line_baseline.json",
        PROCESSED_META_DIR / "yellow_line_gtfs_schedule.csv",
        PROCESSED_META_DIR / "od_audit_stats.json",
        PROCESSED_META_DIR / "assignment_summary.json",
    ]
    missing_p = [p.name for p in req_processed if not p.exists()]
    record(
        "Processed artifacts existence",
        len(missing_p) == 0,
        f"{len(req_processed)-len(missing_p)}/{len(req_processed)} present"
        + (f", missing={missing_p}" if missing_p else ""),
    )
    if missing_p:
        return False, lines

    # 2. Load core datasets
    stn_meta = pd.read_csv(PROCESSED_META_DIR / "station_metadata.csv")
    edges_full = pd.read_csv(PROCESSED_META_DIR / "edge_metadata_full.csv")
    edges_heavy = pd.read_csv(PROCESSED_META_DIR / "edge_metadata_heavy_rail.csv")
    od_df = pd.read_parquet(PROCESSED_PARQUET_DIR / "od_hourly_2023_2026.parquet")
    exo = pd.read_parquet(PROCESSED_PARQUET_DIR / "exogenous_hourly.parquet")
    ef_full_df = pd.read_parquet(PROCESSED_PARQUET_DIR / "edge_flow_full.parquet")
    ef_heavy_df = pd.read_parquet(PROCESSED_PARQUET_DIR / "edge_flow_heavy_rail.parquet")
    audit = json.loads((PROCESSED_META_DIR / "od_audit_stats.json").read_text(encoding="utf-8"))
    assign_sum = json.loads((PROCESSED_META_DIR / "assignment_summary.json").read_text(encoding="utf-8"))
    yellow_base = json.loads((PROCESSED_META_DIR / "yellow_line_baseline.json").read_text(encoding="utf-8"))
    gwn = np.load(PROCESSED_TENSORS_DIR / "gwn_dataset.npz", allow_pickle=False)

    # 3. 100% station code match
    valid_stns = set(stn_meta["station_code"].astype(str))
    od_stns = set(od_df["origin"].astype(str).unique()) | set(od_df["dest"].astype(str).unique())
    unknown = sorted(od_stns - valid_stns)
    record(
        "Station code match (O-D vs GTFS 50 parents)",
        len(unknown) == 0 and len(valid_stns) == 50,
        f"GTFS_parents={len(valid_stns)}, OD_unique={len(od_stns)}, unmatched={len(unknown)}",
    )

    # 4. Exact O-D passenger conservation (accounting for post-end_date service-day rollover)
    raw_sum = sum(a["raw_total_exits"] for a in audit["yearly_model_audits"])
    inter_sum = sum(a["interstation_exits"] for a in audit["yearly_model_audits"])
    self_sum = sum(a["self_trip_exits"] for a in audit["yearly_model_audits"])
    rollover_inter = int(audit.get("boundary_rollover_interstation_exits", 0))
    od_pq_sum = int(od_df["exits"].sum())
    record(
        "O-D passenger conservation (raw == inter + self; parquet == inter - rollover)",
        (raw_sum == inter_sum + self_sum) and (od_pq_sum == inter_sum - rollover_inter),
        f"raw={raw_sum:,}, inter={inter_sum:,}, self={self_sum:,}, rollover_inter={rollover_inter:,}, "
        f"parquet_inter={od_pq_sum:,}, diff={(inter_sum - rollover_inter) - od_pq_sum}",
    )

    # 5. Kirchhoff node balance & path-length conservation
    k_err = float(assign_sum["kirchhoff_mnl"]["max_abs_err"])
    pl_err = float(assign_sum["path_length_rel_err_mnl"])
    record(
        "Kirchhoff node flow balance (MNL full 50-station)",
        k_err < 1e-4,
        f"max_abs_err={k_err:.3e}, mean_abs_err={assign_sum['kirchhoff_mnl']['mean_abs_err']:.3e}",
    )
    record(
        "Edge-flow path-length conservation",
        pl_err < 1e-4,
        f"expected={assign_sum['expected_edge_rider_sum_mnl']:,.1f}, actual={assign_sum['actual_edge_rider_sum_mnl']:,.1f}, rel_err={pl_err:.3e}",
    )

    # 6. Continuous hourly timeline & closed-hour zeros
    expected_hours = (
        (pd.Timestamp(audit["model_end_date"]) - pd.Timestamp(audit["model_start_date"])).days + 1
    ) * 24
    ts = pd.to_datetime(exo["timestamp"])
    is_mono = ts.is_monotonic_increasing and ts.is_unique
    diffs = ts.diff().dropna()
    all_1h = bool((diffs == pd.Timedelta(hours=1)).all())
    record(
        "Continuous hourly timeline (no gaps/duplicates)",
        len(exo) == expected_hours and is_mono and all_1h,
        f"hours={len(exo)} (expected {expected_hours}), monotonic={is_mono}, all_1h_step={all_1h}",
    )

    # Zero-ridership hours must have 0 edge flow on every edge
    zero_mask = (exo["total_exits"] == 0).to_numpy()
    F_full = ef_full_df.drop(columns=["timestamp"]).to_numpy()
    max_flow_on_closed = float(np.abs(F_full[zero_mask]).max()) if zero_mask.any() else 0.0
    record(
        "Closed/zero-ridership hours carry zero edge flow",
        max_flow_on_closed == 0.0,
        f"zero_hours={int(zero_mask.sum())}, max_edge_flow_on_zero_hours={max_flow_on_closed}",
    )

    # 7. No NaN / Inf / negative values in all tensors & parquets
    Y = gwn["Y"]
    X_dyn = gwn["X_dynamic"]
    X_stat = gwn["X_edge_static"]
    adj_l = gwn["adj_line_graph"]
    P_fwd = gwn["P_fwd"]
    P_bwd = gwn["P_bwd"]

    nan_inf_ok = all(
        np.isfinite(arr).all() for arr in [Y, X_dyn, X_stat, adj_l, P_fwd, P_bwd]
    ) and (not exo.drop(columns=["timestamp", "date", "holiday_name"]).isna().any().any())
    nonneg_ok = (Y >= 0).all() and (adj_l >= 0).all() and (P_fwd >= 0).all() and (P_bwd >= 0).all()
    pfwd_rowsum_err = float(np.abs(P_fwd.sum(axis=1) - 1.0).max())
    pbwd_rowsum_err = float(np.abs(P_bwd.sum(axis=1) - 1.0).max())

    record(
        "Zero NaN/Inf across NPZ tensors & exogenous features",
        nan_inf_ok,
        f"Y={Y.shape}, X_dyn={X_dyn.shape}, X_stat={X_stat.shape}",
    )
    record(
        "Non-negativity & random-walk row normalization",
        bool(nonneg_ok and pfwd_rowsum_err < 1e-5 and pbwd_rowsum_err < 1e-5),
        f"Y_min={float(Y.min()):.4f}, P_fwd_err={pfwd_rowsum_err:.2e}, P_bwd_err={pbwd_rowsum_err:.2e}",
    )

    # 8. Strict chronological split & zero leakage in normalization stats
    tr = gwn["train_idx"]
    va = gwn["val_idx"]
    te = gwn["test_idx"]
    disjoint = (len(set(tr) & set(va)) == 0) and (len(set(va) & set(te)) == 0) and (len(set(tr) & set(te)) == 0)
    ordered = (int(tr.max()) < int(va.min())) and (int(va.max()) < int(te.min()))
    covers_all = (len(tr) + len(va) + len(te)) == len(Y)
    mean_err = float(np.abs(Y[tr].mean(axis=0, dtype=np.float64) - gwn["train_y_mean"]).max())
    std_err = float(np.abs(np.maximum(Y[tr].std(axis=0, dtype=np.float64), 1e-6) - gwn["train_y_std"]).max())
    record(
        "Chronological split & train-only scaler (no leakage)",
        bool(disjoint and ordered and covers_all and mean_err < 1e-4 and std_err < 1e-4),
        f"train={len(tr)}, val={len(va)}, test={len(te)}, mean_err={mean_err:.2e}, std_err={std_err:.2e}",
    )

    # 9. Heavy-rail subgraph sanity & Yellow Line GTFS baseline
    # Note: official BART GTFS has 95 heavy-rail directed edges (47 bidirectional pairs + 1 one-way SBRN->MLBR trip)
    y_seq = yellow_base["canonical_stations_southbound"]
    y_seq_ok = all(s in valid_stns for s in y_seq) and ("ANTC" not in y_seq) and ("OAKL" not in y_seq)
    segs_ok = all(s["run_time_sec"] > 0 for s in yellow_base["segments_southbound"])
    wk_deps = yellow_base["daily_departures_transbay_core"].get("Weekday", {})
    deps_ok = wk_deps.get("Yellow-S", 0) > 0 and wk_deps.get("Yellow-N", 0) > 0
    record(
        "Yellow Line heavy-rail GTFS baseline integrity",
        bool(y_seq_ok and segs_ok and deps_ok and len(edges_heavy) == 95 and len(edges_full) == 101),
        f"heavy_edges={len(edges_heavy)}, full_edges={len(edges_full)}, y_stations={len(y_seq)}, "
        f"one_way={yellow_base['one_way_total_time_min']}m, weekday_deps={wk_deps}",
    )

    # 10. Evidence tables & 300-DPI PNG charts
    req_ev = [
        EVIDENCE_TABLES_DIR / "dataset_overview.csv",
        EVIDENCE_TABLES_DIR / "dataset_overview.md",
        EVIDENCE_TABLES_DIR / "station_mapping.csv",
        EVIDENCE_TABLES_DIR / "line_comparison.csv",
        EVIDENCE_TABLES_DIR / "yellow_line_bidirectional_stats.csv",
        EVIDENCE_TABLES_DIR / "assignment_comparison.csv",
        EVIDENCE_TABLES_DIR / "weekday_and_exogenous_stats.csv",
        EVIDENCE_TABLES_DIR / "conservation_verification.csv",
        EVIDENCE_DIR / "metrics_digest.json",
        EVIDENCE_FIGURES_DIR / "fig1_bart_network_map.png",
        EVIDENCE_FIGURES_DIR / "fig2_yellow_tidal_flow_24h.png",
        EVIDENCE_FIGURES_DIR / "fig3_weekday_variation_vs_gtfs.png",
        EVIDENCE_FIGURES_DIR / "fig4_weather_holiday_impact.png",
        EVIDENCE_FIGURES_DIR / "fig5_covid_regime_shift_2019_2026.png",
    ]
    missing_ev = [p.name for p in req_ev if not p.exists() or p.stat().st_size == 0]
    record(
        "Evidence tables & 5 high-DPI PNG charts",
        len(missing_ev) == 0,
        f"{len(req_ev)-len(missing_ev)}/{len(req_ev)} non-empty"
        + (f", missing/empty={missing_ev}" if missing_ev else ""),
    )

    lines.append("=" * 76)
    lines.append(f"OVERALL RESULT: {'ALL CHECKS PASSED' if all_ok else 'FAILED'}")
    return all_ok, lines


def test_step1_verification() -> None:
    ok, lines = run_all_checks()
    report = "\n".join(lines) + "\n"
    (EVIDENCE_DIR / "verification_report.txt").write_text(report, encoding="utf-8")
    assert ok, f"Step 1 verification failed:\n{report}"


if __name__ == "__main__":
    ok, lines = run_all_checks()
    report = "\n".join(lines) + "\n"
    out_path = EVIDENCE_DIR / "verification_report.txt"
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved report to: {out_path}")
    sys.exit(0 if ok else 1)
