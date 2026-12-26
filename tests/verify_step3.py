"""Automated verification suite for Step 3 Robust MILP & Yellow Line timetables."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.step3.config import Step3Config


def verify_step3() -> int:
    cfg = Step3Config()
    lines = []
    passed = 0
    failed = 0

    def check(name: str, ok: bool, detail: str) -> None:
        nonlocal passed, failed
        tag = "PASS" if ok else "FAIL"
        lines.append(f"[{tag}] {name}: {detail}")
        if ok:
            passed += 1
        else:
            failed += 1

    # 1. Check digest & mass conservation
    digest_path = cfg.evidence_dir / "step3_metrics_digest.json"
    digest = json.loads(digest_path.read_text(encoding="utf-8"))
    check("mass_conservation_24_to_48", digest["max_disagg_mass_err"] < 1e-6, f"max_err={digest['max_disagg_mass_err']:.3e}")

    # 2. Check daily optimization summary (518 days x 4 scenarios)
    sum_df = pd.read_csv(cfg.timetables_dir / "daily_optimization_summary.csv")
    check("daily_summary_rows", len(sum_df) == 518 * 4, f"rows={len(sum_df)} (expected 2072)")

    milp_df = sum_df[sum_df["scenario"] != "GTFS_Baseline"]
    all_opt = bool((milp_df["status"] == 0).all())
    zero_gap = bool((milp_df["mip_gap"].abs() <= 1e-6).all())
    check("all_1554_milps_optimal", all_opt and len(milp_df) == 1554, f"n={len(milp_df)}, non_opt={(milp_df['status']!=0).sum()}")
    check("zero_optimality_gap", zero_gap, f"max_gap={milp_df['mip_gap'].abs().max():.3e}")

    # Hard constraints verification across all MILP rows
    ck_viol = int((milp_df["total_carkm"] > milp_df["gtfs_carkm_budget"] * (1.0 + 1e-6)).sum())
    tr_viol = int((milp_df["max_sim_trains"] > cfg.max_simultaneous_trains + 1e-6).sum())
    car_viol = int((milp_df["max_sim_cars"] > cfg.max_simultaneous_cars + 1e-6).sum())
    imb_viol = int((milp_df["dir_imbalance_trips"] > cfg.max_daily_dir_imbalance_trips + 1e-6).sum())
    hw_viol = int((milp_df["max_headway_step"] > cfg.max_headway_step_change).sum())
    macro_viol = int((milp_df["macro_consist_violations"] > 0).sum())
    check("carkm_budget_constraint", ck_viol == 0, f"violations={ck_viol}, max_ratio={(milp_df['total_carkm']/milp_df['gtfs_carkm_budget']).max():.6f}")
    check("fleet_trains_ceiling", tr_viol == 0, f"violations={tr_viol}, max_trains={milp_df['max_sim_trains'].max():.3f}/{cfg.max_simultaneous_trains}")
    check("fleet_cars_ceiling", car_viol == 0, f"violations={car_viol}, max_cars={milp_df['max_sim_cars'].max():.3f}/{cfg.max_simultaneous_cars}")
    check("directional_balance_constraint", imb_viol == 0, f"violations={imb_viol}, max_imb={milp_df['dir_imbalance_trips'].max():.3f}")
    check("smooth_headway_step_constraint", hw_viol == 0, f"violations={hw_viol}, max_step={int(milp_df['max_headway_step'].max())}")
    check("macro_period_consist_uniformity", macro_viol == 0, f"violations={macro_viol}")

    # 3. Check continuous 25-station timetable Parquet for Step 4
    tt_path = cfg.timetables_dir / "yellow_line_timetables_all_test.parquet"
    tt = pd.read_parquet(tt_path)
    req_cols = {"date", "scenario", "direction", "trip_id", "num_cars", "capacity", "station_id", "arrival_min", "departure_min"}
    check("timetable_schema", req_cols.issubset(set(tt.columns)), f"cols={list(tt.columns)}")
    check("timetable_no_nans", int(tt.isna().sum().sum()) == 0, f"nans={int(tt.isna().sum().sum())}")
    check("timetable_coverage_518x4x2",
          tt["date"].nunique() == 518 and tt["scenario"].nunique() == 4 and tt["direction"].nunique() == 2,
          f"dates={tt['date'].nunique()}, scens={tt['scenario'].nunique()}, dirs={tt['direction'].nunique()}")

    # Every trip has exactly 25 stations
    stops_per_trip = tt.groupby("trip_id", observed=True)["station_seq"].count()
    check("exactly_25_stations_per_trip", bool((stops_per_trip == 25).all()), f"unique_trips={len(stops_per_trip):,}, min={stops_per_trip.min()}, max={stops_per_trip.max()}")

    # Monotonic arrival/departure along every trip
    tt_s = tt.sort_values(["trip_id", "station_seq"])
    same_trip = tt_s["trip_id"].to_numpy()[1:] == tt_s["trip_id"].to_numpy()[:-1]
    arr_diff = tt_s["arrival_min"].to_numpy()[1:] - tt_s["departure_min"].to_numpy()[:-1]
    non_mono_seg = int((arr_diff[same_trip] <= 0.0).sum())
    neg_dwell = int((tt_s["departure_min"].to_numpy() < tt_s["arrival_min"].to_numpy() - 1e-4).sum())
    check("monotonic_station_times", non_mono_seg == 0 and neg_dwell == 0, f"non_mono_seg={non_mono_seg}, neg_dwell={neg_dwell}")

    # Consecutive headway check at origin terminal for all MILP schedules (>= 7.5 min, no boundary bunching)
    orig = tt[tt["station_seq"] == 0].copy()
    orig_milp = orig[orig["scenario"] != "GTFS_Baseline"].sort_values(["date", "scenario", "direction", "departure_min"])
    grp_cols = ["date", "scenario", "direction"]
    orig_milp["prev_dep"] = orig_milp.groupby(grp_cols, observed=True)["departure_min"].shift(1)
    orig_milp["hw_actual"] = orig_milp["departure_min"] - orig_milp["prev_dep"]
    hw_valid = orig_milp["hw_actual"].dropna()
    min_hw = float(hw_valid.min())
    min_hw_req = float(min(cfg.headway_candidates_min))
    bunch_viol = int((hw_valid < min_hw_req - 1e-3).sum())
    check("no_boundary_train_bunching", bunch_viol == 0, f"min_actual_hw={min_hw:.2f} min (req>={min_hw_req:.1f}), violations={bunch_viol}")

    # 4. Check evidence files exist
    figs = sorted(p.name for p in cfg.figures_dir.glob("*.png"))
    check("four_300dpi_charts", len(figs) == 4, f"figs={figs}")

    header = f"STEP 3 VERIFICATION REPORT — PASSED: {passed}/{passed + failed}\n" + "=" * 68
    report = header + "\n" + "\n".join(lines) + f"\nOVERALL RESULT: {'ALL CHECKS PASSED' if failed == 0 else 'SOME CHECKS FAILED'}\n"
    (cfg.evidence_dir / "verification_report.txt").write_text(report, encoding="utf-8")
    print(report)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(verify_step3())
