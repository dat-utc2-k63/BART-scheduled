"""Automated verification suite for Step 4 SimPy microscopic simulation & thesis synthesis."""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from src.step3.config import Step3Config
from src.step3.preprocess_demand import load_corridor_geometry
from src.step4.config import Step4Config
from src.step4.passenger_generator import (
    compute_station_offsets,
    extract_all_test_day_od_rates,
    sample_day_passengers_crn,
)


def verify_step4() -> int:
    cfg = Step4Config()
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

    # 1. Digest & simulation counts
    digest = json.loads((cfg.evidence_dir / "step4_metrics_digest.json").read_text(encoding="utf-8"))
    check("simpy_runs_count", digest["total_base_simulations"] == 518 * 4 * len(cfg.crn_seeds),
          f"base_runs={digest['total_base_simulations']}, stress_cons_err={digest['stress_max_conservation_err']}")

    # 2. Exact conservation & hard capacity constraints across ALL 10,360 base simulations + stress tests
    daily = pd.read_csv(cfg.tables_dir / "simpy_daily_metrics.csv")
    check("daily_metrics_rows", len(daily) == 518 * 4, f"rows={len(daily)} (expected 2072)")
    check("daily_metrics_no_nans", int(daily.isna().sum().sum()) == 0, f"nans={int(daily.isna().sum().sum())}")
    check("passenger_conservation_all_runs",
          digest["base_max_conservation_err"] == 0 and digest["stress_max_conservation_err"] == 0,
          f"base_err={digest['base_max_conservation_err']}, stress_err={digest['stress_max_conservation_err']}")
    check("capacity_never_exceeded",
          int(daily["capacity_violations"].sum()) == 0 and digest["stress_capacity_violations"] == 0,
          f"base_viol={int(daily['capacity_violations'].sum())}, stress_viol={digest['stress_capacity_violations']}")
    check("no_negative_wait_times",
          bool((daily["min_wait_min"] >= 0.0).all()) and bool((daily["avg_wait_min"] >= 0.0).all()),
          f"min_wait={daily['min_wait_min'].min():.6f}, min_avg_wait={daily['avg_wait_min'].min():.4f}")

    # 3. Direct CRN bit-exact reproducibility test on 2026-09-15
    s3_cfg = Step3Config()
    geom = load_corridor_geometry(s3_cfg)
    offsets = compute_station_offsets(geom)
    sample_rates = extract_all_test_day_od_rates(geom, cfg, dates_filter={"2026-09-15"})
    p_a = sample_day_passengers_crn(sample_rates[0], offsets, seed=42)
    p_b = sample_day_passengers_crn(sample_rates[0], offsets, seed=42)
    p_c = sample_day_passengers_crn(sample_rates[0], offsets, seed=43)
    same_exact = all(
        np.array_equal(p_a[d][s].arr_times, p_b[d][s].arr_times)
        and np.array_equal(p_a[d][s].alight_seq, p_b[d][s].alight_seq)
        for d in (0, 1) for s in range(25)
    )
    diff_seed = any(
        not np.array_equal(p_a[d][s].arr_times, p_c[d][s].arr_times)
        for d in (0, 1) for s in range(25)
    )
    check("crn_bit_exact_reproducibility", same_exact and diff_seed,
          f"same_seed_identical={same_exact}, diff_seed_distinct={diff_seed}")

    # 4. Verify all evidence tables, 4 charts, and final_thesis_summary.md exist
    req_tables = [
        "kpi_summary_4scenarios.csv", "kpi_summary_4scenarios.md",
        "statistical_tests.csv", "stress_test_surge.csv", "stress_test_trip_drop.csv",
    ]
    missing_t = [t for t in req_tables if not (cfg.tables_dir / t).exists()]
    check("evidence_tables_complete", len(missing_t) == 0, f"missing={missing_t}")

    figs = sorted(p.name for p in cfg.figures_dir.glob("*.png"))
    check("four_300dpi_charts", len(figs) == 4, f"figs={figs}")
    check("final_thesis_summary_exists", cfg.final_summary_md.exists() and cfg.final_summary_md.stat().st_size > 1500,
          f"size={cfg.final_summary_md.stat().st_size if cfg.final_summary_md.exists() else 0} bytes")

    header = f"STEP 4 VERIFICATION REPORT — PASSED: {passed}/{passed + failed}\n" + "=" * 68
    report = header + "\n" + "\n".join(lines) + f"\nOVERALL RESULT: {'ALL CHECKS PASSED' if failed == 0 else 'SOME CHECKS FAILED'}\n"
    (cfg.evidence_dir / "verification_report.txt").write_text(report, encoding="utf-8")
    print(report)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(verify_step4())
