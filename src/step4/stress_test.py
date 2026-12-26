"""Monte Carlo stress testing: Demand Surge (0%..+25%), Random Delays (12% BART OTP), Dynamic Dwell & Trip Drop."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.step4.config import Step4Config
from src.step4.passenger_generator import DayODRates, sample_day_passengers_crn
from src.step4.sim_engine import TripSpec, simulate_day_simpy


def _stress_day_worker(args: tuple) -> Tuple[List[dict], List[dict]]:
    day_rates, trips_by_scen, offsets_by_dir, cfg = args
    surge_rows: List[dict] = []
    drop_rows: List[dict] = []
    date_int = int(day_rates.date.replace("-", ""))

    # 1. Demand Surge sweep: Surge_Only vs Surge_Plus_Delay
    for surge in cfg.stress_surge_levels:
        scale = 1.0 + float(surge)
        for seed in cfg.stress_seeds:
            pax = sample_day_passengers_crn(day_rates, offsets_by_dir, seed=seed, demand_scale=scale)
            for mode, delay_prob in (("Surge_Only", 0.0), ("Surge_Plus_Delay", cfg.stress_delay_prob)):
                for scen in cfg.stress_scenarios:
                    delay_rng = np.random.default_rng(seed * 7919 + date_int + int(round(surge * 100)))
                    res = simulate_day_simpy(
                        passengers=pax,
                        trips_by_dir=trips_by_scen[scen],
                        cfg=cfg,
                        stress_delay_prob=delay_prob,
                        stress_delay_range=cfg.stress_delay_range_min,
                        dynamic_dwell=True,
                        delay_rng=delay_rng,
                        drop_peak_trip=False,
                        record_heatmap=False,
                    )
                    surge_rows.append(
                        {
                            "date": day_rates.date,
                            "mode": mode,
                            "surge_pct": int(round(surge * 100)),
                            "seed": int(seed),
                            "scenario": scen,
                            "avg_wait_min": res.avg_wait_min,
                            "p95_wait_min": res.p95_wait_min,
                            "left_behind_rate_pct": res.left_behind_rate_pct,
                            "left_behind_pax": res.left_behind_pax,
                            "max_load_factor_pct": res.max_load_factor_pct,
                            "full_trains_count": res.full_trains_count,
                            "mean_delay_min": res.mean_delay_min,
                            "capacity_violations": res.capacity_violations,
                            "conservation_diff": res.total_generated - (res.total_alighted + res.end_of_day_unboarded),
                        }
                    )

    # 2. Single AM Peak Trip Cancellation Shock (Yellow-S 07:30-08:00 origin departure)
    for seed in cfg.stress_seeds:
        pax = sample_day_passengers_crn(day_rates, offsets_by_dir, seed=seed, demand_scale=1.0)
        for drop_flag in (False, True):
            for scen in cfg.stress_scenarios:
                res = simulate_day_simpy(
                    passengers=pax,
                    trips_by_dir=trips_by_scen[scen],
                    cfg=cfg,
                    stress_delay_prob=0.0,
                    dynamic_dwell=True,
                    drop_peak_trip=drop_flag,
                    record_heatmap=False,
                )
                drop_rows.append(
                    {
                        "date": day_rates.date,
                        "trip_dropped": int(drop_flag),
                        "seed": int(seed),
                        "scenario": scen,
                        "avg_wait_min": res.avg_wait_min,
                        "p95_wait_min": res.p95_wait_min,
                        "left_behind_rate_pct": res.left_behind_rate_pct,
                        "left_behind_pax": res.left_behind_pax,
                        "max_load_factor_pct": res.max_load_factor_pct,
                        "full_trains_count": res.full_trains_count,
                        "capacity_violations": res.capacity_violations,
                    }
                )
    return surge_rows, drop_rows


def run_stress_tests(
    peak_days: List[DayODRates],
    trips_by_date: Dict[str, Dict[str, Dict[int, List[TripSpec]]]],
    offsets_by_dir: Dict[int, np.ndarray],
    cfg: Step4Config,
) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    """Run Monte Carlo stress tests on top peak weekdays and return aggregated DataFrames + conservation errors."""
    tasks = [
        (d, trips_by_date[d.date], offsets_by_dir, cfg)
        for d in peak_days
    ]
    all_surge: List[dict] = []
    all_drop: List[dict] = []
    if cfg.max_workers > 1 and len(tasks) > 2:
        with ProcessPoolExecutor(max_workers=cfg.max_workers) as pool:
            for s_rows, d_rows in pool.map(_stress_day_worker, tasks):
                all_surge.extend(s_rows)
                all_drop.extend(d_rows)
    else:
        for t in tasks:
            s_rows, d_rows = _stress_day_worker(t)
            all_surge.extend(s_rows)
            all_drop.extend(d_rows)

    surge_raw = pd.DataFrame(all_surge)
    drop_raw = pd.DataFrame(all_drop)
    max_cons_err = int(surge_raw["conservation_diff"].abs().max()) if len(surge_raw) else 0

    surge_agg = (
        surge_raw.groupby(["mode", "surge_pct", "scenario"], as_index=False)
        .agg(
            n_runs=("seed", "count"),
            avg_wait_min=("avg_wait_min", "mean"),
            avg_wait_std=("avg_wait_min", "std"),
            p95_wait_min=("p95_wait_min", "mean"),
            p95_wait_std=("p95_wait_min", "std"),
            left_behind_rate_pct=("left_behind_rate_pct", "mean"),
            left_behind_rate_std=("left_behind_rate_pct", "std"),
            left_behind_pax_mean=("left_behind_pax", "mean"),
            max_load_factor_pct=("max_load_factor_pct", "mean"),
            full_trains_mean=("full_trains_count", "mean"),
            mean_delay_min=("mean_delay_min", "mean"),
            capacity_violations=("capacity_violations", "sum"),
        )
    )
    for col in ("avg_wait_min", "avg_wait_std", "p95_wait_min", "p95_wait_std",
                "left_behind_rate_pct", "left_behind_rate_std", "left_behind_pax_mean",
                "max_load_factor_pct", "full_trains_mean", "mean_delay_min"):
        surge_agg[col] = surge_agg[col].round(4)

    drop_agg = (
        drop_raw.groupby(["trip_dropped", "scenario"], as_index=False)
        .agg(
            n_runs=("seed", "count"),
            avg_wait_min=("avg_wait_min", "mean"),
            p95_wait_min=("p95_wait_min", "mean"),
            left_behind_rate_pct=("left_behind_rate_pct", "mean"),
            left_behind_pax_mean=("left_behind_pax", "mean"),
            max_load_factor_pct=("max_load_factor_pct", "mean"),
            full_trains_mean=("full_trains_count", "mean"),
            capacity_violations=("capacity_violations", "sum"),
        )
    )
    for col in ("avg_wait_min", "p95_wait_min", "left_behind_rate_pct", "left_behind_pax_mean", "max_load_factor_pct", "full_trains_mean"):
        drop_agg[col] = drop_agg[col].round(4)

    return surge_agg, drop_agg, max_cons_err
