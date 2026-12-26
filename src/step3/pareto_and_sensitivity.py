"""Exact epsilon-constraint Pareto frontier, beta sensitivity, and Step 2 forecast model sensitivity."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.step3.config import Step3Config
from src.step3.milp_solver import evaluate_schedule_on_demand, solve_day_milp
from src.step3.preprocess_demand import CorridorGeometry, DayDemandBundle


def select_representative_weekdays(days: List[DayDemandBundle]) -> List[DayDemandBundle]:
    """Select 15 diverse non-holiday weekdays: 5 peak Tue-Thu, 5 median Tue-Thu, 5 Fri/rainy."""
    wk = [d for d in days if d.is_weekend == 0 and d.is_holiday == 0]
    tue_thu = sorted(
        [d for d in wk if d.day_of_week in (1, 2, 3)],
        key=lambda d: float(d.L_true.max()),
        reverse=True,
    )
    top5 = tue_thu[:5]
    mid_idx = len(tue_thu) // 2
    mid5 = tue_thu[mid_idx - 2 : mid_idx + 3]

    fri_rain = sorted(
        [d for d in wk if d.day_of_week == 4 and d.is_rainy_day == 1],
        key=lambda d: d.daily_rain_mm,
        reverse=True,
    )
    if len(fri_rain) < 5:
        extra = [d for d in wk if d.day_of_week == 4 and d not in fri_rain]
        extra.sort(key=lambda d: float(d.L_true.max()))
        fri_rain = (fri_rain + extra)[:5]
    else:
        fri_rain = fri_rain[:5]

    selected = []
    seen = set()
    for d in top5 + mid5 + fri_rain:
        if d.date not in seen:
            seen.add(d.date)
            selected.append(d)
    return selected


def run_pareto_epsilon_constraint(
    rep_days: List[DayDemandBundle],
    geom: CorridorGeometry,
    cfg: Step3Config,
) -> pd.DataFrame:
    """Sweep car-km budget eps in [-25%, +10%] vs GTFS on representative weekdays."""
    one_way_km = (geom.one_way_km_by_dir["Yellow-S"], geom.one_way_km_by_dir["Yellow-N"])
    rows: List[dict] = []

    for eps in cfg.pareto_eps_grid:
        wait_list, ovl_list, ck_list, tr_list, budget_list = [], [], [], [], []
        mean_wait_list, p90_ovl_list, c6_list, c8_list, c10_list = [], [], [], [], []
        for day in rep_days:
            sol = solve_day_milp(
                D_obj=day.D_p50,
                L_cap=day.L_p90,
                active_slots=day.active_slots,
                carkm_budget=day.gtfs_carkm,
                one_way_km=one_way_km,
                half_cycle_min=geom.half_cycle_min,
                cfg=cfg,
                beta=cfg.beta_overload_penalty,
                lam_carkm=cfg.lam_carkm_pareto,
                eps=eps,
            )
            ev = evaluate_schedule_on_demand(
                sol.deps, sol.headways, sol.cars,
                day.active_slots, day.D_true, day.L_true, one_way_km, cfg,
            )
            wait_list.append(ev["total_wait_pax_min"])
            mean_wait_list.append(ev["mean_wait_min"])
            ovl_list.append(ev["total_overload_pax"])
            p90_ovl_list.append(float(sol.u_opt.sum()))
            ck_list.append(ev["total_carkm"])
            tr_list.append(ev["total_trips"])
            budget_list.append(day.gtfs_carkm * (1.0 + eps))
            c6_list.append(ev["pct_6car"])
            c8_list.append(ev["pct_8car"])
            c10_list.append(ev["pct_10car"])

        rows.append(
            {
                "eps_pct": round(eps * 100.0, 1),
                "n_days": len(rep_days),
                "budget_carkm_mean": round(float(np.mean(budget_list)), 1),
                "used_carkm_mean": round(float(np.mean(ck_list)), 1),
                "trips_mean": round(float(np.mean(tr_list)), 2),
                "wait_pax_min_mean": round(float(np.mean(wait_list)), 1),
                "mean_wait_min": round(float(np.mean(mean_wait_list)), 3),
                "overload_true_mean": round(float(np.mean(ovl_list)), 2),
                "overload_p90_model_mean": round(float(np.mean(p90_ovl_list)), 2),
                "pct_6car": round(float(np.mean(c6_list)), 2),
                "pct_8car": round(float(np.mean(c8_list)), 2),
                "pct_10car": round(float(np.mean(c10_list)), 2),
            }
        )
    return pd.DataFrame(rows)


def run_beta_sensitivity(
    rep_days: List[DayDemandBundle],
    geom: CorridorGeometry,
    cfg: Step3Config,
) -> pd.DataFrame:
    """Test overload penalty beta in {10, 20, 30, 50} at eps = 0%."""
    one_way_km = (geom.one_way_km_by_dir["Yellow-S"], geom.one_way_km_by_dir["Yellow-N"])
    rows: List[dict] = []

    for beta in cfg.beta_sensitivity_grid:
        wait_list, mean_wait_list, ovl_list, ck_list, tr_list = [], [], [], [], []
        c6_list, c8_list, c10_list, ovl_days = [], [], [], 0
        for day in rep_days:
            sol = solve_day_milp(
                D_obj=day.D_p50,
                L_cap=day.L_p90,
                active_slots=day.active_slots,
                carkm_budget=day.gtfs_carkm,
                one_way_km=one_way_km,
                half_cycle_min=geom.half_cycle_min,
                cfg=cfg,
                beta=beta,
                lam_carkm=cfg.lam_carkm_tiebreak,
                eps=0.0,
            )
            ev = evaluate_schedule_on_demand(
                sol.deps, sol.headways, sol.cars,
                day.active_slots, day.D_true, day.L_true, one_way_km, cfg,
            )
            wait_list.append(ev["total_wait_pax_min"])
            mean_wait_list.append(ev["mean_wait_min"])
            ovl_list.append(ev["total_overload_pax"])
            if ev["total_overload_pax"] > 1.0:
                ovl_days += 1
            ck_list.append(ev["total_carkm"])
            tr_list.append(ev["total_trips"])
            c6_list.append(ev["pct_6car"])
            c8_list.append(ev["pct_8car"])
            c10_list.append(ev["pct_10car"])

        rows.append(
            {
                "beta": float(beta),
                "n_days": len(rep_days),
                "used_carkm_mean": round(float(np.mean(ck_list)), 1),
                "trips_mean": round(float(np.mean(tr_list)), 2),
                "wait_pax_min_mean": round(float(np.mean(wait_list)), 1),
                "mean_wait_min": round(float(np.mean(mean_wait_list)), 3),
                "overload_true_mean": round(float(np.mean(ovl_list)), 2),
                "overload_days": int(ovl_days),
                "pct_6car": round(float(np.mean(c6_list)), 2),
                "pct_8car": round(float(np.mean(c8_list)), 2),
                "pct_10car": round(float(np.mean(c10_list)), 2),
            }
        )
    return pd.DataFrame(rows)


def run_forecast_model_sensitivity(
    days: List[DayDemandBundle],
    geom: CorridorGeometry,
    cfg: Step3Config,
) -> pd.DataFrame:
    """Compare downstream MILP decision quality: GWN (Cal) vs LightGBM vs Deterministic vs Oracle on all weekdays."""
    one_way_km = (geom.one_way_km_by_dir["Yellow-S"], geom.one_way_km_by_dir["Yellow-N"])
    # Run on 60 evenly spaced weekdays (fast, representative across full 2025-2026 Test)
    wk = [d for d in days if d.is_weekend == 0]
    step = max(1, len(wk) // 60)
    sample_wk = wk[::step][:60]

    rows: List[dict] = []
    for label, d_attr, l_attr in [
        ("GWN_Robust_P50_P90", "D_p50", "L_p90"),
        ("LightGBM_Robust_P50_P90", "D_lgbm_p50", "L_lgbm_p90"),
        ("GWN_Det_P50_P50", "D_p50", "L_p50"),
        ("Oracle_True", "D_true", "L_true"),
    ]:
        waits, mwaits, ovls, cks, trs, ovl_days = [], [], [], [], [], 0
        for day in sample_wk:
            sol = solve_day_milp(
                D_obj=getattr(day, d_attr),
                L_cap=getattr(day, l_attr),
                active_slots=day.active_slots,
                carkm_budget=day.gtfs_carkm,
                one_way_km=one_way_km,
                half_cycle_min=geom.half_cycle_min,
                cfg=cfg,
            )
            ev = evaluate_schedule_on_demand(
                sol.deps, sol.headways, sol.cars,
                day.active_slots, day.D_true, day.L_true, one_way_km, cfg,
            )
            waits.append(ev["total_wait_pax_min"])
            mwaits.append(ev["mean_wait_min"])
            ovls.append(ev["total_overload_pax"])
            if ev["total_overload_pax"] > 1.0:
                ovl_days += 1
            cks.append(ev["total_carkm"])
            trs.append(ev["total_trips"])
        rows.append(
            {
                "model_policy": label,
                "n_weekdays": len(sample_wk),
                "mean_wait_pax_min": round(float(np.mean(waits)), 1),
                "mean_wait_min": round(float(np.mean(mwaits)), 3),
                "total_overload_pax": round(float(np.sum(ovls)), 1),
                "mean_overload_pax": round(float(np.mean(ovls)), 2),
                "overload_days": int(ovl_days),
                "mean_carkm": round(float(np.mean(cks)), 1),
                "mean_trips": round(float(np.mean(trs)), 2),
            }
        )
    return pd.DataFrame(rows)
