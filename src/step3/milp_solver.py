"""Exact linearized Robust MILP solver using HiGHS (via scipy.optimize.milp)."""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from src.step3.config import Step3Config, slot_to_macro_period
from src.step3.preprocess_demand import CorridorGeometry, DayDemandBundle


@dataclass
class DaySolution:
    status: int
    message: str
    mip_gap: float
    solve_ms: float
    obj_val: float
    deps: np.ndarray            # (T, 2) departures per 30-min slot
    headways: np.ndarray        # (T, 2) minutes
    cars: np.ndarray            # (T, 2) consist length (6, 8, or 10)
    u_opt: np.ndarray           # (T, 2) modeled overload carryover
    total_carkm: float
    total_trips: float
    max_sim_trains: float
    max_sim_cars: float
    dir_imbalance_trips: float
    max_headway_step: int
    macro_consist_violations: int


def solve_day_milp(
    D_obj: np.ndarray,
    L_cap: np.ndarray,
    active_slots: np.ndarray,
    carkm_budget: float,
    one_way_km: Tuple[float, float],
    half_cycle_min: float,
    cfg: Step3Config,
    beta: float | None = None,
    lam_carkm: float | None = None,
    eps: float = 0.0,
) -> DaySolution:
    """Solve single-day Yellow Line timetable MILP to global optimality (HiGHS, gap=0%)."""
    beta_val = cfg.beta_overload_penalty if beta is None else float(beta)
    lam_val = cfg.lam_carkm_tiebreak if lam_carkm is None else float(lam_carkm)
    H = np.asarray(cfg.headway_candidates_min, dtype=np.float64)
    C = np.asarray(cfg.consist_candidates_cars, dtype=np.float64)
    C_eff = cfg.car_effective_capacity
    delta = cfg.slot_minutes

    T = len(active_slots)
    N_K, N_M = len(H), len(C)
    period_ids = [slot_to_macro_period(int(s)) for s in active_slots]
    unique_periods = sorted(set(period_ids))
    p_to_idx = {p: i for i, p in enumerate(unique_periods)}
    N_P = len(unique_periods)

    n_x = T * 2 * N_K * N_M
    n_y = N_P * 2 * N_M
    n_u = T * 2
    n_var = n_x + n_y + n_u

    def ix(t: int, d: int, k: int, m: int) -> int:
        return (((t * 2 + d) * N_K + k) * N_M + m)

    def iy(pi: int, d: int, m: int) -> int:
        return n_x + ((pi * 2 + d) * N_M + m)

    def iu(t: int, d: int) -> int:
        return n_x + n_y + (t * 2 + d)

    # Objective vector
    obj = np.zeros(n_var, dtype=np.float64)
    deps_k = delta / H
    for t in range(T):
        for d in range(2):
            km_d = one_way_km[d]
            for k in range(N_K):
                wait_coeff = D_obj[t, d] * (H[k] * 0.5)
                for m in range(N_M):
                    carkm_km = deps_k[k] * C[m] * km_d
                    obj[ix(t, d, k, m)] = wait_coeff + lam_val * carkm_km
            obj[iu(t, d)] = beta_val

    integrality = np.zeros(n_var, dtype=np.int8)
    integrality[: n_x + n_y] = 1
    lb = np.zeros(n_var, dtype=np.float64)
    ub = np.full(n_var, np.inf, dtype=np.float64)
    ub[: n_x + n_y] = 1.0

    r_idx: List[int] = []
    c_idx: List[int] = []
    vals: List[float] = []
    lbs: List[float] = []
    ubs: List[float] = []
    row_i = 0

    def add_row(entries: List[Tuple[int, float]], lo: float, hi: float) -> None:
        nonlocal row_i
        for j, v in entries:
            r_idx.append(row_i)
            c_idx.append(j)
            vals.append(v)
        lbs.append(lo)
        ubs.append(hi)
        row_i += 1

    # (1a) Exactly one consist length per (macro_period, direction)
    for pi in range(N_P):
        for d in range(2):
            add_row([(iy(pi, d, m), 1.0) for m in range(N_M)], 1.0, 1.0)

    # (1b) Link slot config x to macro-period consist y (also guarantees sum_{k,m} x_{t,d,k,m} == 1)
    for t in range(T):
        pi = p_to_idx[period_ids[t]]
        for d in range(2):
            for m in range(N_M):
                ent = [(ix(t, d, k, m), 1.0) for k in range(N_K)]
                ent.append((iy(pi, d, m), -1.0))
                add_row(ent, 0.0, 0.0)

    # (2) Capacity balance with overload queue carryover (reset across overnight gap)
    for t in range(T):
        is_reset = (t == 0) or (int(active_slots[t]) - int(active_slots[t - 1]) > 1)
        for d in range(2):
            ent = [(iu(t, d), 1.0)]
            if not is_reset:
                ent.append((iu(t - 1, d), -1.0))
            for k in range(N_K):
                for m in range(N_M):
                    cap_km = deps_k[k] * C[m] * C_eff
                    ent.append((ix(t, d, k, m), cap_km))
            add_row(ent, float(L_cap[t, d]), np.inf)

    # (3) Daily car-km budget <= (1 + eps) * GTFS baseline car-km
    budget_rhs = float(carkm_budget) * (1.0 + float(eps))
    ent_ck = [
        (ix(t, d, k, m), deps_k[k] * C[m] * one_way_km[d])
        for t in range(T)
        for d in range(2)
        for k in range(N_K)
        for m in range(N_M)
    ]
    add_row(ent_ck, 0.0, budget_rhs)

    # (4) Fleet ceilings: simultaneous active trains & cars
    for t in range(T):
        ent_tr: List[Tuple[int, float]] = []
        ent_car: List[Tuple[int, float]] = []
        for d in range(2):
            for k in range(N_K):
                tr_k = half_cycle_min / H[k]
                for m in range(N_M):
                    ent_tr.append((ix(t, d, k, m), tr_k))
                    ent_car.append((ix(t, d, k, m), tr_k * C[m]))
        add_row(ent_tr, 0.0, cfg.max_simultaneous_trains)
        add_row(ent_car, 0.0, cfg.max_simultaneous_cars)

    # (5) Smooth headway transition between adjacent active slots
    step_lim = float(cfg.max_headway_step_change)
    for t in range(T - 1):
        if int(active_slots[t + 1]) - int(active_slots[t]) == 1:
            for d in range(2):
                ent_sm = [
                    (ix(t + 1, d, k, m), float(k))
                    for k in range(N_K)
                    for m in range(N_M)
                ] + [
                    (ix(t, d, k, m), -float(k))
                    for k in range(N_K)
                    for m in range(N_M)
                ]
                add_row(ent_sm, -step_lim, step_lim)

    # (6) Daily directional trip balance (terminal turnaround consistency)
    ent_bal = [
        (ix(t, 0, k, m), deps_k[k])
        for t in range(T)
        for k in range(N_K)
        for m in range(N_M)
    ] + [
        (ix(t, 1, k, m), -deps_k[k])
        for t in range(T)
        for k in range(N_K)
        for m in range(N_M)
    ]
    add_row(ent_bal, -cfg.max_daily_dir_imbalance_trips, cfg.max_daily_dir_imbalance_trips)

    A = csc_matrix((vals, (r_idx, c_idx)), shape=(row_i, n_var))
    t0 = time.perf_counter()
    res = milp(
        c=obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, lbs, ubs),
        options={
            "mip_rel_gap": cfg.mip_rel_gap,
            "time_limit": cfg.solver_time_limit_sec,
            "presolve": True,
        },
    )
    solve_ms = (time.perf_counter() - t0) * 1000.0

    if not res.success or res.x is None:
        raise RuntimeError(f"MILP failed (status={res.status}): {res.message}")

    x_sol = np.round(res.x[:n_x]).reshape(T, 2, N_K, N_M)
    u_opt = np.maximum(0.0, res.x[n_x + n_y :]).reshape(T, 2)

    deps = np.zeros((T, 2), dtype=np.float64)
    headways = np.zeros((T, 2), dtype=np.float64)
    cars = np.zeros((T, 2), dtype=np.float64)
    k_idx_mat = np.zeros((T, 2), dtype=np.int32)
    for t in range(T):
        for d in range(2):
            km_pair = np.argwhere(x_sol[t, d] > 0.5)
            if len(km_pair) != 1:
                raise RuntimeError(f"Invalid binary solution at slot={t}, dir={d}: {km_pair}")
            k, m = int(km_pair[0, 0]), int(km_pair[0, 1])
            k_idx_mat[t, d] = k
            headways[t, d] = H[k]
            deps[t, d] = delta / H[k]
            cars[t, d] = C[m]

    km_vec = np.array(one_way_km, dtype=np.float64)[None, :]
    total_carkm = float((deps * cars * km_vec).sum())
    total_trips = float(deps.sum())
    sim_trains = ((half_cycle_min / headways)).sum(axis=1)
    sim_cars = ((half_cycle_min / headways) * cars).sum(axis=1)
    dir_imb = float(abs(deps[:, 0].sum() - deps[:, 1].sum()))

    max_step = 0
    for t in range(T - 1):
        if int(active_slots[t + 1]) - int(active_slots[t]) == 1:
            for d in range(2):
                max_step = max(max_step, abs(int(k_idx_mat[t + 1, d]) - int(k_idx_mat[t, d])))

    # Verify macro-period consist uniformity
    macro_viol = 0
    for p in unique_periods:
        idxs = [t for t, pid in enumerate(period_ids) if pid == p]
        for d in range(2):
            if len(set(cars[idxs, d].tolist())) > 1:
                macro_viol += 1

    mip_gap = float(getattr(res, "mip_gap", 0.0) or 0.0)
    return DaySolution(
        status=int(res.status),
        message=str(res.message),
        mip_gap=mip_gap,
        solve_ms=solve_ms,
        obj_val=float(res.fun),
        deps=deps,
        headways=headways,
        cars=cars,
        u_opt=u_opt,
        total_carkm=total_carkm,
        total_trips=total_trips,
        max_sim_trains=float(sim_trains.max()),
        max_sim_cars=float(sim_cars.max()),
        dir_imbalance_trips=dir_imb,
        max_headway_step=max_step,
        macro_consist_violations=macro_viol,
    )


def evaluate_schedule_on_demand(
    deps: np.ndarray,
    headways: np.ndarray,
    cars: np.ndarray,
    active_slots: np.ndarray,
    D_eval: np.ndarray,
    L_eval: np.ndarray,
    one_way_km: Tuple[float, float],
    cfg: Step3Config,
) -> Dict[str, float]:
    """Evaluate any schedule fairly on demand (typically Ground Truth D_true, L_true)."""
    C_eff = cfg.car_effective_capacity
    T = len(active_slots)
    wait_pax_min = 0.0
    overload_pax_sum = 0.0
    max_slot_overload = 0.0
    overload_slots = 0
    u_prev = np.zeros(2, dtype=np.float64)

    for ti, s in enumerate(active_slots):
        if ti == 0 or (int(s) - int(active_slots[ti - 1]) > 1):
            u_prev[:] = 0.0
        for d in range(2):
            h = float(headways[ti, d])
            cap = float(deps[ti, d]) * float(cars[ti, d]) * C_eff
            wait_pax_min += float(D_eval[ti, d]) * (h * 0.5)
            u = max(0.0, float(L_eval[ti, d]) + float(u_prev[d]) - cap)
            overload_pax_sum += u
            if u > 1e-6:
                overload_slots += 1
            if u > max_slot_overload:
                max_slot_overload = u
            u_prev[d] = u

    total_boardings = float(D_eval.sum())
    km_vec = np.array(one_way_km, dtype=np.float64)[None, :]
    total_carkm = float((deps * cars * km_vec).sum())
    total_trips = float(deps.sum())
    n_slots_dir = float(T * 2)
    return {
        "total_boardings": total_boardings,
        "total_wait_pax_min": wait_pax_min,
        "mean_wait_min": wait_pax_min / total_boardings if total_boardings > 0 else 0.0,
        "total_overload_pax": overload_pax_sum,
        "max_slot_overload": max_slot_overload,
        "overload_slots": int(overload_slots),
        "total_carkm": total_carkm,
        "total_trips": total_trips,
        "pct_6car": 100.0 * float((cars == 6).sum()) / n_slots_dir,
        "pct_8car": 100.0 * float((cars == 8).sum()) / n_slots_dir,
        "pct_10car": 100.0 * float((cars == 10).sum()) / n_slots_dir,
    }


def _solve_day_all_scenarios_worker(args: tuple) -> Tuple[str, Dict[str, dict]]:
    """Top-level picklable worker solving Det, Rob, and Oracle MILP for 1 day."""
    day, one_way_km, half_cycle_min, cfg = args
    results: Dict[str, dict] = {}

    # 1. GTFS Baseline (no optimization)
    g_metrics = evaluate_schedule_on_demand(
        day.gtfs_deps, day.gtfs_headways, day.gtfs_cars,
        day.active_slots, day.D_true, day.L_true, one_way_km, cfg,
    )
    sim_trains_g = (half_cycle_min / day.gtfs_headways).sum(axis=1)
    sim_cars_g = ((half_cycle_min / day.gtfs_headways) * day.gtfs_cars).sum(axis=1)
    results["GTFS_Baseline"] = {
        "status": 0,
        "mip_gap": 0.0,
        "solve_ms": 0.0,
        "obj_val": 0.0,
        "deps": day.gtfs_deps,
        "headways": day.gtfs_headways,
        "cars": day.gtfs_cars,
        "u_opt": np.zeros_like(day.D_true),
        "max_sim_trains": float(sim_trains_g.max()),
        "max_sim_cars": float(sim_cars_g.max()),
        "dir_imbalance_trips": float(abs(day.gtfs_deps[:, 0].sum() - day.gtfs_deps[:, 1].sum())),
        "max_headway_step": 0,
        "macro_consist_violations": 0,
        **g_metrics,
    }

    # 2-4. Deterministic, Robust, Oracle MILP
    specs = [
        ("Deterministic_MILP", day.D_p50, day.L_p50),
        ("Robust_MILP", day.D_p50, day.L_p90),
        ("Oracle_MILP", day.D_true, day.L_true),
    ]
    for name, D_obj, L_cap in specs:
        sol = solve_day_milp(
            D_obj=D_obj,
            L_cap=L_cap,
            active_slots=day.active_slots,
            carkm_budget=day.gtfs_carkm,
            one_way_km=one_way_km,
            half_cycle_min=half_cycle_min,
            cfg=cfg,
        )
        ev = evaluate_schedule_on_demand(
            sol.deps, sol.headways, sol.cars,
            day.active_slots, day.D_true, day.L_true, one_way_km, cfg,
        )
        results[name] = {
            "status": sol.status,
            "mip_gap": sol.mip_gap,
            "solve_ms": sol.solve_ms,
            "obj_val": sol.obj_val,
            "deps": sol.deps,
            "headways": sol.headways,
            "cars": sol.cars,
            "u_opt": sol.u_opt,
            "max_sim_trains": sol.max_sim_trains,
            "max_sim_cars": sol.max_sim_cars,
            "dir_imbalance_trips": sol.dir_imbalance_trips,
            "max_headway_step": sol.max_headway_step,
            "macro_consist_violations": sol.macro_consist_violations,
            **ev,
        }
    return day.date, results


def run_all_scenarios(
    days: List[DayDemandBundle],
    geom: CorridorGeometry,
    cfg: Step3Config,
) -> Dict[str, Dict[str, dict]]:
    """Run all 4 scenarios across all Test days using parallel HiGHS workers."""
    one_way_km = (geom.one_way_km_by_dir["Yellow-S"], geom.one_way_km_by_dir["Yellow-N"])
    tasks = [(d, one_way_km, geom.half_cycle_min, cfg) for d in days]
    all_out: Dict[str, Dict[str, dict]] = {}
    if cfg.max_workers > 1 and len(days) > 10:
        with ProcessPoolExecutor(max_workers=cfg.max_workers) as pool:
            for dt_str, res_dict in pool.map(_solve_day_all_scenarios_worker, tasks, chunksize=8):
                all_out[dt_str] = res_dict
    else:
        for t in tasks:
            dt_str, res_dict = _solve_day_all_scenarios_worker(t)
            all_out[dt_str] = res_dict
    return all_out
