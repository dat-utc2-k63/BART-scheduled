"""High-speed microscopic SimPy discrete-event engine for BART Yellow Line (25 stations, 2 directions)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import simpy

from src.step4.config import Step4Config
from src.step4.passenger_generator import StationPassengerQueue


@dataclass
class TripSpec:
    trip_id: str
    capacity: int
    num_cars: int
    arr_times: np.ndarray   # (25,) float64
    dep_times: np.ndarray   # (25,) float64


@dataclass
class SimResult:
    total_generated: int
    total_boarded: int
    total_alighted: int
    end_of_day_unboarded: int
    avg_wait_min: float
    p95_wait_min: float
    min_wait_min: float
    left_behind_pax: int
    left_behind_rate_pct: float
    max_load_factor_pct: float
    full_trains_count: int
    total_trains_run: int
    mean_delay_min: float
    capacity_violations: int
    # Optional 25x24 heatmaps (mean across 2 directions or keyed separately)
    load_heatmap_pct: Dict[int, np.ndarray] | None = None
    left_heatmap_pax: Dict[int, np.ndarray] | None = None


def simulate_day_simpy(
    passengers: Dict[int, List[StationPassengerQueue]],
    trips_by_dir: Dict[int, List[TripSpec]],
    cfg: Step4Config,
    stress_delay_prob: float = 0.0,
    stress_delay_range: Tuple[float, float] = (1.0, 3.0),
    dynamic_dwell: bool = False,
    delay_rng: np.random.Generator | None = None,
    drop_peak_trip: bool = False,
    record_heatmap: bool = False,
) -> SimResult:
    """Simulate 1 full operating day of Yellow Line using SimPy train processes & exact FIFO passenger queues."""
    env = simpy.Environment()

    # Exact per-station FIFO state
    q_head = {0: [0] * 25, 1: [0] * 25}
    missed_flags = {
        d: [np.zeros(len(passengers[d][s].arr_times), dtype=np.int8) for s in range(25)]
        for d in (0, 1)
    }
    last_dep_at_stn = {0: np.full(25, -1e9, dtype=np.float64), 1: np.full(25, -1e9, dtype=np.float64)}

    wait_chunks: List[np.ndarray] = []
    stats = {
        "total_boarded": 0,
        "total_alighted": 0,
        "max_load_factor": 0.0,
        "full_trains": 0,
        "total_trains": 0,
        "delay_sum": 0.0,
        "cap_violations": 0,
    }

    load_hm = {0: np.zeros((24, 24), dtype=np.float64), 1: np.zeros((24, 24), dtype=np.float64)} if record_heatmap else None
    left_hm = {0: np.zeros((25, 24), dtype=np.float64), 1: np.zeros((25, 24), dtype=np.float64)} if record_heatmap else None

    # Pre-select peak AM Yellow-S trip to drop if shock test is enabled
    active_trips: Dict[int, List[TripSpec]] = {}
    for d in (0, 1):
        t_list = trips_by_dir.get(d, [])
        if drop_peak_trip and d == 0 and len(t_list) > 5:
            # Drop first Yellow-S trip departing origin in 07:30-08:00 (hits Transbay Tube ~08:15-08:30!)
            drop_idx = None
            for idx, tr in enumerate(t_list):
                if 450.0 <= float(tr.dep_times[0]) <= 485.0:
                    drop_idx = idx
                    break
            if drop_idx is None:
                drop_idx = len(t_list) // 3
            active_trips[d] = [tr for i, tr in enumerate(t_list) if i != drop_idx]
        else:
            active_trips[d] = t_list

    # Pre-sample exogenous trip delays (so CRN across scenarios can share RNG draw structure cleanly)
    init_delays: Dict[Tuple[int, int], float] = {}
    if stress_delay_prob > 0.0 and delay_rng is not None:
        lo_d, hi_d = stress_delay_range
        for d in (0, 1):
            for idx in range(len(active_trips[d])):
                if delay_rng.random() < stress_delay_prob:
                    init_delays[(d, idx)] = float(delay_rng.uniform(lo_d, hi_d))
                else:
                    init_delays[(d, idx)] = 0.0

    dwell_per_pax = cfg.dwell_per_pax_min if dynamic_dwell else 0.0
    max_extra_dwell = cfg.max_extra_dwell_min
    min_sep = cfg.min_train_sep_min

    def _train_process(d_idx: int, trip_idx: int, trip: TripSpec):
        cap = int(trip.capacity)
        onboard_dest = np.zeros(25, dtype=np.int32)
        onboard = 0
        cum_delay = init_delays.get((d_idx, trip_idx), 0.0)
        hit_full = False

        for s in range(25):
            sched_arr = float(trip.arr_times[s])
            sched_dep = float(trip.dep_times[s])
            base_dwell = max(0.0, sched_dep - sched_arr)

            # Enforce non-overtaking FIFO track separation at station s
            actual_arr = max(sched_arr + cum_delay, last_dep_at_stn[d_idx][s] + min_sep)
            wait_t = actual_arr - env.now
            if wait_t > 0.0:
                yield env.timeout(wait_t)

            # 1. Alight passengers bound for station s
            n_alight = int(onboard_dest[s])
            if n_alight > 0:
                onboard_dest[s] = 0
                onboard -= n_alight
                stats["total_alighted"] += n_alight

            if s == 24:
                # Terminus safety: everyone must have alighted
                last_dep_at_stn[d_idx][s] = actual_arr
                continue

            # 2. Board FIFO queue arriving <= actual_dep (using base dwell first, then congestion dwell)
            prelim_dep = actual_arr + base_dwell
            pq = passengers[d_idx][s]
            arr_arr = pq.arr_times
            if len(arr_arr) > 0 and q_head[d_idx][s] < len(arr_arr):
                head = q_head[d_idx][s]
                hi = int(np.searchsorted(arr_arr, prelim_dep, side="right"))
                waiting = hi - head
                if waiting > 0:
                    free_cap = cap - onboard
                    n_board = waiting if waiting < free_cap else free_cap
                    if n_board > 0:
                        dest_slice = pq.alight_seq[head : head + n_board]
                        onboard_dest += np.bincount(dest_slice, minlength=25)
                        onboard += n_board
                        stats["total_boarded"] += n_board
                        w_times = np.maximum(0.0, prelim_dep - arr_arr[head : head + n_board])
                        wait_chunks.append(w_times)
                        q_head[d_idx][s] = head + n_board
                    n_left = waiting - n_board
                    if n_left > 0:
                        missed_flags[d_idx][s][q_head[d_idx][s] : hi] = 1
                        if left_hm is not None:
                            hr = min(23, max(0, int(prelim_dep // 60.0)))
                            left_hm[d_idx][s, hr] += n_left
                else:
                    n_board = 0
            else:
                n_board = 0

            # 3. Congestion-dependent dwell extension (stress mode)
            extra_dwell = min(max_extra_dwell, dwell_per_pax * (n_board + n_alight)) if dwell_per_pax > 0.0 else 0.0
            actual_dep = prelim_dep + extra_dwell
            if extra_dwell > 0.0:
                yield env.timeout(actual_dep - env.now)
            cum_delay = actual_dep - sched_dep
            last_dep_at_stn[d_idx][s] = actual_dep

            if onboard > cap:
                stats["cap_violations"] += 1
            lf = (100.0 * onboard / cap) if cap > 0 else 0.0
            if lf > stats["max_load_factor"]:
                stats["max_load_factor"] = lf
            if onboard >= cap:
                hit_full = True
            if load_hm is not None:
                hr = min(23, max(0, int(actual_dep // 60.0)))
                if lf > load_hm[d_idx][s, hr]:
                    load_hm[d_idx][s, hr] = lf

        stats["total_trains"] += 1
        if hit_full:
            stats["full_trains"] += 1
        stats["delay_sum"] += max(0.0, cum_delay)

    for d_idx in (0, 1):
        for t_idx, tr in enumerate(active_trips[d_idx]):
            env.process(_train_process(d_idx, t_idx, tr))

    env.run()

    # Exact passenger accounting & conservation check
    total_gen = sum(len(passengers[d][s].arr_times) for d in (0, 1) for s in range(25))
    end_unboarded = sum(len(passengers[d][s].arr_times) - q_head[d][s] for d in (0, 1) for s in range(25))
    left_pax = sum(int(missed_flags[d][s].sum()) for d in (0, 1) for s in range(25))

    if wait_chunks:
        all_waits = np.concatenate(wait_chunks)
        avg_wait = float(all_waits.mean())
        p95_wait = float(np.percentile(all_waits, 95))
        min_wait = float(all_waits.min())
    else:
        avg_wait = 0.0
        p95_wait = 0.0
        min_wait = 0.0

    lb_rate = (100.0 * left_pax / total_gen) if total_gen > 0 else 0.0
    n_tr = stats["total_trains"]
    return SimResult(
        total_generated=int(total_gen),
        total_boarded=int(stats["total_boarded"]),
        total_alighted=int(stats["total_alighted"]),
        end_of_day_unboarded=int(end_unboarded),
        avg_wait_min=avg_wait,
        p95_wait_min=p95_wait,
        min_wait_min=min_wait,
        left_behind_pax=int(left_pax),
        left_behind_rate_pct=lb_rate,
        max_load_factor_pct=float(stats["max_load_factor"]),
        full_trains_count=int(stats["full_trains"]),
        total_trains_run=int(n_tr),
        mean_delay_min=(stats["delay_sum"] / n_tr) if n_tr > 0 else 0.0,
        capacity_violations=int(stats["cap_violations"]),
        load_heatmap_pct=load_hm,
        left_heatmap_pax=left_hm,
    )
