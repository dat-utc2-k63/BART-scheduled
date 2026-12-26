"""Convert optimal 30-min (headway, consist) plans into collision-free continuous 25-station timetables."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.step3.config import Step3Config
from src.step3.preprocess_demand import CorridorGeometry, DayDemandBundle


def _contiguous_blocks(active_slots: np.ndarray) -> List[Tuple[int, int]]:
    """Return inclusive index ranges [start_idx, end_idx] inside active_slots."""
    if len(active_slots) == 0:
        return []
    blocks: List[Tuple[int, int]] = []
    start = 0
    for i in range(1, len(active_slots)):
        if int(active_slots[i]) - int(active_slots[i - 1]) > 1:
            blocks.append((start, i - 1))
            start = i
    blocks.append((start, len(active_slots) - 1))
    return blocks


def generate_direction_departures(
    active_slots: np.ndarray,
    headways: np.ndarray,
    cars: np.ndarray,
    slot_minutes: float = 30.0,
    min_headway_min: float = 7.5,
) -> List[Tuple[float, int]]:
    """Generate continuous (departure_min, num_cars) tuples across contiguous operating blocks.

    Boundary transitions use smooth average headway 0.5*(h_cur + h_next), clamped >= min_headway_min,
    preventing two trains from bunching across 30-minute slot boundaries.
    """
    departures: List[Tuple[float, int]] = []
    blocks = _contiguous_blocks(active_slots)

    for b_start, b_end in blocks:
        block_slots = active_slots[b_start : b_end + 1]
        block_start_min = float(block_slots[0]) * slot_minutes
        block_end_min = float(block_slots[-1] + 1) * slot_minutes
        slot_to_idx = {int(s): (b_start + offset) for offset, s in enumerate(block_slots)}

        # Start slightly inside the block so first train departs cleanly at e.g. 00:02 or 05:02
        t_cur = block_start_min + 2.0
        while t_cur < block_end_min - 1e-6:
            s_cur = int(t_cur // slot_minutes)
            idx_cur = slot_to_idx.get(s_cur)
            if idx_cur is None:
                break
            h_cur = float(headways[idx_cur])
            c_cur = int(round(float(cars[idx_cur])))
            departures.append((t_cur, c_cur))

            # Tentative next departure using current slot's headway
            t_next = t_cur + h_cur
            if t_next >= block_end_min - 1e-6:
                break
            s_next = int(t_next // slot_minutes)
            if s_next != s_cur and s_next in slot_to_idx:
                idx_next = slot_to_idx[s_next]
                h_next = float(headways[idx_next])
                step_h = max(min_headway_min, 0.5 * (h_cur + h_next))
                t_next = t_cur + step_h
            t_cur = t_next

    return departures


def build_all_timetables(
    days: List[DayDemandBundle],
    all_results: Dict[str, Dict[str, dict]],
    geom: CorridorGeometry,
    cfg: Step3Config,
    scenarios: Tuple[str, ...] = ("GTFS_Baseline", "Deterministic_MILP", "Robust_MILP", "Oracle_MILP"),
) -> pd.DataFrame:
    """Propagate every scheduled departure across all 25 stations for all days & scenarios."""
    # Precompute cumulative offsets (arr_offset_min, dep_offset_min) per station index 0..24
    offsets: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {}
    for d_name in ("Yellow-S", "Yellow-N"):
        segs = geom.segments_by_dir[d_name]
        stns = geom.stations_by_dir[d_name]
        n_st = len(stns)
        arr_off = np.zeros(n_st, dtype=np.float32)
        dep_off = np.zeros(n_st, dtype=np.float32)
        cum = 0.0
        for seg in segs:
            cum += seg.run_time_min
            j = seg.seq + 1
            arr_off[j] = cum
            cum += seg.dwell_at_v_min
            dep_off[j] = cum
        offsets[d_name] = (arr_off, dep_off, stns)

    c_eff = float(cfg.car_effective_capacity)
    c_nom = float(cfg.car_nominal_capacity)
    # Build columnar lists for ultra-fast DataFrame construction
    col_date: List[np.ndarray] = []
    col_scen: List[np.ndarray] = []
    col_dir: List[np.ndarray] = []
    col_trip: List[np.ndarray] = []
    col_cars: List[np.ndarray] = []
    col_cap: List[np.ndarray] = []
    col_nomcap: List[np.ndarray] = []
    col_stn: List[np.ndarray] = []
    col_seq: List[np.ndarray] = []
    col_arr: List[np.ndarray] = []
    col_dep: List[np.ndarray] = []

    seq_base = np.arange(25, dtype=np.int16)

    for day in days:
        dt_str = day.date
        dt_short = dt_str.replace("-", "")
        day_res = all_results[dt_str]
        for scen in scenarios:
            sol = day_res[scen]
            scen_code = {"GTFS_Baseline": "GTFS", "Deterministic_MILP": "DET", "Robust_MILP": "ROB", "Oracle_MILP": "ORA"}[scen]
            hw_mat = sol["headways"]
            car_mat = sol["cars"]
            for d_idx, d_name in enumerate(("Yellow-S", "Yellow-N")):
                deps_list = generate_direction_departures(
                    day.active_slots,
                    hw_mat[:, d_idx],
                    car_mat[:, d_idx],
                    slot_minutes=cfg.slot_minutes,
                    min_headway_min=float(min(cfg.headway_candidates_min)),
                )
                n_tr = len(deps_list)
                if n_tr == 0:
                    continue
                arr_off, dep_off, stns = offsets[d_name]
                t_deps = np.array([x[0] for x in deps_list], dtype=np.float32)
                n_cars_arr = np.array([x[1] for x in deps_list], dtype=np.int16)

                n_rows = n_tr * 25
                arr_mat = (t_deps[:, None] + arr_off[None, :]).ravel()
                dep_mat = (t_deps[:, None] + dep_off[None, :]).ravel()
                cars_rep = np.repeat(n_cars_arr, 25)
                cap_rep = (cars_rep.astype(np.float32) * c_eff).astype(np.int16)
                nom_rep = (cars_rep.astype(np.float32) * c_nom).astype(np.int16)

                dir_code = "S" if d_name == "Yellow-S" else "N"
                trip_ids = [f"{dt_short}_{scen_code}_{dir_code}_{i + 1:03d}" for i in range(n_tr)]

                col_date.append(np.full(n_rows, dt_str, dtype=object))
                col_scen.append(np.full(n_rows, scen, dtype=object))
                col_dir.append(np.full(n_rows, d_name, dtype=object))
                col_trip.append(np.repeat(np.array(trip_ids, dtype=object), 25))
                col_cars.append(cars_rep)
                col_cap.append(cap_rep)
                col_nomcap.append(nom_rep)
                col_stn.append(np.tile(np.array(stns, dtype=object), n_tr))
                col_seq.append(np.tile(seq_base, n_tr))
                col_arr.append(arr_mat)
                col_dep.append(dep_mat)

    out_df = pd.DataFrame(
        {
            "date": pd.Categorical(np.concatenate(col_date)),
            "scenario": pd.Categorical(np.concatenate(col_scen)),
            "direction": pd.Categorical(np.concatenate(col_dir)),
            "trip_id": np.concatenate(col_trip),
            "num_cars": np.concatenate(col_cars).astype(np.int16),
            "capacity": np.concatenate(col_cap).astype(np.int16),
            "nominal_capacity": np.concatenate(col_nomcap).astype(np.int16),
            "station_id": pd.Categorical(np.concatenate(col_stn)),
            "station_seq": np.concatenate(col_seq).astype(np.int16),
            "arrival_min": np.round(np.concatenate(col_arr), 2).astype(np.float32),
            "departure_min": np.round(np.concatenate(col_dep), 2).astype(np.float32),
        }
    )
    return out_df
