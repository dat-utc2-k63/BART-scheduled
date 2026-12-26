"""Line-consistent Yellow O-D projection & NHPP passenger generator with Common Random Numbers (CRN)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from src.step3.preprocess_demand import CorridorGeometry
from src.step4.config import Step4Config


@dataclass
class DayODRates:
    date: str
    service_type: str
    day_of_week: int
    is_weekend: int
    is_holiday: int
    # Sparse lists per direction (0=Yellow-S, 1=Yellow-N) for ultra-fast NHPP sampling:
    # arrays of equal length K: slot_idx (0..47), board_seq (0..23), alight_seq (1..24), rate (float64)
    sparse_rates: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    expected_total_pax: float


@dataclass
class StationPassengerQueue:
    arr_times: np.ndarray    # float64 sorted ascending
    alight_seq: np.ndarray   # int16 target station index (> board_seq)


def build_yellow_od_projection_map(
    geom: CorridorGeometry,
    cfg: Step4Config,
) -> Dict[Tuple[str, str], Tuple[int, int, int, Dict[str, float]]]:
    """Map every 50x50 O-D pair to its Yellow Line sub-trip (dir_idx, board_seq, alight_seq, p_yellow_by_svc)."""
    sm = pd.read_csv(cfg.meta_dir / "station_metadata.csv")
    stn_lines = {
        str(r.station_code): set(str(r.lines_served).split("|"))
        for r in sm.itertuples(index=False)
    }
    ebart = {"ANTC", "PCTR"}

    def _eff_lines(stn: str) -> set[str]:
        if stn in ebart:
            return {"Yellow"}
        if stn == "OAKL":
            return {"Blue", "Green", "Orange"}
        return stn_lines.get(stn, set())

    ef = pd.read_csv(cfg.meta_dir / "edge_metadata_full.csv")
    G = nx.DiGraph()
    for r in ef.itertuples(index=False):
        G.add_edge(str(r.u), str(r.v), weight=float(r.total_hop_sec))

    pos_s = {s: i for i, s in enumerate(geom.stations_by_dir["Yellow-S"])}
    pos_n = {s: i for i, s in enumerate(geom.stations_by_dir["Yellow-N"])}
    y_edges_s = {seg.edge_id for seg in geom.segments_by_dir["Yellow-S"]}
    y_edges_n = {seg.edge_id for seg in geom.segments_by_dir["Yellow-N"]}

    proj_map: Dict[Tuple[str, str], Tuple[int, int, int, Dict[str, float]]] = {}
    all_stns = sorted(G.nodes())
    for o in all_stns:
        paths = nx.single_source_dijkstra_path(G, o, weight="weight")
        lo = _eff_lines(o)
        for d, path in paths.items():
            if o == d:
                continue
            ld = _eff_lines(d)
            s_hits = [(path[k], path[k + 1]) for k in range(len(path) - 1) if f"{path[k]}->{path[k + 1]}" in y_edges_s]
            n_hits = [(path[k], path[k + 1]) for k in range(len(path) - 1) if f"{path[k]}->{path[k + 1]}" in y_edges_n]
            if s_hits:
                d_idx, i_b, j_a = 0, pos_s[s_hits[0][0]], pos_s[s_hits[-1][1]]
            elif n_hits:
                d_idx, i_b, j_a = 1, pos_n[n_hits[0][0]], pos_n[n_hits[-1][1]]
            else:
                continue
            if j_a <= i_b:
                continue

            direct = lo & ld
            if direct:
                if "Yellow" not in direct:
                    continue
                cand_lines = direct
            else:
                if lo == {"Yellow"} or ld == {"Yellow"}:
                    cand_lines = {"Yellow"}
                elif "Yellow" in (lo | ld):
                    cand_lines = (lo if "Yellow" in lo else ld) & {"Yellow", "Red", "Blue", "Green"}
                    if "Yellow" not in cand_lines:
                        continue
                else:
                    continue

            p_by_svc = {
                svc: lf["Yellow"] / sum(lf[c] for c in cand_lines)
                for svc, lf in cfg.line_freq_by_service.items()
            }
            proj_map[(o, d)] = (d_idx, i_b, j_a, p_by_svc)

    return proj_map


def _map_slot_to_active_window(slot_idx: int, service_type: str) -> Tuple[int, float, float]:
    """Map any 30-min slot 0..47 to an active service slot and [start_min, end_min] inside the slot.

    Last slot of each operating block ends 10 min before block close so riders don't spawn after the final train.
    """
    if service_type == "Weekday":
        first_am = 10   # 05:00
    elif service_type == "Saturday":
        first_am = 12   # 06:00
    else:
        first_am = 16   # 08:00

    # Residual exit-hour lag right after midnight (01:00-02:59) came from 00:30-01:00 departures
    if slot_idx in (2, 3, 4, 5):
        s_eff = 1
    elif 6 <= slot_idx < first_am:
        s_eff = first_am
    else:
        s_eff = slot_idx

    t_lo = float(s_eff) * 30.0
    t_hi = float(s_eff + 1) * 30.0
    # Trim final slots of each block slightly so last spawned riders precede the final scheduled train (~xx:52-58)
    if s_eff == 1:
        t_lo, t_hi = 30.0, 48.0
    elif s_eff == 47:
        t_lo, t_hi = 1410.0, 1428.0
    elif s_eff in (0, first_am):
        t_lo = float(s_eff) * 30.0 + 2.0
    return s_eff, t_lo, t_hi


def extract_all_test_day_od_rates(
    geom: CorridorGeometry,
    cfg: Step4Config,
    dates_filter: set[str] | None = None,
) -> List[DayODRates]:
    """Project real hourly O-D parquet for Test days (2025-07-01..2026-11-30) into sparse 30-min Yellow rates."""
    proj_map = build_yellow_od_projection_map(geom, cfg)

    # Read test dates metadata from Step 2 forecast parquet
    fc_meta = pd.read_parquet(
        cfg.forecast_parquet,
        columns=["date", "day_of_week", "is_weekend", "is_holiday"],
    ).drop_duplicates(subset=["date"]).sort_values("date")
    fc_meta["date"] = fc_meta["date"].astype(str)
    if dates_filter is not None:
        fc_meta = fc_meta[fc_meta["date"].isin(dates_filter)].copy()
    test_dates = set(fc_meta["date"].tolist())

    od = pd.read_parquet(cfg.processed_parquet_dir / "od_hourly_2023_2026.parquet")
    od["date"] = od["date"].astype(str)
    od = od[od["date"].isin(test_dates)].copy()

    # Vectorized map of (origin, dest) -> (dir_idx, i_b, j_a, p_w, p_sa, p_su)
    pair_rows = [
        (o, d, v[0], v[1], v[2], v[3]["Weekday"], v[3]["Saturday"], v[3]["Sunday"])
        for (o, d), v in proj_map.items()
    ]
    pair_df = pd.DataFrame(
        pair_rows,
        columns=["origin", "dest", "dir_idx", "board_seq", "alight_seq", "p_wd", "p_sa", "p_su"],
    )
    od = od.merge(pair_df, on=["origin", "dest"], how="inner")
    od = od.merge(fc_meta, on="date", how="inner")
    od["service_type"] = np.where(
        od["day_of_week"] == 5, "Saturday", np.where(od["day_of_week"] == 6, "Sunday", "Weekday")
    )
    p_col = np.where(od["service_type"] == "Saturday", od["p_sa"], np.where(od["service_type"] == "Sunday", od["p_su"], od["p_wd"]))
    od["riders_y"] = od["exits"].astype(np.float64) * p_col

    # Aggregate hourly Yellow O-D on (date, dir_idx, board_seq, alight_seq, hour)
    agg = (
        od.groupby(["date", "service_type", "day_of_week", "is_weekend", "is_holiday", "dir_idx", "board_seq", "alight_seq", "hour"], as_index=False)["riders_y"]
        .sum()
    )
    agg = agg[agg["riders_y"] > 1e-6].copy()

    # Build sparse DayODRates objects with mass-preserving 1h -> 30min split
    by_date: Dict[str, dict] = {}
    for r in fc_meta.itertuples(index=False):
        svc = "Saturday" if int(r.day_of_week) == 5 else ("Sunday" if int(r.day_of_week) == 6 else "Weekday")
        by_date[str(r.date)] = {
            "service_type": svc,
            "day_of_week": int(r.day_of_week),
            "is_weekend": int(r.is_weekend),
            "is_holiday": int(r.is_holiday),
            "lists": {0: [[], [], [], []], 1: [[], [], [], []]},
            "total": 0.0,
        }

    # Group by (date, dir_idx, board_seq, alight_seq) to apply slope-weighted 24->48 split
    for (dt_str, d_idx, b_s, a_s), grp in agg.groupby(["date", "dir_idx", "board_seq", "alight_seq"], sort=False):
        rec = by_date[str(dt_str)]
        f24 = np.zeros(24, dtype=np.float64)
        f24[grp["hour"].to_numpy(dtype=np.int32)] = grp["riders_y"].to_numpy(dtype=np.float64)
        rec["total"] += float(f24.sum())
        ls = rec["lists"][int(d_idx)]
        for h in range(24):
            f = f24[h]
            if f <= 1e-9:
                continue
            fp = f24[h - 1] if h > 0 else 0.0
            fn = f24[h + 1] if h < 23 else 0.0
            s0 = (3.0 * f + fp) * 0.25
            s1 = (3.0 * f + fn) * 0.25
            w0 = s0 / (s0 + s1) if (s0 + s1) > 0.0 else 0.5
            r0, r1 = f * w0, f * (1.0 - w0)
            if r0 > 1e-9:
                ls[0].append(2 * h)
                ls[1].append(int(b_s))
                ls[2].append(int(a_s))
                ls[3].append(r0)
            if r1 > 1e-9:
                ls[0].append(2 * h + 1)
                ls[1].append(int(b_s))
                ls[2].append(int(a_s))
                ls[3].append(r1)

    out: List[DayODRates] = []
    for dt_str in sorted(by_date.keys()):
        rec = by_date[dt_str]
        sparse_rates: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for d_idx in (0, 1):
            sl, bs, al, rt = rec["lists"][d_idx]
            sparse_rates[d_idx] = (
                np.array(sl, dtype=np.int16),
                np.array(bs, dtype=np.int16),
                np.array(al, dtype=np.int16),
                np.array(rt, dtype=np.float64),
            )
        out.append(
            DayODRates(
                date=dt_str,
                service_type=rec["service_type"],
                day_of_week=rec["day_of_week"],
                is_weekend=rec["is_weekend"],
                is_holiday=rec["is_holiday"],
                sparse_rates=sparse_rates,
                expected_total_pax=rec["total"],
            )
        )
    return out


def compute_station_offsets(geom: CorridorGeometry) -> Dict[int, np.ndarray]:
    """Cumulative travel+dwell offset (minutes from origin departure) for stations 0..24 per direction."""
    offsets: Dict[int, np.ndarray] = {}
    for d_idx, d_name in ((0, "Yellow-S"), (1, "Yellow-N")):
        off = np.zeros(25, dtype=np.float64)
        cum = 0.0
        for seg in geom.segments_by_dir[d_name]:
            cum += seg.run_time_min
            off[seg.seq + 1] = cum
            cum += seg.dwell_at_v_min
        offsets[d_idx] = off
    return offsets


def sample_day_passengers_crn(
    day_rates: DayODRates,
    offsets_by_dir: Dict[int, np.ndarray],
    seed: int,
    demand_scale: float = 1.0,
) -> Dict[int, List[StationPassengerQueue]]:
    """Sample exact NHPP passenger arrivals per station using Common Random Numbers (CRN).

    Calling this with identical (day_rates, seed, demand_scale) ALWAYS returns bit-exact identical queues
    across all timetable scenarios.
    """
    date_int = int(day_rates.date.replace("-", ""))
    rng = np.random.default_rng(seed * 1000003 + date_int)
    svc = day_rates.service_type

    # Precompute effective [t_lo, t_hi] lookup per slot 0..47
    slot_lo = np.zeros(48, dtype=np.float64)
    slot_hi = np.zeros(48, dtype=np.float64)
    for s in range(48):
        _, lo, hi = _map_slot_to_active_window(s, svc)
        slot_lo[s] = lo
        slot_hi[s] = hi

    out: Dict[int, List[StationPassengerQueue]] = {}
    for d_idx in (0, 1):
        sl_arr, bs_arr, al_arr, rt_arr = day_rates.sparse_rates[d_idx]
        off = offsets_by_dir[d_idx]
        if len(rt_arr) == 0:
            out[d_idx] = [StationPassengerQueue(np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int16)) for _ in range(25)]
            continue

        counts = rng.poisson(np.maximum(0.0, rt_arr * demand_scale))
        nz = counts > 0
        if not np.any(nz):
            out[d_idx] = [StationPassengerQueue(np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int16)) for _ in range(25)]
            continue

        cnt_nz = counts[nz]
        bs_nz = np.repeat(bs_arr[nz], cnt_nz)
        al_nz = np.repeat(al_arr[nz], cnt_nz)
        lo_nz = np.repeat(slot_lo[sl_arr[nz]], cnt_nz)
        hi_nz = np.repeat(slot_hi[sl_arr[nz]], cnt_nz)
        arr_times = lo_nz + rng.random(len(bs_nz)) * (hi_nz - lo_nz) + off[bs_nz]

        # Partition cleanly into 25 sorted station FIFO queues
        queues: List[StationPassengerQueue] = []
        order = np.argsort(bs_nz, kind="stable")
        bs_s = bs_nz[order]
        arr_s = arr_times[order]
        al_s = al_nz[order]
        bounds = np.searchsorted(bs_s, np.arange(26))
        for stn in range(25):
            a, b = int(bounds[stn]), int(bounds[stn + 1])
            if a == b:
                queues.append(StationPassengerQueue(np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int16)))
            else:
                at = arr_s[a:b]
                al = al_s[a:b]
                t_ord = np.argsort(at, kind="mergesort")
                queues.append(StationPassengerQueue(at[t_ord], al[t_ord]))
        out[d_idx] = queues
    return out
