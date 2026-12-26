"""Preprocess Step 2 hourly forecasts & GTFS metadata into Step 3 30-min optimization inputs."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.step3.config import Step3Config


@dataclass
class SegmentSpec:
    seq: int
    u: str
    v: str
    edge_id: str
    run_time_min: float
    dwell_at_v_min: float
    distance_km: float
    is_transbay: bool


@dataclass
class CorridorGeometry:
    stations_by_dir: Dict[str, List[str]]          # Yellow-S: PITT->SFIA, Yellow-N: SFIA->PITT
    segments_by_dir: Dict[str, List[SegmentSpec]]   # 24 segments in order of travel
    one_way_time_min_by_dir: Dict[str, float]
    one_way_km_by_dir: Dict[str, float]
    half_cycle_min: float                           # max one-way time + turnaround
    yellow_shares: Dict[Tuple[str, str], float]     # (service_type, edge_id) -> share in (0, 1]


@dataclass
class DayDemandBundle:
    date: str
    service_type: str
    day_of_week: int
    is_weekend: int
    is_holiday: int
    is_provisional_2026: int
    daily_rain_mm: float
    is_rainy_day: int
    active_slots: np.ndarray          # (T,) int slot indices in 0..47
    # Arrays shaped (T, 2) where col 0 = Yellow-S, col 1 = Yellow-N
    D_p50: np.ndarray
    L_p50: np.ndarray
    L_p90: np.ndarray
    D_true: np.ndarray
    L_true: np.ndarray
    D_lgbm_p50: np.ndarray
    L_lgbm_p90: np.ndarray
    # GTFS Baseline per 30-min active slot
    gtfs_deps: np.ndarray             # (T, 2) departures per 30-min slot
    gtfs_headways: np.ndarray         # (T, 2) min
    gtfs_cars: np.ndarray             # (T, 2) cars (8.0)
    gtfs_carkm: float
    gtfs_trips: float
    # Exact hourly mass conservation diagnostics
    max_disagg_mass_err: float


def compute_gtfs_yellow_shares(cfg: Step3Config, yellow_edge_ids: set[str]) -> Dict[Tuple[str, str], float]:
    """Compute exact multi-line Yellow trip share per (service_type, edge_id) from raw GTFS."""
    gtfs = cfg.gtfs_dir
    cal = pd.read_csv(gtfs / "calendar.txt")
    routes = pd.read_csv(gtfs / "routes.txt")
    trips = pd.read_csv(gtfs / "trips.txt")
    st = pd.read_csv(gtfs / "stop_times.txt", usecols=["trip_id", "stop_id", "stop_sequence"])
    stops = pd.read_csv(gtfs / "stops.txt", usecols=["stop_id", "parent_station"])

    stops["stop_id"] = stops["stop_id"].astype(str)
    stops["parent_station"] = stops["parent_station"].fillna(stops["stop_id"]).astype(str)
    stop_to_parent = stops.set_index("stop_id")["parent_station"].to_dict()

    st["stop_id"] = st["stop_id"].astype(str)
    st["parent"] = st["stop_id"].map(stop_to_parent)

    trips["route_id"] = trips["route_id"].astype(str)
    routes["route_id"] = routes["route_id"].astype(str)
    trips = trips.merge(routes[["route_id", "route_short_name"]], on="route_id", how="left")

    def _svc_type(row: pd.Series) -> str:
        if row["monday"] == 1:
            return "Weekday"
        if row["saturday"] == 1:
            return "Saturday"
        if row["sunday"] == 1:
            return "Sunday"
        return "Other"

    cal["service_type"] = cal.apply(_svc_type, axis=1)
    trips = trips.merge(cal[["service_id", "service_type"]], on="service_id", how="left")

    st = st.sort_values(["trip_id", "stop_sequence"])
    st["next_parent"] = st.groupby("trip_id")["parent"].shift(-1)
    edges_st = st.dropna(subset=["next_parent"]).copy()
    edges_st["edge_id"] = edges_st["parent"] + "->" + edges_st["next_parent"]
    edges_st = edges_st[edges_st["edge_id"].isin(yellow_edge_ids)].copy()
    edges_st = edges_st.merge(trips[["trip_id", "route_short_name", "service_type"]], on="trip_id", how="left")

    tot_e = edges_st.groupby(["service_type", "edge_id"]).size().rename("tot_trips")
    yel_e = (
        edges_st[edges_st["route_short_name"].isin(["Yellow-S", "Yellow-N"])]
        .groupby(["service_type", "edge_id"])
        .size()
        .rename("yel_trips")
    )
    sh = pd.concat([tot_e, yel_e], axis=1).fillna(0.0).reset_index()
    sh["share"] = np.where(sh["tot_trips"] > 0, sh["yel_trips"] / sh["tot_trips"], 1.0)
    sh["share"] = np.clip(sh["share"], 0.0, 1.0)

    out: Dict[Tuple[str, str], float] = {}
    for row in sh.itertuples(index=False):
        out[(str(row.service_type), str(row.edge_id))] = float(row.share)
    return out


def load_corridor_geometry(cfg: Step3Config) -> CorridorGeometry:
    """Load exact station ordering, segment travel times, dwells, distances, and Yellow shares."""
    bl = json.loads((cfg.meta_dir / "yellow_line_baseline.json").read_text(encoding="utf-8"))
    em = pd.read_csv(cfg.meta_dir / "edge_metadata_heavy_rail.csv")
    em_idx = em.set_index("edge_id")

    stations_s: List[str] = list(bl["canonical_stations_southbound"])
    stations_n: List[str] = list(reversed(stations_s))

    segs_s: List[SegmentSpec] = []
    for s in bl["segments_southbound"]:
        segs_s.append(
            SegmentSpec(
                seq=int(s["seq"]),
                u=str(s["u"]),
                v=str(s["v"]),
                edge_id=str(s["edge_id"]),
                run_time_min=float(s["run_time_sec"]) / 60.0,
                dwell_at_v_min=float(s["dwell_at_v_sec"]) / 60.0,
                distance_km=float(s["distance_km"]),
                is_transbay=bool(s["is_transbay"]),
            )
        )

    # Northbound SFIA -> PITT in travel order
    segs_n: List[SegmentSpec] = []
    for idx, s in enumerate(reversed(bl["segments_southbound"])):
        eid = f"{s['v']}->{s['u']}"
        row = em_idx.loc[eid]
        run_sec = float(row["travel_time_sec"])
        hop_sec = float(row["total_hop_sec"])
        # Last arrival terminus (PITT) has zero dwell for propagation
        dwell_sec = 0.0 if idx == len(bl["segments_southbound"]) - 1 else max(0.0, hop_sec - run_sec)
        segs_n.append(
            SegmentSpec(
                seq=idx,
                u=str(s["v"]),
                v=str(s["u"]),
                edge_id=eid,
                run_time_min=run_sec / 60.0,
                dwell_at_v_min=dwell_sec / 60.0,
                distance_km=float(row["distance_km"]),
                is_transbay=bool(row["is_transbay"]),
            )
        )

    time_s = sum(seg.run_time_min + seg.dwell_at_v_min for seg in segs_s)
    time_n = sum(seg.run_time_min + seg.dwell_at_v_min for seg in segs_n)
    km_s = sum(seg.distance_km for seg in segs_s)
    km_n = sum(seg.distance_km for seg in segs_n)

    yellow_edge_ids = {seg.edge_id for seg in segs_s} | {seg.edge_id for seg in segs_n}
    shares = compute_gtfs_yellow_shares(cfg, yellow_edge_ids)

    return CorridorGeometry(
        stations_by_dir={"Yellow-S": stations_s, "Yellow-N": stations_n},
        segments_by_dir={"Yellow-S": segs_s, "Yellow-N": segs_n},
        one_way_time_min_by_dir={"Yellow-S": time_s, "Yellow-N": time_n},
        one_way_km_by_dir={"Yellow-S": km_s, "Yellow-N": km_n},
        half_cycle_min=max(time_s, time_n) + cfg.turnaround_min_per_terminal,
        yellow_shares=shares,
    )


def disaggregate_24_to_48(arr24: np.ndarray) -> np.ndarray:
    """Mass-preserving slope-weighted split from (24, E) hourly loads to (48, E) 30-min loads."""
    arr24 = np.asarray(arr24, dtype=np.float64)
    out = np.zeros((48, arr24.shape[1]), dtype=np.float64)
    for h in range(24):
        f = arr24[h]
        fp = arr24[h - 1] if h > 0 else np.zeros_like(f)
        fn = arr24[h + 1] if h < 23 else np.zeros_like(f)
        s0 = (3.0 * f + fp) * 0.25
        s1 = (3.0 * f + fn) * 0.25
        denom = s0 + s1
        w0 = np.where(denom > 0.0, s0 / np.where(denom > 0.0, denom, 1.0), 0.5)
        out[2 * h] = f * w0
        out[2 * h + 1] = f * (1.0 - w0)
    return out


def _edge_matrix_to_D_and_L(mat48: np.ndarray, active_slots: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute boarding proxy D (sum of positive increments along travel order) and bottleneck Lmax."""
    act = mat48[active_slots]  # (T, 24)
    L_max = act.max(axis=1)
    prev = np.hstack([np.zeros((act.shape[0], 1), dtype=np.float64), act[:, :-1]])
    D_board = np.maximum(0.0, act - prev).sum(axis=1)
    return D_board, L_max


def _build_gtfs_baseline_arrays(
    gtfs_sched: pd.DataFrame,
    service_type: str,
    active_slots: np.ndarray,
    geom: CorridorGeometry,
    cfg: Step3Config,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    T = len(active_slots)
    deps = np.zeros((T, 2), dtype=np.float64)
    hw = np.zeros((T, 2), dtype=np.float64)
    cars = np.full((T, 2), float(cfg.default_gtfs_cars), dtype=np.float64)
    gs = gtfs_sched[gtfs_sched["service_type"] == service_type]

    for d_idx, d_name in enumerate(["Yellow-S", "Yellow-N"]):
        hmap = gs[gs["direction"] == d_name].set_index("hour")["departures_per_hour"].to_dict()
        for ti, s in enumerate(active_slots):
            dep_hr = float(hmap.get(int(s) // 2, 0.0))
            if dep_hr <= 0.0:
                dep_hr = 2.0
            deps[ti, d_idx] = dep_hr / 2.0  # per 30-min slot
            hw[ti, d_idx] = cfg.slot_minutes / deps[ti, d_idx]

    km_vec = np.array([geom.one_way_km_by_dir["Yellow-S"], geom.one_way_km_by_dir["Yellow-N"]], dtype=np.float64)
    total_carkm = float((deps * cars * km_vec[None, :]).sum())
    total_trips = float(deps.sum())
    return deps, hw, cars, total_carkm, total_trips


def prepare_all_test_days(
    cfg: Step3Config,
    geom: CorridorGeometry | None = None,
) -> Tuple[CorridorGeometry, List[DayDemandBundle], Dict[str, dict]]:
    """Load Step 2 forecast Parquet + exogenous weather and construct 518 DayDemandBundles."""
    geom = geom or load_corridor_geometry(cfg)
    df = pd.read_parquet(cfg.forecast_parquet)
    gtfs_sched = pd.read_csv(cfg.meta_dir / "yellow_line_gtfs_schedule.csv")

    # Daily rainfall from Step 1 exogenous table (for Wed vs Fri/Rainy comparison charts)
    exo = pd.read_parquet(
        cfg.processed_parquet_dir / "exogenous_hourly.parquet",
        columns=["date", "rain_mm_mean", "precip_mm_mean", "is_rainy"],
    )
    exo["date"] = exo["date"].astype(str)
    daily_weather = (
        exo.groupby("date", as_index=False)
        .agg(
            daily_rain_mm=("rain_mm_mean", "sum"),
            daily_precip_mm=("precip_mm_mean", "sum"),
            rainy_hours=("is_rainy", "sum"),
        )
    )
    rain_map = daily_weather.set_index("date")["daily_rain_mm"].to_dict()
    rainy_hrs_map = daily_weather.set_index("date")["rainy_hours"].to_dict()

    df["date"] = df["date"].astype(str)
    df["service_type"] = np.where(
        df["day_of_week"] == 5,
        "Saturday",
        np.where(df["day_of_week"] == 6, "Sunday", "Weekday"),
    )
    df["y_share"] = [
        geom.yellow_shares.get((s, e), 1.0)
        for s, e in zip(df["service_type"].to_numpy(), df["edge_id"].to_numpy())
    ]

    val_cols = ["y_p50", "y_p90_cal", "y_true", "lgbm_p50", "lgbm_p90"]
    for col in val_cols:
        df[col + "_ys"] = df[col].astype(np.float64) * df["y_share"].astype(np.float64)

    # Precompute GTFS baseline arrays per service_type
    gtfs_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = {}
    gtfs_summary: Dict[str, dict] = {}
    for svc, slots_tuple in cfg.active_slots_by_service.items():
        slots_arr = np.array(slots_tuple, dtype=np.int32)
        g_tuple = _build_gtfs_baseline_arrays(gtfs_sched, svc, slots_arr, geom, cfg)
        gtfs_cache[svc] = g_tuple
        gtfs_summary[svc] = {
            "active_slots": int(len(slots_arr)),
            "gtfs_carkm": round(g_tuple[3], 2),
            "gtfs_trips": round(g_tuple[4], 2),
            "default_cars": int(cfg.default_gtfs_cars),
        }

    # Build day bundles cleanly in chronological order
    days: List[DayDemandBundle] = []
    # Pre-order geographic seqs -> travel-order seqs
    seqs_s = list(range(24))          # PITT (0) -> SFIA (23)
    seqs_n = list(range(23, -1, -1))  # SFIA (23) -> PITT (0)

    for dt_str, grp in df.groupby("date", sort=True):
        r0 = grp.iloc[0]
        svc = str(r0["service_type"])
        active_slots = np.array(cfg.active_slots_by_service[svc], dtype=np.int32)
        T = len(active_slots)

        D_p50 = np.zeros((T, 2), dtype=np.float64)
        L_p50 = np.zeros((T, 2), dtype=np.float64)
        L_p90 = np.zeros((T, 2), dtype=np.float64)
        D_true = np.zeros((T, 2), dtype=np.float64)
        L_true = np.zeros((T, 2), dtype=np.float64)
        D_lgbm_p50 = np.zeros((T, 2), dtype=np.float64)
        L_lgbm_p90 = np.zeros((T, 2), dtype=np.float64)
        max_mass_err = 0.0

        for d_idx, d_name, seq_order in [(0, "Yellow-S", seqs_s), (1, "Yellow-N", seqs_n)]:
            sd = grp[grp["direction"] == d_name]
            for col_ys, target_D, target_L in [
                ("y_p50_ys", D_p50, L_p50),
                ("y_p90_cal_ys", None, L_p90),
                ("y_true_ys", D_true, L_true),
                ("lgbm_p50_ys", D_lgbm_p50, None),
                ("lgbm_p90_ys", None, L_lgbm_p90),
            ]:
                mat24 = (
                    sd.pivot(index="hour", columns="seq", values=col_ys)[seq_order]
                    .sort_index()
                    .to_numpy(dtype=np.float64)
                )
                mat48 = disaggregate_24_to_48(mat24)
                # Exact mass conservation check: sum of pair of 30-min slots == hourly value
                err = float(np.max(np.abs((mat48[0::2] + mat48[1::2]) - mat24)))
                if err > max_mass_err:
                    max_mass_err = err
                d_vec, l_vec = _edge_matrix_to_D_and_L(mat48, active_slots)
                if target_D is not None:
                    target_D[:, d_idx] = d_vec
                if target_L is not None:
                    target_L[:, d_idx] = l_vec

        g_deps, g_hw, g_cars, g_carkm, g_trips = gtfs_cache[svc]
        rain_mm = float(rain_map.get(dt_str, 0.0))
        is_rainy_day = int(rainy_hrs_map.get(dt_str, 0) >= 3 or rain_mm >= 5.0)

        days.append(
            DayDemandBundle(
                date=str(dt_str),
                service_type=svc,
                day_of_week=int(r0["day_of_week"]),
                is_weekend=int(r0["is_weekend"]),
                is_holiday=int(r0["is_holiday"]),
                is_provisional_2026=int(r0["is_provisional_2026"]),
                daily_rain_mm=round(rain_mm, 2),
                is_rainy_day=is_rainy_day,
                active_slots=active_slots,
                D_p50=D_p50,
                L_p50=L_p50,
                L_p90=L_p90,
                D_true=D_true,
                L_true=L_true,
                D_lgbm_p50=D_lgbm_p50,
                L_lgbm_p90=L_lgbm_p90,
                gtfs_deps=g_deps.copy(),
                gtfs_headways=g_hw.copy(),
                gtfs_cars=g_cars.copy(),
                gtfs_carkm=g_carkm,
                gtfs_trips=g_trips,
                max_disagg_mass_err=max_mass_err,
            )
        )

    return geom, days, gtfs_summary
