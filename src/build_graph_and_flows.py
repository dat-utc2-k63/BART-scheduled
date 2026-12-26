"""Build BART physical & route-expanded graphs, compare SP vs MNL, compute edge flows, and export tensors."""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse

from src.config import (
    BART_CAR_CRUSH_CAP,
    BART_CAR_SEATS,
    BART_YELLOW_CONSIST_OPTIONS,
    BART_YELLOW_DEFAULT_CARS,
    EBART_EDGES,
    K_SHORTEST,
    MAX_COST_GAP_SEC,
    MNL_THETA_PER_SEC,
    OAK_EDGES,
    PROCESSED_META_DIR,
    PROCESSED_PARQUET_DIR,
    PROCESSED_TENSORS_DIR,
    RAW_GTFS_EXTRACTED,
    SENSITIVITY_PENALTIES,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    TRANSFER_PENALTY_SEC,
    TRANSBAY_EDGES,
    VAL_END,
    VAL_START,
    YELLOW_EBART_EXTENSION,
    YELLOW_HEAVY_RAIL_SEQ_S,
    YELLOW_MLBR_EXTENSION,
    ensure_dirs,
)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _gtfs_time_to_sec(t_str: str) -> int:
    h, m, s = str(t_str).strip().split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def _route_color_label(short_name: str) -> str:
    return str(short_name).split("-")[0].strip()


def _load_gtfs_tables() -> dict:
    stops = pd.read_csv(RAW_GTFS_EXTRACTED / "stops.txt")
    routes = pd.read_csv(RAW_GTFS_EXTRACTED / "routes.txt")
    trips = pd.read_csv(RAW_GTFS_EXTRACTED / "trips.txt")
    stop_times = pd.read_csv(RAW_GTFS_EXTRACTED / "stop_times.txt")
    calendar = pd.read_csv(RAW_GTFS_EXTRACTED / "calendar.txt")
    transfers = pd.read_csv(RAW_GTFS_EXTRACTED / "transfers.txt")
    return {
        "stops": stops,
        "routes": routes,
        "trips": trips,
        "stop_times": stop_times,
        "calendar": calendar,
        "transfers": transfers,
    }


def _service_type_map(calendar: pd.DataFrame) -> Dict[str, str]:
    stype = {}
    for _, r in calendar.iterrows():
        sid = str(r["service_id"])
        if r["monday"] == 1 and r["wednesday"] == 1 and r["friday"] == 1:
            stype[sid] = "Weekday"
        elif r["saturday"] == 1:
            stype[sid] = "Saturday"
        elif r["sunday"] == 1:
            stype[sid] = "Sunday"
        else:
            stype[sid] = "Other"
    return stype


def build_edge_metadata(gtfs: dict, stn_meta: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract directed physical rail segments from GTFS (skipping Bus Bridge & u==v duplicates)."""
    stops = gtfs["stops"]
    routes = gtfs["routes"]
    trips = gtfs["trips"]
    st = gtfs["stop_times"].copy()
    stype_map = _service_type_map(gtfs["calendar"])

    rail_routes = routes[routes["route_type"] == 1].copy()
    rail_routes["line_color"] = rail_routes["route_short_name"].map(_route_color_label)
    rail_routes["route_id_str"] = rail_routes["route_id"].astype(str)

    trips = trips.copy()
    trips["route_id_str"] = trips["route_id"].astype(str)
    trips["service_type"] = trips["service_id"].astype(str).map(stype_map).fillna("Other")
    rail_trips = trips.merge(
        rail_routes[["route_id_str", "route_short_name", "line_color"]],
        on="route_id_str",
        how="inner",
    )

    plat_map = stops[stops["location_type"] == 0][["stop_id", "parent_station"]].copy()
    plat_map["parent_station"] = plat_map["parent_station"].astype(str).str.strip().str.upper()

    st = st.merge(
        rail_trips[["trip_id", "route_id_str", "route_short_name", "line_color", "service_type"]],
        on="trip_id",
        how="inner",
    ).merge(plat_map, on="stop_id", how="left")
    st["station"] = st["parent_station"].fillna(st["stop_id"].astype(str)).str.strip().str.upper()
    st["arr_sec"] = st["arrival_time"].map(_gtfs_time_to_sec)
    st["dep_sec"] = st["departure_time"].map(_gtfs_time_to_sec)
    st = st.sort_values(["trip_id", "stop_sequence"]).reset_index(drop=True)

    # Consecutive pairs within each trip
    st["next_trip"] = st["trip_id"].shift(-1)
    st["next_station"] = st["station"].shift(-1)
    st["next_arr_sec"] = st["arr_sec"].shift(-1)
    st["next_dep_sec"] = st["dep_sec"].shift(-1)

    same_trip = st["trip_id"] == st["next_trip"]
    segs = st.loc[same_trip & (st["station"] != st["next_station"])].copy()
    segs["run_time_sec"] = segs["next_arr_sec"] - segs["dep_sec"]
    segs["travel_time_sec"] = segs["next_dep_sec"] - segs["dep_sec"]
    segs = segs[segs["run_time_sec"] > 0].copy()

    # Keep weekday median for primary travel times (fallback to all days if missing)
    wk_segs = segs[segs["service_type"] == "Weekday"]
    agg_src = wk_segs if len(wk_segs) else segs

    edge_stats = (
        agg_src.groupby(["station", "next_station"], as_index=False)
        .agg(
            travel_time_sec=("run_time_sec", "median"),
            total_hop_sec=("travel_time_sec", "median"),
            weekday_trips=("trip_id", "nunique"),
        )
        .rename(columns={"station": "u", "next_station": "v"})
    )

    lines_by_edge = (
        segs.groupby(["station", "next_station"])["line_color"]
        .agg(lambda s: "|".join(sorted(set(s))))
        .reset_index()
        .rename(columns={"station": "u", "next_station": "v", "line_color": "lines"})
    )
    route_shorts_by_edge = (
        segs.groupby(["station", "next_station"])["route_short_name"]
        .agg(lambda s: "|".join(sorted(set(s))))
        .reset_index()
        .rename(columns={"station": "u", "next_station": "v", "route_short_name": "route_short_names"})
    )
    edges = edge_stats.merge(lines_by_edge, on=["u", "v"], how="left").merge(
        route_shorts_by_edge, on=["u", "v"], how="left"
    )

    coord_map = stn_meta.set_index("station_code")[["lat", "lon", "station_name"]].to_dict("index")
    edges["u_name"] = edges["u"].map(lambda s: coord_map[s]["station_name"])
    edges["v_name"] = edges["v"].map(lambda s: coord_map[s]["station_name"])
    edges["u_lat"] = edges["u"].map(lambda s: coord_map[s]["lat"])
    edges["u_lon"] = edges["u"].map(lambda s: coord_map[s]["lon"])
    edges["v_lat"] = edges["v"].map(lambda s: coord_map[s]["lat"])
    edges["v_lon"] = edges["v"].map(lambda s: coord_map[s]["lon"])
    edges["distance_km"] = edges.apply(
        lambda r: round(_haversine_km(r["u_lat"], r["u_lon"], r["v_lat"], r["v_lon"]), 4),
        axis=1,
    )
    edges["speed_kmh"] = (edges["distance_km"] / (edges["travel_time_sec"] / 3600.0)).round(2)
    edges["num_lines"] = edges["lines"].apply(lambda s: len([x for x in str(s).split("|") if x]))
    edges["edge_id"] = edges["u"] + "->" + edges["v"]

    def _subsys(row):
        pair = (row["u"], row["v"])
        if pair in EBART_EDGES:
            return "ebart"
        if pair in OAK_EDGES:
            return "oak_apm"
        return "heavy_rail"

    edges["subsystem"] = edges.apply(_subsys, axis=1)
    edges["is_transbay"] = edges.apply(lambda r: (r["u"], r["v"]) in TRANSBAY_EDGES, axis=1)
    edges["is_yellow"] = edges["lines"].str.contains("Yellow") & (edges["subsystem"] == "heavy_rail")

    # Determine direction label on Yellow heavy-rail trunk
    yellow_s_pairs = {
        (YELLOW_HEAVY_RAIL_SEQ_S[i], YELLOW_HEAVY_RAIL_SEQ_S[i + 1])
        for i in range(len(YELLOW_HEAVY_RAIL_SEQ_S) - 1)
    } | {("SFIA", "MLBR")}
    yellow_n_pairs = {(v, u) for (u, v) in yellow_s_pairs}
    edges["yellow_dir"] = np.where(
        edges.apply(lambda r: (r["u"], r["v"]) in yellow_s_pairs, axis=1),
        "Yellow-S",
        np.where(
            edges.apply(lambda r: (r["u"], r["v"]) in yellow_n_pairs, axis=1),
            "Yellow-N",
            "",
        ),
    )

    edges = edges.sort_values(["u", "v"]).reset_index(drop=True)
    edges["edge_idx"] = np.arange(len(edges), dtype=int)

    heavy = edges[edges["subsystem"] == "heavy_rail"].copy().reset_index(drop=True)
    heavy["heavy_edge_idx"] = np.arange(len(heavy), dtype=int)

    edges.to_csv(PROCESSED_META_DIR / "edge_metadata_full.csv", index=False, encoding="utf-8")
    heavy.to_csv(PROCESSED_META_DIR / "edge_metadata_heavy_rail.csv", index=False, encoding="utf-8")
    print(
        f"[graph] Physical edges extracted: full={len(edges)} directed edges "
        f"(heavy_rail={len(heavy)}, ebart={(edges['subsystem']=='ebart').sum()}, "
        f"oak_apm={(edges['subsystem']=='oak_apm').sum()})"
    )
    return edges, heavy, st


def _build_route_expanded_graph(edges: pd.DataFrame, transfer_penalty_sec: float) -> nx.DiGraph:
    """Build route-expanded graph with (station, line_dir) nodes and transfer penalties."""
    G = nx.DiGraph()
    stn_lines: Dict[str, List[str]] = defaultdict(list)

    for _, r in edges.iterrows():
        u, v = r["u"], r["v"]
        w = float(r["travel_time_sec"])
        for line in str(r["lines"]).split("|"):
            if not line:
                continue
            nu = ("S", u, line)
            nv = ("S", v, line)
            if line not in stn_lines[u]:
                stn_lines[u].append(line)
            if line not in stn_lines[v]:
                stn_lines[v].append(line)
            G.add_edge(nu, nv, weight=w, phys=(u, v), kind="ride")

    for stn, lines in stn_lines.items():
        G.add_node(("ORIG", stn))
        G.add_node(("DEST", stn))
        for l1 in lines:
            G.add_edge(("ORIG", stn), ("S", stn, l1), weight=0.0, kind="entry")
            G.add_edge(("S", stn, l1), ("DEST", stn), weight=0.0, kind="exit")
            for l2 in lines:
                if l1 != l2:
                    G.add_edge(
                        ("S", stn, l1),
                        ("S", stn, l2),
                        weight=float(transfer_penalty_sec),
                        kind="transfer",
                    )
    return G


def _collapse_physical_seq(expanded_path: List[tuple]) -> Tuple[str, ...]:
    seq: List[str] = []
    for node in expanded_path:
        if node[0] == "S":
            stn = node[1]
            if not seq or seq[-1] != stn:
                seq.append(stn)
    return tuple(seq)


def _path_cost(G: nx.DiGraph, path: List[tuple]) -> float:
    return sum(G[path[i]][path[i + 1]]["weight"] for i in range(len(path) - 1))


def compute_assignment_matrix(
    edges: pd.DataFrame,
    stations: List[str],
    transfer_penalty_sec: float,
    use_mnl: bool = True,
    k_shortest: int = K_SHORTEST,
    theta: float = MNL_THETA_PER_SEC,
    max_gap_sec: float = MAX_COST_GAP_SEC,
) -> Tuple[sparse.csr_matrix, Dict[Tuple[str, str], int], dict]:
    """Compute sparse OD->Edge assignment matrix M (N_od x N_edges) with SP or MNL."""
    t0 = time.time()
    G = _build_route_expanded_graph(edges, transfer_penalty_sec)
    edge_to_idx = {(r["u"], r["v"]): int(r["edge_idx"]) for _, r in edges.iterrows()}

    od_list = [(o, d) for o in stations for d in stations if o != d]
    od_to_idx = {pair: i for i, pair in enumerate(od_list)}

    rows, cols, vals = [], [], []
    multi_path_ods = 0
    total_expected_hops = 0.0
    max_alts_found = 1
    expected_hops_vec = np.zeros(len(od_list), dtype=np.float64)

    for od_i, (o, d) in enumerate(od_list):
        src, dst = ("ORIG", o), ("DEST", d)
        if not use_mnl:
            path = nx.shortest_path(G, src, dst, weight="weight")
            phys_seq = _collapse_physical_seq(path)
            hops = len(phys_seq) - 1
            expected_hops_vec[od_i] = hops
            total_expected_hops += hops
            for k in range(hops):
                rows.append(od_i)
                cols.append(edge_to_idx[(phys_seq[k], phys_seq[k + 1])])
                vals.append(1.0)
        else:
            # Collect up to k_shortest distinct loop-free physical paths
            seen_phys: Dict[Tuple[str, ...], float] = {}
            best_cost = None
            gen = nx.shortest_simple_paths(G, src, dst, weight="weight")
            for tries, path in enumerate(gen):
                cost = _path_cost(G, path)
                if best_cost is None:
                    best_cost = cost
                if cost - best_cost > max_gap_sec:
                    break
                phys_seq = _collapse_physical_seq(path)
                if len(phys_seq) != len(set(phys_seq)):
                    continue
                if phys_seq not in seen_phys:
                    seen_phys[phys_seq] = cost
                if len(seen_phys) >= k_shortest or tries >= 25:
                    break

            paths = list(seen_phys.items())
            if len(paths) > 1:
                multi_path_ods += 1
            max_alts_found = max(max_alts_found, len(paths))

            costs = np.array([c for _, c in paths], dtype=np.float64)
            shifted = -theta * (costs - costs.min())
            probs = np.exp(shifted)
            probs /= probs.sum()

            edge_prob: Dict[int, float] = defaultdict(float)
            exp_hops = 0.0
            for (phys_seq, _), p in zip(paths, probs):
                hops = len(phys_seq) - 1
                exp_hops += float(p) * hops
                for k in range(hops):
                    eidx = edge_to_idx[(phys_seq[k], phys_seq[k + 1])]
                    edge_prob[eidx] += float(p)
            expected_hops_vec[od_i] = exp_hops
            total_expected_hops += exp_hops
            for eidx, p in edge_prob.items():
                rows.append(od_i)
                cols.append(eidx)
                vals.append(p)

    M = sparse.csr_matrix((vals, (rows, cols)), shape=(len(od_list), len(edges)), dtype=np.float64)
    meta = {
        "method": f"MNL_K{k_shortest}_P{int(transfer_penalty_sec)}s" if use_mnl else f"SP_P{int(transfer_penalty_sec)}s",
        "transfer_penalty_sec": transfer_penalty_sec,
        "use_mnl": use_mnl,
        "k_shortest": k_shortest if use_mnl else 1,
        "theta_per_sec": theta if use_mnl else None,
        "od_pairs": len(od_list),
        "multi_path_od_pairs": multi_path_ods,
        "multi_path_pct": round(100.0 * multi_path_ods / len(od_list), 2),
        "max_alternatives": max_alts_found,
        "mean_expected_hops": round(total_expected_hops / len(od_list), 3),
        "runtime_sec": round(time.time() - t0, 2),
    }
    print(
        f"[graph] Assignment {meta['method']}: {meta['od_pairs']} O-D pairs, "
        f"multi_path={multi_path_ods} ({meta['multi_path_pct']}%), "
        f"mean_hops={meta['mean_expected_hops']}, time={meta['runtime_sec']}s"
    )
    return M, od_to_idx, {"meta": meta, "expected_hops_vec": expected_hops_vec}


def build_od_sparse_matrix(
    od_df: pd.DataFrame, exo: pd.DataFrame, od_to_idx: Dict[Tuple[str, str], int]
) -> sparse.csr_matrix:
    """Build sparse matrix OD_mat (T x N_od_pairs) aligned to continuous hourly timeline."""
    ts_key = exo["date"].astype(str) + "_" + exo["hour"].astype(str)
    ts_to_row = {k: i for i, k in enumerate(ts_key.tolist())}

    od_keys = od_df["date"].astype(str) + "_" + od_df["hour"].astype(str)
    row_idx = od_keys.map(ts_to_row).to_numpy(dtype=np.int64)
    pairs = list(zip(od_df["origin"].astype(str).tolist(), od_df["dest"].astype(str).tolist()))
    col_idx = np.array([od_to_idx[p] for p in pairs], dtype=np.int64)
    vals = od_df["exits"].to_numpy(dtype=np.float64)

    return sparse.csr_matrix((vals, (row_idx, col_idx)), shape=(len(exo), len(od_to_idx)), dtype=np.float64)


def verify_kirchhoff(
    F_full: np.ndarray,
    OD_mat: sparse.csr_matrix,
    edges: pd.DataFrame,
    stations: List[str],
    od_to_idx: Dict[Tuple[str, str], int],
) -> dict:
    """Verify exact Kirchhoff flow conservation at every station and every hour."""
    stn_to_idx = {s: i for i, s in enumerate(stations)}
    n_stn = len(stations)
    n_edges = len(edges)

    # Incidence matrix B (n_edges x n_stn): -1 at tail u (outflow), +1 at head v (inflow)
    B = np.zeros((n_edges, n_stn), dtype=np.float64)
    for _, r in edges.iterrows():
        ei = int(r["edge_idx"])
        B[ei, stn_to_idx[r["u"]]] -= 1.0
        B[ei, stn_to_idx[r["v"]]] += 1.0

    # OD net injection matrix I (n_od x n_stn): -1 at origin (leaves node), +1 at dest (enters node)
    od_rows, od_cols, od_vals = [], [], []
    for (o, d), oi in od_to_idx.items():
        od_rows.append(oi); od_cols.append(stn_to_idx[o]); od_vals.append(-1.0)
        od_rows.append(oi); od_cols.append(stn_to_idx[d]); od_vals.append(1.0)
    I_od = sparse.csr_matrix((od_vals, (od_rows, od_cols)), shape=(len(od_to_idx), n_stn))

    net_edge = F_full @ B                 # inflow - outflow
    net_od = (OD_mat @ I_od).toarray()    # dest - orig
    # At every node: (inflow - outflow) == (dest - orig)
    residual = np.abs(net_edge - net_od)
    max_abs_err = float(residual.max())
    mean_abs_err = float(residual.mean())
    print(f"[graph] Kirchhoff check: max_abs_err={max_abs_err:.3e}, mean_abs_err={mean_abs_err:.3e}")
    return {"max_abs_err": max_abs_err, "mean_abs_err": mean_abs_err}


def build_line_graph_adjacencies(heavy: pd.DataFrame) -> dict:
    """Build directed Line-Graph adjacency and Graph WaveNet random-walk transition matrices."""
    E = len(heavy)
    u_arr = heavy["u"].tolist()
    v_arr = heavy["v"].tolist()
    t_arr = heavy["travel_time_sec"].to_numpy(dtype=np.float64)
    sigma = float(np.std(t_arr)) if np.std(t_arr) > 0 else 1.0

    adj_dir = np.zeros((E, E), dtype=np.float32)
    adj_undir = np.zeros((E, E), dtype=np.float32)
    for i in range(E):
        for j in range(E):
            if i == j:
                continue
            # Directed continuation: e_i = (u, v) -> e_j = (v, w) with w != u
            if v_arr[i] == u_arr[j] and u_arr[i] != v_arr[j]:
                w = math.exp(-((t_arr[i] + t_arr[j]) / 2.0) / (2.0 * sigma))
                adj_dir[i, j] = w
                adj_undir[i, j] = max(adj_undir[i, j], w)
                adj_undir[j, i] = max(adj_undir[j, i], w)
            # Also include opposite direction sharing a station in undirected adjacency
            elif u_arr[i] == u_arr[j] or v_arr[i] == v_arr[j]:
                w = math.exp(-((t_arr[i] + t_arr[j]) / 2.0) / (2.0 * sigma)) * 0.5
                adj_undir[i, j] = max(adj_undir[i, j], w)
                adj_undir[j, i] = max(adj_undir[j, i], w)

    # Random-walk transition matrices with self-loops (Graph WaveNet diffusion)
    def _rw_norm(A: np.ndarray) -> np.ndarray:
        A_self = A + np.eye(A.shape[0], dtype=np.float32)
        deg = A_self.sum(axis=1, keepdims=True)
        deg[deg == 0] = 1.0
        return (A_self / deg).astype(np.float32)

    p_fwd = _rw_norm(adj_dir)
    p_bwd = _rw_norm(adj_dir.T)
    return {
        "adj_line_graph": adj_dir,
        "adj_undirected": adj_undir,
        "P_fwd": p_fwd,
        "P_bwd": p_bwd,
    }


def extract_yellow_baseline(gtfs: dict, heavy: pd.DataFrame, F_heavy: np.ndarray, exo: pd.DataFrame) -> dict:
    """Extract Yellow Line GTFS Baseline (run times, dwell times, hourly headway) & empirical load."""
    trips = gtfs["trips"].copy()
    routes = gtfs["routes"].copy()
    stops = gtfs["stops"].copy()
    st = gtfs["stop_times"].copy()
    stype_map = _service_type_map(gtfs["calendar"])

    trips["route_id_str"] = trips["route_id"].astype(str)
    trips["service_type"] = trips["service_id"].astype(str).map(stype_map).fillna("Other")
    y_trips = trips[trips["route_id_str"].isin(["1", "2"])].copy()
    y_trips["direction_label"] = np.where(y_trips["route_id_str"] == "1", "Yellow-S", "Yellow-N")

    plat_map = stops[stops["location_type"] == 0][["stop_id", "parent_station"]].copy()
    plat_map["parent_station"] = plat_map["parent_station"].astype(str).str.strip().str.upper()

    st_y = st.merge(
        y_trips[["trip_id", "direction_label", "service_type"]], on="trip_id", how="inner"
    ).merge(plat_map, on="stop_id", how="left")
    st_y["station"] = st_y["parent_station"].fillna(st_y["stop_id"].astype(str)).str.strip().str.upper()
    st_y["arr_sec"] = st_y["arrival_time"].map(_gtfs_time_to_sec)
    st_y["dep_sec"] = st_y["departure_time"].map(_gtfs_time_to_sec)
    st_y["dwell_sec"] = np.maximum(0, st_y["dep_sec"] - st_y["arr_sec"])
    st_y = st_y.sort_values(["trip_id", "stop_sequence"]).reset_index(drop=True)

    # Filter heavy-rail stops for canonical Yellow Line PITT <-> SFIA
    y_heavy_set = set(YELLOW_HEAVY_RAIL_SEQ_S)
    st_y_heavy = st_y[st_y["station"].isin(y_heavy_set)].copy()

    # Segment run times (heavy rail Yellow-S and Yellow-N)
    st_y_heavy["next_trip"] = st_y_heavy["trip_id"].shift(-1)
    st_y_heavy["next_stn"] = st_y_heavy["station"].shift(-1)
    st_y_heavy["next_arr"] = st_y_heavy["arr_sec"].shift(-1)
    seg_y = st_y_heavy[
        (st_y_heavy["trip_id"] == st_y_heavy["next_trip"])
        & (st_y_heavy["station"] != st_y_heavy["next_stn"])
        & (st_y_heavy["service_type"] == "Weekday")
    ].copy()
    seg_y["run_time_sec"] = seg_y["next_arr"] - seg_y["dep_sec"]
    seg_y = seg_y[seg_y["run_time_sec"] > 0]

    seg_run_s = (
        seg_y[seg_y["direction_label"] == "Yellow-S"]
        .groupby(["station", "next_stn"])["run_time_sec"]
        .median()
        .to_dict()
    )
    seg_run_n = (
        seg_y[seg_y["direction_label"] == "Yellow-N"]
        .groupby(["station", "next_stn"])["run_time_sec"]
        .median()
        .to_dict()
    )

    dwell_by_stn = (
        st_y_heavy[st_y_heavy["service_type"] == "Weekday"]
        .groupby("station")["dwell_sec"]
        .median()
        .to_dict()
    )

    # Canonical segments list
    segments_s = []
    for i in range(len(YELLOW_HEAVY_RAIL_SEQ_S) - 1):
        u, v = YELLOW_HEAVY_RAIL_SEQ_S[i], YELLOW_HEAVY_RAIL_SEQ_S[i + 1]
        rt = float(seg_run_s.get((u, v), seg_run_n.get((v, u), 0.0)))
        row_h = heavy[(heavy["u"] == u) & (heavy["v"] == v)].iloc[0]
        segments_s.append(
            {
                "seq": i,
                "u": u,
                "v": v,
                "edge_id": f"{u}->{v}",
                "run_time_sec": rt,
                "dwell_at_v_sec": float(dwell_by_stn.get(v, 20.0)),
                "distance_km": float(row_h["distance_km"]),
                "is_transbay": bool(row_h["is_transbay"]),
            }
        )

    total_run_s = sum(s["run_time_sec"] for s in segments_s)
    total_dwell_s = sum(float(dwell_by_stn.get(stn, 0.0)) for stn in YELLOW_HEAVY_RAIL_SEQ_S[1:-1])
    one_way_cycle_min = round((total_run_s + total_dwell_s) / 60.0, 2)

    # Hourly departures & headways from GTFS (counted at WOAK heavy-rail core trunk!)
    sched_rows = []
    for stype in ["Weekday", "Saturday", "Sunday"]:
        for dlabel in ["Yellow-S", "Yellow-N"]:
            # Count distinct heavy-rail trips passing Transbay core WOAK
            core = st_y_heavy[
                (st_y_heavy["service_type"] == stype)
                & (st_y_heavy["direction_label"] == dlabel)
                & (st_y_heavy["station"] == "WOAK")
            ].copy()
            core["dep_hour"] = (core["dep_sec"] // 3600) % 24
            hr_cnt = core.groupby("dep_hour")["trip_id"].nunique().to_dict()
            for hr in range(24):
                deps = int(hr_cnt.get(hr, 0))
                hw = round(60.0 / deps, 2) if deps > 0 else None
                sched_rows.append(
                    {
                        "service_type": stype,
                        "direction": dlabel,
                        "hour": hr,
                        "departures_per_hour": deps,
                        "headway_min": hw,
                    }
                )
    sched_df = pd.DataFrame(sched_rows)
    sched_df.to_csv(PROCESSED_META_DIR / "yellow_line_gtfs_schedule.csv", index=False, encoding="utf-8")

    # Summary daily departures by service type
    daily_deps = (
        sched_df.groupby(["service_type", "direction"])["departures_per_hour"]
        .sum()
        .unstack()
        .to_dict("index")
    )

    # Empirical weekday Yellow segment hourly load stats (Mean, P50, P90, P95, Max)
    wk_mask = ((exo["is_weekend"] == 0) & (exo["is_holiday"] == 0)).to_numpy()
    hours_arr = exo["hour"].to_numpy()
    yellow_heavy_edges = heavy[heavy["yellow_dir"] != ""].copy()

    empirical_peak_summary = {}
    for _, er in yellow_heavy_edges.iterrows():
        ei = int(er["heavy_edge_idx"])
        eid = er["edge_id"]
        if eid not in {f"{s['u']}->{s['v']}" for s in segments_s} and eid not in {
            f"{s['v']}->{s['u']}" for s in segments_s
        }:
            continue
        hr_stats = {}
        for hr in range(24):
            vals = F_heavy[wk_mask & (hours_arr == hr), ei]
            hr_stats[str(hr)] = {
                "mean": round(float(np.mean(vals)), 2),
                "p50": round(float(np.percentile(vals, 50)), 2),
                "p90": round(float(np.percentile(vals, 90)), 2),
                "p95": round(float(np.percentile(vals, 95)), 2),
                "max": round(float(np.max(vals)), 2),
            }
        empirical_peak_summary[eid] = hr_stats

    # Count distinct eBART & MLBR Yellow trips for documentation
    def _count_ext_trips(stn_code: str) -> dict:
        out = {}
        for stype in ["Weekday", "Saturday", "Sunday"]:
            sub = st_y[(st_y["service_type"] == stype) & (st_y["station"] == stn_code)]
            out[stype] = int(sub["trip_id"].nunique())
        return out

    baseline = {
        "corridor_name": "Yellow Line Heavy-Rail Core (PITT <-> SFIA)",
        "canonical_stations_southbound": YELLOW_HEAVY_RAIL_SEQ_S,
        "mlbr_extension_note": YELLOW_MLBR_EXTENSION,
        "ebart_extension_excluded_from_heavy_rail": YELLOW_EBART_EXTENSION,
        "num_stations": len(YELLOW_HEAVY_RAIL_SEQ_S),
        "num_segments_per_dir": len(segments_s),
        "one_way_run_time_min": round(total_run_s / 60.0, 2),
        "one_way_dwell_time_min": round(total_dwell_s / 60.0, 2),
        "one_way_total_time_min": one_way_cycle_min,
        "round_trip_min_excl_turnaround": round(2 * one_way_cycle_min, 2),
        "recommended_turnaround_min_per_terminal": 8.0,
        "round_trip_cycle_min_est": round(2 * one_way_cycle_min + 16.0, 2),
        "daily_departures_transbay_core": daily_deps,
        "ebart_antc_trips_by_service": _count_ext_trips("ANTC"),
        "mlbr_yellow_trips_by_service": _count_ext_trips("MLBR"),
        "rolling_stock_reference": {
            "car_seats": BART_CAR_SEATS,
            "car_crush_capacity": BART_CAR_CRUSH_CAP,
            "consist_options_cars": BART_YELLOW_CONSIST_OPTIONS,
            "default_cars": BART_YELLOW_DEFAULT_CARS,
            "default_seated_capacity": BART_CAR_SEATS * BART_YELLOW_DEFAULT_CARS,
            "default_crush_capacity": BART_CAR_CRUSH_CAP * BART_YELLOW_DEFAULT_CARS,
        },
        "segments_southbound": segments_s,
        "station_median_dwell_sec_weekday": {k: float(v) for k, v in sorted(dwell_by_stn.items())},
        "empirical_weekday_hourly_load": empirical_peak_summary,
    }
    (PROCESSED_META_DIR / "yellow_line_baseline.json").write_text(
        json.dumps(baseline, indent=2), encoding="utf-8"
    )
    print(
        f"[graph] Yellow baseline saved: {len(YELLOW_HEAVY_RAIL_SEQ_S)} stations, "
        f"one-way={one_way_cycle_min} min, weekday deps={daily_deps.get('Weekday')}"
    )
    return baseline


def run_build_graph_and_flows() -> dict:
    ensure_dirs()
    stn_meta = pd.read_csv(PROCESSED_META_DIR / "station_metadata.csv")
    stations = stn_meta["station_code"].tolist()
    od_df = pd.read_parquet(PROCESSED_PARQUET_DIR / "od_hourly_2023_2026.parquet")
    exo = pd.read_parquet(PROCESSED_PARQUET_DIR / "exogenous_hourly.parquet")

    gtfs = _load_gtfs_tables()
    edges, heavy, _ = build_edge_metadata(gtfs, stn_meta)

    # 1. Compute primary MNL & comparison assignment matrices
    M_sp, od_to_idx, sp_info = compute_assignment_matrix(
        edges, stations, transfer_penalty_sec=TRANSFER_PENALTY_SEC, use_mnl=False
    )
    M_mnl, _, mnl_info = compute_assignment_matrix(
        edges,
        stations,
        transfer_penalty_sec=TRANSFER_PENALTY_SEC,
        use_mnl=True,
        k_shortest=K_SHORTEST,
        theta=MNL_THETA_PER_SEC,
    )
    sens_mats = {}
    sens_infos = {}
    for p_sec in [180.0, 480.0]:
        Ms, _, info_s = compute_assignment_matrix(
            edges, stations, transfer_penalty_sec=p_sec, use_mnl=True, k_shortest=K_SHORTEST, theta=MNL_THETA_PER_SEC
        )
        sens_mats[f"mnl_p{int(p_sec)}"] = Ms
        sens_infos[f"mnl_p{int(p_sec)}"] = info_s["meta"]

    # 2. Sparse OD matrix & hourly edge flows
    OD_mat = build_od_sparse_matrix(od_df, exo, od_to_idx)
    F_full_mnl = (OD_mat @ M_mnl).toarray()
    F_full_sp = (OD_mat @ M_sp).toarray()

    # Compare SP vs MNL on 2024 weekdays (and full range)
    wk24 = ((exo["year"] == 2024) & (exo["is_weekend"] == 0) & (exo["is_holiday"] == 0)).to_numpy()
    diff_sp_mnl = np.abs(F_full_mnl - F_full_sp)
    edge_ids = edges["edge_id"].tolist()

    # Identify key competing corridors
    corridor_pairs = ["WOAK->EMBR", "EMBR->WOAK", "MCAR->19TH", "19TH->MCAR", "12TH->LAKE", "LAKE->12TH", "LAKE->FTVL", "FTVL->LAKE", "BAYF->SANL", "SANL->BAYF"]
    corridor_cmp = []
    for eid in corridor_pairs:
        if eid in edge_ids:
            ci = edge_ids.index(eid)
            sp_mean = float(F_full_sp[wk24, ci].mean())
            mnl_mean = float(F_full_mnl[wk24, ci].mean())
            p180_mean = float((OD_mat[wk24] @ sens_mats["mnl_p180"][:, ci]).toarray().mean())
            p480_mean = float((OD_mat[wk24] @ sens_mats["mnl_p480"][:, ci]).toarray().mean())
            pct_diff = 100.0 * (mnl_mean - sp_mean) / sp_mean if sp_mean > 0 else 0.0
            corridor_cmp.append(
                {
                    "edge_id": eid,
                    "sp_p300_wkday_mean_hr": round(sp_mean, 2),
                    "mnl_p300_wkday_mean_hr": round(mnl_mean, 2),
                    "mnl_p180_wkday_mean_hr": round(p180_mean, 2),
                    "mnl_p480_wkday_mean_hr": round(p480_mean, 2),
                    "mnl_vs_sp_pct": round(pct_diff, 2),
                }
            )

    # Rider share on multi-path OD pairs
    od_totals_per_pair = np.asarray(OD_mat.sum(axis=0)).ravel()
    # Compare rows where M_sp != M_mnl
    diff_rows_mask = np.asarray(np.abs(M_mnl - M_sp).sum(axis=1)).ravel() > 1e-9
    riders_affected = float(od_totals_per_pair[diff_rows_mask].sum())
    riders_total = float(od_totals_per_pair.sum())

    # Conservation checks
    kirchhoff_mnl = verify_kirchhoff(F_full_mnl, OD_mat, edges, stations, od_to_idx)
    kirchhoff_sp = verify_kirchhoff(F_full_sp, OD_mat, edges, stations, od_to_idx)

    actual_sum_mnl = float(F_full_mnl.sum())
    expected_sum_mnl = float(od_totals_per_pair @ mnl_info["expected_hops_vec"])
    path_len_rel_err = abs(actual_sum_mnl - expected_sum_mnl) / expected_sum_mnl

    # Shuttle-internal vs heavy-rail-crossing stats
    ebart_stns = {"ANTC", "PCTR"}
    oak_stns = {"OAKL"}
    od_is_ebart_int = od_df["origin"].isin(ebart_stns) & od_df["dest"].isin(ebart_stns)
    od_is_ebart_cross = od_df["origin"].isin(ebart_stns) ^ od_df["dest"].isin(ebart_stns)
    od_is_oak_cross = od_df["origin"].isin(oak_stns) ^ od_df["dest"].isin(oak_stns)

    assignment_summary = {
        "sp_p300": sp_info["meta"],
        "mnl_p300": mnl_info["meta"],
        "sensitivities": sens_infos,
        "od_pairs_with_different_weights": int(diff_rows_mask.sum()),
        "od_pairs_different_pct": round(100.0 * diff_rows_mask.sum() / len(od_to_idx), 2),
        "total_interstation_riders": riders_total,
        "riders_on_competing_path_ods": riders_affected,
        "riders_affected_pct": round(100.0 * riders_affected / riders_total, 2),
        "global_corr_sp_vs_mnl": round(float(np.corrcoef(F_full_sp.ravel(), F_full_mnl.ravel())[0, 1]), 6),
        "global_mae_sp_vs_mnl": round(float(diff_sp_mnl.mean()), 4),
        "corridor_comparison_2024_weekday": corridor_cmp,
        "kirchhoff_mnl": kirchhoff_mnl,
        "kirchhoff_sp": kirchhoff_sp,
        "expected_edge_rider_sum_mnl": expected_sum_mnl,
        "actual_edge_rider_sum_mnl": actual_sum_mnl,
        "path_length_rel_err_mnl": path_len_rel_err,
        "shuttle_decomposition": {
            "ebart_internal_exits": int(od_df.loc[od_is_ebart_int, "exits"].sum()),
            "ebart_crossing_heavy_rail_exits": int(od_df.loc[od_is_ebart_cross, "exits"].sum()),
            "oak_crossing_heavy_rail_exits": int(od_df.loc[od_is_oak_cross, "exits"].sum()),
            "ebart_internal_pct": round(100.0 * od_df.loc[od_is_ebart_int, "exits"].sum() / riders_total, 4),
            "ebart_crossing_pct": round(100.0 * od_df.loc[od_is_ebart_cross, "exits"].sum() / riders_total, 4),
            "oak_crossing_pct": round(100.0 * od_df.loc[od_is_oak_cross, "exits"].sum() / riders_total, 4),
        },
    }
    (PROCESSED_META_DIR / "assignment_summary.json").write_text(
        json.dumps(assignment_summary, indent=2), encoding="utf-8"
    )

    # 3. Save edge flow parquets (full 50-station + sliced 47-station heavy-rail)
    heavy_mask = (edges["subsystem"] == "heavy_rail").to_numpy()
    F_heavy = F_full_mnl[:, heavy_mask]

    df_full = pd.DataFrame(F_full_mnl.astype(np.float32), columns=edge_ids)
    df_full.insert(0, "timestamp", exo["timestamp"])
    df_full.to_parquet(PROCESSED_PARQUET_DIR / "edge_flow_full.parquet", index=False)

    heavy_ids = heavy["edge_id"].tolist()
    df_heavy = pd.DataFrame(F_heavy.astype(np.float32), columns=heavy_ids)
    df_heavy.insert(0, "timestamp", exo["timestamp"])
    df_heavy.to_parquet(PROCESSED_PARQUET_DIR / "edge_flow_heavy_rail.parquet", index=False)

    # 4. Export Graph WaveNet tensor bundle (NPZ) with strict train-only normalization stats
    adj_dict = build_line_graph_adjacencies(heavy)
    dyn_cols = [
        "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
        "is_weekend", "is_holiday", "is_operating_hour",
        "temp_c", "precip_mm_mean", "wind_kmh_mean", "is_rainy",
    ]
    X_dyn = exo[dyn_cols].to_numpy(dtype=np.float32)

    stat_cols = ["travel_time_sec", "distance_km", "num_lines", "is_transbay", "is_yellow"]
    X_stat = heavy[stat_cols].astype(np.float32).to_numpy(dtype=np.float32)

    dates_arr = exo["date"].to_numpy(dtype=str)
    train_idx = np.where((dates_arr >= TRAIN_START) & (dates_arr <= TRAIN_END))[0].astype(np.int32)
    val_idx = np.where((dates_arr >= VAL_START) & (dates_arr <= VAL_END))[0].astype(np.int32)
    test_idx = np.where(dates_arr >= TEST_START)[0].astype(np.int32)

    Y = F_heavy.astype(np.float32)
    train_y_mean = Y[train_idx].mean(axis=0, dtype=np.float64).astype(np.float32)
    train_y_std = np.maximum(Y[train_idx].std(axis=0, dtype=np.float64), 1e-6).astype(np.float32)
    train_x_mean = X_dyn[train_idx].mean(axis=0, dtype=np.float64).astype(np.float32)
    train_x_std = np.maximum(X_dyn[train_idx].std(axis=0, dtype=np.float64), 1e-6).astype(np.float32)

    np.savez_compressed(
        PROCESSED_TENSORS_DIR / "gwn_dataset.npz",
        Y=Y,
        X_dynamic=X_dyn,
        dynamic_feature_names=np.array(dyn_cols),
        X_edge_static=X_stat,
        static_feature_names=np.array(stat_cols),
        adj_line_graph=adj_dict["adj_line_graph"],
        adj_undirected=adj_dict["adj_undirected"],
        P_fwd=adj_dict["P_fwd"],
        P_bwd=adj_dict["P_bwd"],
        timestamps=exo["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S").to_numpy(dtype=str),
        edge_ids=np.array(heavy_ids),
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        train_y_mean=train_y_mean,
        train_y_std=train_y_std,
        train_x_mean=train_x_mean,
        train_x_std=train_x_std,
    )
    print(
        f"[graph] Exported gwn_dataset.npz: Y={Y.shape}, X_dyn={X_dyn.shape}, X_stat={X_stat.shape}, "
        f"splits=(train:{len(train_idx)}, val:{len(val_idx)}, test:{len(test_idx)})"
    )

    # 5. Export Yellow Line GTFS Baseline for Step 3 Robust MILP
    yellow_baseline = extract_yellow_baseline(gtfs, heavy, F_heavy, exo)
    return {"assignment_summary": assignment_summary, "yellow_baseline": yellow_baseline}


if __name__ == "__main__":
    run_build_graph_and_flows()
