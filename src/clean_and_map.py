"""Clean, normalize, audit, and align BART O-D, GTFS station metadata, weather, and holidays."""
from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import holidays
import numpy as np
import pandas as pd

from src.config import (
    COVID_YEARS,
    EBART_STATIONS,
    EVIDENCE_TABLES_DIR,
    MODEL_ANNUAL_GZ_YEARS,
    OAK_STATIONS,
    OD_ANNUAL_GZ_FILES,
    OD_MONTHLY_ZIP_2025,
    OD_MONTHLY_ZIP_2026_PROVISIONAL,
    OD_MONTHLY_ZIP_2026_SETTLED,
    PROCESSED_META_DIR,
    PROCESSED_PARQUET_DIR,
    PROV_MAX_ANOMALOUS_DROP,
    PROV_MIN_DAY_COVERAGE,
    RAINY_HOUR_MM,
    RAW_GTFS_EXTRACTED,
    RAW_OD_DIR,
    RAW_WEATHER_DIR,
    ensure_dirs,
)


def _route_color_label(short_name: str) -> str:
    return str(short_name).split("-")[0].strip()


def build_station_metadata() -> pd.DataFrame:
    """Parse GTFS stops/routes/trips/stop_times to map 109 platforms -> 50 parent stations."""
    ensure_dirs()
    stops = pd.read_csv(RAW_GTFS_EXTRACTED / "stops.txt")
    routes = pd.read_csv(RAW_GTFS_EXTRACTED / "routes.txt")
    trips = pd.read_csv(RAW_GTFS_EXTRACTED / "trips.txt")
    stop_times = pd.read_csv(
        RAW_GTFS_EXTRACTED / "stop_times.txt", usecols=["trip_id", "stop_id"]
    )

    rail_routes = routes[routes["route_type"] == 1].copy()
    rail_routes["line_color"] = rail_routes["route_short_name"].map(_route_color_label)

    # GTFS counts for documentation
    loc_counts = stops["location_type"].value_counts(dropna=False).to_dict()
    parents = stops[stops["location_type"] == 1].copy()
    platforms = stops[stops["location_type"] == 0].copy()

    if platforms["parent_station"].isna().any():
        missing = platforms[platforms["parent_station"].isna()]["stop_id"].tolist()
        raise ValueError(f"Platforms missing parent_station: {missing}")

    platform_counts = (
        platforms.groupby("parent_station")["stop_id"]
        .agg(platform_count="count", platform_ids=lambda s: "|".join(sorted(s.astype(str))))
        .reset_index()
        .rename(columns={"parent_station": "station_code"})
    )

    # Map lines serving each parent station
    trips["route_id"] = trips["route_id"].astype(str)
    rail_routes["route_id"] = rail_routes["route_id"].astype(str)
    platforms["stop_id"] = platforms["stop_id"].astype(str)
    platforms["parent_station"] = platforms["parent_station"].astype(str)
    stop_times["stop_id"] = stop_times["stop_id"].astype(str)
    rail_trips = trips.merge(
        rail_routes[["route_id", "line_color"]], on="route_id", how="inner"
    )[["trip_id", "line_color"]]
    st_rail = stop_times.merge(rail_trips, on="trip_id", how="inner").merge(
        platforms[["stop_id", "parent_station"]], on="stop_id", how="left"
    )
    st_rail["station_code"] = st_rail["parent_station"].fillna(st_rail["stop_id"])
    lines_by_stn = (
        st_rail.groupby("station_code")["line_color"]
        .agg(lambda s: "|".join(sorted(set(s))))
        .reset_index()
        .rename(columns={"line_color": "lines_served"})
    )

    # Station metadata table
    meta = parents[["stop_id", "stop_name", "stop_lat", "stop_lon"]].rename(
        columns={"stop_id": "station_code", "stop_name": "station_name", "stop_lat": "lat", "stop_lon": "lon"}
    )
    meta["station_code"] = meta["station_code"].astype(str).str.strip().str.upper()
    meta = meta.merge(platform_counts, on="station_code", how="left")
    meta = meta.merge(lines_by_stn, on="station_code", how="left")
    meta["num_lines"] = meta["lines_served"].fillna("").apply(
        lambda s: len([x for x in s.split("|") if x])
    )
    meta["is_ebart"] = meta["station_code"].isin(EBART_STATIONS)
    meta["is_oak_apm"] = meta["station_code"].isin(OAK_STATIONS)
    meta["subsystem"] = np.where(
        meta["is_ebart"],
        "ebart",
        np.where(meta["is_oak_apm"], "oak_apm", "heavy_rail"),
    )
    meta["is_yellow"] = meta["lines_served"].fillna("").str.contains("Yellow") & ~meta["is_ebart"]
    meta = meta.sort_values("station_code").reset_index(drop=True)
    meta["station_idx"] = np.arange(len(meta), dtype=int)

    # Also save GTFS stop breakdown stats for docs
    gtfs_stop_stats = {
        "total_stops_txt_rows": int(len(stops)),
        "location_type_0_platforms": int(loc_counts.get(0, 0)),
        "location_type_1_parent_stations": int(loc_counts.get(1, 0)),
        "location_type_2_entrances": int(loc_counts.get(2, 0)),
        "rail_routes_count": int(len(rail_routes)),
        "excluded_bus_bridge_routes": routes[routes["route_type"] != 1]["route_short_name"].tolist(),
        "heavy_rail_station_count": int((meta["subsystem"] == "heavy_rail").sum()),
        "ebart_station_codes": sorted(EBART_STATIONS),
        "oak_station_codes": sorted(OAK_STATIONS),
    }
    (PROCESSED_META_DIR / "gtfs_stop_stats.json").write_text(
        json.dumps(gtfs_stop_stats, indent=2), encoding="utf-8"
    )

    meta.to_csv(PROCESSED_META_DIR / "station_metadata.csv", index=False, encoding="utf-8")
    meta.to_csv(EVIDENCE_TABLES_DIR / "station_mapping.csv", index=False, encoding="utf-8")
    print(
        f"[clean] Station metadata saved: {len(meta)} parent stations "
        f"({gtfs_stop_stats['location_type_0_platforms']} platforms mapped, "
        f"{gtfs_stop_stats['heavy_rail_station_count']} heavy-rail)"
    )
    return meta


def _read_annual_gz(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        header=None,
        names=["date", "hour", "origin", "dest", "exits"],
        dtype={"date": "string", "hour": "int32", "origin": "string", "dest": "string", "exits": "int64"},
        compression="gzip",
    )
    return df


def _read_monthly_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"Expected 1 CSV in {path.name}, found {csv_names}")
        with zf.open(csv_names[0]) as f:
            df = pd.read_csv(f, encoding="utf-8-sig")
    expected_cols = [
        "Date",
        "60 min - Exit",
        "Entry Station Four-Letter Code",
        "Exit Station Four-Letter Code",
        "# of Total Exits",
    ]
    if list(df.columns) != expected_cols:
        raise ValueError(f"Unexpected columns in {path.name}: {list(df.columns)}")
    df.columns = ["date", "hour", "origin", "dest", "exits"]
    df["date"] = df["date"].astype("string")
    df["hour"] = pd.to_numeric(df["hour"], errors="raise").astype("int32")
    df["origin"] = df["origin"].astype("string")
    df["dest"] = df["dest"].astype("string")
    df["exits"] = pd.to_numeric(df["exits"], errors="raise").astype("int64")
    return df


def _audit_df(
    df: pd.DataFrame, valid_stations: set[str], label: str, allow_service_hours: bool = False
) -> Tuple[dict, pd.DataFrame]:
    df["origin"] = df["origin"].str.strip().str.upper()
    df["dest"] = df["dest"].str.strip().str.upper()
    df["date"] = df["date"].str.strip()

    raw_rows = int(len(df))
    null_rows = int(df.isna().any(axis=1).sum())
    zero_rows = int((df["exits"] == 0).sum())
    neg_rows = int((df["exits"] < 0).sum())
    max_hr = 26 if allow_service_hours else 23
    invalid_hours = sorted(set(df.loc[(df["hour"] < 0) | (df["hour"] > max_hr), "hour"].tolist()))
    hour_24_plus_mask = df["hour"] >= 24
    hour_24_rows = int(hour_24_plus_mask.sum())
    hour_24_exits = int(df.loc[hour_24_plus_mask, "exits"].sum())

    if neg_rows > 0:
        raise ValueError(f"{label}: found {neg_rows} negative exit rows")
    if invalid_hours:
        raise ValueError(f"{label}: found invalid hours {invalid_hours}")

    # Normalize GTFS-style service-day hours (24, 25, 26) -> calendar (date+1, hour-24)
    if hour_24_rows > 0:
        dt_norm = pd.to_datetime(df["date"]) + pd.to_timedelta(df["hour"] // 24, unit="D")
        df["date"] = dt_norm.dt.strftime("%Y-%m-%d").astype("string")
        df["hour"] = (df["hour"] % 24).astype("int32")

    unknown_orig = sorted(set(df["origin"].unique()) - valid_stations)
    unknown_dest = sorted(set(df["dest"].unique()) - valid_stations)

    self_mask = df["origin"] == df["dest"]
    raw_total_exits = int(df["exits"].sum())
    self_exits = int(df.loc[self_mask, "exits"].sum())
    inter_exits = int(df.loc[~self_mask, "exits"].sum())
    n_dates = int(df["date"].nunique())
    min_date = str(df["date"].min())
    max_date = str(df["date"].max())

    audit = {
        "label": label,
        "raw_rows": raw_rows,
        "null_rows": null_rows,
        "zero_exit_rows": zero_rows,
        "negative_exit_rows": neg_rows,
        "hour_24_rows": hour_24_rows,
        "hour_24_plus_exits": hour_24_exits,
        "unknown_origin_codes": unknown_orig,
        "unknown_dest_codes": unknown_dest,
        "raw_total_exits": raw_total_exits,
        "self_trip_rows": int(self_mask.sum()),
        "self_trip_exits": self_exits,
        "interstation_exits": inter_exits,
        "unique_dates": n_dates,
        "min_date": min_date,
        "max_date": max_date,
        "unique_stations": int(len(set(df["origin"].unique()) | set(df["dest"].unique()))),
        "positive_rows": int((df["exits"] > 0).sum()),
    }
    return audit, df


def process_covid_historical(valid_stations: set[str]) -> Tuple[pd.DataFrame, List[dict]]:
    """Summarize 2019-2022 annual O-D files for COVID regime-shift evidence."""
    t0 = time.time()
    daily_parts = []
    audits = []
    for yr in COVID_YEARS:
        path = RAW_OD_DIR / OD_ANNUAL_GZ_FILES[yr]
        df = _read_annual_gz(path)
        audit, df = _audit_df(df, valid_stations, f"{yr}")
        audit["format"] = "annual_csv_gz_no_header"
        audit["provisional"] = False
        audits.append(audit)

        daily = df.groupby("date", as_index=False)["exits"].sum()
        daily["year"] = yr
        daily_parts.append(daily)
        print(
            f"[clean] Historical {yr}: {audit['raw_rows']:,} rows, "
            f"{audit['raw_total_exits']:,} exits, {audit['unique_dates']} days, "
            f"unknown={audit['unknown_origin_codes'] + audit['unknown_dest_codes']}"
        )

    covid_daily = pd.concat(daily_parts, ignore_index=True)
    covid_daily["date"] = pd.to_datetime(covid_daily["date"])
    covid_daily.to_parquet(PROCESSED_PARQUET_DIR / "covid_historical_daily.parquet", index=False)
    print(f"[clean] COVID historical summary done in {time.time()-t0:.1f}s")
    return covid_daily, audits


def process_modeling_od(valid_stations: set[str]) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load, audit, filter, and unify 2023-2026 O-D data into parquet + audit JSON."""
    t0 = time.time()
    yearly_audits: List[dict] = []
    monthly_audits: List[dict] = []
    od_chunks: List[pd.DataFrame] = []
    hourly_total_chunks: List[pd.DataFrame] = []

    def _consume(
        df_raw: pd.DataFrame, label: str, fmt: str, provisional: bool, allow_service_hours: bool = False
    ) -> dict:
        audit, df = _audit_df(df_raw, valid_stations, label, allow_service_hours=allow_service_hours)
        audit["format"] = fmt
        audit["provisional"] = provisional
        if audit["unknown_origin_codes"] or audit["unknown_dest_codes"]:
            raise ValueError(
                f"{label}: unmatched station codes vs GTFS 50 parent stations: "
                f"orig={audit['unknown_origin_codes']}, dest={audit['unknown_dest_codes']}"
            )

        # Hourly system-wide totals (preserving self + interstation conservation)
        is_self = df["origin"] == df["dest"]
        df["self_exits"] = np.where(is_self, df["exits"], 0)
        df["inter_exits"] = np.where(~is_self, df["exits"], 0)
        ht = (
            df.groupby(["date", "hour"], as_index=False)[["exits", "inter_exits", "self_exits"]]
            .sum()
            .rename(columns={"exits": "total_exits", "inter_exits": "interstation_exits"})
        )
        ht["provisional"] = provisional
        hourly_total_chunks.append(ht)

        # Keep positive inter-station rows for graph flow assignment
        inter_df = df.loc[(~is_self) & (df["exits"] > 0), ["date", "hour", "origin", "dest", "exits"]].copy()
        inter_df["year"] = pd.to_datetime(inter_df["date"]).dt.year.astype("int16")
        inter_df["hour"] = inter_df["hour"].astype("int8")
        inter_df["exits"] = inter_df["exits"].astype("int32")
        od_chunks.append(inter_df)
        return audit

    # 2023-2024 annual .csv.gz
    for yr in MODEL_ANNUAL_GZ_YEARS:
        path = RAW_OD_DIR / OD_ANNUAL_GZ_FILES[yr]
        df_raw = _read_annual_gz(path)
        audit = _consume(df_raw, str(yr), "annual_csv_gz_no_header", provisional=False)
        yearly_audits.append(audit)
        print(
            f"[clean] Model {yr}: {audit['raw_rows']:,} rows, "
            f"{audit['raw_total_exits']:,} exits, self={audit['self_trip_exits']:,}, "
            f"zero_rows={audit['zero_exit_rows']:,}, days={audit['unique_dates']}"
        )

    # 2025 monthly .zip
    for fname in OD_MONTHLY_ZIP_2025:
        df_raw = _read_monthly_zip(RAW_OD_DIR / fname)
        label = fname[:6]
        audit = _consume(df_raw, label, "monthly_zip_header_bom", provisional=False, allow_service_hours=True)
        monthly_audits.append(audit)
    print(f"[clean] Model 2025: 12 monthly ZIPs loaded")

    # 2026 settled monthly .zip
    for fname in OD_MONTHLY_ZIP_2026_SETTLED:
        df_raw = _read_monthly_zip(RAW_OD_DIR / fname)
        label = fname[:6]
        audit = _consume(df_raw, label, "monthly_zip_header_bom", provisional=False, allow_service_hours=True)
        monthly_audits.append(audit)
    print(f"[clean] Model 2026 settled: 8 monthly ZIPs loaded")

    # 2026 provisional monthly .zip
    for fname in OD_MONTHLY_ZIP_2026_PROVISIONAL:
        df_raw = _read_monthly_zip(RAW_OD_DIR / fname)
        label = fname[:6] + "_prov"
        audit = _consume(df_raw, label, "monthly_zip_header_bom_provisional", provisional=True, allow_service_hours=True)
        monthly_audits.append(audit)
    print(f"[clean] Model 2026 provisional: 3 monthly ZIPs loaded")

    od_all = pd.concat(od_chunks, ignore_index=True)
    # Check duplicate (date, hour, origin, dest) keys and aggregate if any
    n_before = len(od_all)
    od_all = (
        od_all.groupby(["date", "hour", "origin", "dest"], as_index=False, observed=True)["exits"]
        .sum()
    )
    od_all["hour"] = od_all["hour"].astype("int8")
    od_all["exits"] = od_all["exits"].astype("int32")
    n_dedup_merged = n_before - len(od_all)

    ht_all = (
        pd.concat(hourly_total_chunks, ignore_index=True)
        .groupby(["date", "hour"], as_index=False)
        .agg(
            total_exits=("total_exits", "sum"),
            interstation_exits=("interstation_exits", "sum"),
            self_exits=("self_exits", "sum"),
            provisional=("provisional", "max"),
        )
    )
    ht_all["dt"] = pd.to_datetime(ht_all["date"])

    # Audit provisional months (2026-09, 2026-10, 2026-11) vs 2026-01..2026-08 settled
    ht_all["ym"] = ht_all["dt"].dt.to_period("M").astype(str)
    ht_all["is_wkday"] = ht_all["dt"].dt.dayofweek < 5
    ca_holidays = holidays.US(subdiv="CA", years=[2023, 2024, 2025, 2026])
    ht_all["is_holiday"] = ht_all["dt"].dt.date.isin(set(ca_holidays.keys()))

    daily_2026 = (
        ht_all[ht_all["dt"].dt.year == 2026]
        .groupby(["ym", "date", "is_wkday", "is_holiday", "provisional"], as_index=False)["total_exits"]
        .sum()
    )
    settled_2026_wk = daily_2026[(~daily_2026["provisional"]) & (daily_2026["is_wkday"]) & (~daily_2026["is_holiday"])]
    settled_wk_mean = float(settled_2026_wk["total_exits"].mean())

    prov_checks = {}
    include_provisional = True
    for ym, expected_days in [("2026-09", 30), ("2026-10", 31), ("2026-11", 30)]:
        sub = daily_2026[daily_2026["ym"] == ym]
        sub_wk = sub[(sub["is_wkday"]) & (~sub["is_holiday"])]
        day_cov = len(sub) / expected_days
        wk_mean = float(sub_wk["total_exits"].mean()) if len(sub_wk) else 0.0
        rel_diff = (wk_mean - settled_wk_mean) / settled_wk_mean
        ok = (day_cov >= PROV_MIN_DAY_COVERAGE) and (rel_diff >= -PROV_MAX_ANOMALOUS_DROP)
        if not ok:
            include_provisional = False
        prov_checks[ym] = {
            "days_present": int(len(sub)),
            "expected_days": expected_days,
            "day_coverage": round(day_cov, 4),
            "avg_weekday_exits": round(wk_mean, 1),
            "settled_2026_avg_weekday_exits": round(settled_wk_mean, 1),
            "rel_diff_vs_settled_2026": round(rel_diff, 4),
            "passed_quality_gate": ok,
        }

    end_date = "2026-11-30" if include_provisional else "2026-08-31"
    print(
        f"[clean] Provisional quality gate: include_provisional={include_provisional}, "
        f"end_date={end_date}, details={prov_checks}"
    )

    # Always trim service-day rollover rows past end_date (e.g. 2026-12-01 00..02 from 2026-11-30 h24-26)
    rollover_od_mask = od_all["date"] > end_date
    rollover_ht_mask = ht_all["date"] > end_date
    boundary_rollover_inter_exits = int(od_all.loc[rollover_od_mask, "exits"].sum())
    boundary_rollover_total_exits = int(ht_all.loc[rollover_ht_mask, "total_exits"].sum())
    boundary_rollover_rows = int(rollover_od_mask.sum())
    if boundary_rollover_total_exits > 0:
        print(
            f"[clean] Trimmed {boundary_rollover_total_exits:,} post-{end_date} rollover exits "
            f"(interstation={boundary_rollover_inter_exits:,}, rows={boundary_rollover_rows:,})"
        )

    od_model = od_all.loc[~rollover_od_mask].copy()
    ht_model = ht_all.loc[~rollover_ht_mask].copy()

    # Build annual rollups for 2025 & 2026 to match 2019-2024 schema
    def _rollup_year(yr_prefix: str, include_prov: bool = True) -> dict:
        sel = [
            m for m in monthly_audits
            if m["label"].startswith(yr_prefix) and (include_prov or not m["provisional"])
        ]
        return {
            "label": yr_prefix,
            "raw_rows": sum(m["raw_rows"] for m in sel),
            "null_rows": sum(m["null_rows"] for m in sel),
            "zero_exit_rows": sum(m["zero_exit_rows"] for m in sel),
            "negative_exit_rows": sum(m["negative_exit_rows"] for m in sel),
            "hour_24_rows": sum(m["hour_24_rows"] for m in sel),
            "hour_24_plus_exits": sum(m["hour_24_plus_exits"] for m in sel),
            "raw_total_exits": sum(m["raw_total_exits"] for m in sel),
            "self_trip_rows": sum(m["self_trip_rows"] for m in sel),
            "self_trip_exits": sum(m["self_trip_exits"] for m in sel),
            "interstation_exits": sum(m["interstation_exits"] for m in sel),
            "unique_dates": int(ht_model.loc[ht_model["dt"].dt.year == int(yr_prefix), "date"].nunique()),
            "min_date": min(m["min_date"] for m in sel),
            "max_date": min(end_date, max(m["max_date"] for m in sel)),
            "positive_rows": sum(m["positive_rows"] for m in sel),
            "months_included": len(sel),
            "has_provisional": any(m["provisional"] for m in sel),
            "format": "monthly_zip_header_bom",
        }

    yearly_audits.append(_rollup_year("2025", True))
    yearly_audits.append(_rollup_year("2026", include_provisional))

    # Save parquet artifacts
    od_model.to_parquet(PROCESSED_PARQUET_DIR / "od_hourly_2023_2026.parquet", index=False)
    ht_model[["date", "hour", "total_exits", "interstation_exits", "self_exits", "provisional"]].to_parquet(
        PROCESSED_PARQUET_DIR / "hourly_totals_2023_2026.parquet", index=False
    )

    audit_bundle = {
        "include_provisional_2026_09_11": include_provisional,
        "model_start_date": "2023-01-01",
        "model_end_date": end_date,
        "duplicate_od_keys_merged": int(n_dedup_merged),
        "boundary_rollover_interstation_exits": boundary_rollover_inter_exits,
        "boundary_rollover_total_exits": boundary_rollover_total_exits,
        "boundary_rollover_rows": boundary_rollover_rows,
        "provisional_checks": prov_checks,
        "yearly_model_audits": yearly_audits,
        "monthly_model_audits": monthly_audits,
    }
    print(f"[clean] Modeling O-D saved: {len(od_model):,} interstation rows in {time.time()-t0:.1f}s")
    return od_model, ht_model, audit_bundle


def build_exogenous_hourly(end_date: str, ht_model: pd.DataFrame) -> pd.DataFrame:
    """Create continuous hourly timeline 2023-01-01..end_date with weather, holidays & cycles."""
    ensure_dirs()
    start_ts = pd.Timestamp("2023-01-01 00:00:00")
    end_ts = pd.Timestamp(f"{end_date} 23:00:00")
    idx = pd.date_range(start_ts, end_ts, freq="h")

    exo = pd.DataFrame({"timestamp": idx})
    exo["date"] = exo["timestamp"].dt.strftime("%Y-%m-%d")
    exo["hour"] = exo["timestamp"].dt.hour.astype("int8")
    exo["day_of_week"] = exo["timestamp"].dt.dayofweek.astype("int8")  # Mon=0 .. Sun=6
    exo["month"] = exo["timestamp"].dt.month.astype("int8")
    exo["year"] = exo["timestamp"].dt.year.astype("int16")
    exo["is_weekend"] = (exo["day_of_week"] >= 5).astype("int8")

    # California holidays
    ca_hol = holidays.US(subdiv="CA", years=[2023, 2024, 2025, 2026])
    hol_dates = {d.strftime("%Y-%m-%d"): name for d, name in ca_hol.items()}
    exo["holiday_name"] = exo["date"].map(hol_dates).fillna("")
    exo["is_holiday"] = (exo["holiday_name"] != "").astype("int8")

    # Cyclical temporal encodings
    exo["hour_sin"] = np.sin(2 * np.pi * exo["hour"] / 24.0)
    exo["hour_cos"] = np.cos(2 * np.pi * exo["hour"] / 24.0)
    exo["dow_sin"] = np.sin(2 * np.pi * exo["day_of_week"] / 7.0)
    exo["dow_cos"] = np.cos(2 * np.pi * exo["day_of_week"] / 7.0)
    exo["month_sin"] = np.sin(2 * np.pi * (exo["month"] - 1) / 12.0)
    exo["month_cos"] = np.cos(2 * np.pi * (exo["month"] - 1) / 12.0)

    # Merge Open-Meteo hourly weather
    weather = pd.read_csv(RAW_WEATHER_DIR / "weather_bay_area_2023_2026.csv")
    weather["timestamp"] = pd.to_datetime(weather["time"])
    w_cols = ["timestamp", "temp_c", "precip_mm_mean", "precip_mm_max", "rain_mm_mean", "wind_kmh_mean"]
    exo = exo.merge(weather[w_cols], on="timestamp", how="left")
    # Fill any rare DST gap cleanly
    for c in ["temp_c", "precip_mm_mean", "precip_mm_max", "rain_mm_mean", "wind_kmh_mean"]:
        exo[c] = exo[c].interpolate(method="linear").bfill().ffill()
    exo["is_rainy"] = (exo["precip_mm_mean"] >= RAINY_HOUR_MM).astype("int8")

    # Merge observed system hourly totals (0 for closed hours!)
    obs = ht_model[["date", "hour", "total_exits", "interstation_exits", "self_exits"]].copy()
    exo = exo.merge(obs, on=["date", "hour"], how="left")
    for c in ["total_exits", "interstation_exits", "self_exits"]:
        exo[c] = exo[c].fillna(0).astype("int64")

    # Standard BART operating hours flag (weekday 5-23 & 0; Sat 6-23 & 0; Sun 8-23 & 0)
    h = exo["hour"]
    dow = exo["day_of_week"]
    exo["is_operating_hour"] = np.where(
        dow < 5,
        ((h >= 5) | (h == 0)),
        np.where(dow == 5, ((h >= 6) | (h == 0)), ((h >= 8) | (h == 0))),
    ).astype("int8")
    exo["is_zero_ridership_hour"] = (exo["total_exits"] == 0).astype("int8")

    exo.to_parquet(PROCESSED_PARQUET_DIR / "exogenous_hourly.parquet", index=False)
    print(
        f"[clean] Exogenous hourly timeline saved: {len(exo):,} hours "
        f"({exo['date'].min()} -> {exo['date'].max()}), "
        f"zero_hours={int(exo['is_zero_ridership_hour'].sum()):,} "
        f"({100*exo['is_zero_ridership_hour'].mean():.2f}%)"
    )
    return exo


def run_clean_and_map() -> None:
    meta = build_station_metadata()
    valid_stations = set(meta["station_code"].tolist())

    _, covid_audits = process_covid_historical(valid_stations)
    _, ht_model, audit_bundle = process_modeling_od(valid_stations)
    exo = build_exogenous_hourly(audit_bundle["model_end_date"], ht_model)

    audit_bundle["covid_historical_audits"] = covid_audits
    audit_bundle["continuous_timeline_hours"] = int(len(exo))
    audit_bundle["zero_ridership_hours"] = int(exo["is_zero_ridership_hour"].sum())
    audit_bundle["zero_ridership_pct"] = round(float(100 * exo["is_zero_ridership_hour"].mean()), 2)
    audit_bundle["weather_missing_after_fill"] = int(
        exo[["temp_c", "precip_mm_mean", "wind_kmh_mean"]].isna().sum().sum()
    )
    (PROCESSED_META_DIR / "od_audit_stats.json").write_text(
        json.dumps(audit_bundle, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    run_clean_and_map()
