"""Idempotent downloader for BART Hourly O-D (2019-2026), GTFS Static, and Open-Meteo weather."""
from __future__ import annotations

import gzip
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Tuple

import pandas as pd
import requests

from src.config import (
    GTFS_URL,
    OD_ANNUAL_GZ_FILES,
    OD_MONTHLY_ZIP_ALL,
    OPEN_METEO_URL,
    RAW_GTFS_DIR,
    RAW_GTFS_EXTRACTED,
    RAW_OD_DIR,
    RAW_WEATHER_DIR,
    RIDERSHIP_BASE_URL,
    WEATHER_END_DATE,
    WEATHER_LOCATIONS,
    WEATHER_START_DATE,
    WEATHER_TIMEZONE,
    WEATHER_VARS,
    ensure_dirs,
)

HEADERS = {"User-Agent": "Mozilla/5.0 (BART-Research-Pipeline/1.0)"}


def _is_valid_archive(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    name = path.name[:-5] if path.name.endswith(".part") else path.name
    try:
        if name.endswith(".gz"):
            with gzip.open(path, "rb") as f:
                f.read(256)
            return True
        if name.endswith(".zip"):
            with zipfile.ZipFile(path, "r") as zf:
                return len(zf.namelist()) > 0
    except Exception:
        return False
    return False


def _download_file(url: str, dest: Path, retries: int = 3) -> Tuple[str, str, int]:
    """Download URL to dest with atomic temp file and archive integrity check."""
    if _is_valid_archive(dest):
        return (dest.name, "cached", dest.stat().st_size)

    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 16):
                        if chunk:
                            f.write(chunk)
            if not _is_valid_archive(tmp):
                raise RuntimeError(f"Downloaded archive failed integrity check: {dest.name}")
            tmp.replace(dest)
            return (dest.name, "downloaded", dest.stat().st_size)
        except Exception as e:
            last_err = e
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to download {url} after {retries} retries: {last_err}")


def download_od_files(max_workers: int = 6) -> list[dict]:
    """Download all 2019-2024 annual .csv.gz and 2025-2026 monthly .zip O-D files."""
    ensure_dirs()
    tasks = []
    for fname in list(OD_ANNUAL_GZ_FILES.values()) + list(OD_MONTHLY_ZIP_ALL):
        tasks.append((RIDERSHIP_BASE_URL + fname, RAW_OD_DIR / fname))

    results = []
    t0 = time.time()
    print(f"[download] Fetching {len(tasks)} BART O-D files from {RIDERSHIP_BASE_URL} ...")
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_map = {ex.submit(_download_file, url, dest): (url, dest) for url, dest in tasks}
        for fut in as_completed(fut_map):
            name, status, nbytes = fut.result()
            results.append({"file": name, "status": status, "bytes": nbytes})
    n_dl = sum(1 for r in results if r["status"] == "downloaded")
    n_ca = sum(1 for r in results if r["status"] == "cached")
    tot_mb = sum(r["bytes"] for r in results) / (1024 * 1024)
    print(
        f"[download] O-D done in {time.time()-t0:.1f}s: "
        f"{n_dl} downloaded, {n_ca} cached, total {tot_mb:.1f} MB"
    )
    return sorted(results, key=lambda x: x["file"])


def download_gtfs() -> Path:
    """Download and extract BART GTFS Static feed directly into RAW_GTFS_DIR (removes temp zip)."""
    ensure_dirs()
    if (RAW_GTFS_DIR / "stops.txt").exists() and (RAW_GTFS_DIR / "stop_times.txt").exists():
        print(f"[download] GTFS already extracted in {RAW_GTFS_DIR}")
        return RAW_GTFS_DIR

    zip_path = RAW_GTFS_DIR / "google_transit.zip"
    name, status, nbytes = _download_file(GTFS_URL, zip_path)
    print(f"[download] GTFS {name}: {status} ({nbytes/1024:.1f} KB)")

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_GTFS_DIR)
        files = zf.namelist()
    zip_path.unlink(missing_ok=True)
    print(f"[download] Extracted {len(files)} GTFS files to {RAW_GTFS_DIR} (removed temp zip)")
    return RAW_GTFS_DIR


def _fetch_open_meteo_location(loc_key: str, meta: dict) -> pd.DataFrame:
    params = {
        "latitude": meta["lat"],
        "longitude": meta["lon"],
        "start_date": WEATHER_START_DATE,
        "end_date": WEATHER_END_DATE,
        "hourly": WEATHER_VARS,
        "timezone": WEATHER_TIMEZONE,
    }
    r = requests.get(OPEN_METEO_URL, params=params, headers=HEADERS, timeout=60)
    r.raise_for_status()
    data = r.json()

    hourly = data["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    # Open-Meteo in local timezone may emit duplicate row on fall-back DST; deduplicate cleanly
    df = df.groupby("time", as_index=False).mean(numeric_only=True)
    rename_map = {
        c: f"{c}_{loc_key}" for c in df.columns if c != "time"
    }
    df = df.rename(columns=rename_map)
    print(f"[download] Weather {meta['name']} ({loc_key}): downloaded, {len(df)} hourly rows")
    return df


def download_weather() -> Path:
    """Download Open-Meteo Historical hourly weather for SF and Oakland and combine."""
    ensure_dirs()
    out_csv = RAW_WEATHER_DIR / "weather_bay_area_2023_2026.csv"
    if out_csv.exists() and out_csv.stat().st_size > 10000:
        print(f"[download] Combined weather cached: {out_csv}")
        return out_csv

    dfs = []
    for key, meta in WEATHER_LOCATIONS.items():
        dfs.append(_fetch_open_meteo_location(key, meta))

    merged = dfs[0].merge(dfs[1], on="time", how="outer").sort_values("time").reset_index(drop=True)
    # Corridor aggregates across SF & Oakland
    merged["temp_c"] = merged[["temperature_2m_sf", "temperature_2m_oak"]].mean(axis=1)
    merged["precip_mm_mean"] = merged[["precipitation_sf", "precipitation_oak"]].mean(axis=1)
    merged["precip_mm_max"] = merged[["precipitation_sf", "precipitation_oak"]].max(axis=1)
    merged["rain_mm_mean"] = merged[["rain_sf", "rain_oak"]].mean(axis=1)
    merged["wind_kmh_mean"] = merged[["wind_speed_10m_sf", "wind_speed_10m_oak"]].mean(axis=1)
    merged["weather_code_sf"] = merged["weather_code_sf"].round()
    merged["weather_code_oak"] = merged["weather_code_oak"].round()
    merged.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"[download] Combined weather saved: {out_csv} ({len(merged)} rows)")
    return out_csv


def download_all() -> None:
    download_od_files()
    download_gtfs()
    download_weather()


if __name__ == "__main__":
    download_all()
