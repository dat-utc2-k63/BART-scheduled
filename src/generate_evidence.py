"""Generate publication-ready evidence tables (.csv/.md) and 300-DPI charts (.png) for Step 1."""
from __future__ import annotations

import json
from pathlib import Path

import holidays
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from scipy import stats

from src.config import (
    EVIDENCE_DIR,
    EVIDENCE_FIGURES_DIR,
    EVIDENCE_TABLES_DIR,
    LINE_COLORS,
    PROCESSED_META_DIR,
    PROCESSED_PARQUET_DIR,
    PROCESSED_TENSORS_DIR,
    RAINY_DAY_LIGHT_MM,
    RAINY_DAY_MOD_MM,
    TEST_START,
    TRAIN_END,
    VAL_END,
    VAL_START,
    YELLOW_EBART_EXTENSION,
    YELLOW_HEAVY_RAIL_SEQ_S,
    YELLOW_MLBR_EXTENSION,
    ensure_dirs,
)

# Clean typography supporting Vietnamese diacritics on Windows/Linux
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#FCFCFD",
        "savefig.dpi": 300,
    }
)


def _df_to_md(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in headers) + " |")
    return "\n".join(lines) + "\n"


def _compute_dataset_overview(audit: dict, covid_daily: pd.DataFrame, exo: pd.DataFrame) -> Tuple_ret:
    ca_hol = set(holidays.US(subdiv="CA", years=list(range(2019, 2027))).keys())

    # 2019 pre-COVID baseline average weekday exits
    cd = covid_daily.copy()
    cd["is_wk"] = cd["date"].dt.dayofweek < 5
    cd["is_hol"] = cd["date"].dt.date.isin(ca_hol)
    wk2019 = cd[(cd["year"] == 2019) & (cd["is_wk"]) & (~cd["is_hol"])]["exits"].mean()

    rows = []
    for a in audit["covid_historical_audits"]:
        yr = int(a["label"])
        sub = cd[(cd["year"] == yr) & (cd["is_wk"]) & (~cd["is_hol"])]
        avg_wk = float(sub["exits"].mean())
        rows.append(
            {
                "year": str(yr),
                "phase": "Pre-COVID" if yr == 2019 else "COVID/Recovery (Excluded)",
                "format": a["format"],
                "raw_rows": a["raw_rows"],
                "zero_exit_rows": a["zero_exit_rows"],
                "self_trip_exits": a["self_trip_exits"],
                "total_exits": a["raw_total_exits"],
                "days_covered": a["unique_dates"],
                "avg_weekday_exits": round(avg_wk, 0),
                "pct_of_2019_weekday": round(100.0 * avg_wk / wk2019, 1),
            }
        )

    for a in audit["yearly_model_audits"]:
        yr = int(a["label"])
        sub = exo[(exo["year"] == yr) & (exo["is_weekend"] == 0) & (exo["is_holiday"] == 0)]
        daily_wk = sub.groupby("date")["total_exits"].sum()
        avg_wk = float(daily_wk.mean())
        phase = "Post-COVID (Train)" if yr <= 2024 else ("Post-COVID (Val+Test)" if yr == 2025 else "Post-COVID (Test)")
        if yr == 2026 and a.get("has_provisional"):
            phase = "Post-COVID (Test, incl. Sep-Nov prov)"
        rows.append(
            {
                "year": str(yr),
                "phase": phase,
                "format": a["format"],
                "raw_rows": a["raw_rows"],
                "zero_exit_rows": a["zero_exit_rows"],
                "self_trip_exits": a["self_trip_exits"],
                "total_exits": a["raw_total_exits"],
                "days_covered": a["unique_dates"],
                "avg_weekday_exits": round(avg_wk, 0),
                "pct_of_2019_weekday": round(100.0 * avg_wk / wk2019, 1),
            }
        )

    ov = pd.DataFrame(rows)
    ov.to_csv(EVIDENCE_TABLES_DIR / "dataset_overview.csv", index=False, encoding="utf-8")
    (EVIDENCE_TABLES_DIR / "dataset_overview.md").write_text(_df_to_md(ov), encoding="utf-8")
    return ov, float(wk2019)


Tuple_ret = tuple


def _compute_line_comparison(heavy: pd.DataFrame, F_heavy: np.ndarray, exo: pd.DataFrame) -> pd.DataFrame:
    """Compare all 5 heavy-rail BART lines on volume, peak load, and AM/PM tidal asymmetry."""
    wk = ((exo["is_weekend"] == 0) & (exo["is_holiday"] == 0)).to_numpy()
    hrs = exo["hour"].to_numpy()
    am_mask = wk & np.isin(hrs, [7, 8, 9])
    pm_mask = wk & np.isin(hrs, [16, 17, 18])

    n_wkdays = int(exo.loc[wk, "date"].nunique())
    line_names = ["Yellow", "Red", "Blue", "Green", "Orange"]

    rows = []
    for ln in line_names:
        sub = heavy[heavy["lines"].str.contains(ln)]
        idxs = sub["heavy_edge_idx"].to_numpy()
        dist = sub["distance_km"].to_numpy()

        # Total passenger-km per weekday on segments served by this line (corridor proxy)
        pkm_wkday = float((F_heavy[wk][:, idxs] * dist).sum() / n_wkdays)
        mean_seg_wkday = float(F_heavy[wk][:, idxs].sum(axis=0).mean() / n_wkdays)
        max_hr_p90 = float(np.percentile(F_heavy[wk][:, idxs], 90))
        max_hr_mean_peak = float(F_heavy[am_mask | pm_mask][:, idxs].mean(axis=0).max())

        # Compute max directional asymmetry (ratio of AM peak dominant flow to reverse flow) across bidirectional pairs
        best_am_ratio = 1.0
        best_pm_ratio = 1.0
        best_pair = ""
        best_score = 0.0
        pair_seen = set()
        for _, r in sub.iterrows():
            u, v = r["u"], r["v"]
            if (v, u) in pair_seen:
                continue
            rev = sub[(sub["u"] == v) & (sub["v"] == u)]
            if len(rev) == 0:
                continue
            pair_seen.add((u, v))
            i_fwd = int(r["heavy_edge_idx"])
            i_rev = int(rev.iloc[0]["heavy_edge_idx"])
            am_f, am_r = float(F_heavy[am_mask, i_fwd].mean()), float(F_heavy[am_mask, i_rev].mean())
            pm_f, pm_r = float(F_heavy[pm_mask, i_fwd].mean()), float(F_heavy[pm_mask, i_rev].mean())
            am_ratio = max(am_f, am_r) / max(1.0, min(am_f, am_r))
            pm_ratio = max(pm_f, pm_r) / max(1.0, min(pm_f, pm_r))
            # Check reversal score: AM dominant != PM dominant
            reverses = (am_f > am_r and pm_r > pm_f) or (am_r > am_f and pm_f > pm_r)
            vol = max(am_f, am_r) + max(pm_f, pm_r)
            if reverses and vol > best_score:
                best_score = vol
                best_am_ratio = am_ratio
                best_pm_ratio = pm_ratio
                best_pair = f"{u}<->{v}"

        # Unique stations served by this line (heavy rail only)
        stns = set(sub["u"]).union(set(sub["v"]))
        exclusive_segs = int((sub["num_lines"] == 1).sum())
        exclusive_pkm_wkday = float(
            (F_heavy[wk][:, sub.loc[sub["num_lines"] == 1, "heavy_edge_idx"].to_numpy()]
             * sub.loc[sub["num_lines"] == 1, "distance_km"].to_numpy()).sum() / n_wkdays
        ) if exclusive_segs > 0 else 0.0

        rows.append(
            {
                "line": ln,
                "heavy_rail_stations": len(stns),
                "directed_segments": len(sub),
                "exclusive_directed_segments": exclusive_segs,
                "corridor_pkm_per_weekday": round(pkm_wkday, 0),
                "exclusive_pkm_per_weekday": round(exclusive_pkm_wkday, 0),
                "mean_seg_riders_per_weekday": round(mean_seg_wkday, 0),
                "max_peak_hr_mean_load": round(max_hr_mean_peak, 1),
                "p90_hourly_seg_load": round(max_hr_p90, 1),
                "strongest_tidal_pair": best_pair,
                "am_tidal_ratio": round(best_am_ratio, 2),
                "pm_tidal_ratio": round(best_pm_ratio, 2),
            }
        )

    df = pd.DataFrame(rows).sort_values("exclusive_pkm_per_weekday", ascending=False).reset_index(drop=True)
    df.to_csv(EVIDENCE_TABLES_DIR / "line_comparison.csv", index=False, encoding="utf-8")
    return df


def _compute_yellow_bidirectional_stats(heavy: pd.DataFrame, F_heavy: np.ndarray, exo: pd.DataFrame) -> Tuple_ret:
    wk = ((exo["is_weekend"] == 0) & (exo["is_holiday"] == 0)).to_numpy()
    hrs = exo["hour"].to_numpy()
    e_map = heavy.set_index("edge_id")["heavy_edge_idx"].to_dict()

    periods = {
        "AM_Peak_07_09": [7, 8, 9],
        "Midday_10_14": [10, 11, 12, 13, 14],
        "PM_Peak_16_18": [16, 17, 18],
        "Evening_19_23": [19, 20, 21, 22, 23],
        "Early_05_06": [5, 6],
    }
    key_pairs = [
        ("WOAK", "EMBR", "Transbay Tube (Trunk)"),
        ("ORIN", "ROCK", "Caldecott Tunnel (Yellow-only)"),
        ("ROCK", "MCAR", "Rockridge-MacArthur (Yellow-only)"),
        ("WCRK", "LAFY", "Walnut Creek-Lafayette (Yellow-only)"),
        ("GLEN", "BALB", "SF Trunk (Glen Park-Balboa)"),
        ("SBRN", "SFIA", "SFO Airport Branch"),
    ]
    rows = []
    for u, v, desc in key_pairs:
        eid_s, eid_n = f"{u}->{v}", f"{v}->{u}"
        if eid_s not in e_map or eid_n not in e_map:
            continue
        is_, in_ = e_map[eid_s], e_map[eid_n]
        for pname, phrs in periods.items():
            m = wk & np.isin(hrs, phrs)
            vs = F_heavy[m, is_]
            vn = F_heavy[m, in_]
            rows.append(
                {
                    "corridor": desc,
                    "pair": f"{u}<->{v}",
                    "period": pname,
                    "yellow_s_mean": round(float(vs.mean()), 1),
                    "yellow_s_p90": round(float(np.percentile(vs, 90)), 1),
                    "yellow_n_mean": round(float(vn.mean()), 1),
                    "yellow_n_p90": round(float(np.percentile(vn, 90)), 1),
                    "ratio_S_to_N": round(float(vs.mean() / max(1.0, vn.mean())), 2),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(EVIDENCE_TABLES_DIR / "yellow_line_bidirectional_stats.csv", index=False, encoding="utf-8")

    # Hourly 24h series for key segments
    hr_rows = []
    for hr in range(24):
        m = wk & (hrs == hr)
        for u, v, tag in [("WOAK", "EMBR", "transbay"), ("ORIN", "ROCK", "caldecott")]:
            is_, in_ = e_map[f"{u}->{v}"], e_map[f"{v}->{u}"]
            vs, vn = F_heavy[m, is_], F_heavy[m, in_]
            hr_rows.append(
                {
                    "segment": tag,
                    "hour": hr,
                    "in_mean": float(vs.mean()),
                    "in_p50": float(np.percentile(vs, 50)),
                    "in_p90": float(np.percentile(vs, 90)),
                    "out_mean": float(vn.mean()),
                    "out_p50": float(np.percentile(vn, 50)),
                    "out_p90": float(np.percentile(vn, 90)),
                }
            )
    hr_df = pd.DataFrame(hr_rows)
    return df, hr_df


def _compute_weekday_and_exogenous(exo: pd.DataFrame, yellow_baseline: dict) -> dict:
    daily = exo.groupby(["date", "day_of_week", "is_weekend", "is_holiday", "holiday_name"], as_index=False).agg(
        daily_exits=("total_exits", "sum"),
        daily_precip_mm=("precip_mm_mean", "sum"),
        daily_temp_c=("temp_c", "mean"),
    )
    daily["date_dt"] = pd.to_datetime(daily["date"])

    # Day-of-week stats (excluding CA holidays for pure weekday pattern)
    dow_names = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "CN"]
    dow_en = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    deps_ref = yellow_baseline["daily_departures_transbay_core"]
    gtfs_wk = deps_ref["Weekday"]["Yellow-S"] + deps_ref["Weekday"]["Yellow-N"]
    gtfs_sa = deps_ref["Saturday"]["Yellow-S"] + deps_ref["Saturday"]["Yellow-N"]
    gtfs_su = deps_ref["Sunday"]["Yellow-S"] + deps_ref["Sunday"]["Yellow-N"]

    dow_rows = []
    for d in range(7):
        sub = daily[(daily["day_of_week"] == d) & (daily["is_holiday"] == 0)]
        gtfs_cnt = gtfs_wk if d < 5 else (gtfs_sa if d == 5 else gtfs_su)
        dow_rows.append(
            {
                "dow": d,
                "day_vi": dow_names[d],
                "day_en": dow_en[d],
                "n_days": int(len(sub)),
                "mean_exits": round(float(sub["daily_exits"].mean()), 1),
                "median_exits": round(float(sub["daily_exits"].median()), 1),
                "std_exits": round(float(sub["daily_exits"].std()), 1),
                "q25_exits": round(float(sub["daily_exits"].quantile(0.25)), 1),
                "q75_exits": round(float(sub["daily_exits"].quantile(0.75)), 1),
                "gtfs_yellow_daily_trains": int(gtfs_cnt),
                "riders_per_gtfs_yellow_train_proxy": round(float(sub["daily_exits"].mean() / gtfs_cnt), 1),
            }
        )
    dow_df = pd.DataFrame(dow_rows)

    # Compare Tue-Thu vs Mon vs Fri
    tue_thu_mean = float(daily[(daily["day_of_week"].isin([1, 2, 3])) & (daily["is_holiday"] == 0)]["daily_exits"].mean())
    mon_mean = float(dow_df.loc[0, "mean_exits"])
    fri_mean = float(dow_df.loc[4, "mean_exits"])
    mon_vs_tt_pct = round(100.0 * (mon_mean - tue_thu_mean) / tue_thu_mean, 2)
    fri_vs_tt_pct = round(100.0 * (fri_mean - tue_thu_mean) / tue_thu_mean, 2)

    # Rainy vs Dry weekdays (non-holiday)
    wk_nonhol = daily[(daily["is_weekend"] == 0) & (daily["is_holiday"] == 0)].copy()
    wk_nonhol["rain_bin"] = pd.cut(
        wk_nonhol["daily_precip_mm"],
        bins=[-0.01, RAINY_DAY_LIGHT_MM, RAINY_DAY_MOD_MM, 1e9],
        labels=["Dry (<0.5mm)", "Light (0.5-5mm)", "Mod/Heavy (>5mm)"],
    )
    rain_stats = []
    for b in ["Dry (<0.5mm)", "Light (0.5-5mm)", "Mod/Heavy (>5mm)"]:
        s = wk_nonhol[wk_nonhol["rain_bin"] == b]["daily_exits"]
        rain_stats.append(
            {
                "category": str(b),
                "n_days": int(len(s)),
                "mean_exits": round(float(s.mean()), 1),
                "median_exits": round(float(s.median()), 1),
                "std_exits": round(float(s.std()), 1),
            }
        )
    dry_vals = wk_nonhol[wk_nonhol["daily_precip_mm"] < RAINY_DAY_LIGHT_MM]["daily_exits"]
    wet_vals = wk_nonhol[wk_nonhol["daily_precip_mm"] >= RAINY_DAY_LIGHT_MM]["daily_exits"]
    heavy_vals = wk_nonhol[wk_nonhol["daily_precip_mm"] >= RAINY_DAY_MOD_MM]["daily_exits"]
    t_wet, p_wet = stats.ttest_ind(wet_vals, dry_vals, equal_var=False)
    u_wet, pu_wet = stats.mannwhitneyu(wet_vals, dry_vals, alternative="two-sided")
    t_hvy, p_hvy = stats.ttest_ind(heavy_vals, dry_vals, equal_var=False)

    # Holiday vs Normal Weekday
    hol_wk = daily[(daily["is_weekend"] == 0) & (daily["is_holiday"] == 1)]
    t_hol, p_hol = stats.ttest_ind(hol_wk["daily_exits"], wk_nonhol["daily_exits"], equal_var=False)
    u_hol, pu_hol = stats.mannwhitneyu(hol_wk["daily_exits"], wk_nonhol["daily_exits"], alternative="two-sided")

    named_hols = (
        daily[daily["is_holiday"] == 1]
        .groupby("holiday_name", as_index=False)
        .agg(n_days=("date", "count"), mean_exits=("daily_exits", "mean"))
        .sort_values("mean_exits")
    )

    # Save combined CSV
    exo_rows = []
    for _, r in dow_df.iterrows():
        exo_rows.append({"group": "day_of_week", "label": r["day_en"], "n_days": r["n_days"], "mean_exits": r["mean_exits"], "std_exits": r["std_exits"], "gtfs_yellow_trains": r["gtfs_yellow_daily_trains"]})
    for rs in rain_stats:
        exo_rows.append({"group": "rain_weekday", "label": rs["category"], "n_days": rs["n_days"], "mean_exits": rs["mean_exits"], "std_exits": rs["std_exits"], "gtfs_yellow_trains": gtfs_wk})
    exo_rows.append({"group": "holiday", "label": "CA Holiday (Weekday)", "n_days": int(len(hol_wk)), "mean_exits": round(float(hol_wk["daily_exits"].mean()), 1), "std_exits": round(float(hol_wk["daily_exits"].std()), 1), "gtfs_yellow_trains": None})
    pd.DataFrame(exo_rows).to_csv(EVIDENCE_TABLES_DIR / "weekday_and_exogenous_stats.csv", index=False, encoding="utf-8")

    return {
        "dow_df": dow_df,
        "daily_df": daily,
        "rain_stats": rain_stats,
        "named_hols": named_hols,
        "summary": {
            "tue_thu_mean": round(tue_thu_mean, 1),
            "mon_mean": round(mon_mean, 1),
            "fri_mean": round(fri_mean, 1),
            "mon_vs_tue_thu_pct": mon_vs_tt_pct,
            "fri_vs_tue_thu_pct": fri_vs_tt_pct,
            "dry_weekday_mean": round(float(dry_vals.mean()), 1),
            "dry_weekday_n": int(len(dry_vals)),
            "rainy_weekday_mean": round(float(wet_vals.mean()), 1),
            "rainy_weekday_n": int(len(wet_vals)),
            "rainy_vs_dry_pct": round(100.0 * (wet_vals.mean() - dry_vals.mean()) / dry_vals.mean(), 2),
            "rainy_welch_t": round(float(t_wet), 3),
            "rainy_welch_p": float(p_wet),
            "rainy_mwu_p": float(pu_wet),
            "heavy_rain_mean": round(float(heavy_vals.mean()), 1),
            "heavy_rain_n": int(len(heavy_vals)),
            "heavy_rain_vs_dry_pct": round(100.0 * (heavy_vals.mean() - dry_vals.mean()) / dry_vals.mean(), 2),
            "heavy_rain_welch_p": float(p_hvy),
            "holiday_weekday_mean": round(float(hol_wk["daily_exits"].mean()), 1),
            "holiday_weekday_n": int(len(hol_wk)),
            "normal_weekday_mean": round(float(wk_nonhol["daily_exits"].mean()), 1),
            "holiday_vs_normal_pct": round(100.0 * (hol_wk["daily_exits"].mean() - wk_nonhol["daily_exits"].mean()) / wk_nonhol["daily_exits"].mean(), 2),
            "holiday_welch_t": round(float(t_hol), 3),
            "holiday_welch_p": float(p_hol),
            "holiday_mwu_p": float(pu_hol),
            "gtfs_yellow_daily_trains": {"weekday": gtfs_wk, "saturday": gtfs_sa, "sunday": gtfs_su},
        },
    }


def _plot_fig1_network(stn_meta: pd.DataFrame, edges: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 11.0))
    ax.set_facecolor("#F6F8FB")

    # Draw non-Yellow heavy rail first
    seen_undir = set()
    for _, r in edges.iterrows():
        key = tuple(sorted([r["u"], r["v"]]))
        if key in seen_undir:
            continue
        seen_undir.add(key)
        lines = str(r["lines"]).split("|")
        subsys = r["subsystem"]
        xs = [r["u_lon"], r["v_lon"]]
        ys = [r["u_lat"], r["v_lat"]]

        if subsys == "ebart":
            ax.plot(xs, ys, color="#B8860B", linestyle="--", linewidth=2.6, zorder=3)
        elif subsys == "oak_apm":
            ax.plot(xs, ys, color=LINE_COLORS["Grey"], linestyle="--", linewidth=2.6, zorder=3)
        elif "Yellow" in lines:
            # Draw bold black casing + bright gold Yellow Line on top
            ax.plot(xs, ys, color="#222222", linewidth=6.2, solid_capstyle="round", zorder=4)
            ax.plot(xs, ys, color=LINE_COLORS["Yellow"], linewidth=4.0, solid_capstyle="round", zorder=5)
        else:
            # Primary color for non-Yellow shared edges
            col = LINE_COLORS.get(lines[0], "#555555")
            ax.plot(xs, ys, color=col, linewidth=2.8, alpha=0.82, solid_capstyle="round", zorder=2)

    # Stations
    for _, s in stn_meta.iterrows():
        if s["subsystem"] == "ebart":
            ax.scatter(s["lon"], s["lat"], s=58, facecolor="white", edgecolor="#B8860B", linewidth=2.0, zorder=6)
        elif s["subsystem"] == "oak_apm":
            ax.scatter(s["lon"], s["lat"], s=58, facecolor="white", edgecolor=LINE_COLORS["Grey"], linewidth=2.0, zorder=6)
        elif s["is_yellow"]:
            ax.scatter(s["lon"], s["lat"], s=72, facecolor="#FFE066", edgecolor="#1A1A1A", linewidth=1.6, zorder=7)
        else:
            ax.scatter(s["lon"], s["lat"], s=42, facecolor="white", edgecolor="#333333", linewidth=1.1, zorder=6)

    # Carefully placed non-overlapping annotations for major stations
    label_offsets = {
        "ANTC": (7, 4), "PCTR": (7, -11), "PITT": (7, 5), "CONC": (7, 2),
        "WCRK": (7, 0), "ORIN": (7, 4), "ROCK": (0, 9), "MCAR": (-48, 4),
        "WOAK": (7, -14), "EMBR": (-40, 12), "POWL": (-48, -10), "DALY": (8, -4),
        "SFIA": (7, -4), "MLBR": (-46, -10), "RICH": (-42, 0), "DBRK": (7, 2),
        "COLS": (-42, -10), "OAKL": (-46, -12), "DUBL": (7, 2), "BERY": (7, -4),
    }
    coords = stn_meta.set_index("station_code")
    for code, (dx, dy) in label_offsets.items():
        if code not in coords.index:
            continue
        r = coords.loc[code]
        weight = "bold" if code in {"PITT", "WOAK", "EMBR", "SFIA", "MLBR", "ANTC", "OAKL", "MCAR"} else "normal"
        ax.annotate(
            f"{code}",
            xy=(r["lon"], r["lat"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.6 if weight == "bold" else 7.9,
            fontweight=weight,
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.86),
            zorder=8,
        )

    # Transbay Tube callout pointing cleanly to mid-bay segment
    ax.annotate(
        "Đường hầm\nTransbay Tube",
        xy=(-122.345, 37.800),
        xytext=(-122.495, 37.875),
        fontsize=9,
        fontweight="bold",
        color="#8A6100",
        arrowprops=dict(arrowstyle="->", color="#8A6100", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF8D6", ec="#B8860B", alpha=0.95),
        zorder=9,
    )

    yellow_handle = Line2D(
        [0], [0],
        color=LINE_COLORS["Yellow"],
        lw=3.8,
        path_effects=[pe.Stroke(linewidth=6.2, foreground="#222222"), pe.Normal()],
        label="Tuyến Yellow (core tối ưu: PITT↔SFIA)",
    )
    legend_elems = [
        yellow_handle,
        Line2D([0], [0], color=LINE_COLORS["Red"], lw=2.8, label="Tuyến Red"),
        Line2D([0], [0], color=LINE_COLORS["Blue"], lw=2.8, label="Tuyến Blue"),
        Line2D([0], [0], color=LINE_COLORS["Green"], lw=2.8, label="Tuyến Green"),
        Line2D([0], [0], color=LINE_COLORS["Orange"], lw=2.8, label="Tuyến Orange"),
        Line2D([0], [0], color="#B8860B", lw=2.4, ls="--", label="Nhánh phụ eBART (tách khỏi MILP)"),
        Line2D([0], [0], color=LINE_COLORS["Grey"], lw=2.4, ls="--", label="Nhánh phụ OAK APM (tách khỏi MILP)"),
    ]
    ax.legend(handles=legend_elems, loc="lower left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.8)

    xmin, xmax = stn_meta["lon"].min(), stn_meta["lon"].max()
    ymin, ymax = stn_meta["lat"].min(), stn_meta["lat"].max()
    ax.set_xlim(xmin - 0.045, xmax + 0.045)
    ax.set_ylim(ymin - 0.03, ymax + 0.035)

    ax.set_title(
        "Đồ thị mạng lưới BART theo tọa độ thực (50 ga GTFS → 47 ga heavy-rail)",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Kinh độ (Longitude)", fontsize=10.5)
    ax.set_ylabel("Vĩ độ (Latitude)", fontsize=10.5)
    ax.set_aspect(1.0 / np.cos(np.radians(37.75)))
    fig.tight_layout()
    fig.savefig(EVIDENCE_FIGURES_DIR / "fig1_bart_network_map.png", bbox_inches="tight")
    plt.close(fig)


def _plot_fig2_tidal(hr_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.9), sharey=False)

    configs = [
        (axes[0], "transbay", "Đoạn WOAK ↔ EMBR (Transbay Tube — lõi chung)", "Vào SF (S)", "Ra East Bay (N)"),
        (axes[1], "caldecott", "Đoạn ORIN ↔ ROCK (Caldecott Tunnel — độc quyền Yellow)", "Vào SF (S)", "Ra East Bay (N)"),
    ]
    for ax, seg_tag, title, lbl_in, lbl_out in configs:
        sub = hr_df[hr_df["segment"] == seg_tag].sort_values("hour")
        h = sub["hour"].to_numpy()
        ax.plot(h, sub["in_mean"], color="#D97706", lw=2.6, marker="o", ms=4, label=f"Hướng {lbl_in} (Mean)")
        ax.fill_between(h, sub["in_p50"], sub["in_p90"], color="#F59E0B", alpha=0.24, label=f"Hướng {lbl_in} (P50–P90)")
        ax.plot(h, sub["out_mean"], color="#1D4ED8", lw=2.6, marker="s", ms=4, label=f"Hướng {lbl_out} (Mean)")
        ax.fill_between(h, sub["out_p50"], sub["out_p90"], color="#3B82F6", alpha=0.22, label=f"Hướng {lbl_out} (P50–P90)")

        ax.axvspan(7, 9, color="#FEF3C7", alpha=0.55, zorder=0)
        ax.axvspan(16, 18, color="#DBEAFE", alpha=0.55, zorder=0)
        y_top = max(sub["in_p90"].max(), sub["out_p90"].max()) * 1.24
        ax.text(8, y_top * 0.96, "AM Peak\n(7h–9h)", ha="center", va="top", fontsize=8.6, color="#92400E", fontweight="bold")
        ax.text(17, y_top * 0.96, "PM Peak\n(16h–18h)", ha="center", va="top", fontsize=8.6, color="#1E40AF", fontweight="bold")

        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=10)
        ax.set_xlabel("Giờ trong ngày (theo giờ ra khỏi cổng — Exit Hour)", fontsize=9.8)
        ax.set_ylabel("Lưu lượng hành khách (người/giờ)", fontsize=9.8)
        ax.set_xticks(range(0, 24, 2))
        ax.set_xlim(-0.3, 23.3)
        ax.set_ylim(0, y_top)

    h0, l0 = axes[0].get_legend_handles_labels()
    fig.legend(
        h0, l0, loc="upper center", bbox_to_anchor=(0.5, 0.935),
        ncol=4, frameon=True, facecolor="white", framealpha=0.95, fontsize=9.0,
    )
    fig.suptitle(
        "Hiệu ứng luồng khách 'thủy triều' 2 chiều tuyến Yellow (ngày thường 2023–2026)",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.875])
    fig.savefig(EVIDENCE_FIGURES_DIR / "fig2_yellow_tidal_flow_24h.png", bbox_inches="tight")
    plt.close(fig)


def _plot_fig3_weekday_vs_gtfs(exo_pack: dict) -> None:
    dow_df = exo_pack["dow_df"]
    x = np.arange(len(dow_df))
    means = dow_df["mean_exits"].to_numpy() / 1000.0
    yerr_lo = (dow_df["mean_exits"] - dow_df["q25_exits"]).to_numpy() / 1000.0
    yerr_hi = (dow_df["q75_exits"] - dow_df["mean_exits"]).to_numpy() / 1000.0
    gtfs_trains = dow_df["gtfs_yellow_daily_trains"].to_numpy()

    colors = ["#F59E0B", "#B45309", "#B45309", "#B45309", "#F59E0B", "#64748B", "#94A3B8"]
    txt_colors = ["#111111", "white", "white", "white", "#111111", "white", "#111111"]
    fig, ax1 = plt.subplots(figsize=(10.8, 5.9))

    ax1.bar(x, means, width=0.58, color=colors, edgecolor="#222222", linewidth=0.9, zorder=3, label="Lưu lượng TB (IQR q25–q75)")
    ax1.errorbar(x, means, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#111111", capsize=5, lw=1.4, zorder=4)

    for i, m in enumerate(means):
        ax1.text(
            i, m * 0.50, f"{m:.1f}k",
            ha="center", va="center", fontsize=9.4, fontweight="bold",
            color=txt_colors[i], zorder=5,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(dow_df["day_vi"].tolist(), fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Tổng lượt khách hệ thống / ngày (nghìn người)", fontsize=10.5, color="#1F2937")
    ax1.set_ylim(0, max(means + yerr_hi) * 1.36)

    ax2 = ax1.twinx()
    ax2.plot(x, gtfs_trains, color="#DC2626", lw=2.8, marker="D", ms=7, linestyle="-", zorder=6, label="Số chuyến Yellow GTFS/ngày (2 chiều)")
    ax2.set_ylabel("Số chuyến tàu Yellow theo lịch GTFS (chuyến/ngày)", fontsize=10.5, color="#DC2626")
    ax2.tick_params(axis="y", labelcolor="#DC2626")
    ax2.set_ylim(0, max(gtfs_trains) * 1.36)
    ax2.grid(False)

    # Annotate Mon/Fri vs Tue-Thu gap cleanly above everything
    s = exo_pack["summary"]
    ax1.annotate(
        f"Thứ 2 ({s['mon_vs_tue_thu_pct']:+.1f}%) & Thứ 6 ({s['fri_vs_tue_thu_pct']:+.1f}%) so với T3–T5,\nnhưng GTFS vẫn cố định {int(gtfs_trains[0])} chuyến/ngày!",
        xy=(0, means[0] + yerr_hi[0] + 2.0),
        xytext=(2.1, max(means + yerr_hi) * 1.18),
        ha="center",
        fontsize=9.0,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FEE2E2", ec="#DC2626", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3, connectionstyle="arc3,rad=0.12"),
        zorder=7,
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=9.0)

    ax1.set_title(
        "Biến động lưu lượng theo thứ trong tuần so với lịch tàu cứng GTFS (2023–2026, trừ ngày lễ)",
        fontsize=12.8,
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    fig.savefig(EVIDENCE_FIGURES_DIR / "fig3_weekday_variation_vs_gtfs.png", bbox_inches="tight")
    plt.close(fig)


def _plot_fig4_weather_holiday(exo_pack: dict) -> None:
    s = exo_pack["summary"]
    rain_stats = exo_pack["rain_stats"]
    named_hols = exo_pack["named_hols"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel (a): Rain bins
    ax = axes[0]
    labels = ["Khô ráo\n(<0.5 mm)", "Mưa nhẹ\n(0.5–5 mm)", "Mưa vừa/lớn\n(>5 mm)"]
    vals = [r["mean_exits"] / 1000.0 for r in rain_stats]
    ns = [r["n_days"] for r in rain_stats]
    cols = ["#F59E0B", "#38BDF8", "#1D4ED8"]
    bars = ax.bar(range(3), vals, width=0.58, color=cols, edgecolor="#222222", lw=0.9)
    for i, (v, n) in enumerate(zip(vals, ns)):
        pct = 0.0 if i == 0 else (100.0 * (v - vals[0]) / vals[0])
        lbl = f"{v:.1f}k\n(n={n})" if i == 0 else f"{v:.1f}k ({pct:+.1f}%)\n(n={n})"
        ax.text(i, v + 3.5, lbl, ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Lượt khách ngày thường / ngày (nghìn người)", fontsize=10)
    ax.set_ylim(0, max(vals) * 1.24)
    p_txt = f"p = {s['rainy_welch_p']:.2e}" if s["rainy_welch_p"] < 0.001 else f"p = {s['rainy_welch_p']:.4f}"
    ax.set_title(f"(a) Ảnh hưởng mưa tới ngày thường\n(Mưa vs Khô: {s['rainy_vs_dry_pct']:+.1f}%, Welch {p_txt})", fontsize=11, fontweight="bold", pad=10)

    # Panel (b): Normal weekday vs named CA holidays
    ax = axes[1]
    top_hols = named_hols.copy()
    hol_labels = ["Ngày thường\n(bình thường)"] + [h.replace(" (observed)", "*") for h in top_hols["holiday_name"].tolist()]
    hol_vals = [s["normal_weekday_mean"] / 1000.0] + (top_hols["mean_exits"].to_numpy() / 1000.0).tolist()
    y_pos = np.arange(len(hol_labels))
    h_colors = ["#10B981"] + ["#EF4444"] * (len(hol_labels) - 1)
    ax.barh(y_pos, hol_vals, color=h_colors, edgecolor="#222222", lw=0.7, height=0.68)
    for i, v in enumerate(hol_vals):
        ax.text(v + 2.0, i, f"{v:.1f}k", va="center", fontsize=7.8, fontweight="bold" if i == 0 else "normal")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(hol_labels, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("Tổng lượt khách / ngày (nghìn người)", fontsize=10)
    ax.set_xlim(0, max(hol_vals) * 1.20)
    ph_txt = f"p = {s['holiday_welch_p']:.2e}" if s["holiday_welch_p"] < 0.001 else f"p = {s['holiday_welch_p']:.4f}"
    ax.set_title(f"(b) Ngày lễ California vs Ngày thường\n(Lễ TB: {s['holiday_vs_normal_pct']:+.1f}%, Welch {ph_txt})", fontsize=11, fontweight="bold", pad=10)

    fig.suptitle(
        "Tác động của biến ngoại sinh (thời tiết mưa & ngày lễ California) tới nhu cầu BART (2023–2026)",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(EVIDENCE_FIGURES_DIR / "fig4_weather_holiday_impact.png", bbox_inches="tight")
    plt.close(fig)


def _plot_fig5_covid_regime(covid_daily: pd.DataFrame, exo: pd.DataFrame, wk2019_mean: float) -> None:
    ca_hol = set(holidays.US(subdiv="CA", years=list(range(2019, 2027))).keys())
    cd = covid_daily.copy()
    cd = cd[(cd["date"].dt.dayofweek < 5) & (~cd["date"].dt.date.isin(ca_hol))]
    cd["month_ts"] = cd["date"].dt.to_period("M").dt.to_timestamp()
    m1 = cd.groupby("month_ts", as_index=False)["exits"].mean()

    ex = exo[(exo["is_weekend"] == 0) & (exo["is_holiday"] == 0)].copy()
    ex["dt"] = pd.to_datetime(ex["date"])
    d2 = ex.groupby("dt", as_index=False)["total_exits"].sum().rename(columns={"dt": "date", "total_exits": "exits"})
    d2["month_ts"] = d2["date"].dt.to_period("M").dt.to_timestamp()
    m2 = d2.groupby("month_ts", as_index=False)["exits"].mean()

    monthly = pd.concat([m1, m2], ignore_index=True).sort_values("month_ts")

    fig, ax = plt.subplots(figsize=(12.6, 5.4))
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2022-12-31"), color="#FEE2E2", alpha=0.75, label="COVID & phục hồi không ổn định (loại bỏ)")
    ax.axvspan(pd.Timestamp(TRAIN_END) + pd.Timedelta(days=1), pd.Timestamp(VAL_END), color="#DBEAFE", alpha=0.55, label="Tập Validation (2025 H1)")
    ax.axvspan(pd.Timestamp(TEST_START), monthly["month_ts"].max() + pd.Timedelta(days=15), color="#DCFCE7", alpha=0.55, label="Tập Test (2025 H2 – 2026)")

    ax.plot(monthly["month_ts"], monthly["exits"] / 1000.0, color="#1F2937", lw=2.4, marker="o", ms=3.5, label="Lưu lượng TB ngày thường / tháng")
    ax.axhline(wk2019_mean / 1000.0, color="#DC2626", ls="--", lw=1.4, label=f"Mức trước COVID 2019 ({wk2019_mean/1000.0:.1f}k/ngày)")

    ax.axvline(pd.Timestamp("2023-01-01"), color="#0F766E", ls="-.", lw=1.8)
    ax.text(pd.Timestamp("2023-01-15"), wk2019_mean / 1000.0 * 0.96, "Bắt đầu Train\n(2023-01)", color="#0F766E", fontsize=8.8, fontweight="bold", va="top")
    ax.axvline(pd.Timestamp(VAL_START), color="#1D4ED8", ls=":", lw=1.6)
    ax.axvline(pd.Timestamp(TEST_START), color="#15803D", ls=":", lw=1.6)

    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("Lượt khách TB ngày thường (nghìn người/ngày)", fontsize=10.5)
    ax.set_xlabel("Thời gian (2019–2026)", fontsize=10.5)
    ax.set_title(
        "Chuyển dịch chế độ lưu lượng BART giai đoạn 2019–2026: bằng chứng loại bỏ 2020–2022",
        fontsize=13.0,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylim(0, wk2019_mean / 1000.0 * 1.18)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.96, fontsize=8.6)
    fig.tight_layout()
    fig.savefig(EVIDENCE_FIGURES_DIR / "fig5_covid_regime_shift_2019_2026.png", bbox_inches="tight")
    plt.close(fig)


def run_generate_evidence() -> dict:
    ensure_dirs()
    audit = json.loads((PROCESSED_META_DIR / "od_audit_stats.json").read_text(encoding="utf-8"))
    gtfs_stop_stats = json.loads((PROCESSED_META_DIR / "gtfs_stop_stats.json").read_text(encoding="utf-8"))
    assign_sum = json.loads((PROCESSED_META_DIR / "assignment_summary.json").read_text(encoding="utf-8"))
    yellow_base = json.loads((PROCESSED_META_DIR / "yellow_line_baseline.json").read_text(encoding="utf-8"))

    stn_meta = pd.read_csv(PROCESSED_META_DIR / "station_metadata.csv")
    edges = pd.read_csv(PROCESSED_META_DIR / "edge_metadata_full.csv")
    heavy = pd.read_csv(PROCESSED_META_DIR / "edge_metadata_heavy_rail.csv")
    exo = pd.read_parquet(PROCESSED_PARQUET_DIR / "exogenous_hourly.parquet")
    covid_daily = pd.read_parquet(PROCESSED_PARQUET_DIR / "covid_historical_daily.parquet")
    F_heavy = pd.read_parquet(PROCESSED_PARQUET_DIR / "edge_flow_heavy_rail.parquet").drop(columns=["timestamp"]).to_numpy()

    ov_df, wk2019_mean = _compute_dataset_overview(audit, covid_daily, exo)
    line_df = _compute_line_comparison(heavy, F_heavy, exo)
    y_bi_df, hr_df = _compute_yellow_bidirectional_stats(heavy, F_heavy, exo)
    exo_pack = _compute_weekday_and_exogenous(exo, yellow_base)

    # Assignment comparison CSV
    pd.DataFrame(assign_sum["corridor_comparison_2024_weekday"]).to_csv(
        EVIDENCE_TABLES_DIR / "assignment_comparison.csv", index=False, encoding="utf-8"
    )

    # Conservation verification table
    cons_rows = []
    for a in audit["yearly_model_audits"]:
        diff = a["raw_total_exits"] - (a["interstation_exits"] + a["self_trip_exits"])
        cons_rows.append(
            {
                "year": a["label"],
                "raw_total_exits": a["raw_total_exits"],
                "interstation_exits": a["interstation_exits"],
                "self_trip_exits": a["self_trip_exits"],
                "conservation_diff": diff,
                "status": "PASS" if diff == 0 else "FAIL",
            }
        )
    cons_df = pd.DataFrame(cons_rows)
    cons_df.to_csv(EVIDENCE_TABLES_DIR / "conservation_verification.csv", index=False, encoding="utf-8")

    # Charts (300 DPI)
    _plot_fig1_network(stn_meta, edges)
    _plot_fig2_tidal(hr_df)
    _plot_fig3_weekday_vs_gtfs(exo_pack)
    _plot_fig4_weather_holiday(exo_pack)
    _plot_fig5_covid_regime(covid_daily, exo, wk2019_mean)

    # Consolidated digest JSON for docs/step1_research_and_design.md
    gwn = np.load(PROCESSED_TENSORS_DIR / "gwn_dataset.npz", allow_pickle=False)
    digest = {
        "gtfs_stop_stats": gtfs_stop_stats,
        "dataset_window": {
            "start": audit["model_start_date"],
            "end": audit["model_end_date"],
            "include_provisional_2026_09_11": audit["include_provisional_2026_09_11"],
            "provisional_checks": audit["provisional_checks"],
            "continuous_hours": audit["continuous_timeline_hours"],
            "zero_ridership_hours": audit["zero_ridership_hours"],
            "zero_ridership_pct": audit["zero_ridership_pct"],
            "duplicate_od_keys_merged": audit["duplicate_od_keys_merged"],
            "weather_missing_after_fill": audit["weather_missing_after_fill"],
        },
        "pre_covid_2019_avg_weekday_exits": round(wk2019_mean, 1),
        "dataset_overview": ov_df.to_dict("records"),
        "line_comparison": line_df.to_dict("records"),
        "assignment_summary": assign_sum,
        "weekday_and_exogenous": exo_pack["summary"],
        "weekday_table": exo_pack["dow_df"].to_dict("records"),
        "rain_bins": exo_pack["rain_stats"],
        "yellow_baseline_meta": {
            k: v for k, v in yellow_base.items()
            if k not in {"empirical_weekday_hourly_load", "segments_southbound"}
        },
        "yellow_transbay_am_peak": y_bi_df[(y_bi_df["pair"] == "WOAK<->EMBR") & (y_bi_df["period"].isin(["AM_Peak_07_09", "PM_Peak_16_18", "Midday_10_14"]))].to_dict("records"),
        "yellow_caldecott_am_peak": y_bi_df[(y_bi_df["pair"] == "ORIN<->ROCK") & (y_bi_df["period"].isin(["AM_Peak_07_09", "PM_Peak_16_18", "Midday_10_14"]))].to_dict("records"),
        "gwn_shapes": {
            "Y": list(gwn["Y"].shape),
            "X_dynamic": list(gwn["X_dynamic"].shape),
            "X_edge_static": list(gwn["X_edge_static"].shape),
            "adj_line_graph": list(gwn["adj_line_graph"].shape),
            "P_fwd": list(gwn["P_fwd"].shape),
            "P_bwd": list(gwn["P_bwd"].shape),
            "train_len": int(len(gwn["train_idx"])),
            "val_len": int(len(gwn["val_idx"])),
            "test_len": int(len(gwn["test_idx"])),
            "dynamic_feature_names": gwn["dynamic_feature_names"].tolist(),
            "static_feature_names": gwn["static_feature_names"].tolist(),
        },
    }
    (EVIDENCE_DIR / "metrics_digest.json").write_text(
        json.dumps(digest, indent=2), encoding="utf-8"
    )
    print(f"[evidence] Generated all tables & 5 charts (300 DPI) in {EVIDENCE_DIR}")
    return digest


if __name__ == "__main__":
    run_generate_evidence()
