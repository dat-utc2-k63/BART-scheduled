"""End-to-end Step 3 runner: Robust MILP optimization, Pareto, sensitivity, timetables & 300-DPI evidence."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from src.step3.config import MACRO_PERIOD_NAMES, Step3Config, slot_to_macro_period
from src.step3.milp_solver import run_all_scenarios
from src.step3.pareto_and_sensitivity import (
    run_beta_sensitivity,
    run_forecast_model_sensitivity,
    run_pareto_epsilon_constraint,
    select_representative_weekdays,
)
from src.step3.preprocess_demand import CorridorGeometry, DayDemandBundle, prepare_all_test_days
from src.step3.timetable_generator import build_all_timetables

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
)

CAR_COLORS = {6: "#0EA5E9", 8: "#F59E0B", 10: "#DC2626"}
SCEN_ORDER = ("GTFS_Baseline", "Deterministic_MILP", "Robust_MILP", "Oracle_MILP")


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def _build_daily_summary(
    days: List[DayDemandBundle],
    all_results: Dict[str, Dict[str, dict]],
) -> pd.DataFrame:
    rows: List[dict] = []
    for d in days:
        for scen in SCEN_ORDER:
            r = all_results[d.date][scen]
            rows.append(
                {
                    "date": d.date,
                    "service_type": d.service_type,
                    "day_of_week": d.day_of_week,
                    "is_weekend": d.is_weekend,
                    "is_holiday": d.is_holiday,
                    "is_rainy_day": d.is_rainy_day,
                    "daily_rain_mm": d.daily_rain_mm,
                    "is_provisional_2026": d.is_provisional_2026,
                    "scenario": scen,
                    "status": int(r["status"]),
                    "mip_gap": float(r["mip_gap"]),
                    "solve_ms": round(float(r["solve_ms"]), 2),
                    "total_boardings": round(float(r["total_boardings"]), 1),
                    "total_wait_pax_min": round(float(r["total_wait_pax_min"]), 1),
                    "mean_wait_min": round(float(r["mean_wait_min"]), 3),
                    "total_overload_pax": round(float(r["total_overload_pax"]), 2),
                    "max_slot_overload": round(float(r["max_slot_overload"]), 2),
                    "overload_slots": int(r["overload_slots"]),
                    "total_carkm": round(float(r["total_carkm"]), 2),
                    "gtfs_carkm_budget": round(float(d.gtfs_carkm), 2),
                    "carkm_pct_vs_gtfs": round(100.0 * (float(r["total_carkm"]) - d.gtfs_carkm) / d.gtfs_carkm, 3),
                    "total_trips": round(float(r["total_trips"]), 2),
                    "max_sim_trains": round(float(r["max_sim_trains"]), 3),
                    "max_sim_cars": round(float(r["max_sim_cars"]), 3),
                    "dir_imbalance_trips": round(float(r["dir_imbalance_trips"]), 3),
                    "max_headway_step": int(r["max_headway_step"]),
                    "macro_consist_violations": int(r["macro_consist_violations"]),
                    "pct_6car": round(float(r["pct_6car"]), 2),
                    "pct_8car": round(float(r["pct_8car"]), 2),
                    "pct_10car": round(float(r["pct_10car"]), 2),
                }
            )
    return pd.DataFrame(rows)


def _summarize_scenarios(daily_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[dict] = []
    subsets = [
        ("All_Test_518", daily_df),
        ("Weekday_NonHoliday", daily_df[(daily_df["is_weekend"] == 0) & (daily_df["is_holiday"] == 0)]),
        ("Holiday_Weekdays", daily_df[(daily_df["is_weekend"] == 0) & (daily_df["is_holiday"] == 1)]),
        ("Weekend_Sat_Sun", daily_df[daily_df["is_weekend"] == 1]),
    ]
    for scope, sub in subsets:
        gtfs_wait = float(sub[sub["scenario"] == "GTFS_Baseline"]["total_wait_pax_min"].mean())
        for scen in SCEN_ORDER:
            s = sub[sub["scenario"] == scen]
            mean_wait = float(s["total_wait_pax_min"].mean())
            rows.append(
                {
                    "scope": scope,
                    "n_days": int(len(s)),
                    "scenario": scen,
                    "optimal_pct": round(100.0 * float((s["status"] == 0).mean()), 1),
                    "mean_solve_ms": round(float(s["solve_ms"].mean()), 1),
                    "mean_trips": round(float(s["total_trips"].mean()), 2),
                    "mean_carkm": round(float(s["total_carkm"].mean()), 1),
                    "carkm_vs_gtfs_pct": round(float(s["carkm_pct_vs_gtfs"].mean()), 2),
                    "mean_wait_pax_min": round(mean_wait, 1),
                    "wait_vs_gtfs_pct": round(100.0 * (mean_wait - gtfs_wait) / gtfs_wait, 2) if gtfs_wait > 0 else 0.0,
                    "mean_wait_min_per_pax": round(float(s["mean_wait_min"].mean()), 3),
                    "total_overload_pax": round(float(s["total_overload_pax"].sum()), 1),
                    "overload_days": int((s["total_overload_pax"] > 1.0).sum()),
                    "pct_6car": round(float(s["pct_6car"].mean()), 1),
                    "pct_8car": round(float(s["pct_8car"].mean()), 1),
                    "pct_10car": round(float(s["pct_10car"].mean()), 1),
                }
            )
    return pd.DataFrame(rows)


def _compute_period_allocation(
    days: List[DayDemandBundle],
    all_results: Dict[str, Dict[str, dict]],
    geom: CorridorGeometry,
) -> pd.DataFrame:
    """Compare average Weekday trips & car-km allocated by macro-period between GTFS and Robust MILP."""
    km_vec = np.array([geom.one_way_km_by_dir["Yellow-S"], geom.one_way_km_by_dir["Yellow-N"]], dtype=np.float64)
    wk_days = [d for d in days if d.is_weekend == 0 and d.is_holiday == 0]
    acc: Dict[tuple, List[float]] = {}
    for d in wk_days:
        for scen in ("GTFS_Baseline", "Robust_MILP"):
            r = all_results[d.date][scen]
            for ti, s in enumerate(d.active_slots):
                p = MACRO_PERIOD_NAMES[slot_to_macro_period(int(s))]
                trips_t = float(r["deps"][ti].sum())
                carkm_t = float((r["deps"][ti] * r["cars"][ti] * km_vec).sum())
                key = (scen, p)
                if key not in acc:
                    acc[key] = [0.0, 0.0]
                acc[key][0] += trips_t
                acc[key][1] += carkm_t

    order = ["Late_Night", "Early_AM", "AM_Peak", "Midday", "PM_Peak", "Evening"]
    n_wk = float(len(wk_days))
    rows = []
    for p in order:
        for scen in ("GTFS_Baseline", "Robust_MILP"):
            tr, ck = acc.get((scen, p), [0.0, 0.0])
            rows.append(
                {
                    "period": p,
                    "scenario": scen,
                    "mean_trips_per_day": round(tr / n_wk, 2),
                    "mean_carkm_per_day": round(ck / n_wk, 1),
                }
            )
    return pd.DataFrame(rows)


def _plot_fig1_peak_day(
    peak_day: DayDemandBundle,
    all_results: Dict[str, Dict[str, dict]],
    cfg: Step3Config,
    out_path: Path,
) -> None:
    """Plot peak weekday schedule (GTFS vs Robust MILP bars colored by 6/8/10 cars) over P50/P90 load."""
    gtfs = all_results[peak_day.date]["GTFS_Baseline"]
    rob = all_results[peak_day.date]["Robust_MILP"]
    x_hrs = peak_day.active_slots.astype(float) * 0.5 + 0.25  # slot center hour

    fig, axes = plt.subplots(2, 1, figsize=(13.6, 8.2), sharex=True)
    dir_meta = [
        (0, "Yellow-S (PITT → SFIA, chiều vào San Francisco — cao điểm sáng)"),
        (1, "Yellow-N (SFIA → PITT, chiều ra East Bay — cao điểm chiều)"),
    ]
    for ax, (d_idx, title) in zip(axes, dir_meta):
        ax2 = ax.twinx()
        # Hourly equivalent trips/hr = deps_30m * 2
        g_rate = gtfs["deps"][:, d_idx] * 2.0
        r_rate = rob["deps"][:, d_idx] * 2.0
        r_cars = rob["cars"][:, d_idx].astype(int)
        bar_colors = [CAR_COLORS.get(c, "#6B7280") for c in r_cars]

        ax.bar(x_hrs, r_rate, width=0.40, color=bar_colors, edgecolor="#1F2937", lw=0.45, alpha=0.82, zorder=2)
        ax.step(x_hrs, g_rate, where="mid", color="#111827", lw=2.0, ls="--", zorder=4, label="GTFS gốc (8 toa)")

        # Demand lines on right axis (pax/30min)
        ax2.plot(x_hrs, peak_day.L_p50[:, d_idx], color="#0F766E", lw=1.9, marker="o", ms=2.5, zorder=5, label="Tải nút cổ chai P50")
        ax2.plot(x_hrs, peak_day.L_p90[:, d_idx], color="#7C3AED", lw=2.0, ls="-.", zorder=5, label="Tải nút cổ chai P90 (Cal)")

        ax.set_ylabel("Tần suất (chuyến / giờ)", fontsize=9.8)
        ax2.set_ylabel("Tải nút cổ chai (khách / 30 phút)", fontsize=9.8, color="#4C1D95")
        ax2.tick_params(axis="y", colors="#4C1D95")
        ax.set_ylim(0, max(9.5, float(max(g_rate.max(), r_rate.max())) * 1.32))
        ax2.set_ylim(0, max(500.0, float(peak_day.L_p90[:, d_idx].max()) * 1.32))
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=8)
        ax2.grid(False)

    axes[-1].set_xlabel("Giờ trong ngày (khung 30 phút hoạt động)", fontsize=10)
    axes[-1].set_xlim(-0.2, 24.2)
    axes[-1].set_xticks(range(0, 25, 2))

    legend_items = [
        Patch(facecolor=CAR_COLORS[6], edgecolor="#1F2937", label="Robust MILP: 6 toa"),
        Patch(facecolor=CAR_COLORS[8], edgecolor="#1F2937", label="Robust MILP: 8 toa"),
        Patch(facecolor=CAR_COLORS[10], edgecolor="#1F2937", label="Robust MILP: 10 toa"),
        plt.Line2D([0], [0], color="#111827", lw=2.0, ls="--", label="GTFS gốc (8 toa)"),
        plt.Line2D([0], [0], color="#0F766E", lw=1.9, marker="o", ms=3.5, label="Tải P50 / 30 phút"),
        plt.Line2D([0], [0], color="#7C3AED", lw=2.0, ls="-.", label="Tải P90 (Cal) / 30 phút"),
    ]
    fig.legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=6, frameon=True, facecolor="white", fontsize=8.4)
    fig.suptitle(
        f"Lịch tàu Robust MILP vs GTFS gốc theo nhu cầu P50/P90 — Ngày cao điểm {peak_day.date}",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2_adaptive_days(
    busy_day: DayDemandBundle,
    fri_rain_day: DayDemandBundle,
    hol_day: DayDemandBundle,
    all_results: Dict[str, Dict[str, dict]],
    out_path: Path,
) -> None:
    """Compare total two-way hourly departures (trips/hr) on Tue-Thu peak vs Fri/rainy vs Holiday vs rigid GTFS."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), sharey=False)
    slots = busy_day.active_slots
    x_hrs = slots.astype(float) * 0.5 + 0.25

    def _tot_rate(day: DayDemandBundle, scen: str) -> np.ndarray:
        return all_results[day.date][scen]["deps"].sum(axis=1) * 2.0

    def _tot_carkm_rate(day: DayDemandBundle, scen: str) -> np.ndarray:
        r = all_results[day.date][scen]
        return (r["deps"] * r["cars"]).sum(axis=1) * 2.0  # cars/hr (2-way)

    # Left panel: Total 2-way trains/hr
    axes[0].step(x_hrs, _tot_rate(busy_day, "GTFS_Baseline"), where="mid", color="#111827", lw=2.2, ls="--", label="GTFS cố định (mọi ngày thường)")
    axes[0].step(x_hrs, _tot_rate(busy_day, "Robust_MILP"), where="mid", color="#DC2626", lw=2.0, label=f"T3–T4 đông ({busy_day.date})")
    axes[0].step(x_hrs, _tot_rate(fri_rain_day, "Robust_MILP"), where="mid", color="#2563EB", lw=1.9, label=f"Thứ 6 mưa ({fri_rain_day.date}, {fri_rain_day.daily_rain_mm:.1f}mm)")
    axes[0].step(x_hrs, _tot_rate(hol_day, "Robust_MILP"), where="mid", color="#10B981", lw=1.9, label=f"Ngày lễ ({hol_day.date})")
    axes[0].set_title("Tổng tần suất 2 chiều (chuyến / giờ)", fontsize=11.0, fontweight="bold", pad=8)
    axes[0].set_xlabel("Giờ trong ngày", fontsize=9.8)
    axes[0].set_ylabel("Chuyến / giờ (2 chiều)", fontsize=9.8)
    axes[0].set_xticks(range(0, 25, 4))
    axes[0].set_ylim(0, max(19.0, float(_tot_rate(busy_day, "Robust_MILP").max()) * 1.25))

    # Right panel: Total 2-way cars/hr (captures 6 vs 8 vs 10 consist adaptation!)
    axes[1].step(x_hrs, _tot_carkm_rate(busy_day, "GTFS_Baseline"), where="mid", color="#111827", lw=2.2, ls="--", label="GTFS cố định (8 toa)")
    axes[1].step(x_hrs, _tot_carkm_rate(busy_day, "Robust_MILP"), where="mid", color="#DC2626", lw=2.0, label=f"T3–T4 đông ({all_results[busy_day.date]['Robust_MILP']['total_carkm']:,.0f} toa-km)")
    axes[1].step(x_hrs, _tot_carkm_rate(fri_rain_day, "Robust_MILP"), where="mid", color="#2563EB", lw=1.9, label=f"T6 mưa ({all_results[fri_rain_day.date]['Robust_MILP']['total_carkm']:,.0f} toa-km)")
    axes[1].step(x_hrs, _tot_carkm_rate(hol_day, "Robust_MILP"), where="mid", color="#10B981", lw=1.9, label=f"Ngày lễ ({all_results[hol_day.date]['Robust_MILP']['total_carkm']:,.0f} toa-km)")
    axes[1].set_title("Tổng cung toa xe 2 chiều (toa / giờ)", fontsize=11.0, fontweight="bold", pad=8)
    axes[1].set_xlabel("Giờ trong ngày", fontsize=9.8)
    axes[1].set_ylabel("Toa / giờ (2 chiều)", fontsize=9.8)
    axes[1].set_xticks(range(0, 25, 4))
    axes[1].set_ylim(0, max(135.0, float(_tot_carkm_rate(busy_day, "Robust_MILP").max()) * 1.25))

    h0, l0 = axes[0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=4, frameon=True, facecolor="white", fontsize=8.5)
    fig.suptitle("Tính thích ứng theo ngày của Robust MILP so với lịch GTFS cứng (cùng ngân sách tối đa)", fontsize=12.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig3_pareto(
    pareto_df: pd.DataFrame,
    rep_days: List[DayDemandBundle],
    all_results: Dict[str, Dict[str, dict]],
    out_path: Path,
) -> None:
    """Plot exact epsilon-constraint Pareto frontier: Car-km vs Mean Wait & Overload."""
    # Baseline averages over the exact same representative days
    def _rep_avg(scen: str) -> tuple[float, float, float]:
        ck = np.mean([all_results[d.date][scen]["total_carkm"] for d in rep_days])
        wt = np.mean([all_results[d.date][scen]["mean_wait_min"] for d in rep_days])
        ov = np.mean([all_results[d.date][scen]["total_overload_pax"] for d in rep_days])
        return float(ck), float(wt), float(ov)

    g_ck, g_wt, g_ov = _rep_avg("GTFS_Baseline")
    d_ck, d_wt, d_ov = _rep_avg("Deterministic_MILP")
    r_ck, r_wt, r_ov = _rep_avg("Robust_MILP")
    o_ck, o_wt, o_ov = _rep_avg("Oracle_MILP")

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))

    # Left: Car-km vs Mean Wait (min/pax)
    x_p = pareto_df["used_carkm_mean"].to_numpy() / 1000.0
    y_w = pareto_df["mean_wait_min"].to_numpy()
    axes[0].plot(x_p, y_w, color="#1D4ED8", lw=2.3, marker="o", ms=6, label="Biên Pareto Robust MILP (ε-Constraint)")
    for i, row in pareto_df.iterrows():
        ep = row["eps_pct"]
        if ep in (-25.0, -15.0, -10.0, 0.0, 10.0):
            dx, dy = (0.8, 0.08) if ep != 0.0 else (-3.5, 0.14)
            axes[0].annotate(f"{ep:+.0f}%", (x_p[i], y_w[i]), xytext=(x_p[i] + dx, y_w[i] + dy), fontsize=7.8, color="#1E3A8A", fontweight="bold")
    axes[0].scatter([g_ck / 1000.0], [g_wt], s=140, color="#111827", marker="X", zorder=6, label=f"GTFS gốc ({g_wt:.2f} phút)")
    axes[0].scatter([d_ck / 1000.0], [d_wt], s=110, color="#F59E0B", marker="s", zorder=6, label=f"Deterministic P50 ({d_wt:.2f} phút)")
    axes[0].scatter([r_ck / 1000.0], [r_wt], s=130, color="#DC2626", marker="*", zorder=7, label=f"Robust MILP ε=0% ({r_wt:.2f} phút)")
    axes[0].scatter([o_ck / 1000.0], [o_wt], s=100, color="#10B981", marker="^", zorder=6, label=f"Oracle MILP ({o_wt:.2f} phút)")
    axes[0].set_title("Đánh đổi Toa-km vs Thời gian chờ TB (phút/khách)", fontsize=10.8, fontweight="bold", pad=8)
    axes[0].set_xlabel("Tổng toa-km / ngày (nghìn toa-km)", fontsize=9.8)
    axes[0].set_ylabel("Thời gian chờ trung bình (phút / khách)", fontsize=9.8)
    axes[0].set_ylim(y_w.min() - 0.35, max(g_wt, y_w.max()) + 0.45)

    # Right: Car-km vs Mean Overload (pax-slots/day)
    y_o = pareto_df["overload_true_mean"].to_numpy()
    axes[1].plot(x_p, y_o, color="#7C3AED", lw=2.3, marker="o", ms=6, label="Quá tải thực tế trên biên Pareto")
    axes[1].scatter([g_ck / 1000.0], [g_ov], s=140, color="#111827", marker="X", zorder=6, label=f"GTFS gốc ({g_ov:,.0f} khách)")
    axes[1].scatter([d_ck / 1000.0], [d_ov], s=110, color="#F59E0B", marker="s", zorder=6, label=f"Deterministic P50 ({d_ov:,.0f} khách)")
    axes[1].scatter([r_ck / 1000.0], [r_ov], s=130, color="#DC2626", marker="*", zorder=7, label=f"Robust MILP ε=0% ({r_ov:,.0f} khách)")
    axes[1].scatter([o_ck / 1000.0], [o_ov], s=100, color="#10B981", marker="^", zorder=6, label=f"Oracle MILP ({o_ov:,.0f} khách)")
    axes[1].set_title("Đánh đổi Toa-km vs Hành khách quá tải thực tế", fontsize=10.8, fontweight="bold", pad=8)
    axes[1].set_xlabel("Tổng toa-km / ngày (nghìn toa-km)", fontsize=9.8)
    axes[1].set_ylabel("Hành khách quá tải TB / ngày (lượt-khung)", fontsize=9.8)
    ymax_o = max(100.0, float(max(y_o.max(), g_ov, d_ov, r_ov)) * 1.25)
    axes[1].set_ylim(-ymax_o * 0.05, ymax_o)

    h0, l0 = axes[0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=5, frameon=True, facecolor="white", fontsize=8.0)
    fig.suptitle(
        f"Đường cong Pareto (ε-Constraint) trên {len(rep_days)} ngày thường đại diện (đánh giá trên Ground Truth)",
        fontsize=12.6,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.84])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_fig4_beta_and_periods(
    beta_df: pd.DataFrame,
    period_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Left: Sensitivity to overload penalty beta. Right: Car-km reallocation across macro-periods."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Left panel: beta sensitivity
    x = np.arange(len(beta_df))
    w = 0.36
    b_labels = [f"β = {int(b)}" for b in beta_df["beta"].to_numpy()]
    ov_vals = beta_df["overload_true_mean"].to_numpy()
    ck_vals = beta_df["used_carkm_mean"].to_numpy() / 1000.0
    wt_vals = beta_df["mean_wait_min"].to_numpy()

    ax1 = axes[0]
    ax1_r = ax1.twinx()
    bars = ax1.bar(x - w / 2, ov_vals, width=w, color="#DC2626", edgecolor="#1F2937", lw=0.6, label="Quá tải TB / ngày (lượt-khung)")
    ax1.bar(x + w / 2, ck_vals, width=w, color="#2563EB", edgecolor="#1F2937", lw=0.6, label="Toa-km TB (nghìn km)")
    ax1_r.plot(x, wt_vals, color="#0F766E", lw=2.2, marker="D", ms=6, label="Thời gian chờ TB (phút/khách)")

    label_bbox = dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.90)
    for i in range(len(beta_df)):
        ax1.text(x[i] - w / 2, ov_vals[i] + max(1.0, max(ov_vals.max(), ck_vals.max())) * 0.02, f"{ov_vals[i]:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", bbox=label_bbox, zorder=5)
        ax1.text(x[i] + w / 2, ck_vals[i] + max(1.0, max(ov_vals.max(), ck_vals.max())) * 0.02, f"{ck_vals[i]:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", bbox=label_bbox, zorder=5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(b_labels, fontsize=9.2, fontweight="bold")
    ax1.set_ylim(0, max(20.0, max(ov_vals.max(), ck_vals.max()) * 1.38))
    ax1_r.set_ylim(wt_vals.min() - 1.5, wt_vals.max() + 0.25)
    ax1.set_ylabel("Quá tải (lượt-khung) / Toa-km (nghìn)", fontsize=9.5)
    ax1_r.set_ylabel("Thời gian chờ TB (phút/khách)", fontsize=9.5, color="#0F766E")
    ax1_r.tick_params(axis="y", colors="#0F766E")
    ax1_r.grid(False)
    ax1.set_title("Độ nhạy theo trọng số phạt quá tải β (ε = 0%)", fontsize=10.8, fontweight="bold", pad=8)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, facecolor="white", fontsize=8.0)

    # Right panel: Car-km reallocation across 4 main + 2 shoulder macro-periods
    p_order = ["Early_AM", "AM_Peak", "Midday", "PM_Peak", "Evening", "Late_Night"]
    p_vn = {
        "Early_AM": "Sáng sớm\n(05–07h)",
        "AM_Peak": "Cao điểm Sáng\n(07–10h)",
        "Midday": "Giữa ngày\n(10–16h)",
        "PM_Peak": "Cao điểm Chiều\n(16–19h)",
        "Evening": "Buổi tối\n(19–24h)",
        "Late_Night": "Đêm\n(00–01h)",
    }
    piv = period_df.pivot(index="period", columns="scenario", values="mean_carkm_per_day").reindex(p_order)
    xp = np.arange(len(p_order))
    vg = piv["GTFS_Baseline"].to_numpy() / 1000.0
    vr = piv["Robust_MILP"].to_numpy() / 1000.0

    ax2 = axes[1]
    ax2.bar(xp - w / 2, vg, width=w, color="#64748B", edgecolor="#1F2937", lw=0.6, label="GTFS gốc (8 toa cố định)")
    ax2.bar(xp + w / 2, vr, width=w, color="#F59E0B", edgecolor="#1F2937", lw=0.6, label="Robust MILP (6/8/10 toa)")
    for i in range(len(p_order)):
        ax2.text(xp[i] - w / 2, vg[i] + 0.6, f"{vg[i]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax2.text(xp[i] + w / 2, vr[i] + 0.6, f"{vr[i]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([p_vn[p] for p in p_order], fontsize=8.1, fontweight="bold")
    ax2.set_ylim(0, max(vg.max(), vr.max()) * 1.24)
    ax2.set_ylabel("Toa-km trung bình / ngày thường (nghìn)", fontsize=9.5)
    ax2.set_title("Tái phân bổ toa-km theo khung giờ (TB ngày thường)", fontsize=10.8, fontweight="bold", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, facecolor="white", fontsize=8.2)

    fig.suptitle("Phân tích độ nhạy tham số β & cơ chế tái phân bổ năng lực vận tải tuyến Yellow", fontsize=12.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_step3() -> dict:
    t_start = time.perf_counter()
    cfg = Step3Config()
    cfg.ensure_dirs()

    print("[step3] Loading GTFS geometry, yellow shares, and Step 2 forecasts...")
    geom, days, gtfs_summary = prepare_all_test_days(cfg)
    max_mass_err = max(d.max_disagg_mass_err for d in days)
    print(f"[step3] Prepared {len(days)} Test days | max disagg mass error: {max_mass_err:.2e}")
    print(f"[step3] Half-cycle: {geom.half_cycle_min:.1f} min | One-way km: S={geom.one_way_km_by_dir['Yellow-S']:.2f}, N={geom.one_way_km_by_dir['Yellow-N']:.2f}")
    print(f"[step3] GTFS baseline budgets: {gtfs_summary}")

    print(f"[step3] Solving {len(days)} x 3 = {len(days)*3} MILP instances with HiGHS ({cfg.max_workers} workers)...")
    t_milp = time.perf_counter()
    all_results = run_all_scenarios(days, geom, cfg)
    milp_wall_s = time.perf_counter() - t_milp
    print(f"[step3] Solved all {len(days)*3} MILPs in {milp_wall_s:.1f}s")

    # Daily & aggregate summary tables
    daily_df = _build_daily_summary(days, all_results)
    daily_df.to_csv(cfg.timetables_dir / "daily_optimization_summary.csv", index=False, encoding="utf-8")

    comp_df = _summarize_scenarios(daily_df)
    comp_df.to_csv(cfg.tables_dir / "scenario_comparison.csv", index=False, encoding="utf-8")
    (cfg.tables_dir / "scenario_comparison.md").write_text(_df_to_md(comp_df), encoding="utf-8")

    period_df = _compute_period_allocation(days, all_results, geom)
    period_df.to_csv(cfg.tables_dir / "period_allocation_summary.csv", index=False, encoding="utf-8")

    # Pareto & Sensitivity
    rep_days = select_representative_weekdays(days)
    print(f"[step3] Running Pareto (8 eps) & Beta sensitivity (4 betas) on {len(rep_days)} representative weekdays...")
    pareto_df = run_pareto_epsilon_constraint(rep_days, geom, cfg)
    pareto_df.to_csv(cfg.tables_dir / "pareto_epsilon_constraint.csv", index=False, encoding="utf-8")

    beta_df = run_beta_sensitivity(rep_days, geom, cfg)
    beta_df.to_csv(cfg.tables_dir / "sensitivity_beta.csv", index=False, encoding="utf-8")

    print("[step3] Running forecast model sensitivity (GWN vs LightGBM vs Det vs Oracle on 60 weekdays)...")
    fc_df = run_forecast_model_sensitivity(days, geom, cfg)
    fc_df.to_csv(cfg.tables_dir / "sensitivity_forecast_model.csv", index=False, encoding="utf-8")

    # Generate continuous 25-station timetables for ALL 518 days x 4 scenarios
    print("[step3] Generating continuous 25-station timetables for Step 4 (SimPy)...")
    t_tt = time.perf_counter()
    tt_df = build_all_timetables(days, all_results, geom, cfg)
    tt_parquet = cfg.timetables_dir / "yellow_line_timetables_all_test.parquet"
    tt_df.to_parquet(tt_parquet, index=False)

    # Sample 1 full week (Mon-Sun) CSV for quick manual inspection
    sample_dates = sorted({d.date for d in days if "2025-10-13" <= d.date <= "2025-10-19"})
    tt_sample = tt_df[tt_df["date"].isin(sample_dates)]
    tt_sample.to_csv(cfg.timetables_dir / "yellow_line_timetables_sample_week.csv", index=False, encoding="utf-8")
    print(f"[step3] Timetables saved: {tt_parquet} ({len(tt_df):,} rows) in {time.perf_counter() - t_tt:.1f}s")

    # Pick representative showcase days for Figures 1 & 2
    wk_nonhol = [d for d in days if d.is_weekend == 0 and d.is_holiday == 0]
    peak_day = max([d for d in wk_nonhol if d.day_of_week in (1, 2, 3)], key=lambda d: float(d.L_true.max()))
    fri_candidates = [d for d in wk_nonhol if d.day_of_week == 4 and d.is_rainy_day == 1]
    fri_rain_day = max(fri_candidates, key=lambda d: d.daily_rain_mm) if fri_candidates else min([d for d in wk_nonhol if d.day_of_week == 4], key=lambda d: float(d.L_true.max()))
    hol_candidates = [d for d in days if d.is_weekend == 0 and d.is_holiday == 1]
    hol_day = min(hol_candidates, key=lambda d: float(d.D_true.sum()))

    _plot_fig1_peak_day(peak_day, all_results, cfg, cfg.figures_dir / "fig1_peak_day_schedule_vs_demand.png")
    _plot_fig2_adaptive_days(peak_day, fri_rain_day, hol_day, all_results, cfg.figures_dir / "fig2_adaptive_wed_vs_fri_rain_holiday.png")
    _plot_fig3_pareto(pareto_df, rep_days, all_results, cfg.figures_dir / "fig3_pareto_epsilon_constraint.png")
    _plot_fig4_beta_and_periods(beta_df, period_df, cfg.figures_dir / "fig4_sensitivity_beta_and_periods.png")

    digest = {
        "n_test_days": int(len(days)),
        "milp_instances_solved": int(len(days) * 3),
        "milp_wall_sec": round(milp_wall_s, 2),
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "max_disagg_mass_err": max_mass_err,
        "timetable_parquet": str(tt_parquet),
        "timetable_rows": int(len(tt_df)),
        "timetable_trips_total": int(tt_df["trip_id"].nunique()),
        "corridor_km": geom.one_way_km_by_dir,
        "corridor_one_way_min": geom.one_way_time_min_by_dir,
        "half_cycle_min": geom.half_cycle_min,
        "car_effective_capacity": cfg.car_effective_capacity,
        "car_nominal_capacity": cfg.car_nominal_capacity,
        "key_yellow_shares_weekday": {
            e: round(geom.yellow_shares.get(("Weekday", e), 1.0), 4)
            for e in ["ORIN->ROCK", "ROCK->MCAR", "MCAR->19TH", "12TH->WOAK", "WOAK->EMBR", "EMBR->WOAK", "DALY->COLM"]
        },
        "gtfs_summary": gtfs_summary,
        "showcase_days": {
            "peak_tue_thu": peak_day.date,
            "fri_rainy": fri_rain_day.date,
            "fri_rain_mm": fri_rain_day.daily_rain_mm,
            "holiday": hol_day.date,
            "representative_weekdays_count": int(len(rep_days)),
            "representative_weekdays": [d.date for d in rep_days],
        },
        "scenario_comparison": comp_df.to_dict(orient="records"),
        "pareto_epsilon_constraint": pareto_df.to_dict(orient="records"),
        "sensitivity_beta": beta_df.to_dict(orient="records"),
        "sensitivity_forecast_model": fc_df.to_dict(orient="records"),
        "period_allocation": period_df.to_dict(orient="records"),
    }
    (cfg.evidence_dir / "step3_metrics_digest.json").write_text(json.dumps(digest, indent=2), encoding="utf-8")
    print(f"[step3] DONE in {digest['total_wall_sec']:.1f}s! Evidence saved to {cfg.evidence_dir}")
    return digest


if __name__ == "__main__":
    run_step3()
