"""Configuration and constants for Step 3 Robust MILP optimization."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Step3Config:
    project_root: Path = PROJECT_ROOT
    gtfs_dir: Path = PROJECT_ROOT / "data" / "raw" / "gtfs"
    meta_dir: Path = PROJECT_ROOT / "data" / "processed" / "metadata"
    processed_parquet_dir: Path = PROJECT_ROOT / "data" / "processed" / "parquet"
    forecast_parquet: Path = PROJECT_ROOT / "data" / "predictions" / "yellow_line_test_forecast.parquet"
    timetables_dir: Path = PROJECT_ROOT / "data" / "timetables"
    evidence_dir: Path = PROJECT_ROOT / "reports" / "step3_evidence"

    # Time discretization
    slot_minutes: float = 30.0
    slots_per_day: int = 48

    # Candidate headways (min) and consist lengths (cars)
    # h_min = 7.5 min => max 8 Yellow trains/hr in 4-line Transbay Tube (24 trains/hr ATC ceiling)
    headway_candidates_min: Tuple[float, ...] = (7.5, 10.0, 12.0, 15.0, 20.0, 30.0)
    consist_candidates_cars: Tuple[int, ...] = (6, 8, 10)
    default_gtfs_cars: int = 8

    # Rolling stock capacity (BART Fleet of the Future D/E cars)
    car_seats: int = 54
    car_nominal_capacity: float = 120.0
    car_crush_capacity: float = 190.0
    tcqsm_load_balance_factor: float = 0.90  # => 108 effective pax/car (exact 2.0x seated standard)

    # Operational cycle & fleet limits (from yellow_line_baseline.json)
    turnaround_min_per_terminal: float = 8.0
    max_simultaneous_trains: float = 24.0
    max_simultaneous_cars: float = 192.0
    max_headway_step_change: int = 2
    max_daily_dir_imbalance_trips: float = 4.0

    # Objective weights
    beta_overload_penalty: float = 30.0  # pax-min penalty per overloaded pax-slot
    lam_carkm_tiebreak: float = 0.05  # pax-min per car-km (avoids wasting cars on low-demand days)
    lam_carkm_pareto: float = 0.02  # smaller tie-break for pure epsilon-constraint Pareto frontier

    # Pareto & Sensitivity grids
    pareto_eps_grid: Tuple[float, ...] = (-0.25, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10)
    beta_sensitivity_grid: Tuple[float, ...] = (10.0, 20.0, 30.0, 50.0)

    # Active 30-min slot ranges matching GTFS service windows
    active_slots_by_service: Dict[str, Tuple[int, ...]] = field(
        default_factory=lambda: {
            "Weekday": tuple([0, 1] + list(range(10, 48))),   # 00-01 & 05-24 (40 slots)
            "Saturday": tuple([0, 1] + list(range(12, 48))),  # 00-01 & 06-24 (38 slots)
            "Sunday": tuple([0, 1] + list(range(16, 48))),    # 00-01 & 08-24 (34 slots)
        }
    )

    # Solver
    mip_rel_gap: float = 0.0
    solver_time_limit_sec: float = 30.0
    max_workers: int = 6

    @property
    def car_effective_capacity(self) -> float:
        return self.car_nominal_capacity * self.tcqsm_load_balance_factor

    @property
    def figures_dir(self) -> Path:
        return self.evidence_dir / "figures"

    @property
    def tables_dir(self) -> Path:
        return self.evidence_dir / "tables"

    def ensure_dirs(self) -> None:
        self.timetables_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir.mkdir(parents=True, exist_ok=True)


# 6 yard-feasible macro-periods where consist length (6/8/10 cars) stays fixed per direction
MACRO_PERIOD_NAMES: Dict[int, str] = {
    0: "Late_Night",  # 00:00-01:00
    1: "Early_AM",    # 05:00-07:00
    2: "AM_Peak",     # 07:00-10:00
    3: "Midday",      # 10:00-16:00
    4: "PM_Peak",     # 16:00-19:00
    5: "Evening",     # 19:00-24:00
}


def slot_to_macro_period(slot: int) -> int:
    hr = slot // 2
    if hr < 5:
        return 0
    if hr < 7:
        return 1
    if hr < 10:
        return 2
    if hr < 16:
        return 3
    if hr < 19:
        return 4
    return 5
