"""Configuration and constants for Step 4 SimPy verification and Monte Carlo stress testing."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Step4Config:
    project_root: Path = PROJECT_ROOT
    meta_dir: Path = PROJECT_ROOT / "data" / "processed" / "metadata"
    processed_parquet_dir: Path = PROJECT_ROOT / "data" / "processed" / "parquet"
    forecast_parquet: Path = PROJECT_ROOT / "data" / "predictions" / "yellow_line_test_forecast.parquet"
    timetables_parquet: Path = PROJECT_ROOT / "data" / "timetables" / "yellow_line_timetables_all_test.parquet"
    step3_daily_summary: Path = PROJECT_ROOT / "data" / "timetables" / "daily_optimization_summary.csv"
    evidence_dir: Path = PROJECT_ROOT / "reports" / "step4_evidence"
    final_summary_md: Path = PROJECT_ROOT / "reports" / "final_thesis_summary.md"

    # Common Random Numbers (CRN) replications across ALL 518 Test days
    crn_seeds: Tuple[int, ...] = (42, 43, 44, 45, 46)

    # Monte Carlo Stress Testing on top peak weekdays
    stress_num_days: int = 20
    stress_seeds: Tuple[int, ...] = (101, 102, 103, 104, 105, 106, 107, 108, 109, 110)
    stress_surge_levels: Tuple[float, ...] = (0.0, 0.10, 0.15, 0.20, 0.25)
    stress_delay_prob: float = 0.12          # BART on-time performance ~88-95%
    stress_delay_range_min: Tuple[float, float] = (1.0, 3.0)
    dwell_per_pax_min: float = 0.0020        # extra dwell sec = 0.12s/pax above baseline
    max_extra_dwell_min: float = 1.5         # capped extra dwell at congested stations
    min_train_sep_min: float = 0.5           # minimum non-overtaking separation at same platform

    # Scenarios evaluated
    scenarios: Tuple[str, ...] = ("GTFS_Baseline", "Deterministic_MILP", "Robust_MILP", "Oracle_MILP")
    stress_scenarios: Tuple[str, ...] = ("GTFS_Baseline", "Deterministic_MILP", "Robust_MILP")

    # Parallel workers
    max_workers: int = 6

    # Line-level daily trip frequencies from GTFS (used for line-consistent O-D sharing)
    line_freq_by_service: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: {
            "Weekday": {"Yellow": 103.0, "Red": 45.0, "Blue": 59.0, "Green": 44.0, "Orange": 60.0},
            "Saturday": {"Yellow": 57.0, "Red": 42.0, "Blue": 50.0, "Green": 46.0, "Orange": 50.0},
            "Sunday": {"Yellow": 51.0, "Red": 36.0, "Blue": 42.0, "Green": 42.0, "Orange": 42.0},
        }
    )

    @property
    def figures_dir(self) -> Path:
        return self.evidence_dir / "figures"

    @property
    def tables_dir(self) -> Path:
        return self.evidence_dir / "tables"

    def ensure_dirs(self) -> None:
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir.mkdir(parents=True, exist_ok=True)
