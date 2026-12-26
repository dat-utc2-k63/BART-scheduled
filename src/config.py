"""Central configuration for BART Predict-then-Optimize Step 1."""
from pathlib import Path

# Project directories
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_OD_DIR = RAW_DIR / "od"
RAW_GTFS_DIR = RAW_DIR / "gtfs"
RAW_GTFS_EXTRACTED = RAW_GTFS_DIR
RAW_WEATHER_DIR = RAW_DIR / "weather"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_TENSORS_DIR = PROCESSED_DIR / "tensors"
PROCESSED_PARQUET_DIR = PROCESSED_DIR / "parquet"
PROCESSED_META_DIR = PROCESSED_DIR / "metadata"
REPORTS_DIR = ROOT_DIR / "reports"
EVIDENCE_DIR = REPORTS_DIR / "step1_evidence"
EVIDENCE_FIGURES_DIR = EVIDENCE_DIR / "figures"
EVIDENCE_TABLES_DIR = EVIDENCE_DIR / "tables"
DOCS_DIR = ROOT_DIR / "docs"

# Official data sources
RIDERSHIP_BASE_URL = "https://ridership.bart.gov/data/hourly-od/"
GTFS_URL = "https://www.bart.gov/dev/schedules/google_transit.zip"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"

# Exact file manifests discovered from https://ridership.bart.gov/data/hourly-od/index.html
COVID_YEARS = [2019, 2020, 2021, 2022]
MODEL_ANNUAL_GZ_YEARS = [2023, 2024]

OD_ANNUAL_GZ_FILES = {
    yr: f"date-hour-soo-dest-{yr}.csv.gz" for yr in (COVID_YEARS + MODEL_ANNUAL_GZ_YEARS)
}

OD_MONTHLY_ZIP_2025 = [f"2025{m:02d}_FlatODbyHour.zip" for m in range(1, 13)]
OD_MONTHLY_ZIP_2026_SETTLED = [f"2026{m:02d}_FlatODbyHour.zip" for m in range(1, 9)]
OD_MONTHLY_ZIP_2026_PROVISIONAL = [
    f"2026{m:02d}_FlatODbyHour_provisional.zip" for m in range(9, 12)
]
OD_MONTHLY_ZIP_ALL = (
    OD_MONTHLY_ZIP_2025 + OD_MONTHLY_ZIP_2026_SETTLED + OD_MONTHLY_ZIP_2026_PROVISIONAL
)

# Weather coordinates (San Francisco & Oakland corridor)
WEATHER_LOCATIONS = {
    "sf": {"lat": 37.7749, "lon": -122.4194, "name": "San Francisco"},
    "oak": {"lat": 37.8044, "lon": -122.2712, "name": "Oakland"},
}
WEATHER_START_DATE = "2023-01-01"
WEATHER_END_DATE = "2026-11-30"
WEATHER_TIMEZONE = "America/Los_Angeles"
WEATHER_VARS = "temperature_2m,precipitation,rain,wind_speed_10m,weather_code"

# Network & subsystem definitions
EBART_STATIONS = {"ANTC", "PCTR"}
OAK_STATIONS = {"OAKL"}
EBART_EDGES = {("ANTC", "PCTR"), ("PCTR", "ANTC"), ("PCTR", "PITT"), ("PITT", "PCTR")}
OAK_EDGES = {("COLS", "OAKL"), ("OAKL", "COLS")}
TRANSBAY_EDGES = {("WOAK", "EMBR"), ("EMBR", "WOAK")}

# Official BART line colors (for plotting & metadata)
LINE_COLORS = {
    "Yellow": "#F5B800",   # slightly deepened gold for high contrast on white slides
    "Red": "#ED1C24",
    "Blue": "#0099CC",
    "Green": "#339933",
    "Orange": "#FF7F00",
    "Grey": "#8C9AA6",
}

# Route assignment parameters
TRANSFER_PENALTY_SEC = 300.0   # 5 minutes baseline transfer penalty
MNL_THETA_PER_SEC = 0.005      # 0.30 per minute (standard logit dispersion)
K_SHORTEST = 3                 # top K distinct physical paths
MAX_COST_GAP_SEC = 900.0       # ignore paths > 15 min worse than best path
SENSITIVITY_PENALTIES = [180.0, 300.0, 480.0]

# Chronological train/val/test split (no data leakage)
TRAIN_START = "2023-01-01"
TRAIN_END = "2024-12-31"
VAL_START = "2025-01-01"
VAL_END = "2025-06-30"
TEST_START = "2025-07-01"

# Provisional data quality thresholds
PROV_MIN_DAY_COVERAGE = 0.90
PROV_MAX_ANOMALOUS_DROP = 0.30

# Canonical heavy-rail Yellow Line station sequence (Southbound: PITT -> SFIA/MLBR)
YELLOW_HEAVY_RAIL_SEQ_S = [
    "PITT", "NCON", "CONC", "PHIL", "WCRK", "LAFY", "ORIN", "ROCK", "MCAR",
    "19TH", "12TH", "WOAK", "EMBR", "MONT", "POWL", "CIVC", "16TH", "24TH",
    "GLEN", "BALB", "DALY", "COLM", "SSAN", "SBRN", "SFIA",
]
YELLOW_MLBR_EXTENSION = ["SFIA", "MLBR"]
YELLOW_EBART_EXTENSION = ["ANTC", "PCTR", "PITT"]

# BART Fleet of the Future (D/E cars) reference capacity parameters
BART_CAR_SEATS = 54
BART_CAR_CRUSH_CAP = 190
BART_YELLOW_CONSIST_OPTIONS = [6, 8, 10]
BART_YELLOW_DEFAULT_CARS = 8

# Rain threshold (mm/hour or mm/day for daily analysis)
RAINY_HOUR_MM = 0.5
RAINY_DAY_LIGHT_MM = 0.5
RAINY_DAY_MOD_MM = 5.0


def ensure_dirs() -> None:
    for d in (
        RAW_OD_DIR,
        RAW_GTFS_DIR,
        RAW_WEATHER_DIR,
        PROCESSED_TENSORS_DIR,
        PROCESSED_PARQUET_DIR,
        PROCESSED_META_DIR,
        EVIDENCE_FIGURES_DIR,
        EVIDENCE_TABLES_DIR,
        DOCS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
