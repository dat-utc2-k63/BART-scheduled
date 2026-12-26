"""Multi-environment configuration (Local & Kaggle GPU T4/P100) for Step 2."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import numpy as np


def _is_kaggle() -> bool:
    return Path("/kaggle/input").exists()


def _find_file(candidates_root: Path, filename: str) -> Path:
    if not candidates_root.exists():
        return candidates_root / filename
    matches = sorted(candidates_root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not locate '{filename}' under {candidates_root}")
    return matches[0]


@dataclass
class Step2Config:
    # Environment
    is_kaggle: bool = field(default_factory=_is_kaggle)
    seed: int = 42

    # Paths (auto-resolved in __post_init__)
    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent.parent)
    gwn_npz_path: Path | None = None
    edge_meta_path: Path | None = None
    station_meta_path: Path | None = None
    yellow_baseline_path: Path | None = None
    output_dir: Path | None = None
    predictions_dir: Path | None = None
    evidence_dir: Path | None = None

    # Forecasting formulation
    lookback: int = 168          # 7 days historical context
    horizon: int = 24            # Day-Ahead 24-hour schedule horizon
    num_edges: int = 95          # Heavy-rail directed edges from Step 1
    quantiles: Tuple[float, float] = (0.5, 0.9)
    train_stride: int = 1        # Hourly sliding windows for Train
    eval_stride: int = 24        # Non-overlapping daily 00:00..23:00 for Val/Test

    # Chronological metadata
    settled_test_end: str = "2026-08-31"
    am_peak_hours: Tuple[int, ...] = (7, 8, 9)
    pm_peak_hours: Tuple[int, ...] = (16, 17, 18)

    # Neural training defaults (tuned for Kaggle T4/P100 16GB VRAM)
    batch_size: int = 32
    eval_batch_size: int = 64
    max_epochs: int = 60
    patience: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    num_workers: int = 0
    use_amp: bool = True

    # LSTM hyperparameters
    lstm_hidden: int = 64
    lstm_layers: int = 2
    lstm_edge_emb: int = 16
    lstm_dropout: float = 0.2

    # Graph WaveNet hyperparameters (receptive field = 191 >= lookback 168; tuned for T4/P100 16GB)
    gwn_residual_channels: int = 32
    gwn_dilation_channels: int = 32
    gwn_skip_channels: int = 64
    gwn_end_channels: int = 64
    gwn_blocks: int = 2
    gwn_dilations: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 32)
    gwn_kernel_size: int = 2
    gwn_gcn_order: int = 2
    gwn_adp_dim: int = 16
    gwn_dropout: float = 0.2
    gwn_decoder_hidden: int = 32

    # LightGBM hyperparameters
    lgbm_n_estimators: int = 1200
    lgbm_learning_rate: float = 0.05
    lgbm_num_leaves: int = 63
    lgbm_min_child_samples: int = 100
    lgbm_subsample: float = 0.8
    lgbm_colsample_bytree: float = 0.8
    lgbm_early_stopping: int = 50
    lgbm_max_train_days: int | None = None

    # Conformal P90 calibration target
    target_p90_coverage: float = 0.90

    def __post_init__(self) -> None:
        if self.is_kaggle:
            k_in = Path("/kaggle/input")
            self.gwn_npz_path = self.gwn_npz_path or _find_file(k_in, "gwn_dataset.npz")
            self.edge_meta_path = self.edge_meta_path or _find_file(k_in, "edge_metadata_heavy_rail.csv")
            self.station_meta_path = self.station_meta_path or _find_file(k_in, "station_metadata.csv")
            self.yellow_baseline_path = self.yellow_baseline_path or _find_file(k_in, "yellow_line_baseline.json")
            self.output_dir = self.output_dir or Path(os.environ.get("BART_STEP2_OUT", "/kaggle/working/step2_outputs"))
            self.predictions_dir = self.predictions_dir or Path("/kaggle/working/predictions")
            self.evidence_dir = self.evidence_dir or Path("/kaggle/working/step2_evidence")
        else:
            proc = self.root_dir / "data" / "processed"
            self.gwn_npz_path = self.gwn_npz_path or (proc / "tensors" / "gwn_dataset.npz")
            self.edge_meta_path = self.edge_meta_path or (proc / "metadata" / "edge_metadata_heavy_rail.csv")
            self.station_meta_path = self.station_meta_path or (proc / "metadata" / "station_metadata.csv")
            self.yellow_baseline_path = self.yellow_baseline_path or (proc / "metadata" / "yellow_line_baseline.json")
            self.output_dir = self.output_dir or Path(
                os.environ.get("BART_STEP2_OUT", str(self.root_dir / "data" / "step2_outputs"))
            )
            self.predictions_dir = self.predictions_dir or (self.root_dir / "data" / "predictions")
            self.evidence_dir = self.evidence_dir or (self.root_dir / "reports" / "step2_evidence")

    def ensure_output_dirs(self) -> None:
        for d in (
            self.output_dir,
            self.predictions_dir,
            self.evidence_dir / "figures",
            self.evidence_dir / "tables",
        ):
            Path(d).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
