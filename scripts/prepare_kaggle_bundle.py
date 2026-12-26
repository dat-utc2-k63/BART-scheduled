"""Package Step 1 processed tensors, metadata, and src/step2 code into a Kaggle Dataset bundle."""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUNDLE_DIR = ROOT / "kaggle_bundle" / "bart_step2_dataset"
BUNDLE_ZIP = ROOT / "kaggle_bundle" / "bart_step2_bundle.zip"

DATA_FILES = [
    ("data/processed/tensors/gwn_dataset.npz", "data/processed/tensors/gwn_dataset.npz"),
    ("data/processed/metadata/edge_metadata_heavy_rail.csv", "data/processed/metadata/edge_metadata_heavy_rail.csv"),
    ("data/processed/metadata/station_metadata.csv", "data/processed/metadata/station_metadata.csv"),
    ("data/processed/metadata/yellow_line_baseline.json", "data/processed/metadata/yellow_line_baseline.json"),
]


def build_bundle() -> Path:
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    # Copy required Step 1 processed files
    for src_rel, dst_rel in DATA_FILES:
        src = ROOT / src_rel
        if not src.exists():
            raise FileNotFoundError(f"Missing required Step 1 file: {src}")
        dst = BUNDLE_DIR / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # Copy src/step2 Python code (excluding __pycache__)
    dst_src = BUNDLE_DIR / "src" / "step2"
    shutil.copytree(
        ROOT / "src" / "step2",
        dst_src,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
    )
    # Create empty src/__init__.py for clean imports
    (BUNDLE_DIR / "src" / "__init__.py").write_text("", encoding="utf-8")

    # Kaggle dataset-metadata.json template (pass dataset_id or replace placeholder)
    meta = {
        "title": "BART Step 2 Dataset and Code",
        "id": "tradamduy/bart-step2-dataset",
        "licenses": [{"name": "CC-BY-4.0"}],
    }
    (BUNDLE_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Zip cleanly for 1-file upload to Kaggle Datasets
    if BUNDLE_ZIP.exists():
        BUNDLE_ZIP.unlink()
    with zipfile.ZipFile(BUNDLE_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in sorted(BUNDLE_DIR.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(BUNDLE_DIR))

    mb = BUNDLE_ZIP.stat().st_size / (1024 * 1024)
    print(f"[bundle] Created Kaggle bundle dir: {BUNDLE_DIR}")
    print(f"[bundle] Created Kaggle zip:        {BUNDLE_ZIP} ({mb:.2f} MB)")
    print("[bundle] Upload bart_step2_bundle.zip as a Private Dataset on Kaggle, then attach it to notebooks/step2_kaggle_training.ipynb.")
    return BUNDLE_ZIP


if __name__ == "__main__":
    build_bundle()
