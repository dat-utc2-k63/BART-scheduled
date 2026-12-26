"""End-to-end orchestrator for Step 1: download -> clean & map -> graph & flows -> evidence."""
from __future__ import annotations

import time

from src.build_graph_and_flows import run_build_graph_and_flows
from src.clean_and_map import run_clean_and_map
from src.download_data import download_all
from src.generate_evidence import run_generate_evidence


def main() -> None:
    t0 = time.time()
    print("=" * 72)
    print("BART Predict-then-Optimize | Step 1 Pipeline")
    print("=" * 72)

    print("\n--- [1/4] Downloading raw datasets (O-D 2019-2026, GTFS, Open-Meteo) ---")
    download_all()

    print("\n--- [2/4] Cleaning, mapping stations, auditing & aligning timeline ---")
    run_clean_and_map()

    print("\n--- [3/4] Building graph, comparing SP vs MNL, computing edge flows & exports ---")
    run_build_graph_and_flows()

    print("\n--- [4/4] Generating report evidence tables & 300-DPI charts ---")
    run_generate_evidence()

    print("\n" + "=" * 72)
    print(f"Step 1 completed successfully in {time.time() - t0:.1f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()
