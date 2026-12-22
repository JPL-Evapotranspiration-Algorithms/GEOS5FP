"""Guarded advanced spatio-temporal example (#97)."""

from pathlib import Path
from GEOS5FP import GEOS5FPConnection
from spatiotemporal_utils import load_spatiotemporal_csv


def main():
    csv_path = Path(__file__).resolve().parent.parent / "notebooks" / "spatio_temporal.csv"
    if not csv_path.exists():
        print(f"Skipping advanced_spatio_temporal_example: missing fixture {csv_path}")
        return

    gdf = load_spatiotemporal_csv(str(csv_path))
    conn = GEOS5FPConnection()
    print(f"Loaded {len(gdf)} records; connection ready: {conn.remote}")


if __name__ == "__main__":
    main()
