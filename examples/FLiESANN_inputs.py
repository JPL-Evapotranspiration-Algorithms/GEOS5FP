"""Guarded FLiESANN inputs example (#97)."""

from pathlib import Path
from GEOS5FP import GEOS5FPConnection


def main():
    csv_path = Path("notebooks/ECOv003_calval_times_locations.csv")
    if not csv_path.exists():
        print(f"Skipping FLiESANN_inputs: missing fixture {csv_path}")
        return

    conn = GEOS5FPConnection()
    print(f"Connection ready: {conn.remote}")


if __name__ == "__main__":
    main()
