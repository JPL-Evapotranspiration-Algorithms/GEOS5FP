"""Guarded GEOS5FP download example (#97)."""

from GEOS5FP import GEOS5FP


def main():
    try:
        from sentinel_tiles import sentinel_tiles
    except ImportError:
        print("Skipping example_download: optional dependency 'sentinel_tiles' is not installed.")
        return

    geos5fp = GEOS5FP()
    geometry = sentinel_tiles.grid("11SPS")
    timestamp = "2025-02-22 12:00:00"
    print("Ta_C:", geos5fp.Ta_C(time_UTC=timestamp, geometry=geometry))


if __name__ == "__main__":
    main()
