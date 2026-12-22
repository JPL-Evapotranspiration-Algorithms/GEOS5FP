"""Guarded FLiESANN GEOS-5 FP input generator (#97)."""

import logging
from GEOS5FP import GEOS5FP

GEOS5FP_INPUTS = ["COT", "AOT", "vapor_gccm", "ozone_cm", "wind_speed_mps", "Ca"]
logger = logging.getLogger(__name__)


def generate_FLiESANN_GEOS5FP_inputs(filename: str = None, update_package_data: bool = True):
    try:
        from ECOv002_calval_tables import load_times_locations
    except ImportError:
        logger.warning("Skipping example: optional dependency 'ECOv002_calval_tables' is not installed.")
        return None

    targets_df = load_times_locations()
    conn = GEOS5FP()
    results_df = conn.query(target_variables=GEOS5FP_INPUTS, targets_df=targets_df, verbose=True)

    if update_package_data and filename:
        results_df.to_csv(filename, index=False)

    return results_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    generate_FLiESANN_GEOS5FP_inputs()
