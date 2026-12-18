"""Guarded single-day BESS-JPL GEOS-5 FP input generator (#97)."""

import logging
from GEOS5FP import GEOS5FP

GEOS5FP_INPUTS = ["Ca", "wind_speed_mps"]
logger = logging.getLogger(__name__)


def generate_BESSJPL_GEOS5FP_inputs_single_day(filename: str = None, update_package_data: bool = True):
    try:
        from ECOv002_calval_tables import load_calval_table
    except ImportError:
        logger.warning("Skipping example: optional dependency 'ECOv002_calval_tables' is not installed.")
        return None

    full_df = load_calval_table()
    first_date = str(full_df["time_UTC"].iloc[0]).split(" ")[0]
    targets_df = full_df[full_df["time_UTC"].astype(str).str.startswith(first_date)].copy()
    if len(targets_df) == 0:
        return None

    conn = GEOS5FP()
    results_df = conn.query(target_variables=GEOS5FP_INPUTS, targets_df=targets_df, verbose=True)

    if update_package_data and filename:
        results_df.to_csv(filename, index=False)

    return results_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    generate_BESSJPL_GEOS5FP_inputs_single_day()
