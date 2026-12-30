# Changelog

All notable changes to `GEOS5FP` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.28.1] - 2026-12-30

### Changed
- Removed duplicated upstream CMR documentation from `README.md` and consolidated `GEOS5FP` concurrency and caching documentation.
- Moved the full release history from `README.md` into `CHANGELOG.md`.
- Organized full usage documentation into `docs/usage.md` and reference tables into `docs/reference.md`, keeping `README.md` focused on installation, quickstart, return types, and concurrency/caching.

## [2.28.0] - 2026-12-15

### Changed
- Scoped to output-invariant ECOSTRESS Collection 3 performance scaling (`#86`–`#91`): added lock-free fast-path cache hits with in-process `netCDF4` validation (`#86`), NFS/GPFS-safe `_FileLock` with `O_CREAT | O_EXCL` stale-lock eviction (`#87`), shared on-disk directory listing cache with TTL (`#88`), per-instance in-memory raster cache (`#89`), `Client-Id: JPL-ECOSTRESS-C3-PGE` headers with bounded semaphores and jittered backoff (`#90`), and atomic quarantine of corrupt `.nc4` files (`#91`).

## [2.27.0] - 2026-11-23

### Fixed
- Applied `VARIABLE_TRANSFORMATIONS` in `GEOS5FPConnection.variable()` for raster / `interpolate()` results so `vapor_gccm()` (`TQV / 10.0` in g cm^-2) and `ozone_cm()` (`TO3 / 1000.0` in cm) apply unit conversions consistently across gridded raster and point queries (`#83`).

## [2.26.0] - 2026-11-23

### Added
- Explicit `return_dict` option to `.query()` for gridded geometries (`#76`).
- `Td_C()` and computed `'Td_C'` (`#78`).
- Deprecated `wind_speed()` wrapper delegating to `wind_speed_mps()` (`#80`).

### Changed
- Unpacked `MultiPoint` geometries in spatio-temporal batch `.query()` (`#74`).
- Added writable `tempfile.gettempdir()` fallback when `pooch.os_cache()` is read-only (`#75`).
- Honored `allow_fallback=True` on single-timestamp point `.query()` calls (`#77`).
- Routed `COMPUTED_VARIABLES` in `GEOS5FPConnection.variable()` (`#79`).
- Preserved `point_index` in `MultiPoint` `time_range` queries (`#81`).

## [2.25.0] - 2026-11-23

### Added
- Multi-variable raster `dict[str, Raster]` returns (`#65`) and standalone `query()` raster support (`#66`).
- All 14 `COMPUTED_VARIABLES` across batch, point, and time-series modes (`#61`, `#62`).
- TTL expiration and `refresh=True` invalidation to directory listing caches (`#68`).

### Changed
- Unified single-element sequence & `variables=` alias handling on gridded geometries (`#60`).
- Applied `vapor_gccm` and `ozone_cm` unit transformations (`#63`) and linear temporal interpolation in batch queries (`#64`).
- Scoped socket timeouts with thread locking and added retry backoff to `query_geos5fp_point_multi` (`#67`).
- Deprecated `save_products` and hardened `HEAD` checks (`#69`).
- Relocated root scripts to `examples/`, converted root point tests to mocked unit tests (`#70`), and moved script-only packages to optional dependencies (`#71`).

## [2.24.0] - 2026-11-17

### Added
- Direct `netCDF4` reading (`_read_via_netcdf4`) and validation (`_validate_with_netcdf4`) fallbacks when `gdal_HDF5.so` is unavailable.
- Inter-process file locking (`_granule_file_lock`) and `albedo_visible`/`albedo_NIR` computed variables.

### Fixed
- Subprocess `ImportError` JSON serialization.

### Changed
- Set `requires-python = ">=3.11"`.

## [2.23.0] - 2026-11-10

### Added
- Enabled `pooch` download progress bar display and added `examples/download_progress.py`.

## [2.22.0] - 2026-11-10

### Changed
- Replaced custom streaming download transport with `pooch.HTTPDownloader` using out-of-tree temporary staging and atomic cross-device publication (`_publish_staged_file`).

## [2.21.0] - 2026-10-12

### Fixed
- Default `expected_hours` (`[1.5, 4.5, ..., 22.5]`) for 3-hourly `tavg3_*` products.

## [2.20.0] - 2026-07-23

### Fixed
- Restored single-time raster snapshot routing in `GEOS5FPConnection.query()` and fixed `MultiPoint` OPeNDAP queries.

## [2.19.0] - 2026-01-20

### Added
- `PAR_albedo` and `NIR_albedo` methods and constants.

## [2.18.0] - 2026-01-16

### Added
- `Tmin_C` computed variable.

## [2.17.0] - 2026-01-16

### Changed
- Reduced batch time-clustering window to 1 day and fixed multi-dataset batch count estimation.

## [2.16.0] - 2026-01-15

### Changed
- Disabled `tqdm` notebook progress bars to prevent UI freezing.

## [2.15.0] - 2026-01-14

### Changed
- Extended `rasters` point wrapper unwrapping to single-time point queries.

## [2.14.0] - 2026-01-02

### Added
- Unwrapping for `rasters` point geometry wrapper objects in batch queries.

## [2.13.0] - 2026-01-02

### Changed
- Standardized single-variable non-raster queries to return 1D `numpy.ndarray`.

## [2.12.0] - 2026-01-02

### Changed
- Extracted `query()` into standalone `GEOS5FP/query.py` module.

## [2.11.0] - 2025-12-30

### Added
- 7-day temporal chunking for long single-point OPeNDAP time-series queries.

## [2.10.0] - 2025-12-23

### Changed
- Unified variable retrieval methods under `.query()` and added single-point geometry broadcasting.

## [2.9.1] - 2025-12-22

### Added
- 120s socket timeouts and retry backoff to OPeNDAP point queries.

## [2.9.0] - 2025-12-19

### Added
- Detailed per-step progress and ETA logging for granule searches and time-series queries.

## [2.8.0] - 2025-12-18

### Added
- `pd.DatetimeIndex` support and suppressed timezone/NumPy warnings in tests.

## [2.7.0] - 2025-12-18

### Added
- Support for passing `pandas.Series`, lists, tuples, and NumPy arrays as `time_UTC`.

## [2.6.0] - 2025-12-16

### Changed
- Renamed visible albedo fraction to `PAR_proportion` alongside `NIR_proportion`.

## [2.5.0] - 2025-12-16

### Added
- Visible/NIR albedo scale factors, examples, and expanded `README.md` documentation.

## [2.4.0] - 2025-12-10

### Added
- `Ca` alias, `wind_speed_mps`, and `decode_cf=False` OPeNDAP optimization to eliminate remote hangs.

## [2.3.0] - 2025-11-25

### Added
- Elapsed time and ETA progress logging/bars for batch and point queries.

## [2.1.0] - 2025-11-25

### Added
- `targets_df` table enrichment, `cluster_times`, `calculate_RH`, computed variables (`RH`, `Ta_C`, etc.), SSL helper modules, and `lanczos` default resampling.

## [2.0.1] - 2025-11-25

### Fixed
- Suppressed `NumExpr` thread-count log messages on package import.

## [2.0.0] - 2025-11-24

### Added
- OPeNDAP point/time-series queries (`GEOS5FP_point.py`), CSV-driven variable registry (`variables.csv`), vectorized table queries, and unit test suite.

## [1.3.2] - 2025-11-05

### Added
- Multi-stage SSL fallback including legacy `DEFAULT@SECLEVEL=1` cipher context.

## [1.3.1] - 2025-10-28

### Added
- `GEOS5FPSSLError` and automatic SSL verification fallback for NCCS connections.

## [1.3.0] - 2025-10-27

### Added
- Comprehensive NetCDF validation (`validate_GEOS5FP_NetCDF_file`) with subprocess isolation against C++/GDAL crashes.

## [1.2.4] - 2025-10-24

### Added
- Nearest-neighbor resampling when reading granules for `Point` geometries.

## [1.2.3] - 2025-08-04

### Added
- `ChunkedEncodingError` and `ConnectionError` retry handling; switched to `importlib.metadata` versioning.

## [1.2.2] - 2025-07-22

### Changed
- Reduced verbose directory initialization logging.

## [1.2.1] - 2025-07-22

### Changed
- Cleaned up unused constant imports in `GEOS5FP_granule.py`.

## [1.2.0] - 2025-07-22

### Changed
- Removed `working_directory`; defaulted `download_directory` to `~/data/GEOS5FP`; replaced `wget` with `requests` + `tqdm`; improved date/time string parsing.

## [1.1.2] - 2025-07-15

### Changed
- Reduced redundant remote HTTP `HEAD` requests when granules are already cached locally.

## [1.1.1] - 2025-03-28

### Changed
- Renamed package to uppercase `GEOS5FP`; skipped remote checks when local files exist; removed intermediate product files.

## [1.0.7] - 2025-03-10

### Added
- `brew` and `mamba` installation instructions for `wget`.

## [1.0.6] - 2025-03-10

### Changed
- Updated README installation instructions for `wget`.

## [1.0.5] - 2025-02-28

### Changed
- Standardized module-level loggers across connection and granule classes.

## [1.0.4] - 2025-02-26

### Added
- Exported `constants` and `exceptions` at package top level.

## [1.0.3] - 2025-02-26

### Fixed
- Relative imports, added dependency import tests, and configured GitHub Actions CI.

## [1.0.2] - 2025-02-26

### Changed
- Modularized monolithic script into `GEOS5FPConnection`, `GEOS5FPGranule`, `HTTP_listing`, `constants`, and `exceptions`.

## [1.0.1] - 2024-07-20

### Added
- Initial PyPI release (`geos5fp`); HTTP directory listing, `wget` download, temporal interpolation, and spatial downscaling.
