# Comprehensive Development Plan: `GEOS5FP` (`v1.0.1` – `v2.28.0`)

**Author:** Gregory H. Halverson (NASA Jet Propulsion Laboratory)

**Repository:** [JPL-Evapotranspiration-Algorithms/GEOS5FP](https://github.com/JPL-Evapotranspiration-Algorithms/GEOS5FP)

**Date:** December 15, 2026

**Completed Milestones:** `v1.0.1` – `v2.28.0` (186 passing unit tests)

**Downstream Ecosystem:** `ECOv003-L3T-L4T-JET`, `ECOv003-L2T-STARS`, `JET3`, `BESS-JPL`, `FLiESANN`, `PM-JPL`, `AquaSEBS`

## Executive Summary

The `GEOS5FP` Python package provides programmatic retrieval, spatio-temporal interpolation, empirical downscaling, and tabular extraction for NASA's **GEOS-5 Forward Processing (GEOS-5 FP)** near-real-time meteorological assimilation products.

Across 46 releases from `v1.0.1` (July 2024) through `v2.28.0` (December 2026), `GEOS5FP` evolved from a monolithic raster download-and-interpolation script into a modular, multi-modal, high-concurrency scientific data access engine supporting:

* **Gridded raster retrieval and empirical downscaling** via `rasters`, `netCDF4`, and GDAL
* **High-throughput OPeNDAP point, multi-point, time-series, and batch table queries** via `xarray`, `netCDF4`, `pandas`, and `geopandas`
* **Automatic evaluation and consistent physical unit scaling of derived meteorological variables** across gridded, point, time-series, and batch modes
* **HPC/PGE shared-storage concurrency (`14–16x`, ~820–910 concurrent workers)** via lock-free fast-path cache hits, double-checked NFS/GPFS-safe advisory locking (`_FileLock`), shared on-disk directory listing caches with TTL, per-instance in-memory raster caching, pre-commit NetCDF4 integrity validation, corrupt-file quarantine/recovery, and bounded HTTP/OPeNDAP concurrency (`Client-Id: JPL-ECOSTRESS-C3-PGE`)

This document consolidates the complete release history (`v1.0.1` – `v2.28.0`), the engineering specifications for `v2.26.0` (`#74`–`#81`), `v2.27.0` (`#83`), and `v2.28.0` (`performance_improvement` Wave 1 LOM Scaling), and the coordinated multi-repository rollout across `ECOv003-L2T-STARS`, `JET3`, `ECOv003-L3T-L4T-JET`, and the `ecostress-level-2-3-4` container.

---

## Part I: Completed Development History (`v1.0.1` – `v2.25.0`)

### Era 1: Monolithic Prototype & Initial PyPI Release (`v1.0.1` – `v1.0.7`, June 2024 – March 2025)

* **`v1.0.1` (2024-07-20):** Initial PyPI release (`geos5fp`), containing `geos5fp/geos5fp.py` and `geos5fp/downscaling/downscaling.py` implementing HTTP directory scraping (`BeautifulSoup`), `wget` downloads, linear temporal interpolation (`before_and_after` / `interpolate`), and empirical spatial downscaling (`linear_downscale`, `bias_correct`, `downscale_air_temperature`, `downscale_soil_moisture`, `downscale_vapor_pressure_deficit`, and `downscale_relative_humidity`).
* **`v1.0.2` – `v1.0.7` (2025-02-26 – 2025-03-10):** Modularized the package into `GEOS5FPConnection`, `GEOS5FPGranule`, `HTTP_listing`, `constants`, `exceptions`, and `Timer`; fixed relative imports; configured GitHub Actions CI; and documented `wget` installation via `brew`/`mamba`.

### Era 2: Local Cache Simplification, Uppercase Rebranding & Pure-Python Downloads (`v1.1.1` – `v1.2.4`, March 2025 – October 2025)

* **`v1.1.1` – `v1.1.2` (2025-03-28 – 2025-07-15):** Renamed the package to uppercase `GEOS5FP`; short-circuited remote HTTP checks when local files already existed; and eliminated intermediate GeoTIFF product caches (`GEOS5FP_products`) and `working_directory` in favor of a single `download_directory` (`~/data/GEOS5FP`).
* **`v1.2.0` – `v1.2.4` (2025-07-22 – 2025-10-24):** Replaced `wget` with pure-Python chunked `requests` streaming and `tqdm` progress bars; added flexible string date/time parsing (`dateutil.parser`); migrated to dynamic `importlib.metadata` versioning; added `ChunkedEncodingError` / `ConnectionError` retry handling; and added nearest-neighbor resampling for `Point` granule reads.

### Era 3: Crash-Resilient NetCDF Validation & SSL Hardening (`v1.3.0` – `v1.3.2`, October 2025 – November 2025)

* **`v1.3.0` (2025-10-27):** Introduced `validate_GEOS5FP_NetCDF_file.py` with comprehensive integrity checks (file size, filename regex, CRS/bounds, variables, NaN ratios) executed inside an isolated subprocess (`_validate_in_subprocess`) with JSON IPC and configurable timeouts to protect parent pipelines from C++ `SIGABRT`/segfault crashes in GDAL/HDF5.
* **`v1.3.1` – `v1.3.2` (2025-10-28 – 2025-11-05):** Added `GEOS5FPSSLError`, `create_robust_session`, `create_legacy_ssl_context`, and multi-stage SSL fallback handling for NASA NCCS connections.

### Era 4: OPeNDAP Point Queries, Vectorized Tables & Computed Variables (`v2.0.0` – `v2.11.0`, November 2025 – December 2025)

* **`v2.0.0` – `v2.1.0` (2025-11-24 – 2025-11-25):** Introduced `GEOS5FP_point.py` (`query_geos5fp_point`, `query_geos5fp_point_multi`) using `xarray` and `netCDF4` against NASA's OPeNDAP server (`opendap.nccs.nasa.gov/dods/GEOS-5/fp/0.25_deg/assim`); centralized variable mappings into `GEOS5FP/variables.csv`; implemented vectorized spatio-temporal batching (`targets_df`, coordinate grouping, `cluster_times`); added derived meteorological variables (`RH`, `Ta_C`, `Ea_Pa`, `SVP_Pa`, `VPD_kPa`, `Td_K`); set default downsampling to `lanczos`; and established a comprehensive `pytest` suite.
* **`v2.3.0` – `v2.11.0` (2025-11-25 – 2025-12-30):** Added elapsed time and ETA progress tracking; disabled xarray CF decoding/locking on remote OPeNDAP datasets; added socket timeouts and retry backoff; added `Ca` alias, `wind_speed_mps`, and albedo proportion factors; added `pandas.Series` / `DatetimeIndex` / array `time_UTC` support; and implemented 7-day temporal chunking for long single-point time-series queries.

### Era 5: Query Modularization, Pooch Staged Downloads, GDAL Independence & Query Parity (`v2.12.0` – `v2.25.0`, December 2025 – November 2026)

* **`v2.12.0` – `v2.21.0` (2026-01-02 – 2026-10-12):** Extracted `query()` into `GEOS5FP/query.py`; standardized single-variable non-raster queries to return `numpy.ndarray`; added unwrapping for `rasters` point geometry wrappers; added `Tmin_C`, `PAR_albedo`, and `NIR_albedo`; restored single-time raster snapshot routing; and fixed default `expected_hours` (`[1.5, 4.5, ..., 22.5]`) for 3-hourly `tavg3` products.
* **`v2.22.0` – `v2.23.0` (2026-11-10):** Replaced custom `requests` chunk loops and removed `GEOS5FP/download_file.py` in favor of `pooch.HTTPDownloader` with per-attempt temporary staging under `pooch.os_cache("GEOS5FP")` (outside cloud-synced `download_directory` paths), atomic cross-device publication (`_publish_staged_file`), verified HTTPS, and progress bars.
* **`v2.24.0` (2026-11-17):** Switched primary NetCDF validation to `netCDF4.Dataset` (`_validate_with_netcdf4`) and added `GEOS5FPGranule._read_via_netcdf4` fallback so valid `.nc4` granules load reliably even when GDAL's `gdal_HDF5.so` plugin is absent; fixed subprocess `ImportError` JSON serialization; added inter-process file locking (`_granule_file_lock`); registered `albedo_visible` and `albedo_NIR`; and set minimum Python support to `>=3.11`.
* **`v2.25.0` (2026-11-23):** Resolved `#60`–`#71` (unified 1-element sequences and `variables=` alias on gridded geometries; added `dict[str, Raster]` multi-variable raster returns and standalone `query()` raster support; implemented all 14 `COMPUTED_VARIABLES` and OPeNDAP unit scaling; added linear temporal interpolation in batch queries; added socket timeout locking, retry backoff on `query_geos5fp_point_multi`, and TTL cache expiration; trimmed runtime dependencies and relocated scripts to `examples/`).

---

## Part II: Completed Spatial Query & Container Resilience Release (`v2.26.0`, November 23, 2026)

Integration testing across `ECOv003-L3T-L4T-JET v1.23.0` and `JET3 v3.2.0` identified eight spatial-query edge cases, container filesystem constraints, and API parity items (`#74`–`#81`), all resolved in **`GEOS5FP v2.26.0`**:

1. **Spatial & Tabular `.query()` Correctness (`#74`, `#76`, `#77`, `#81` — `GEOS5FP/query.py`):**
   * **Issue `#74` (`UPD-1`, Critical) — Unpack `MultiPoint` Geometries in Spatio-Temporal Batch `.query()`:** Unpacked `pts = list(unwrapped_input_geom.geoms)` when `len(pts) == len(times)` (broadcasting single-point `MultiPoint`s and raising `ValueError` on length mismatch).
   * **Issue `#76` (`UPD-3`, High) — Explicit `return_dict` Option on Gridded `.query()`:** Added `return_dict: bool = False` to `query()` so callers expecting `dict[str, Raster]` receive a dictionary even when querying a single variable (`variables=["CO2SC"]`), while preserving `return_dict=False` returning a `Raster` by default.
   * **Issue `#77` (`UPD-4`, Medium) — Honor `allow_fallback=True` on Single-Timestamp Point Queries:** Added `_fallback_single_point_via_interpolate()` so single-timestamp `Point`/`MultiPoint` `.query()` calls fall back to `conn.interpolate()` (with `VARIABLE_TRANSFORMATIONS`) when OPeNDAP fails and `allow_fallback=True`.
   * **Issue `#81` (`UPD-8`, Low) — Preserve Point Identity in `MultiPoint` `time_range` Queries:** Attached a `point_index` column and returned a time-indexed `GeoDataFrame` containing `geometry` whenever `len(points) > 1`.
2. **Read-Only Container Staging Resilience (`#75` — `GEOS5FP/GEOS5FP_connection.py`):**
   * **Issue `#75` (`UPD-2`, High) — Writable Fallback for Pooch Staging Root:** Added `_resolve_staging_root()` to probe `pooch.os_cache("GEOS5FP")` (`~/.cache/GEOS5FP`) first and fall back to `Path(tempfile.gettempdir()) / "GEOS5FP_cache"` when `$HOME` is mounted read-only in HPC Apptainer/Singularity containers.
3. **SI Unit & Backward-Compatible Method Parity (`#78`, `#79`, `#80` — `GEOS5FP_connection.py`, `constants.py`, `query.py`):**
   * **Issue `#78` (`UPD-5`, Medium):** Implemented `GEOS5FPConnection.Td_C()` (`self.Td_K(...) - 273.15`) and registered `'Td_C'` in `COMPUTED_VARIABLES` and `COMPUTED_DEPENDENCIES`.
   * **Issue `#79` (`UPD-6`, Medium):** Routed `variable_name in COMPUTED_VARIABLES` inside `GEOS5FPConnection.variable()` to the corresponding computed method before calling `get_variable_info()`.
   * **Issue `#80` (`UPD-7`, Low):** Added a deprecated `GEOS5FPConnection.wind_speed()` wrapper emitting `DeprecationWarning` and delegating to `wind_speed_mps()`.

---

## Part III: Completed Gridded Raster Unit Conversion Fix (`v2.27.0`, November 23, 2026)

### 1. Root-Cause Investigation & Downstream Impact (`#83`)

During end-to-end validation of `ECOv003-L3T-L4T-JET v1.23.0` against public ECOSTRESS Collection 3 reference granules (`orbit=44841`, `scene=001`, `tile=11SPS`, `2026-06-02T18:00:12Z`, `BuildID 0700`), incoming global shortwave radiation (`Rg` in `L3T_ETAUX`) exhibited a systematic **`+74.35 W/m²`** positive bias (`RMSE = 74.757 W/m²`, $r = 0.38894$) caused by unscaled `TQV` (`vapor_gccm`, $10\times$ too high) and `TO3` (`ozone_cm`, $1000\times$ too high) on gridded raster queries routed through `GEOS5FPConnection.variable()` $\rightarrow$ `GEOS5FPConnection.interpolate()`.

Applying `VARIABLE_TRANSFORMATIONS` (`vapor_gccm / 10.0` and `ozone_cm / 1000.0`) on gridded raster queries reduced `Rg` **`Bias` from `+74.349 W/m²` to `-0.02331 W/m²`**, reduced **`RMSE` from `74.757 W/m²` to `0.52714 W/m²`**, and restored **Pearson $r$ from `0.38894` to `0.99859`**.

### 2. Implemented Changes (`v2.27.0` — 180 Passing Tests)

* **`GEOS5FP/GEOS5FP_connection.py`:** Applied `VARIABLE_TRANSFORMATIONS[variable_name]` in `GEOS5FPConnection.variable()` immediately after `self.interpolate(...)` and before `rt.clip(...)`.
* **`tests/test_variable_queries.py`:** Added `test_vapor_gccm_and_ozone_cm_raster_unit_conversions` and `test_vapor_gccm_and_ozone_cm_point_query_no_double_scaling`.

---

## Part IV: Completed Wave 1 HPC/PGE Concurrency & LOM Scaling Release (`v2.28.0`, December 15, 2026)

### 1. Operational Context & Concurrency Bottlenecks Resolved

Under the **ECOSTRESS Collection 3 Coordinated Performance & Life-of-Mission (LOM) Scaling Plan** (`11x` / 690 concurrent jobs $\rightarrow$ `14–16x` / ~820–910 concurrent jobs to achieve LOM completion by **June 2027**), `GEOS5FP v2.27.0` capped horizontal `ECOv003-L3T-L4T-JET` scaling at **9x–10x** (~148 concurrent JET workers $\rightarrow$ ~190 target) due to:

1. **Unconditional `.nc4` file locks & subprocess validation storms on cache hits:** `download_file()` acquired an OS file lock *before* checking whether the target `.nc4` file already existed on shared storage and spawned a Python subprocess (`use_subprocess=True`) on every cache hit.
2. **Degraded NFS/GPFS lock hangs:** Unbounded `fcntl.flock` / `filelock` calls lacked timeout bounds and `O_CREAT | O_EXCL` stale-lock fallbacks for shared network filesystems where advisory `flock()` fails (`ENOLCK` / `EOPNOTSUPP`).
3. **Redundant directory listings & unbounded HTTP/OPeNDAP concurrency:** Overlapping workers repeatedly queried identical remote HTTP directory listings without sharing an on-disk TTL cache, lacked `Client-Id: JPL-ECOSTRESS-C3-PGE` identification, and lacked bounded semaphores + jittered backoff.
4. **Repeated disk reads within a single tile run:** Multi-variable JET invocations (`Ta_C`, `RH`, `SM`, `AOT`, `COT`, `vapor_gccm`, `ozone_cm`, `wind_speed_mps`, `Td_K`, `CO2SC`) repeatedly reopened and resampled the same bracketing `.nc4` granules.

### 2. Implemented Architecture & Changes (`v2.28.0` — 186 Passing Tests)

* **Lock-Free Fast-Path Cache Hits & Double-Checked Locking (`GEOS5FP/GEOS5FP_connection.py`):**
  * `download_file()` validates existing cached `.nc4` files via direct in-process `netCDF4` (`use_subprocess=False`) **before** acquiring any file lock, achieving zero lock contention and zero subprocess fork overhead on cache hits.
  * On a cache miss, workers acquire `_FileLock`, re-check existence and integrity inside the lock, download into an out-of-tree temporary staging directory via `pooch.HTTPDownloader`, validate NetCDF4 integrity **prior** to atomic `os.replace()` publication, and quarantine corrupt files atomically (`_quarantine_and_remove_corrupt_file`).
  * Non-TTY PGE workers automatically disable `pooch` progress bars (`sys.stderr.isatty()`) to keep batch logs clean.
* **NFS/GPFS-Safe `_FileLock` (`GEOS5FP/GEOS5FP_connection.py`):**
  * Uses non-blocking `fcntl.flock(..., LOCK_EX | LOCK_NB)` polling bounded by `lock_timeout_seconds` (`60.0s` default) with automatic `O_CREAT | O_EXCL` atomic lockfile fallback and stale-lock eviction (`stale_lock_seconds=180.0s` default) when `flock()` is unsupported (`ENOLCK`/`EOPNOTSUPP`) or times out.
* **Shared On-Disk Directory Listing Cache with TTL (`GEOS5FP/GEOS5FP_connection.py`):**
  * Persists remote directory listings to `<download_directory>/.cache/listings/<sha256>.json` using double-checked `_FileLock` + atomic `os.replace()` governed by `cache_ttl_seconds` (`600.0s` default), eliminating duplicate HTTP directory scrapes across concurrent workers.
* **Per-Instance In-Memory Raster Cache (`GEOS5FP/GEOS5FP_connection.py`):**
  * Added `_read_granule_cached()` (`self._raster_cache`) keyed by `(filename_absolute, mtime_ns, variable, geometry_id, resampling, bounds)` so repeated variable queries within a tile run reuse already-parsed/resampled `Raster` objects in memory.
* **Bounded HTTP/OPeNDAP Concurrency, `Client-Id` & Jittered Backoff (`constants.py`, `create_robust_session.py`, `HTTP_listing.py`, `GEOS5FP_point.py`, `GEOS5FP_granule.py`):**
  * Attached `Client-Id: JPL-ECOSTRESS-C3-PGE` headers, guarded HTTP and OPeNDAP calls with `threading.Semaphore(max_concurrent_requests=8)`, added jittered exponential backoff across `429`/`500`/`502`/`503`/`504` responses, and replaced raw `os.remove()` on corrupt reads in `GEOS5FPGranule.read()` with atomic `.corrupt.<pid>.<ns>` quarantine.
  * Preserved 100% backward compatibility across all public classes, method signatures, defaults, and **`BuildID 0700`** bit-for-bit numerical outputs.
* **Verification Suite (`tests/test_concurrency_and_locking.py` & `pyproject.toml`):**
  * Added `[tool.pytest.ini_options]` (`testpaths = ["tests"]`) in `pyproject.toml` and 6 comprehensive offline concurrency/invariance unit tests verifying lock-free fast paths, 16-worker double-checked locking, degraded-NFS `ENOLCK` fallback + stale-lock eviction, corrupt `.nc4` quarantine/re-fetch recovery, shared on-disk listing cache TTL expiration, and `BuildID 0700` golden-granule output invariance.

---

## Part V: Coordinated Wave 1–3 Downstream Rollout & Verification Checklist

1. **Publish `GEOS5FP v2.28.0` (Wave 1):**
   * Merge `performance_improvement` into `main` and publish GitHub release `v2.28.0` (triggering automated PyPI publication via `.github/workflows/python-publish.yml`) alongside `harmonized-landsat-sentinel v2.5.0` and `VCD43NRT v1.7.0`.
2. **Release `ECOv003-L2T-STARS v1.21.0` & `JET3 v3.4.0` (Wave 2):**
   * Pin `harmonized-landsat-sentinel~=2.5.0`, `VCD43NRT~=1.7.0`, and `GEOS5FP~=2.28.0` in `ECOv003-L2T-STARS/pyproject.toml`; enable `prefer_cached_sources=True`, cgroup-aware `rayon` thread sizing, single-pass COG writing, and concurrent NDVI/albedo fusion.
   * Pin `GEOS5FP~=2.28.0` in `JET3` (`v3.4.0`) and memoize repeated `GEOS5FP_connection` calls across constituent ET/radiation models within `JET()`.
3. **Release `ECOv003-L3T-L4T-JET v1.24.0` (Wave 2):**
   * Pin `GEOS5FP~=2.28.0` and `JET3~=3.4.0` in `ECOv003-L3T-L4T-JET/pyproject.toml`.
   * Set `SHOW_DISTRIBUTION = False` by default in `constants.py` (skipping redundant full-array histogram passes when `--strip-console` is active), reuse opened zip handles in `read_ECOv003_inputs.py`, and parallelize `L3T_JET`, `L3T_ETAUX`, `L4T_ESI`, and `L4T_WUE` serialization via a 4-worker `ThreadPoolExecutor` with `/tmp` staging.
4. **Rebuild `ecostress-level-2-3-4` Container & Execute Step-Wise Production Ramp (Wave 3):**
   * Rebuild the unified `linux/amd64` container (`eco-level-2-3-4-application`) with `ECOv003-L2T-STARS>=1.21.0` and `ECOv003-L3T-L4T-JET>=1.24.0`, keeping `GDAL_DRIVER_PATH`, `GDAL_DATA`, and `PROJ_DATA` pinned.
   * Run the `BuildID 0700` bit-for-bit golden granule regression gate (`orbit=44841, scene=001, tile=11SPS` and multi-tile scenes) verifying `np.array_equal(..., equal_nan=True)` and exact JSON metadata parity before ramping Collection 3 Reprocessing workers step-wise from `11x` to `14–16x` (~820–910 concurrent jobs) for the **June 2027 LOM** deadline.