# `GEOS5FP` Python Package

[![CI](https://github.com/JPL-Evapotranspiration-Algorithms/GEOS5FP/actions/workflows/ci.yml/badge.svg)](https://github.com/JPL-Evapotranspiration-Algorithms/GEOS5FP/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/GEOS5FP.svg)](https://pypi.org/project/GEOS5FP/)
[![Python](https://img.shields.io/pypi/pyversions/GEOS5FP.svg)](https://pypi.org/project/GEOS5FP/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Citation](https://img.shields.io/badge/cite-CITATION.cff-informational.svg)](CITATION.cff)

The `GEOS5FP` Python package provides programmatic retrieval, spatio-temporal interpolation, empirical downscaling, and tabular extraction for NASA's near-real-time **GEOS-5 Forward Processing (GEOS-5 FP)** meteorological assimilation products.

[Gregory H. Halverson](https://github.com/gregory-halverson-jpl) (they/them)<br>
[gregory.h.halverson@jpl.nasa.gov](mailto:gregory.h.halverson@jpl.nasa.gov)<br>
NASA Jet Propulsion Laboratory 329G

## Citing this Package

See [CITATION.cff](CITATION.cff) for structured metadata. Until a Zenodo DOI is minted, please cite the software package along with the GEOS-5 FP file specification and system documentation:

```bibtex
@software{halverson2026geos5fp,
  author       = {Halverson, Gregory H.},
  title        = {{GEOS5FP}: Near-real-time {GEOS-5 FP} near-surface meteorology in {Python}},
  year         = {2026},
  version      = {2.28.1},
  institution  = {NASA Jet Propulsion Laboratory},
  url          = {https://github.com/JPL-Evapotranspiration-Algorithms/GEOS5FP}
}

@techreport{lucchesi_geos5fp_spec,
  author       = {Lucchesi, R. and El Akkraoui, A.},
  title        = {File Specification for {GEOS}-5 {FP} (Forward Processing)},
  institution  = {Global Modeling and Assimilation Office, NASA Goddard Space Flight Center},
  number       = {GMAO Office Note No. 4 (Version 2.0)},
  url          = {https://gmao.gsfc.nasa.gov/publications/office_notes/}
}

@article{molod2015geos5,
  author       = {Molod, A. and Takacs, L. and Suarez, M. and Bacmeister, J.},
  title        = {Development of the {GEOS}-5 atmospheric general circulation model: evolution from {MERRA} to {MERRA2}},
  journal      = {Geoscientific Model Development},
  volume       = {8},
  pages        = {1339--1356},
  year         = {2015},
  doi          = {10.5194/gmd-8-1339-2015}
}
```

The GEOS data used in this study/project have been provided by the Global Modeling and Assimilation Office (GMAO) at NASA Goddard Space Flight Center. Data access is hosted by NASA's Center for Climate Simulation (NCCS) via OPeNDAP (`https://opendap.nccs.nasa.gov/dods/GEOS-5/fp/`) and HTTP (`https://portal.nccs.nasa.gov/datashare/gmao/geos-fp/das`).

## Installation

`GEOS5FP` requires Python `>=3.11` and is available on PyPI:

```bash
pip install GEOS5FP
```

Optional dependencies used by scripts in `examples/` (such as `ECOv002-calval-tables` and `sentinel-tiles`):

```bash
pip install "GEOS5FP[examples]"
```

For local development and running the test suite:

```bash
git clone https://github.com/JPL-Evapotranspiration-Algorithms/GEOS5FP.git
cd GEOS5FP
pip install -e ".[dev]"
pytest
```

## Quickstart

```python
from datetime import datetime
from rasters import Point, RasterGeometry, WGS84
from GEOS5FP import GEOS5FP

conn = GEOS5FP(download_directory="~/data/GEOS5FP")
time_UTC = datetime(2024, 11, 15, 12, 0)

# Point query (1D NumPy array for a single variable)
Ta_K = conn.query(
    target_variables="Ta_K",
    time_UTC=time_UTC,
    geometry=Point(-118.25, 34.05, crs=WGS84),
)

# Gridded raster query (when a RasterGeometry / RasterGrid is supplied)
# geometry = RasterGeometry.open("target_area.tif")
# Ta_C = conn.Ta_C(time_UTC=time_UTC, geometry=geometry, resampling="linear")
```

## Documentation Layout

Following standard Python packaging layout, detailed guides and reference tables live under `docs/` and `CHANGELOG.md` so `README.md` stays focused on onboarding and operations:

* **[Full Usage Guide](docs/usage.md)** — Connection setup, downloading/staging/validation, gridded rasters, single/MultiPoint queries, time-series queries, `targets_df` enrichment, batch queries, raw variable names, all 15 computed variables, and spatial downscaling.
* **[Variables & Reference](docs/reference.md)** — Complete direct variable tables, computed variable formulas, aliases, spatial/temporal cadence, and programmatic discovery (alongside `GEOS5FP/variables.csv` and `GEOS5FP/VARIABLES_README.md`).
* **[Changelog](CHANGELOG.md)** — Keep a Changelog release log and architectural eras.

## Query Return-Type Matrix

| Target Geometry | Temporal Mode | Single Variable | Multiple Variables |
| :--- | :--- | :--- | :--- |
| `RasterGeometry` / `RasterGrid` | Single `time_UTC` | `Raster` (`dict[str, Raster]` if `return_dict=True`) | `dict[str, Raster]` |
| `Point` / `MultiPoint` | Single `time_UTC` | 1D `np.ndarray` | `geopandas.GeoDataFrame` |
| `Point` / `MultiPoint` | `time_range=(start, end)` | 1D `np.ndarray` (`GeoDataFrame` for `MultiPoint`) | `geopandas.GeoDataFrame` |
| Aligned sequences / `targets_df` | Batch `time_UTC` list/series | 1D `np.ndarray` (or enriched `targets_df`) | `geopandas.GeoDataFrame` (or enriched `targets_df`) |

## Concurrency Strategy & Caching

`GEOS5FP` coordinates HTTP directory listings, NetCDF4 granule downloads, OPeNDAP point queries, and raster reads across threads and processes on shared filesystems:

* **In-process request pacing:** `GEOS5FPConnection` bounds outbound HTTP calls with `_http_semaphore` (`max_concurrent_requests`, default `8`), and `GEOS5FP_point` bounds OPeNDAP calls with `_OPENDAP_SEMAPHORE` (`DEFAULT_MAX_CONCURRENT_REQUESTS`, default `8`).
* **HTTP session & retry behavior:** `create_robust_session()` attaches `Client-Id` (`DEFAULT_CLIENT_ID = "JPL-ECOSTRESS-C3-PGE"`), `User-Agent`, and jittered exponential backoff for `429`, `500`, `502`, `503`, and `504` responses; `query_geos5fp_point` and `query_geos5fp_point_multi` also scope `socket.getdefaulttimeout()` under `_SOCKET_TIMEOUT_LOCK`.
* **Lock-free fast path & double-checked locking:** Valid cached `.nc4` granules return without acquiring a lock. On misses, workers acquire `_FileLock` (`fcntl.flock` polling with `O_CREAT | O_EXCL` fallback and stale-lock eviction), re-check the file, validate inside an out-of-tree Pooch staging directory, and publish atomically via `os.replace()`.
* **Layered caching:** Remote directory listings use an in-memory TTL cache backed by an atomic JSON cache under `<download_directory>/.cache/listings/`; read/resampled grids use a bounded per-instance LRU `_raster_cache` keyed by path, `st_mtime_ns`, variable, and geometry metadata.

| Parameter | Default | Scope | Purpose |
| :--- | :--- | :--- | :--- |
| `max_concurrent_requests` | `8` | Connection / OPeNDAP | Bounds concurrent HTTP and OPeNDAP requests. |
| `lock_timeout_seconds` | `60.0` | `_FileLock` | Maximum wait before attempting stale-lock fallback. |
| `stale_lock_seconds` | `180.0` | `_FileLock` | Age threshold for evicting abandoned lockfiles. |
| `cache_ttl_seconds` / `listing_ttl_seconds` | `600.0` | Memory & disk listings | TTL for in-memory and shared listing cache entries. |
| `client_id` | `"JPL-ECOSTRESS-C3-PGE"` | HTTP / Pooch headers | Identifies the client on NCCS requests. |

### Shared-Storage Cache Artifacts & Retention

* **`.lock` sidecars (`<granule>.nc4.lock`, `<listing>.json.lock`):** Created during cache misses or listing refreshes; `O_EXCL` fallback locks are removed on release, while `flock` sidecars may remain until evicted if stale (`> stale_lock_seconds`).
* **Listing cache (`<download_directory>/.cache/listings/*.json`):** Shared across processes with TTL `cache_ttl_seconds` (`600.0s`); safe to delete between runs or bypass with `refresh=True`.
* **Quarantined granules (`*.corrupt.<pid>.<ns>`):** Temporarily renamed before removal when validation or reading fails.

## Known Issues & Future Work

* **Future work — Gridded raster time-series queries (`#92`):** `time_range=(start, end)` queries via `.query()` are currently supported for `Point`, `MultiPoint`, and `GeoDataFrame` targets. Gridded `RasterGrid` / `RasterGeometry` queries require a single `time_UTC` timestamp; multi-timestep raster time-series support over `time_range` is tracked as optional future work (`#92`) outside the output-invariant `v2.28.x` ECOSTRESS Collection 3 scaling release.
* **OPeNDAP server availability:** Point, time-series, and batch table queries rely on NASA NCCS's OPeNDAP service (`opendap.nccs.nasa.gov`), which can occasionally experience transient timeouts or `504 Gateway Time-out` errors. Both `query_geos5fp_point` and `query_geos5fp_point_multi` include automatic jittered exponential-backoff retry logic (`retries=3`), bounded concurrency semaphores, and scoped socket timeouts; you can also initialize `GEOS5FPConnection(allow_fallback=True)` to fall back to HTTP `.nc4` granule downloads for single-point queries.
* **Granule `.lock` files & shared cache:** Concurrent downloads create `<granule>.nc4.lock` files alongside cached granules in `download_directory` using an NFS/GPFS-safe `_FileLock` with automatic stale-lock eviction (`stale_lock_seconds=180.0s`), and cache remote directory listings under `<download_directory>/.cache/listings/`.

## Data Access

This package accesses GEOS-5 FP (Forward Processing) data produced by the Global Modeling and Assimilation Office (GMAO) at NASA Goddard Space Flight Center:

* **OPeNDAP Server:** `https://opendap.nccs.nasa.gov/dods/GEOS-5/fp/`
* **HTTP Server:** `https://portal.nccs.nasa.gov/datashare/gmao/geos-fp/das`
* **Product Overview:** https://gmao.gsfc.nasa.gov/GEOS/