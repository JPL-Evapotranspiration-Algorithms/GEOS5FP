# `GEOS5FP` Usage Guide

Import `GEOS5FP` (alias for `GEOS5FPConnection`) or `GEOS5FPConnection` directly:

```python
from datetime import datetime, timedelta
from GEOS5FP import GEOS5FP, GEOS5FPConnection
```

## Creating a Connection

```python
GEOS5FP_connection = GEOS5FPConnection(
    download_directory="~/data/GEOS5FP",   # Final destination for downloaded .nc4 granules
    remote="https://portal.nccs.nasa.gov/datashare/gmao/geos-fp/das",
    verbose=True,
    use_opendap=True,          # Use OPeNDAP for fast point/table queries
    allow_fallback=False,      # Set True to fall back to HTTP granule downloads if OPeNDAP fails
    listing_ttl_seconds=600,   # Cache remote directory listings for 10 minutes
    cache_ttl_seconds=600,     # Shared on-disk listing cache TTL (seconds)
    lock_timeout_seconds=60.0, # Bounded NFS/GPFS lock acquisition timeout
    client_id="JPL-ECOSTRESS-C3-PGE",
    max_concurrent_requests=8,
)
```

## Downloading, Staging & NetCDF Validation

`GEOS5FPConnection.download_file()` downloads, validates, and caches GEOS-5 FP NetCDF4 granules:

```python
GEOS5FP_connection = GEOS5FPConnection(download_directory="~/data/GEOS5FP")
granule = GEOS5FP_connection.download_file(URL=granule_url)
print(granule.filename)
```

How granule downloads and validation work:

* **Lock-free fast-path cache hits & double-checked locking:** Existing `.nc4` granules are validated in-process via `netCDF4.Dataset` (`use_subprocess=False`) before acquiring any advisory lock, eliminating lock contention across hundreds of concurrent HPC workers. On a cache miss, workers acquire an NFS/GPFS-safe `_FileLock` (`fcntl.flock` polling with `O_CREAT | O_EXCL` stale-lock fallback), re-verify inside the lock, and commit atomically via `os.replace()`.
* **Out-of-tree Pooch staging with read-only container fallback:** Downloads use `pooch.HTTPDownloader` (1 MiB chunks, 120s timeout, verified HTTPS, `Client-Id` header). Each download attempt stages network chunks inside a fresh temporary directory under `pooch.os_cache("GEOS5FP")` (automatically falling back to `tempfile.gettempdir()` when `$HOME` is read-only in containerized HPC environments), outside the configured `download_directory`, and validates NetCDF4 integrity prior to atomic publication.
* **Corrupt granule quarantine & crash-isolated validation:** Invalid or corrupted `.nc4` files are atomically quarantined (`<filename>.corrupt.<pid>.<ns>`) before removal. `validate_GEOS5FP_NetCDF_file()` also supports subprocess isolation (`use_subprocess=True`) for untrusted external files.

You can also validate files or directories directly:

```python
from GEOS5FP import validate_GEOS5FP_NetCDF_file, validate_GEOS5FP_directory, is_valid_GEOS5FP_file

result = validate_GEOS5FP_NetCDF_file("GEOS.fp.asm.tavg1_2d_slv_Nx.20250214_1200.V01.nc4")
print(result.is_valid, result.metadata)
```

## Generating Gridded Raster Data

Retrieve georeferenced `rasters.Raster` objects at any UTC timestamp, reprojected/resampled to a target `RasterGeometry` or `RasterGrid` (default resampling: `"lanczos"` for gridded targets, `"nearest"` for points):

```python
import posixpath
from rasters import RasterGeometry

# Define target geometry (optional; omit for native 0.3125° x 0.25° GEOS-5 FP global grid)
geometry = RasterGeometry.open("target_area.tif")
time_UTC = datetime(2024, 11, 15, 12, 0)
downsampling = "linear"

# Retrieve gridded rasters via dedicated SI-named methods
Ta_C = GEOS5FP_connection.Ta_C(time_UTC=time_UTC, geometry=geometry, resampling=downsampling)
Td_C = GEOS5FP_connection.Td_C(time_UTC=time_UTC, geometry=geometry, resampling=downsampling)
RH = GEOS5FP_connection.RH(time_UTC=time_UTC, geometry=geometry, resampling=downsampling)
SM = GEOS5FP_connection.SM(time_UTC=time_UTC, geometry=geometry, resampling=downsampling)
wind_speed_mps = GEOS5FP_connection.wind_speed_mps(time_UTC=time_UTC, geometry=geometry, resampling=downsampling)

# Save raster to GeoTIFF
Ta_C.to_geotiff("Ta_C.tif")

# Inspect auxiliary granule filenames used for provenance metadata
NWP_filenames = sorted([posixpath.basename(filename) for filename in GEOS5FP_connection.filenames])
```

You can also query gridded rasters through `.query()` using a scalar variable name, a 1-element list, or a multi-variable list (which returns a `dict[str, Raster]`):

```python
# Single-element list on a gridded geometry returns a Raster (or a dict when return_dict=True)
CO2SC = GEOS5FP_connection.query(
    variables=["CO2SC"],
    time_UTC=time_UTC,
    geometry=geometry,
    resampling=downsampling,
)

# Multi-variable list on a gridded geometry returns a dict mapping variable names to Rasters
GEOS5FP_inputs = GEOS5FP_connection.query(
    variables=["Ta_C", "RH", "SM", "wind_speed_mps"],
    time_UTC=time_UTC,
    geometry=geometry,
    resampling=downsampling,
    return_dict=True,
)
```

## Generating Tabular & Point Data with `.query()`

The `.query()` method (available both as `GEOS5FP_connection.query(...)` and as a standalone function `GEOS5FP.query(...)`) provides a unified interface across `Point`, `MultiPoint`, time series, and spatio-temporal tables.

### 1. Single Point and `MultiPoint` Queries

Single-variable point queries return a 1D `numpy.ndarray`; multi-variable point queries return a `geopandas.GeoDataFrame`:

```python
from rasters import Point, MultiPoint, WGS84

time_UTC = datetime(2024, 11, 15, 12, 0)

# Single variable at a point -> returns 1D np.ndarray
Ta_K = GEOS5FP_connection.query(
    target_variables="Ta_K",
    time_UTC=time_UTC,
    geometry=Point(-118.25, 34.05, crs=WGS84),
)

# Multiple points at a single timestamp -> returns 1D np.ndarray of length 3
geometry = MultiPoint(
    [
        (-118.25, 34.05),   # Los Angeles
        (-122.42, 37.77),   # San Francisco
        (-73.94, 40.73),    # New York
    ],
    crs=WGS84,
)
AOT = GEOS5FP_connection.AOT(time_UTC=time_UTC, geometry=geometry)

# Multiple variables at a point -> returns GeoDataFrame
point_gdf = GEOS5FP_connection.query(
    target_variables=["Ta_C", "RH", "VPD_kPa", "wind_speed_mps"],
    time_UTC=time_UTC,
    geometry=Point(-118.25, 34.05, crs=WGS84),
)
```

### 2. Point Time-Series Queries (`time_range`)

Pass `time_range=(start_time, end_time)` to query OPeNDAP time slices efficiently (automatically chunked into 7-day windows for long single-point requests; multi-point time series preserve `point_index` and `geometry`):

```python
end_time = datetime(2024, 11, 15, 0, 0)
start_time = end_time - timedelta(days=7)
geometry = Point(-118.25, 34.05, crs=WGS84)

# Single variable time-series -> returns 1D np.ndarray
Ta_K = GEOS5FP_connection.query(
    target_variables="Ta_K",
    time_range=(start_time, end_time),
    geometry=geometry,
)

# Multi-variable time-series -> returns time-indexed GeoDataFrame
ts_gdf = GEOS5FP_connection.query(
    target_variables=["Ta_C", "RH", "SM", "SWin"],
    time_range=(start_time, end_time),
    geometry=geometry,
    temporal_interpolation="interpolate",  # or "nearest"
)
```

### 3. Enriching Existing Tables (`targets_df`)

Pass a `DataFrame` or `GeoDataFrame` containing `time_UTC` and `geometry` columns via `targets_df` to append queried variables as new columns:

```python
import geopandas as gpd
from shapely.geometry import Point

targets_df = gpd.GeoDataFrame(
    {
        "site_name": ["Los Angeles", "New York"],
        "time_UTC": [datetime(2024, 11, 15, 12), datetime(2024, 11, 15, 13)],
        "geometry": [Point(-118.25, 34.05), Point(-74.0, 40.7)],
    },
    crs="EPSG:4326",
)

results_df = GEOS5FP_connection.query(
    target_variables=["COT", "AOT", "vapor_gccm", "ozone_cm", "wind_speed_mps", "Ca"],
    targets_df=targets_df,
)
```

### 4. Vectorized Spatio-Temporal Batch Queries

Pass aligned sequences (`list`, `tuple`, `np.ndarray`, `pd.Series`, `gpd.GeoSeries`, or a matching `MultiPoint`) of timestamps and geometries. `GEOS5FP` automatically groups records by unique `(lat, lon)` coordinates, clusters timestamps into 1-day batches, fetches all variables per dataset in consolidated OPeNDAP calls, and linearly interpolates to each target timestamp:

```python
import pandas as pd
from rasters import MultiPoint, WGS84

input_df = pd.read_csv("calval_inputs.csv")  # columns: time_UTC, lat, lon
time_UTC = pd.to_datetime(input_df["time_UTC"], format="mixed").tolist()
geometry = MultiPoint(x=input_df["lon"].values, y=input_df["lat"].values, crs=WGS84)

results_gdf = GEOS5FP_connection.query(
    target_variables=["Ta_C", "RH", "SM", "LAI"],
    time_UTC=time_UTC,
    geometry=geometry,
)
```

## Using Raw GEOS-5 FP Variable Names

In addition to predefined variable names, you can query any raw GEOS-5 FP variable directly by specifying `dataset`:

```python
raw_gdf = GEOS5FP_connection.query(
    target_variables=["T2M", "PS", "QV2M"],
    dataset="tavg1_2d_slv_Nx",
    time_range=(start_time, end_time),
    geometry=Point(-118.25, 34.05, crs=WGS84),
)
```

## Querying Computed Variables

All 15 derived meteorological and radiative variables in `COMPUTED_VARIABLES` are supported across gridded raster, single-point, multi-point, time-series, and vectorized batch queries. Required base variables are resolved and fetched automatically and pruned from the final output:

```python
computed_gdf = GEOS5FP_connection.query(
    target_variables=[
        "Ta_C",
        "Tmin_C",
        "RH",
        "SVP_Pa",
        "Ea_Pa",
        "VPD_kPa",
        "Td_K",
        "Td_C",
        "wind_speed_mps",
        "PAR_proportion",
        "NIR_proportion",
        "PAR_albedo",
        "NIR_albedo",
        "albedo_visible",
        "albedo_NIR",
    ],
    time_UTC=datetime(2024, 11, 15, 12, 0),
    geometry=Point(-118.25, 34.05, crs=WGS84),
)
```

## Spatial Downscaling

`GEOS5FP.downscaling` provides empirical thermal and moisture downscaling routines (`linear_downscale`, `bias_correct`, `downscale_air_temperature`, `downscale_soil_moisture`, `downscale_vapor_pressure_deficit`, and `downscale_relative_humidity`), and `GEOS5FP_connection.Ta_K()` accepts a fine-resolution surface temperature raster (`ST_K`) and optional `water` mask directly:

```python
# Retrieve coarse GEOS-5 FP fields on a rescaled grid for regression sharpening
coarse_geometry = geometry.rescale(13720)
Ta_C_coarse = GEOS5FP_connection.Ta_C(time_UTC=time_UTC, geometry=coarse_geometry, resampling="linear")
Td_C_coarse = GEOS5FP_connection.Td_C(time_UTC=time_UTC, geometry=coarse_geometry, resampling="linear")
SM_coarse = GEOS5FP_connection.SM(time_UTC=time_UTC, geometry=coarse_geometry, resampling="linear")

# Or downscale coarse GEOS-5 FP air temperature directly using fine-resolution ST_K
Ta_K_fine = GEOS5FP_connection.Ta_K(
    time_UTC=time_UTC,
    ST_K=ST_K,
    water=water_mask,
)
```
