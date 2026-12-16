"""
Offline tests for v2.28.0 HPC/PGE concurrency, NFS/GPFS-safe locking,
shared listing cache with TTL, and corrupt granule quarantine/recovery.
"""
from concurrent.futures import ThreadPoolExecutor
import errno
import json
from pathlib import Path
from types import SimpleNamespace
import time
from unittest.mock import MagicMock, patch

import netCDF4
import numpy as np
import pytest

from GEOS5FP import GEOS5FPConnection
from GEOS5FP.GEOS5FP_connection import _FileLock
from GEOS5FP.GEOS5FP_granule import GEOS5FPGranule
from GEOS5FP.exceptions import GEOS5FPGranuleNotAvailable


def _write_valid_geos5fp_nc4(path: Path, variables: dict = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # 180 x 360 float32 (~259 KB > 0.1 MB default min_file_size_mb threshold)
    shape = (1, 180, 360)
    if variables is None:
        variables = {"T2M": np.full(shape, 295.15, dtype=np.float32)}

    with netCDF4.Dataset(str(path), mode="w", format="NETCDF4") as ds:
        ds.createDimension("time", 1)
        ds.createDimension("lat", shape[1])
        ds.createDimension("lon", shape[2])

        lats = ds.createVariable("lat", "f8", ("lat",))
        lons = ds.createVariable("lon", "f8", ("lon",))
        lats[:] = np.linspace(-90.0, 90.0, shape[1])
        lons[:] = np.linspace(-180.0, 179.0, shape[2])

        for var_name, val in variables.items():
            arr = np.full(shape, val, dtype=np.float32) if np.isscalar(val) else np.asarray(val, dtype=np.float32)
            var = ds.createVariable(var_name, "f4", ("time", "lat", "lon"), fill_value=1e15)
            var[:] = arr

    return path


def test_lock_free_fast_path_on_valid_cached_nc4(tmp_path, monkeypatch):
    """Valid cached .nc4 files must be returned without acquiring any file lock."""
    dest = tmp_path / "2024.11.15" / "GEOS.fp.asm.tavg1_2d_slv_Nx.20241115_1230.V01.nc4"
    _write_valid_geos5fp_nc4(dest)

    def fail_if_locked(*args, **kwargs):
        raise AssertionError("_granule_file_lock should NOT be acquired on a valid cache hit")

    monkeypatch.setattr("GEOS5FP.GEOS5FP_connection._granule_file_lock", fail_if_locked)

    conn = GEOS5FPConnection(download_directory=str(tmp_path))
    granule = conn.download_file(
        URL="https://example.test/Y2024/M11/D15/GEOS.fp.asm.tavg1_2d_slv_Nx.20241115_1230.V01.nc4",
        filename=str(dest),
    )
    assert granule.filename == str(dest)


def test_double_checked_locking_single_download_across_concurrent_workers(tmp_path, monkeypatch):
    """16 concurrent workers requesting the same missing .nc4 perform exactly 1 HTTP download."""
    dest = tmp_path / "2024.11.15" / "GEOS.fp.asm.tavg1_2d_slv_Nx.20241115_1230.V01.nc4"
    staging_root = tmp_path / "staging"
    monkeypatch.setattr("GEOS5FP.GEOS5FP_connection.pooch.os_cache", lambda app: str(staging_root))

    session = MagicMock()
    session.__enter__.return_value = session
    session.head.return_value = SimpleNamespace(status_code=200, raise_for_status=lambda: None)
    monkeypatch.setattr("GEOS5FP.GEOS5FP_connection.create_robust_session", lambda **kw: session)

    download_count = 0

    class FakeDownloader:
        def __init__(self, **kwargs):
            pass

        def __call__(self, url, output_file, pooch=None):
            nonlocal download_count
            download_count += 1
            time.sleep(0.05)
            _write_valid_geos5fp_nc4(Path(output_file))

    monkeypatch.setattr("GEOS5FP.GEOS5FP_connection.pooch.HTTPDownloader", FakeDownloader)

    url = "https://example.test/Y2024/M11/D15/GEOS.fp.asm.tavg1_2d_slv_Nx.20241115_1230.V01.nc4"

    def worker(_):
        conn = GEOS5FPConnection(download_directory=str(tmp_path), verbose=False)
        return conn.download_file(URL=url, filename=str(dest), retries=1, wait_seconds=0).filename

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(worker, range(16)))

    assert all(r == str(dest) for r in results)
    assert download_count == 1
    assert dest.exists()


def test_file_lock_degraded_nfs_fallback_and_stale_lock_eviction(tmp_path, monkeypatch):
    """_FileLock falls back to O_CREAT | O_EXCL on ENOLCK/EOPNOTSUPP and evicts stale locks."""
    lock_path = tmp_path / "granule.nc4.lock"

    # Write a stale lockfile (timestamp 500s ago)
    lock_path.write_text(json.dumps({"pid": 999999, "created_at": time.time() - 500.0}))

    import fcntl

    def unsupported_flock(fd, op):
        raise OSError(errno.ENOLCK, "No locks available on NFS mount")

    monkeypatch.setattr(fcntl, "flock", unsupported_flock)

    with _FileLock(str(lock_path), timeout_seconds=2.0, stale_seconds=10.0) as lock:
        assert lock._mode == "excl"
        assert lock_path.exists()

    assert not lock_path.exists()


def test_corrupt_nc4_quarantine_and_refetch_recovery(tmp_path, monkeypatch):
    """Corrupt cached .nc4 files are quarantined on fast-path check and cleanly re-fetched."""
    dest = tmp_path / "2024.11.15" / "GEOS.fp.asm.tavg1_2d_slv_Nx.20241115_1230.V01.nc4"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"TRUNCATED_CORRUPT_HEADER")

    staging_root = tmp_path / "staging"
    monkeypatch.setattr("GEOS5FP.GEOS5FP_connection.pooch.os_cache", lambda app: str(staging_root))

    session = MagicMock()
    session.__enter__.return_value = session
    session.head.return_value = SimpleNamespace(status_code=200, raise_for_status=lambda: None)
    monkeypatch.setattr("GEOS5FP.GEOS5FP_connection.create_robust_session", lambda **kw: session)

    class FakeDownloader:
        def __init__(self, **kwargs):
            pass

        def __call__(self, url, output_file, pooch=None):
            _write_valid_geos5fp_nc4(Path(output_file))

    monkeypatch.setattr("GEOS5FP.GEOS5FP_connection.pooch.HTTPDownloader", FakeDownloader)

    conn = GEOS5FPConnection(download_directory=str(tmp_path), verbose=False)
    granule = conn.download_file(
        URL="https://example.test/Y2024/M11/D15/GEOS.fp.asm.tavg1_2d_slv_Nx.20241115_1230.V01.nc4",
        filename=str(dest),
        retries=1,
        wait_seconds=0,
    )
    assert granule.filename == str(dest)
    assert dest.exists()
    assert list(dest.parent.glob("*.corrupt.*")) == []

    # Also verify GEOS5FPGranule.read quarantines & removes corrupt files atomically
    dest.write_bytes(b"CORRUPTED_MID_RUN")
    g = GEOS5FPGranule(str(dest))
    with pytest.raises(GEOS5FPGranuleNotAvailable):
        g.read("T2M")
    assert not dest.exists()
    assert list(dest.parent.glob("*.corrupt.*")) == []


def test_shared_on_disk_listing_cache_with_ttl(tmp_path):
    """Independent GEOS5FPConnection instances share the on-disk directory listing cache until TTL expires."""
    url = "https://example.test/datashare/gmao/geos-fp/das/Y2024/M11/D15/"
    calls = []

    def fake_http_listing(u, timeout=None, retries=None, client_id=None, semaphore=None):
        calls.append((u, client_id))
        return ["GEOS.fp.asm.tavg1_2d_slv_Nx.20241115_1230.V01.nc4"]

    with patch("GEOS5FP.GEOS5FP_connection.HTTP_listing", side_effect=fake_http_listing):
        conn1 = GEOS5FPConnection(download_directory=str(tmp_path), cache_ttl_seconds=60.0)
        res1 = conn1.list_remote_directory(url)

        # Second separate connection instance hits shared on-disk cache without HTTP call
        conn2 = GEOS5FPConnection(download_directory=str(tmp_path), cache_ttl_seconds=60.0)
        res2 = conn2.list_remote_directory(url)

        assert res1 == res2
        assert len(calls) == 1
        assert calls[0][1] == "JPL-ECOSTRESS-C3-PGE"

        # Expired TTL triggers fresh HTTP query
        conn3 = GEOS5FPConnection(download_directory=str(tmp_path), cache_ttl_seconds=0.0)
        res3 = conn3.list_remote_directory(url)
        assert res3 == res1
        assert len(calls) == 2
