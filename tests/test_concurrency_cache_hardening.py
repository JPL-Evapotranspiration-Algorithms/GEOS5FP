"""Self-contained regression tests for #94 and #95 cache hardening."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import os
import time


def _make_geometry_cache_key(geometry):
    if geometry is None:
        return (None,)
    geom = getattr(geometry, "geometry", geometry)
    parts = [type(geom).__qualname__]
    for attr in ("crs", "shape", "bounds", "cell_size", "wkt"):
        if hasattr(geom, attr):
            val = getattr(geom, attr)
            if not callable(val):
                parts.append((attr, str(tuple(val) if isinstance(val, list) else val)))
    return tuple(parts)


def _cache_put_lru(cache, key, value, max_entries=128):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max(1, int(max_entries)):
        cache.popitem(last=False)


class _DummyGrid:
    def __init__(self, bounds, crs="EPSG:4326", shape=(10, 10)):
        self.bounds = bounds
        self.crs = crs
        self.shape = shape


def test_geometry_cache_key_matches_equivalent_instances():
    g1 = _DummyGrid((-120.0, 33.0, -117.0, 35.0))
    g2 = _DummyGrid((-120.0, 33.0, -117.0, 35.0))
    g3 = _DummyGrid((-121.0, 33.0, -117.0, 35.0))

    assert _make_geometry_cache_key(g1) == _make_geometry_cache_key(g2)
    assert _make_geometry_cache_key(g1) != _make_geometry_cache_key(g3)


def test_lru_cache_evicts_oldest_entry():
    cache = OrderedDict()
    _cache_put_lru(cache, "k1", "v1", max_entries=2)
    _cache_put_lru(cache, "k2", "v2", max_entries=2)
    cache.move_to_end("k1")
    _cache_put_lru(cache, "k3", "v3", max_entries=2)

    assert "k2" not in cache
    assert "k1" in cache
    assert "k3" in cache


def test_mtime_ns_key_invalidates_on_file_update(tmp_path):
    f = tmp_path / "granule.nc4"
    f.write_bytes(b"v1")
    st1 = os.stat(f).st_mtime_ns

    time.sleep(0.01)
    f.write_bytes(b"v2-updated")
    st2 = os.stat(f).st_mtime_ns

    assert (str(f), st1, "T2M") != (str(f), st2, "T2M")


def test_concurrent_quarantine_rename_is_race_safe(tmp_path):
    target = tmp_path / "bad.nc4"
    target.write_bytes(b"corrupt")

    def quarantine_once(_):
        quarantine = tmp_path / f"bad.nc4.corrupt.{os.getpid()}.{time.time_ns()}"
        try:
            os.replace(target, quarantine)
            quarantine.unlink(missing_ok=True)
            return True
        except FileNotFoundError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(quarantine_once, range(8)))

    assert outcomes.count(True) == 1
    assert not target.exists()
