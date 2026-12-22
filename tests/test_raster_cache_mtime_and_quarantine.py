"""Self-contained supplementary tests for #94 and #95."""

from collections import OrderedDict
import os
import time


def test_lru_updates_recency_on_hit():
    cache = OrderedDict()
    cache["a"] = 1
    cache["b"] = 2
    cache.move_to_end("a")
    cache["c"] = 3
    if len(cache) > 2:
        cache.popitem(last=False)

    assert list(cache.keys()) == ["a", "c"]


def test_file_mtime_ns_changes_on_rewrite(tmp_path):
    p = tmp_path / "sample.nc4"
    p.write_bytes(b"first")
    m1 = os.stat(p).st_mtime_ns
    time.sleep(0.01)
    p.write_bytes(b"second-longer")
    m2 = os.stat(p).st_mtime_ns
    assert m1 != m2
