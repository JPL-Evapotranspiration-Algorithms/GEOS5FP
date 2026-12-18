# Cross-Package Performance & LOM Scaling Plan (`v2.6.0`)

**Primary Package:** `harmonized-landsat-sentinel` (`v2.6.0` baseline on `concurrency_fixes`)  
**Downstream Consumers:** `ECOv003-L2T-STARS` (`ECOv003_DL`, `L2T_STARS`), `JET3`, `ECOv003-L3T-L4T-JET`, `VCD43NRT`, `GEOS5FP`  
**Unified Runtime Container:** `ecostress-level-2-3-4` (`eco-level-2-3-4-application`, `linux/amd64`)  
**Author:** Gregory H. Halverson (NASA Jet Propulsion Laboratory)  
**Date:** December 18, 2026

---

## 1. Objective & Mission-Agnostic Concurrency Model

This plan tracks performance, CMR query behavior, endpoint configuration, and concurrency parameterization across the upstream/downstream processing stack while preserving strict **`BuildID 0700` output invariance**.

Instead of hardcoding account-specific or mission-specific quota tiers into package constants, `harmonized-landsat-sentinel` `v2.6.0` uses a single **mission-agnostic `concurrency_quota` parameter** (with optional environment fallback) paired with per-process thread pacing and cross-process slot leasing:

1. **Conservative Default Baseline (`30`):** `DEFAULT_CONCURRENCY_QUOTA = 30` (env-backed by `HLS_CONCURRENCY_QUOTA`) keeps out-of-the-box behavior safe for standard accounts and unadjusted bursts to reduce `429` throttling.
2. **Explicit Operator & Fleet Parameterization:** Operators and downstream pipelines pass `concurrency_quota=<N>` or set `HLS_CONCURRENCY_QUOTA=<N>` to match their approved account allowance and aggregate worker budget across `downloader`, `STARS`, and `JET` jobs.
3. **External Quota Coordination:** Any increase above the default baseline is governed externally by CMR Operations / LP DAAC account allowances and verified by telemetry before ramping fleet concurrency toward the **14–16x** (~820–910 concurrent jobs) target needed for **June 2027 Life-of-Mission (LOM)** completion.

---

## 2. CMR Endpoints, Headers, Filtering & Caching Reference

| Component | Identifier / Value | Notes |
| :--- | :--- | :--- |
| **Active CMR Query Endpoint** | `https://cmr.earthdata.nasa.gov/search/granules.umm_json` (`CMR_UMM_JSON_URL`) | Queried via HTTP `GET` with `CMR-Search-After` cursor pagination (`page_size=2000`). |
| **Base CMR Search Endpoint** | `https://cmr.earthdata.nasa.gov/search` (`CMR_SEARCH_URL`) | Assigned to `HLS2Connection.URL`. |
| **Reference Endpoints** | `CMR_GRANULES_JSON_URL`, `CMR_STAC_URL` | Retained in `constants.py` for compatibility; not used by the active UMM-JSON query path. |
| **Default Client-Id** | `DEFAULT_CLIENT_ID = "hls-client"` | Configurable via `client_id` parameter; overrides mission-specific defaults. |
| **Default Collections & Mapping** | `HLSL30.v2.0` (`C2021957657-LPCLOUD`), `HLSS30.v2.0` (`C2021957295-LPCLOUD`) | Mapped via `COLLECTION_CONCEPT_MAP`; `_resolve_concept_ids()` supports custom collections. |
| **Query & Cache Key Inputs** | `(concept_ids, tile, start_temporal, end_temporal, granule_ids)` | Hashed into SHA-256 `.cmr_cache/<sha256>.json` entries with double-checked `_FileLock` and atomic `os.replace()`. |
| **Transient Retry Policy** | `429`, `500`, `502`, `503`, `504` | Exponential backoff with jitter; pooled per-thread `requests.Session` via `_get_pooled_session()`. |

---

## 3. Parameterization Inventory (`harmonized-landsat-sentinel` `v2.6.0`)

| Parameter / Env Var | Default | Scope | Purpose |
| :--- | :---: | :--- | :--- |
| `concurrency_quota` / `HLS_CONCURRENCY_QUOTA` | `30` | Cross-process (shared cache dir) | Bounds aggregate in-flight CMR slots via `<cache_directory>/.cmr_slots/slot_NNN.lease`. |
| `enable_cross_process_gate` | `True` | `HLS_CMR_query()` | Enables/disables file-slot lease gating across OS processes. |
| `semaphore` / `HLS_MAX_CONCURRENT_REQUESTS` | `8` | In-process threads | Local `threading.Semaphore` cap per Python process. |
| `HLS_CROSS_PROCESS_GATE_TIMEOUT_SECONDS` | `30.0` | Cross-process gate | Max wait before warning and applying jittered backoff. |
| `HLS_CROSS_PROCESS_SLOT_TTL_SECONDS` | `120.0` | Cross-process gate | Stale `.lease` eviction age after crashed workers. |
| `HLS_SESSION_POOL_SIZE` | `16` | Per-thread HTTP pool | Connection pool size on reused `requests.Session` adapters. |
| `collections` | `None` (defaults to `COLLECTIONS`) | Query & cache key | Filters CMR queries by collection names/concept IDs. |
| `granule_ids` | `None` | Query & cache key | Filters CMR queries by granule IDs (`readable_granule_name[]`). |
| `client_id` / `DEFAULT_CLIENT_ID` | `"hls-client"` | Request header | Sets CMR `Client-Id` header. |
| `retries` / `cache_directory` / `cache_ttl_seconds` | `3` / `None` / `86400` | Query & cache | Retry budget, shared cache path, and TTL in seconds. |

---

## 4. Current Status & Remaining Gaps in `harmonized-landsat-sentinel`

* **Completed in `v2.6.0` (on `concurrency_fixes`):**
  * Replaced mission-specific quota constants with `DEFAULT_CONCURRENCY_QUOTA` and `HLS_CONCURRENCY_QUOTA`.
  * Added `_CrossProcessConcurrencyGate` with `.cmr_slots/` lease files, stale-slot eviction, and jittered backoff.
  * Added `COLLECTION_CONCEPT_MAP`, `collections`, and `granule_ids` filtering with SHA-256 cache-key inclusion.
  * Added per-thread pooled `requests.Session` reuse (`_get_pooled_session()`) and hardened `_FileLock` (`strict` timeout option + `O_EXCL` fallback).
  * Bumped `pyproject.toml` and `CITATION.cff` to `2.6.0`; added `tests/test_concurrency_quota_param.py` and `docs/concurrency-quota.md`.
* **Remaining before merge/tag:**
  * Wire `collections`, `granule_ids` (`IDs`), `concurrency_quota`, and `enable_cross_process_gate` through `HLS2Connection.search()` (and optionally `__init__()`).
  * Update `README.md` with the `2.6.0` release history entry, mission-agnostic `concurrency_quota` table, and accurate known issues.
  * Decide whether `_CrossProcessConcurrencyGate` timeout fallback should remain warning-plus-backoff or offer a strict fail-fast mode under extreme contention.

---

## 5. Cross-Package Wave Plan

### Wave 1: Ingestion & Ancillary Libraries
1. **`harmonized-landsat-sentinel` (`v2.6.0`):** Finish `HLS2Connection.search()` pass-through wiring, update `README.md`, merge `concurrency_fixes`, and tag `v2.6.0`.
2. **`VCD43NRT`:** Align CMR query caching, `CMR-Search-After` pagination, `Client-Id` parameterization, and double-checked locking on shared mosaics/products.
3. **`GEOS5FP`:** Keep lock-free existence/non-zero checks before acquiring `.nc4` locks, and cache parsed datasets/arrays per connection instance.

### Wave 2: Science Engine & PGEs
4. **`ECOv003-L2T-STARS`:** Pin `harmonized-landsat-sentinel>=2.6.0`, propagate `concurrency_quota` / `HLS_CONCURRENCY_QUOTA` from fleet schedulers, keep cgroup-aware `rayon` thread sizing, and stage on local scratch before moving final granules.
5. **`JET3`:** Memoize repeated `GEOS5FP_connection` warps within a single `JET(...)` call.
6. **`ECOv003-L3T-L4T-JET`:** Pin updated upstream packages, reuse opened archive handles, skip log-only distribution scans when disabled, and parallelize independent product writers.

### Wave 3: Runtime Container & Verification
7. **`ecostress-level-2-3-4`:** Rebuild `linux/amd64` image with `harmonized-landsat-sentinel>=2.6.0` and downstream PGE releases; verify `np.array_equal(..., equal_nan=True)` and `BuildID == "0700"` metadata parity before ramping from `11x` baseline to `14–16x`.