# Slop & Minor Nits Audit — 2026-12-29 (`90d1e1b9`)

**Domain:** S2 (`bug-and-slop-hunter`)
**Baseline:** `origin/main` = `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2`
Minor/cosmetic/dead-code items separated from the main P0–P2 bug list (`docs/bug_and_slop_audit_2026-12-29.md`) to conserve GitHub issue quota.

## Findings

| # | Severity | File:Line | Category | Evidence / Notes |
|---:|---|---|---|---|
| 1 | SLOP | `tools/run_phase4b_moe.py:248,496,542` | Dead CLI flag | `--force-hashing` is parsed and stored on `Phase4bConfig.force_hashing`, but never read anywhere downstream (unlike `run_phase4_cl.py:1324-1326`). Remove or wire. |
| 2 | P3 | `tools/phase4b_t4_run.sh:18` | Shell robustness | Uses `set -u -o pipefail` without `-e` and has no `trap`. Arm pipelines check `PIPESTATUS` explicitly, but setup/teardown failures lack `-e`. |
| 3 | P3 | `src/tmt3/cl/t0_cache.py` | Durability | Missing `os.fsync(f.fileno())` before `os.link`; a crash between flush and link can leave a partial file. Concurrent `FileExistsError` is swallowed silently. |
| 4 | P3 | `src/tmt3/cl/t0_cache.py:21-26` | Cache key hygiene | `Key` NamedTuple omits `dtype`/`device`/`tokenizer`/`backend`/`shape`/`mask`; invalidation relies solely on the separate `fingerprint` guard. |
| 5 | P3 | `tools/run_phase35_upcycle.py:95-119` | Ordering nit | `_validate_v3_task_eval_bytes` computes `required` before defining the nested `check` helper. |
| 6 | P3 | `tools/run_phase4b_moe.py:1473,1493,1533,1594` | Error-handling consistency | `_proto_eval_policy` calls are not wrapped in try/except in `evaluate_stage_moe`, unlike `_eval_ce_for_set` which records `FAILED`. |
| 7 | P2 (non-issue note) | `tools/run_phase4_cl.py:669-686`; `tools/run_phase4b_moe.py:569-570` | Silent coercion | `_jsonable` converts `NaN`/`Inf` floats to `None` before `json.dumps(..., allow_nan=False)`, masking numeric failures as missing values. |
| 8 | NIT | `src/tmt3/cl/t0_cache.py:47-67` | CPU-only build note | `_sdpa_settings` reads CUDA backend toggles; CPU-only torch builds hit the cache bypass safely (slow, not wrong). |

## Clean Checks (Passed)

- **Silent `except Exception: pass`:** 0 matches across `src/tmt3/` and `tools/`.
- **Tautological / weak tests:** 0 matches (`assert True`/`1`/`False`/`0` absent; `skipif` marks carry explicit reasons).
- **Shell quoting (`tools/*.sh`):** no unquoted `$VAR` expansions flagged.
- **Config YAML (`configs/example.yaml`):** internally consistent with `src/tmt3/config.py`.
