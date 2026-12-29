# Wave-2 Bug & Slop Audit — 2026-12-29 (`origin/main` @ `3ff68a86`)

**Domain:** S2 (`bug-and-slop-hunter`, task `S2-13`)
**Base:** `origin/main` = `3ff68a86ffc682acd41fef19f2c1dc71016c7e23` (excluding already-fixed `#36–#40, #48–#56, #58–#60`)
**Scope:** previously unscanned `src/tmt3/{core,train,data,consolidate,formats}/` and 20 unscanned `tools/` scripts.
**Method:** 3 read-only **`opencode/deepseek-v4.1-flash-free`** sweep leaves (`s2-13a-core-train-data`, `s2-13b1-tools-a`, `s2-13b2-tools-b`) on `archlinux` (light static + pure-Python repros only, zero heavy pytest/torch). The second DeepSeek critic leaf hit OpenCode free usage limit, so top P1/P2 candidates were independently cross-checked directly via source reads on `archlinux`. **No GitHub issues or Draft PRs filed yet** — handed to `D1-V1` for verification first.

## Confirmed Reproducible Bugs

### P1 (High)

| ID | File:Line | Status | Summary & Minimal Repro |
|---|---|---|---|
| W2-01 | `src/tmt3/train/sync_hook.py:75-89`; `src/tmt3/consolidate/sync.py:281-294` | CONFIRMED | `drain_at_exit` ignores `pending`, `stopped_budget`, `latest_error`, `remote is None`, return value of `_drainer.stop()`, and never calls `_drainer.check()`. Repro: pending entry + `drain_at_exit(budget_s=0)` returns normally with `ok=True, pending=1, stopped_budget=True`. |
| W2-02 | `src/tmt3/consolidate/sync.py:332-357,520-528,573-614` | SWEEP-CONFIRMED | `CORRUPT` entry stranded after crash between `_attempt` and `_begin_upload`: `_load` only maps `UPLOADING -> PENDING`; reopen + `drain()` reports `ok=True, pending=0, failed=0`. |
| W2-03 | `src/tmt3/data/corpus.py:181-185` | CONFIRMED | `_write_sample` executes `(out / rel).unlink(missing_ok=True)` for every key in `previous["files"]` with no containment check. Repro: `manifest.json` with `{"files": {"../victim.txt": "..."}}` deletes `../victim.txt`. |
| W2-04 | `tools/smoke_phase3_resume_hub.py:394-405` | CONFIRMED | `main()` unconditionally calls `shutil.rmtree(out_dir, ignore_errors=True)` in `finally` when `--keep-local` is absent, even when `run_smoke()` skipped/failed before `mkdir`. Repro: `mkdir -p /tmp/x && touch /tmp/x/keep && python tools/smoke_phase3_resume_hub.py --out-dir /tmp/x` deletes `/tmp/x/keep`. |

### P2 (Medium)

| ID | File:Line | Status | Summary & Minimal Repro |
|---|---|---|---|
| W2-05 | `tools/calibrate_phase4b_router.py:888-896` | CONFIRMED | Under `--max-new-keys` truncation, prints `"writing partial summary"` then `return 0` without writing `--out`. |
| W2-06 | `tools/check_phase35_separability.py:247-255` | CONFIRMED | When L6 < threshold, sets `selected_split_layer = 8` even when only `--layers 6` was evaluated. |
| W2-07 | `tools/run_phase3.py:467-476` | CONFIRMED | `abort_below_cu < 0` and `elapsed_hours_before < 0` fail to reject `NaN` (`nan < 0` is `False`), disabling the wall-clock hard cap (`nan >= max_wall_hours` is `False`). |
| W2-08 | `tools/run_phase3.py:2196-2199` | CONFIRMED | `parse_colab_usage` regex uses `[^0-9\-]*` which crosses newlines: `"balance: unavailable\nusage rate: 1.32 CU/hr"` returns `balance_cu=1.32`. |
| W2-09 | `src/tmt3/core/window_attn.py:691-789,845-856` | SWEEP-CONFIRMED (static) | `WindowAttention.forward` does not reject `WindowKVCache(ring=True)` caches reachable via `decode.step`, treating unwritten zero slots as ordinary KV entries. |
| W2-10 | `src/tmt3/train/tracer.py:475-496` | SWEEP-CONFIRMED | `split_slots` slices oversized runs by `cap * 4` Unicode chars rather than bytes/tokens (`split_slots("漢" * 200, cap=10)` yields 30-token chunks). |
| W2-11 | `src/tmt3/core/pretrained.py:387-420,452-457` | SWEEP-CONFIRMED | `PretrainedConfig.from_dict` drops explicit `head_dim`, unlike `estimate_params` (`:179`). |
| W2-12 | `src/tmt3/train/pretrain.py:1136-1165,1181-1183` | SWEEP-CONFIRMED (static) | Resume loader does not validate optimizer tensor shapes/keys or `data_order` bounds (negative indices silently wrap). |
| W2-13 | `src/tmt3/data/contamination.py:101-105`; `src/tmt3/data/corpus.py:152-160` | SWEEP-CONFIRMED | Concatenating files with `b"".join(...)` and no separator fabricates cross-file contamination n-gram matches. |
| W2-14 | `src/tmt3/data/corpus.py:152-164,176-192` | SWEEP-CONFIRMED | Fixed staging file `out/.contamination-check` deletes pre-existing user file; non-atomic `manifest.json` unlink before rewrite can strand `out`. |
| W2-15 | `src/tmt3/formats/lifelog.py:111-179` / `expert_package.py:114-120` | SWEEP-CONFIRMED | `ValidationCard(acquire=float("nan"), ...).validate()` raises base `PackageValidationError`, not `ValidationCardError`. |
| W2-16 | `src/tmt3/core/window_attn.py:229-239` | SWEEP-CONFIRMED (static) | `_FusedLinearBias.backward` omits `_autocast_off(...)` guard present in sibling `_triton_tmt0.FusedLinearNN` (`:703-719`). |
| W2-17 | `tools/calibrate_phase35_l6_router.py:287` | SWEEP-CONFIRMED | `topic_4`/topic modes hardcode 4 groups regardless of `k_pre` (`--k-pre 2` -> `IndexError`; `--k-pre 5` -> zero row marked valid). |
| W2-18 | `tools/calibrate_phase35_l6_router.py:1036-1042` | SWEEP-CONFIRMED | Cache key/meta omits checkpoint SHA, data dirs, `seq_len`, `batch_size`, `grad_accum`, `val_frac`; changing checkpoint silently reuses stale features. |
| W2-19 | `tools/check_embedder.py:659` | SWEEP-CONFIRMED | `build_report` sets overall `"status": "MEASURED"` when model dir exists even if `latency_cpu.status == "PENDING"`. |

### P3 (Low)

- `src/tmt3/train/pretrain.py:1395-1419` & `src/tmt3/core/pretrained.py:789-807`: `model.eval()`/`core.eval()` not restored via `try/finally`.
- `tools/make_synth_facts.py:248-252`: train fact IDs collide across domains (`F00000` reused in `T1`/`T2`/`T3`).
- `tools/probe_hardware.py:105,125`: `out.splitlines()[0]` crashes `IndexError` on empty exit-0 `nvidia-smi` output.
- `tools/calibrate_phase35_l6_router.py:1042`: non-atomic `np.savez` + uncaught `BadZipFile` on cache load.
- `tools/calibrate_phase4b_router.py:73,968`: cache digest omits model/base identity; empty eval dir raises `ValueError` in `np.stack([])`.
- `tools/check_embedder.py:325,443`: empty `LICENSE*` raises `IndexError`; `resolve_device_label` defaults `available_providers=()`.
- `tools/build_phase4a_data.py:163,528`: `_http_head` runs before checking local cache; `row_range_used` ignores skipped empty rows.
- `tools/gate_a1.py:127`: empty sample causes `IndexError` in `_order8_overlap`.
- `tools/upload_phase4a.py:111`: `HfApi()` / `dataset_info` run before `--dry-run` branch.
- `tools/check_adr_index.py:132`: case-insensitive `MEASURED` matches ordinary prose `"measured"` in ADR-0019.

## Dropped False Positives & Already-Fixed Items

- **FALSE_POSITIVE — `tools/run_4m_life.py:2021-2024,2036-2037`:** intentional by design (`:2039-2041` explicitly documents `"core-only and +store read the frozen core, so they cannot change by construction; +experts reads the trained adapter"`).
- **ALREADY_FIXED_IN_PR61 (`#52`) — `src/tmt3/train/tracer.py:829-853`:** `fit_context_to_window` 1-byte newline budget already fixed in Draft PR `#61`.

## Slop / Cleanup Highlights

| Location | Note |
|---|---|
| `core/{frontend,decode,delta_block,tmt0_block,rope,window_attn,param_roles}.py`, `train/{pretrain,tracer}.py` | 9 identical `_load_torch()`/`$TMT_TORCH_SITE` fallback helpers; centralize once. |
| `core/window_attn.py:208-239` vs `core/_triton_tmt0.py:677-719` | Duplicated autograd linear projection (already drifted on `_autocast_off`). |
| `formats/lifelog.py:111-179` vs `formats/expert_package.py:52-120` | Near-identical validation helpers (already drifted on error class). |
| `tools/smoke_phase3_resume_hub.py:400` | Catches `BaseException` (swallows `KeyboardInterrupt`/`SystemExit`). |
| `tools/calibrate_phase4b_router.py:290` | Dead `probes_dir = Path(...)` immediately deleted via `del`. |
| `tools/phase4b_t4_preflight.py:147` | Unused `torch` parameter in `_build`. |
| `tools/make_synth_facts.py:38` | Docstring grammar order (`qid\|kind\|fid`) contradicts parser (`qid\|fid\|kind`). |
| `tools/run_phase3.py:1782` | `scaffold_artifact(data_files=...)` ignores supplied `data_files`. |
| `tools/run_4m_life.py:1734` | `_retain_way(name, ...)` ignores `name`. |

## S3-07 Minor Non-PR Fuzz Observation (`origin/wip/swarm-s3-refill-core-train` @ `e46d20be`)

- **Audit-only (NO new issue / PR):** `SyncQueue.backoff_delay` (`src/tmt3/consolidate/sync.py`) raises `OverflowError` for `attempts > 1023` because `2 ** exponent` evaluates as an unbounded int converted to float before `min(..., self.backoff_max_s)`. Practical impact is nil under normal `max_attempts=5`, so logged here only as a minor defensive note.
