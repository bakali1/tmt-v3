# `rima` MX150 (`sm_61`) CUDA Verification — Batch 1 (2026-12-29)

- **Host:** `rima` (`b4d8eed4-9b42-497f-94d5-d5512eb65650`)
- **GPU:** `NVIDIA GeForce MX150`, compute capability **`6.1`**, `4027 MiB / 4096 MiB` free before and after, `29°C`
- **Runtime:** Python `3.12.16`, PyTorch `2.7.1+cu126`, CUDA `12.6`, Triton `3.3.1` (`/home/baku/Projects/new-llm/tmt3/.venv-gpu-torch/bin/python`)
- **Serialization:** strictly 1 CUDA worker at a time via `hub_lock.py` (`--host rima --heavy`) + `flock /tmp/rima_mx150.lock`
- **Compute Budget:** **`0.00 CU`** (zero Colab launches, zero PRs/Issues opened, root checkout `wip/phase4b-v2` untouched)
- **Held entries (deferred):** `RIMA-05` (S6 local branch inventory), `RIMA-07` (PR `#62`), `RIMA-08` (PR `#65`)

## Verified Git Refs

| Ref | SHA |
|---|---|
| `origin/main` | `3ff68a86ffc682acd41fef19f2c1dc71016c7e23` |
| `origin/wip/fix-36-triton-hook-guards` (PR `#64`) | `adc680c096bb679aa6727effcd42f426b40b6bcd` |
| `origin/wip/fix-p0-p1-p2-guards` (PR `#61`) | `6b88d192639c91fff7a609938ae5bf368ac4193d` |
| `origin/wip/fix-59-54-55-slop` (PR `#66`) | `d263f91dc9de2e5a6a2d6d879b3d4f0c87ca5162` |

## Batch 1 Results Summary

| ID | Branch / SHA | Result | Key Metrics | Wall Time | Peak VRAM |
|---|---|---|---|---:|---:|
| **RIMA-01** | `origin/main` `3ff68a86` | **PASS** | 130 collected, 100% no failures; CUDA optimizer smoke loss `0.8149505257606506`, grad norm `0.8824366927146912` | `389.240 s` | `16.27 MiB` (smoke) |
| **RIMA-02** | `origin/main` `3ff68a86` | **PASS** | `ce_ngram_cache` CPU **`4.1027×`**, `eval_token_reuse --device cuda` **`1.0590×`**, `mixed_rank_dispatch` CPU loss `5.55809736` | `45.215 s` total | not instrumented |
| **RIMA-03** | PR `#64` `adc680c0` | **PASS** | **`18 passed, 0 failed, 0 skipped`** on real MX150 `sm_61` + Triton `3.3.1` | `20.465 s` (`17.45 s` pytest) | not instrumented |
| **RIMA-04** | `origin/main` `3ff68a86` | **PASS (eager `fp16-amp`)** | `verify_t4.py --cpu-smoke` `ok: true`; CUDA `fp16-amp` packed-vs-grouped diff **`0.0`** (fwd & grad, all 7 targets). `torch.compile` N/A on `sm_61` (`GPUTooOldForTriton`). | `7.466 s` (parity) | `17.08 MiB` |
| **RIMA-06** | PR `#61` `6b88d192` | **PASS** | 21 collected, 100% no failures; CUDA AdamW exception-restore **`0.0`** max diff (`fused=False` and `fused=True`) | `20.133 s` | `0.352 / 0.396 MiB` |
| **RIMA-09** | PR `#66` `d263f91d` | **PASS** | 82 collected, 100% no failures | `718.528 s` | not instrumented |

## Detailed Findings & Commands

### RIMA-01 — Combined `#44–#47` Main Pytest + CUDA Smoke (`3ff68a86`)
- Command: `flock /tmp/rima_mx150.lock env PYTHONPATH=src:tools:tests /home/baku/Projects/new-llm/tmt3/.venv-gpu-torch/bin/python -m pytest -q tests/test_mixed_rank_dispatch.py tests/test_t0_cache.py tests/test_ce_ruler.py tests/test_phase35_upcycle.py tests/test_run_phase3.py`
- Result: 130 collected (via separate `--collect-only`), progress reached 100% with zero failure output in `389.240 s`. *(Note: quiet pytest omitted its numeric summary line.)*
- CUDA optimizer smoke (`cuda:0`, forward + backward + optimizer step + synchronize): loss `0.8149505257606506`, grad norm `0.8824366927146912`, peak allocated VRAM **`16.27 MiB`**.

### RIMA-02 — Micro-Benchmarks (`3ff68a86`)
- `tools/bench_ce_ngram_cache.py` (CPU): `18.980646 s → 4.626343 s` (**`4.1027×`**), max delta `0`, underlying calls `12 → 3` (`24.144 s` wall).
- `tools/bench_eval_token_reuse.py --device cuda`: `0.241353 s → 0.227914 s` (**`1.0590×`**), max delta `0` (`9.064 s` wall).
- `tools/bench_mixed_rank_dispatch.py` (CPU single-thread FP32 fixture): ranks `[32,16,16,16]`, route `0` mean `0.1635624 s`, route `2` mean `0.1579723 s`, both last losses `5.55809736` (`12.007 s` wall).

### RIMA-03 — Issue `#36` Triton FP32 `_forward_hooks` Guards (PR `#64`, `adc680c0`)
- Command: `flock /tmp/rima_mx150.lock env PYTHONPATH=src:tools:tests /home/baku/Projects/new-llm/tmt3/.venv-gpu-torch/bin/python -m pytest -v tests/test_fix_36_triton_hook_guards.py tests/test_fix_34_swiglu_hook_guard.py`
- Result: **`18 passed, 0 failed, 0 skipped`** in `17.45 s` (`20.465 s` wall). All CUDA/Triton tests executed directly on MX150 `sm_61` + Triton `3.3.1` with zero skips.

### RIMA-04 — Mixed-Rank Packed-vs-Grouped Parity & `verify_t4.py` (`3ff68a86`)
- `tools/verify_t4.py --cpu-smoke`: **`PASS`** (`cpu_smoke_r16` and `cpu_smoke_mixed` both `ok: true`).
- CUDA `fp16-amp` packed-vs-grouped parity (`_MixedRankBlockExperts`, mixed ranks `[32,16,16,16]`): all 7 targets had forward max abs diff **`0.0`** and gradient max abs diff **`0.0`**, peak allocated VRAM **`17.08 MiB`**, elapsed `7.466 s`.
- **`torch.compile` limitation (hardware, not a bug):** Inductor raised `torch._inductor.exc.GPUTooOldForTriton: Found NVIDIA GeForce MX150 ... CUDA Capability 6.1`; Triton GPU compilation via Inductor requires compute capability `>= 7.0` (warning: `"Not enough SMs to use max_autotune_gemm mode."`). `torch.compile` parity remains a T4/Colab (`sm_75`) verification item.

### RIMA-06 — P0/P1/P2 Guards & CUDA AdamW Exception-Restore (PR `#61`, `6b88d192`)
- Command: `flock /tmp/rima_mx150.lock env PYTHONPATH=src:tools:tests /home/baku/Projects/new-llm/tmt3/.venv-gpu-torch/bin/python -m pytest -q tests/test_s2_p0_p1_p2_guards.py`
- Result: 21 collected, progress reached 100% with zero failure output in `20.133 s`.
- CUDA AdamW exception-restore smoke (`#58`/`#60`): **PASS** for both `fused=False` (`0.352 MiB` peak VRAM) and `fused=True` (`0.396 MiB` peak VRAM); unselected parameter and moment max diff after restoration **`0.0`** for both.

### RIMA-09 — Phase 4b Integrity & MoE (PR `#66`, `d263f91d`)
- Command: `flock /tmp/rima_mx150.lock env PYTHONPATH=src:tools:tests /home/baku/Projects/new-llm/tmt3/.venv-gpu-torch/bin/python -m pytest -q tests/test_s2_05_phase4b_integrity.py tests/test_phase4b_moe.py`
- Result: 82 collected, progress reached 100% with zero failure output in `718.528 s`.

## Cleanup & Hygiene
- Removed all 4 temporary worktrees (`rima-main`, `rima-pr64`, `rima-pr61`, `rima-pr66`) and `/tmp/tmt3_swarm_wt/rima_04_parity.py`, and pruned worktree metadata.
- GPU VRAM returned to **`4027 MiB / 4096 MiB` free**, zero stray GPU processes.
- Root checkout `/home/baku/Projects/new-llm/tmt-v3` remains clean on `wip/phase4b-v2...origin/wip/phase4b-v2`.
- **No code bugs discovered.**

---

## Batch 2 Final Verification (2026-12-29 — Queue `9/9 DONE`)

### Verified Git Refs

| Ref | SHA |
|---|---|
| `origin/wip/fix-37-38-39-40-moe-guards` (PR `#62`) | `d8b8e8b04524f01459cd68cbd899856096398fe2` |
| `origin/wip/fix-48-50-53-bench` (PR `#65`) | `e69af8a1648dc2c7ed53445f9737dbbf207d5d92` |
| `origin/wip/fix-59-54-55-slop` (PR `#66` final) | `0f55efc9370a556ffe006f3e5c05f34e560d07e8` |

### Batch 2 Results Summary

| ID | Branch / SHA | Result | Key Metrics | Wall Time | Sampled Peak VRAM |
|---|---|---|---|---:|---:|
| **RIMA-07** | PR `#62` `d8b8e8b0` | **PASS** | **`86 passed in 412.81s (0:06:52)`**; CUDA router fwd/bwd loss `0.088837`, grad norm `0.067803` (`16.3 MiB` PyTorch peak allocated) | `418.765 s` | `46 MiB` |
| **RIMA-08** | PR `#65` `e69af8a1` | **PASS** | **`26 passed in 431.29s (0:07:11)`**; frozen-slot smoke `frozen_all_bit_equal: true`, `frozen_max_abs_diff: 0.0`, `data_ptr_unchanged: true`, `unlocked_changed: true` (42 zeroed grad rows) | `434.135 s` | `10 MiB` |
| **RIMA-09 (delta)** | PR `#66` `0f55efc9` | **PASS** | **`22 passed in 5.91s`** (`tests/test_s2_05_phase4b_integrity.py`) | `7.957 s` | `10 MiB` |
| **RIMA-05** | `rima` local repo | **PASS** | Read-only inventory clean (`0` deletions); root on `wip/phase4b-v2` @ `6bad51f` | — | — |

### Detailed Notes
- **RIMA-07 (`d8b8e8b0`):** `pytest --tb=short tests/test_s2_moe_guards.py tests/test_phase4b_moe.py tests/test_phase5_package_contract.py` → **`86 passed in 412.81s (0:06:52)`**, zero CUDA tracebacks. First router sanity snippet used unsupported kwarg `aux_loss_alpha`; corrected to `aux_alpha` and passed on `cuda:0`.
- **RIMA-08 (`e69af8a1`):** `pytest --tb=short tests/test_s2_04_eval_bench.py tests/test_mixed_rank_dispatch.py tests/test_t0_cache.py` → **`26 passed in 431.29s (0:07:11)`**, zero CUDA tracebacks. Frozen-slot smoke passed with exit `0`.
- **RIMA-09 delta (`0f55efc9`):** `pytest --tb=short tests/test_s2_05_phase4b_integrity.py` → **`22 passed in 5.91s`**, zero CUDA tracebacks.
- **RIMA-05 (read-only hygiene snapshot, `0` deletions):**
  - Root status: `## wip/phase4b-v2...origin/wip/phase4b-v2` (`6bad51f`), clean and unchanged.
  - Worktrees: root + pre-existing `/home/baku/.t3/worktrees/tmt-v3/...` worktrees; none of the temporary RIMA worktrees remain; `/tmp/tmt3_swarm_wt` absent.
  - Disk: `/` `457G` total / `261G` used / **`173G` avail (`61%`)**; `/tmp` `5.8G` total / `1.5G` used / **`4.4G` avail (`25%`)**.
  - Final GPU: `NVIDIA GeForce MX150, 4027 MiB, 4096 MiB, 29°C`.
- **No CUDA bugs discovered across all `9/9` `PENDING_RIMA.md` entries.**

---

## 7-PR Stacked MX150 `sm_61` Integration Verification (`S1-RIMA-STACK`)

- **Base:** `origin/main` @ `3ff68a86ffc682acd41fef19f2c1dc71016c7e23`
- **Local stacked merge HEAD (not pushed; worktree removed):** `9256fe1c067062cf16fdb1f23cc33191ae9ab75b`
- **Merge order & outcomes:**
  1. PR `#64` (`adc680c0`) — clean
  2. PR `#62` (`d8b8e8b0`) — clean
  3. PR `#63` (`6cd2c8a2`) — clean
  4. PR `#61` (`6b88d192`) — clean
  5. PR `#65` (`e69af8a1`) — clean
  6. PR `#66` (`0f55efc9`) — expected 1-hunk conflict in `tools/run_phase4b_moe.py`; resolved by preserving `#61`'s `try/finally` around `stack.restore_unselected(optimizer)` and placing `#66`'s `completed_step_indices.append(int(local_step))` immediately after `finally:`
  7. PR `#67` (`2ca9838f`) — clean
- **Stacked pytest (all 11 suites with `--tb=short`):**
  - Suites: `test_fix_36_triton_hook_guards.py`, `test_fix_34_swiglu_hook_guard.py`, `test_s2_p0_p1_p2_guards.py`, `test_s2_moe_guards.py`, `test_s2_04_eval_bench.py`, `test_s2_05_phase4b_integrity.py`, `test_phase5_package_contract.py`, `test_mixed_rank_dispatch.py`, `test_t0_cache.py`, `test_eval_v2plus.py`, `test_mutation_hardening.py`
  - Result: **`145 passed in 429.67s (0:07:09)`** (`432 s` wall time, peak GPU VRAM **`92 MiB`**, **0 failures, 0 tracebacks**)
- **Benchmark (`tools/bench_mixed_rank_dispatch.py`):**
  - `--help` confirms CPU-only fixture (no `--device` flag); default CPU run passed — rank `0` mean **`0.1583 s/step`**, rank `2` mean **`0.1570 s/step`**.
- **Secrets check on stacked tree:** `check_secrets: OK (no secrets, corpora, or checkpoint blobs tracked)` (exit **`0`**).
- **Cleanup:** `/tmp/tmt3_swarm_wt/rima-stack7` removed and pruned; GPU returned to **`4027 MiB / 4096 MiB` free**; root checkout untouched on `wip/phase4b-v2`.

---

## 8-PR Stacked MX150 `sm_61` Integration Verification (`S1-RIMA-STACK8`)

- **Base:** `origin/main` @ `3ff68a86ffc682acd41fef19f2c1dc71016c7e23`
- **Local stacked merge HEAD (not pushed; worktree removed):** `998c300aabfd0f837afc11470df44920e5eee01b`
- **Runner:** `antigravity/gemini-helium` (`thought_level: "low"`, approved outage fallback)
- **GPU (pre → post):** `NVIDIA GeForce MX150, 4027 MiB / 4096 MiB free` (`30°C → 31°C`)
- **Merge order & outcomes (`--no-edit`):**
  1. PR `#64` (`adc680c0`) — clean (`ort`)
  2. PR `#62` (`d8b8e8b0`) — clean (`ort`)
  3. PR `#63` (`6cd2c8a2`) — clean (`ort`, auto-merged `src/tmt3/moe/package.py`)
  4. PR `#61` (`6b88d192`) — clean (`ort`, auto-merged `tools/run_phase35_upcycle.py`)
  5. PR `#65` (`e69af8a1`) — clean (`ort`, auto-merged `src/tmt3/eval/cl_ruler.py`, `src/tmt3/train/tracer.py`)
  6. PR `#66` (`0f55efc9`) — expected 1-hunk conflict resolved in `tools/run_phase4b_moe.py` (kept `#61`'s `try/finally` around `stack.restore_unselected(optimizer)` and `#66`'s `completed_step_indices.append(int(local_step))` right after `finally:`), commit `bc83940`
  7. PR `#67` (`2ca9838f`) — clean (`ort`)
  8. PR `#74` (`77105d66`) — clean (`ort`)
- **14-suite pytest bundle (`flock /tmp/rima_mx150.lock`, `--tb=short`):**
  - Suites: `test_fix_36_triton_hook_guards.py`, `test_fix_34_swiglu_hook_guard.py`, `test_s2_p0_p1_p2_guards.py`, `test_s2_moe_guards.py`, `test_s2_04_eval_bench.py`, `test_s2_05_phase4b_integrity.py`, `test_phase5_package_contract.py`, `test_mixed_rank_dispatch.py`, `test_t0_cache.py`, `test_eval_v2plus.py`, `test_mutation_hardening.py`, `test_w2_p1_sync_corpus_smoke.py`, `test_sync.py`, `test_corpus.py`
  - Result: **`202 passed in 571.91s (0:09:31)`** (`575.04 s` wall time, peak GPU VRAM **`92 MiB`**, exit **`0`**, **0 failures**)
- **Secrets check on stacked tree:** `check_secrets: OK (no secrets, corpora, or checkpoint blobs tracked)` (exit **`0`**).
- **Local checkpoint cache check (read-only, zero downloads):**
  - `find ~/.cache/huggingface /home/baku -maxdepth 5 \( -name "*3003b015*" -o -name "*step061035*" \) 2>/dev/null` → **`ABSENT`**.
- **Cleanup:** `/tmp/tmt3_swarm_wt/rima-stack8` removed and pruned; GPU returned to **`4027 MiB / 4096 MiB` free** (`31°C`); root checkout untouched on `wip/phase4b-v2`.
