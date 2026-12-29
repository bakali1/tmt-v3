# Bug & Slop Audit — 2026-12-29 (`90d1e1b9`)

**Domain:** S2 (`bug-and-slop-hunter`, Zero-CU Swarm, `rima` offline override active)
**Baseline:** `origin/main` = `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2` (PRs `#41–#47` merged)
**Method:**
- **S2-01a** (`archlinux`, `opencode/nemotron-3.5-super-vl-free`): deep read-only sweep of PRs `#41–#47` files.
- **S2-01b** (`agroaudit`, `opencode/nemotron-3.5-super-vl-free`): low-RSS verification of Dec-28 carryovers + `tests/`, `configs/`, `tools/*.sh`, silent `except Exception`.
- **S2-02a** (`mac_m4`, `codex/gpt-6-luna` medium — cross-model critic): live minimal repro gate dropping false positives.
- **Deduplication:** Excluded closed `#1–#5, #19–#28, #34` and pre-existing open `#29, #36, #37, #38, #39, #40`.

## Filed & Verified Issues (`#48–#56, #58–#60`)

| Issue | Severity | Area | File:Line | Summary | Source / Gate |
|---:|---|---|---|---|---|
| #58 | **P0** | MoE | `tools/run_phase4b_moe.py:1291-1298`; `tools/run_phase35_upcycle.py:2533-2542,2771-2780,3662-3686` | Missing `try/finally` around `protect_unselected`/`restore_unselected` can permanently mutate unselected experts on exception (regression in PRs `#44–#47`). | S2-01a |
| #48 | **P1** | Eval | `src/tmt3/eval/ce_ruler.py:638-642` | `_overlap_guard` checks exact containment (`data in train`) only; partial overlap between held-out slices and training bytes passes silently. | S2-01b + S2-02a (`CONFIRMED`) |
| #49 | **P1** | Eval | `src/tmt3/eval/cl_ruler.py:674-702` | `no_regression_verdict(inf, inf)` returns `PASS`; missing `math.isfinite` guard violates `UNMEASURED IS NEVER PASS`. | S2-01b + S2-02a (`CONFIRMED`) |
| #59 | **P1** | Eval | `tools/run_phase4b_moe.py:1684-1690` | `--eval-only` loads lexicographically-latest `*.npz` without verifying arm/seed/`core_version_hash` (regression in PRs `#44/#45`). | S2-01a |
| #50 | **P2** | Eval | `src/tmt3/eval/cl_ruler.py:417-420` | `make_fitted_cell` passes full `len(Y)` to `_se_per_byte` instead of test-row count (caught by cross-model critic after S2-01b called it fixed). | S2-02a (`CONFIRMED`) |
| #51 | **P2** | Config | `src/tmt3/config.py:292-295` | `_as_number` returns `nan`/`inf`/`-inf` unchanged without `math.isfinite` check. | S2-01b + S2-02a (`CONFIRMED`) |
| #52 | **P2** | Eval | `src/tmt3/train/tracer.py:807-853` | `fit_context_to_window` omits prefix-to-tail newline from budget (budget `4`, slot `"abc"`, tail `"q"` returns `'abc\nq'`, 5 bytes). | S2-02a (`CONFIRMED`) |
| #53 | **P2** | Eval | `src/tmt3/train/tracer.py:941,950` | `no_store` control prompt omits `fact_id` prefix used in trained/eval tail. | S2-01b + S2-02a (`CONFIRMED`) |
| #54 | **P2** | Integrity | `tools/run_phase4b_moe.py:827-838,857-860` | Custom `--base-checkpoint` resolves with `expected_sha256=None`, bypassing SHA verification even when `verify_sha=True`. | S2-01b + S2-02a (`CONFIRMED`) |
| #55 | **P2** | Reporting | `tools/run_phase4b_moe.py:1361` | `source_counts` calls `counts_for_steps(0, steps)` and still includes overflow-skipped steps. | S2-01b + S2-02a (`CONFIRMED`) |
| #56 | **P2** | Security | `tools/check_secrets.sh:40,61-62` | Uses Bash 4+ `${f,,}` (fails on macOS Bash 3.2) and skips missing tracked files (`[ -f "$f" ] || continue`). | S2-01b + S2-02a + S2-03a |
| #60 | **P2** | MoE | `tools/run_phase35_upcycle.py:2709-2755` | `set_routed_keep(0.0)` not restored in `try/finally` on exception (regression in PR `#45`). | S2-01a |

## Dropped False Positives (Cross-Model Repro Gate)

1. `tools/run_phase35_upcycle.py:1308-1309,1421-1428` (`cl_eval` local base path SHA skip) — **FALSE_POSITIVE** on the combined claim: for existing local files, prereg computes `_sha256_file(Path(...))` rather than storing the path string.
2. `tools/run_phase4b_moe.py:1314,1348` (`completed_steps = max(1, ...)`) — **FALSE_POSITIVE**: `steps_completed` is reported as `steps - skipped_steps`; `max(1, ...)` only guards division by zero for per-step metrics.

## Deferred CUDA / Triton Verification (`rima` MX150 `sm_61` Offline)

Logged as **`RIMA-04`** in `swarm/PENDING_RIMA.md`:
- `_MixedRankBlockExperts` packed path (`src/tmt3/moe/experts.py:402-461,558-592`, regression from PR `#46`): zero-pads rank groups to `max(rank)` when `min(ranks) >= 16`; verify `r32_grads_after_s0` / `r16_grads_after_s1` parity under `fp16-amp` + `torch.compile` on `sm_61` once `rima` reconnects.

## Fix Progress (S2-03)

- **S2-03a (`wip/fix-37-38-39-40-moe-guards`, commit `8680386ee1bc32267e1a8456a06c93e7040bbe81`)**: fixes open `#37, #38, #39, #40` with **95 passed** on Mac M4 (including new `tests/test_s2_moe_guards.py`). Awaiting cross-model review before push & Draft PR.
- **S2-03b (queued, PR slot `2/10` reserved)**: fixes `#58, #60, #49, #51, #52, #56, #29`.
