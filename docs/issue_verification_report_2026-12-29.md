# Issue & Draft PR Verification Report (`2026-12-29`)

**Verified baseline:** `origin/main` = `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2`  
**Swarm role:** Depth-1 Domain Sub-Orchestrator `D1-V1` (`issue-verifier`)  
**Scope:** All 18 open GitHub issues (`#29, #36, #37, #38, #39, #40, #48, #49, #50, #51, #52, #53, #54, #55, #56, #58, #59, #60`) against Draft PRs `#61, #62, #64, #65, #66`.  
**Mode:** Strictly read-only verification (`0.00 CU`; no PR branches modified, no new PRs/issues/comments).

## Tally

- **Issue Verdicts (18):** `16 CONFIRMED_REAL`, `1 PARTIAL` (`#36`), `1 ALREADY_FIXED` (`#29`), `0 FALSE_POSITIVE`
- **PR Fix Verdicts (18):** `13 FIX_VERIFIED` (incl. `#36` pending `RIMA-03` MX150 GPU smoke), `4 FIX_INCOMPLETE` (`#37, #40, #54, #59`), `1 NO_PR` (`#29`)
- **Follow-up dispatched by Master Orchestrator:** `S2-08` is addressing `#54`, `#59`, and `#48`'s interior-only overlap caveat directly on PRs `#66` & `#65` (pending re-verification after push).

## Summary Table (All 18 Open Issues)

| Issue | Priority | PR | Issue Verdict | PR Fix Verdict | Verifier Model/Host | Evidence (repro command & result) |
|---|---|---|---|---|---|---|
| #29 | P3 | refs #61 (`6b88d192`) | ALREADY_FIXED | NO_PR | `gpt-6-luna` (low) / `archlinux` | Baseline `src/tmt3/cl/data.py:669-676,859-866` (`counts_for_steps`) and `tools/run_phase35_upcycle.py:224-228` (`batch_for_step`) already raise `IndexError` on out-of-range inputs; PR `#61` does not modify `data.py`. |
| #36 | P3 | #64 (`adc680c0`) | PARTIAL | FIX_VERIFIED | `gpt-6-luna` (low) / `Mac M4` | `pytest -q tests/test_fix_36_triton_hook_guards.py` -> `11 passed`. PR `#64` guards `frontend.py:114` and `delta_block.py:548` via `getattr(..., "_forward_hooks", None)`. `pretrain.py:632-645` (`RMSNorm`) has no child submodules; with `FusedRMSNorm.apply` mocked, its own forward hook still fired once via `nn.Module.__call__` (output shape `[2, 8]`). Real CUDA/MX150 smoke remains in `RIMA-03`. |
| #37 | P2 | #62 (`8680386e`) | CONFIRMED_REAL | FIX_INCOMPLETE | `gpt-6.3-astra` (low) / `archlinux` + `gpt-6-luna` (medium) / `Mac M4` | Weakref identity guard added (`experts.py:1284-1310`); `pytest -q tests/test_s2_moe_guards.py` -> `5 passed`; 2-row tensor repro `max_diff 0.0`, shape `(2, 32)`. Remaining gap: parity validation still receives only `rows[:1]` and test coverage (`tests/test_s2_moe_guards.py:27-53`) does not exercise multi-row divergence. |
| #38 | P2 | #62 (`8680386e`) | CONFIRMED_REAL | FIX_VERIFIED | `gpt-6.3-astra` (low) / `archlinux` + `gpt-6-luna` (medium) / `Mac M4` | `MoERouter.route(torch.randn(2,8), labels=torch.tensor([1]))`: baseline silently set `labels=None` in learned & cosine routing; PR raises `ValueError: labels.numel()=1 does not match probs.shape[0]=2` in both (`router.py:779-783,864-868`). |
| #39 | P2 | #62 (`8680386e`) | CONFIRMED_REAL | FIX_VERIFIED | `gpt-6.3-astra` (low) / `archlinux` + `gpt-6-luna` (medium) / `Mac M4` | `proto_assign(torch.ones(1,8), update=...)` with `active_mask.zero_()` across all 4 `(rslot in {None,1}) x (update in {False,True})`: baseline returned slot `0` in 3/4 combos; PR raises `ValueError` in 4/4 (`router.py:501-506`). Minor test gap: `test_s2_moe_guards.py:69-89` only covers the combo that already raised. |
| #40 | P2 | #62 (`8680386e`) | CONFIRMED_REAL | FIX_INCOMPLETE | `gpt-6.3-astra` (low) / `archlinux` + `gpt-6-luna` (medium) / `Mac M4` | Direct `_sanitize_slot_state` torch repro: oversized length 3 with `n_experts=2` raises `PackageError`, **but** undersized `slot_of=[0,-1]` with `n_experts=4` is still returned at length 2 (`{'slots': 1, 'assignment': [0], 'slot_of': [0, -1]}`) and fails later at restore (`experts.py:1972-1975`). Also mutates host expert state before validation (`package.py:630-640`). |
| #48 | P1 | #65 (`a84d584c`) | CONFIRMED_REAL | FIX_VERIFIED | `gpt-6.3-astra` (medium) / `archlinux` | `_overlap_guard` repro (`ce_ruler.py:638-648`): 5/6 and 20,000/20,001 overlaps changed from allowed to rejected. Caveat: boundary-anchor helper only; 500-byte interior-only overlap still passes (`S2-08` dispatched). |
| #49 | P1 | #61 (`6b88d192`) | CONFIRMED_REAL | FIX_VERIFIED | `gpt-6.3-astra` (medium) / `archlinux` | `no_regression_verdict(float('inf'), float('inf'))` changed from `PASS` to `UNMEASURED` (`cl_ruler.py:675-709`). All 7 invalid/overflow cases return `UNMEASURED`; 4 finite controls unchanged. |
| #50 | P2 | #65 (`a84d584c`) | CONFIRMED_REAL | FIX_VERIFIED | `gpt-6.3-astra` (low) / `archlinux` | Repro with 12 train / 8 test rows, `p=0.5` (`cl_ruler.py:417-420,637`): main SE `0.158114` vs PR SE `0.176777` (expected `0.176777`). |
| #51 | P2 | #61 (`6b88d192`) | CONFIRMED_REAL | FIX_VERIFIED | `gpt-6.3-astra` (low) / `archlinux` | `Config.from_dict` repro on `ruler.cl.pass_se_multiplier` (`config.py:293-299`): main accepted `NaN`/`+Inf` (`-Inf` caught by min bound); PR raises `ConfigError` for all three. |
| #52 | P2 | #61 (`6b88d192`) | CONFIRMED_REAL | FIX_VERIFIED | `gpt-6.3-astra` (low) / `archlinux` | `fit_context_to_window` repro (`tracer.py:842-854`): window=4, reserve=0 returned 5-byte `abc\nq` on main vs 1-byte `q` on PR; multibyte UTF-8 boundary cases also pass. |
| #53 | P2 | #65 (`a84d584c`) | CONFIRMED_REAL | FIX_VERIFIED | `gpt-6.3-astra` (low) / `archlinux` | Control lambda repro with `fact_id="A"` (`tracer.py:941,950-952`): main produced `recall A:\n`, PR produces `Arecall A:\n` matching train/eval tail. |
| #54 | P2 | #66 (`e24d5f0e`) | CONFIRMED_REAL | FIX_INCOMPLETE | `gpt-6.3-astra` (low) / `archlinux` | Custom remote normal mode is now rejected, **but** custom local checkpoint hashes itself immediately before load (self-attesting digest) and tiny mode retains the unconditional verification bypass (`tools/run_phase4b_moe.py:819-840,859-881`). `S2-08` dispatched. |
| #55 | P2 | #66 (`e24d5f0e`) | CONFIRMED_REAL | FIX_VERIFIED | `gpt-6.3-astra` (low) / `archlinux` | Extracted counting helper repro (`tools/run_phase4b_moe.py:1294-1312,1372-1379,1403-1412`): completed `[0, 2]` yields `{A: 6, B: 2}` vs `[0, 1, 2]` `{A: 6, B: 6}`, excluding skipped step 1. |
| #56 | P2 | #61 (`6b88d192`) | CONFIRMED_REAL | FIX_VERIFIED | `gpt-6-luna` (medium) / `Mac M4` | macOS `/bin/bash` GNU bash `3.2.57 (arm64-apple-darwin26)`: baseline `90d1e1b` crashed with `line 40: ${f,,}: bad substitution` (exit 1); PR `6b88d19` exits 0 on clean repo and emits `WARN tracked.txt (tracked file missing from working tree)` (exit 0) in temp git repo. |
| #58 | P0 | #61 (`6b88d192`) | CONFIRMED_REAL | FIX_VERIFIED | `gpt-6.3-astra` (medium) / `archlinux` + `gpt-6-luna` (medium) / `Mac M4` | All 16 injected exception paths skipped restore on `90d1e1b9` and restored on `6b88d192`. Mac M4 torch/AdamW repro: baseline `bit_equal False` (14 changed keys) vs PR `bit_equal True` (0 changed keys); `tests/test_s2_p0_p1_p2_guards.py` -> `21 passed`. |
| #59 | P1 | #66 (`e24d5f0e`) | CONFIRMED_REAL | FIX_INCOMPLETE | `gpt-6.3-astra` (medium) / `archlinux` | Validator repro (`tools/run_phase4b_moe.py:1424-1435,1745-1749`): wrong arm/seed rejected, **but** missing tag is accepted and production caller at line 1748 omits expected core hash so wrong-core packages pass. `S2-08` dispatched. |
| #60 | P2 | #61 (`6b88d192`) | CONFIRMED_REAL | FIX_VERIFIED | `gpt-6.3-astra` (low) / `archlinux` + `gpt-6-luna` (medium) / `Mac M4` | Extracted loop repro recorded `[0.0]` on `90d1e1b9` vs `[0.0, 1.0]` on `6b88d192`. Mac M4 module repro: `routed_keep after exception 1.0` with exception propagated; `tests/test_s2_p0_p1_p2_guards.py` -> `21 passed`. |

## Detailed Findings: Non-Standard Verdicts (`ALREADY_FIXED`, `PARTIAL`, `FIX_INCOMPLETE`, & Notable Caveats)

### `#29` (P3) — `ALREADY_FIXED` / `NO_PR`
- `StageStream.counts_for_steps` (`src/tmt3/cl/data.py:669-676`) and `OrderFreeJointStream.counts_for_steps` (`src/tmt3/cl/data.py:859-866`) already validate `start < 0 or start > self.steps/total_steps or stop < start or stop > self.steps/total_steps` and raise `IndexError`.
- `UpcycleStream.batch_for_step` (`tools/run_phase35_upcycle.py:224-228`) already raises `IndexError` when `not (0 <= step_idx < self.steps)`.
- PR `#61` does not modify `src/tmt3/cl/data.py`.
- **Recommendation:** Close `#29` as already fixed on `90d1e1b9` (no PR needed).

### `#36` (P3, PR `#64`) — `PARTIAL` / `FIX_VERIFIED`
- `src/tmt3/core/frontend.py:114` and `src/tmt3/core/delta_block.py:548` needed `_forward_hooks` guards and PR `#64` (`adc680c0`) adds `getattr(..., "_forward_hooks", None)` to both.
- `src/tmt3/train/pretrain.py:632-645` (`RMSNorm`) has no child submodules; Mac M4 torch check with `FusedRMSNorm.apply` mocked confirmed its own registered forward hook fired once through `nn.Module.__call__` (output shape `[2, 8]`).
- `pytest -q tests/test_fix_36_triton_hook_guards.py` -> `11 passed`.
- **Caveat:** Real CUDA/MX150 GPU smoke remains in `RIMA-03` (`rima` offline).

### `#37` (P2, PR `#62`) — `CONFIRMED_REAL` / `FIX_INCOMPLETE`
- Baseline `src/tmt3/moe/experts.py:1276-1288,1310-1316,1339` caches by raw `(id(model), layer)` and checks only `rows[:1]`.
- PR `#62` (`8680386e`, `experts.py:1284-1310,1332-1346,1372`) adds weakref identity guards, fixing stale-ID collisions. On Mac M4, `tests/test_s2_moe_guards.py` passed (`5 passed`) and a direct 2-row tensor repro gave `max_diff 0.0` (shape `(2, 32)`).
- Remaining gap: parity validation still receives only `rows[:1]` on cache misses, and `tests/test_s2_moe_guards.py:27-53` exercises separate live models with one input row.
- **Minimal fix:** Add multi-row early-exit vs full-hook equality assertions (including distinct inputs and changed sequence lengths) and/or widen parity sampling beyond `rows[:1]`.

### `#40` (P2, PR `#62`) — `CONFIRMED_REAL` / `FIX_INCOMPLETE`
- Baseline `src/tmt3/moe/package.py:149-175,343,606-613` permits silent widening; `experts.py:1929-1942` requires exact dimensions during restoration.
- PR `#62` (`8680386e`, `package.py:160-207,375-377,640-653`) rejects oversized `slot_of` vectors (confirmed on Mac M4: len 3 with `n_experts=2` raises `PackageError`), **but** undersized vectors (e.g. `slots=2`, `assignment=[0, None]`, `slot_of=[0, -1]`, `expert_ids={0}`, `n_experts=4`) still pass `_sanitize_slot_state` and return `{'slots': 1, 'assignment': [0], 'slot_of': [0, -1]}` (failing later at `experts.py:1972-1975`).
- Additional risk: `package.py:630-640` flushes and replaces host expert state **before** validation, so malformed packages can partially mutate the stack before raising.
- **Minimal fix:** Validate exact target dimensions (`len(slot_of) == n_experts` and declared slots vs live slot count) **before** mutating host expert state, or explicitly reconstruct `slot_of` to exact `n_experts`.

### `#54` (P2, PR `#66`) — `CONFIRMED_REAL` / `FIX_INCOMPLETE` (`S2-08` dispatched)
- Baseline `tools/run_phase4b_moe.py:827-838,857-865` supplies `expected_sha256=None` for custom references (`src/tmt3/cl/train.py:173-179` only checks when non-null).
- PR `#66` (`e24d5f0e`, `tools/run_phase4b_moe.py:819-840,859-881`) rejects custom remote checkpoints in normal mode, **but**:
  1. For custom **local** checkpoints in normal mode, it computes `expected_sha256` from the current local file immediately before loading it (self-attesting digest — detects only mid-load TOCTOU, not prior corruption/substitution).
  2. In **tiny** mode, custom checkpoints retain the unconditional verification exemption.
- **Minimal fix:** Require an independently supplied expected SHA-256 (or previously persisted trusted digest) for custom checkpoints, and apply it to explicitly supplied tiny-mode checkpoints or document/justify that exemption separately.

### `#59` (P1, PR `#66`) — `CONFIRMED_REAL` / `FIX_INCOMPLETE` (`S2-08` dispatched)
- Baseline `tools/run_phase4b_moe.py:1684-1690` blindly applies the lexicographically latest `*.npz`.
- PR `#66` (`e24d5f0e`, `tools/run_phase4b_moe.py:1745-1749`) retains that selection and adds validation, with two gaps:
  1. Lines `1424-1425` accept an absent tag.
  2. Lines `1431-1435` only compare core hash when an expected core hash is supplied, and the production caller at line `1748` supplies none (`package.py:573-582` likewise requires both hashes).
- **Minimal fix:** Require the expected tag, supply and verify the live core identity at `tools/run_phase4b_moe.py:1748`, and add integration coverage for missing metadata and matching-tag/wrong-core packages.

### Minor Caveats on `FIX_VERIFIED` Issues
- **`#39` (PR `#62`):** Production fix raises in all 4 `(rslot, update)` combinations (verified on both `archlinux` and `Mac M4`), but `tests/test_s2_moe_guards.py:69-89` only tests the combo that already raised on baseline. Recommend parameterizing all 4 combos.
- **`#48` (PR `#65`):** Uses the existing boundary-anchor helper (`ce_ruler.py:607-617`), matching the issue's proposed fix; a 500-byte interior-only overlap with different leading/trailing bytes still passes (`S2-08` dispatched).
- **`#51` (PR `#61`):** Downstream min-bound check already rejected `-Inf` for `ruler.cl.pass_se_multiplier` on `90d1e1b9`; the shared `_as_number` defect was real and PR `#61` rejects all three non-finite values centrally.

## Cleanup Verification
- All temporary Mac M4 worktrees (`/tmp/tmt3_swarm_wt/v1-base`, `v1-pr61`, `v1-pr62`, `v1-pr64`, `v1-r2-pr62`) and temp git repos were removed via `git worktree remove --force` / `rm -rf`.
- All `V1` hub locks (`v1-b1-p0p1-astra`, `v1-b2a-p2-astra`, `v1-b2b-p2-astra`, `v1-b3-mac-luna`, `v1-b4-p3-29-luna`, `v1-b4-p3-36-luna`, `v1-r2-p1-astra`, `v1-r2-p2-astra`, `v1-r2-mac-luna`) were released cleanly.

## Round-2 Re-Verification (`V1-R2`)

Re-verified updated PR heads after `D1-S2` completed `S2-08` & `S2-09`:
- PR `#65` (`origin/wip/fix-48-50-53-bench` @ `79f0015da9c2fc390d50a2813ac09ffd92faa722`, prior R1 `a84d584c`)
- PR `#66` (`origin/wip/fix-59-54-55-slop` @ `6a0b5b2b5f538bed78956d0b99e641fef4829947`, prior R1 `e24d5f0e`)
- PR `#62` (`origin/wip/fix-37-38-39-40-moe-guards` @ `820d8dcd9698d3a45948149bfc6bc6f0da21e0fa`, prior R1 `8680386e`)

### Updated Tally After `V1-R2`
- **Issue Verdicts (18):** `16 CONFIRMED_REAL`, `1 PARTIAL` (`#36`), `1 ALREADY_FIXED` (`#29`), `0 FALSE_POSITIVE`
- **PR Fix Verdicts (18):** `15 FIX_VERIFIED` (incl. `#36` pending `RIMA-03` MX150 smoke, `#48` within documented 128-byte threshold, `#39` with minor test-param note), `2 FIX_INCOMPLETE` (`#37`, `#54`), `1 NO_PR` (`#29`)

### `V1-R2` Verdict Table

| Issue | PR (new SHA) | Prior R1 Verdict | R2 Verdict | Verifier Model/Host | Evidence (exact command/result) |
|---|---|---|---|---|---|
| `#37` | `#62` (`820d8dcd`) | `FIX_INCOMPLETE` | `FIX_INCOMPLETE` | `gpt-6.3-astra` (low) / `archlinux` + `gpt-6-luna` (medium) / `Mac M4` | Full-batch parity now implemented (`experts.py:1372`) & 2nd-row divergence tested (`tests/test_s2_moe_guards.py:70-94`, Mac M4 `RuntimeError` on shape `(2, 32)`, suite `10 passed`). Remaining gap: cache key (`experts.py:1299-1304`) still excludes sequence length, so changed seq-lens do not trigger revalidation. |
| `#39` | `#62` (`820d8dcd`) | `FIX_VERIFIED` (test gap) | `FIX_VERIFIED` (test gap) | `gpt-6.3-astra` (low) / `archlinux` + `gpt-6-luna` (medium) / `Mac M4` | Production fix raises `ValueError` in `4/4` `(rslot in {None,1}) x (update in {False,True})` combos on Mac M4. Minor test gap remains: `tests/test_s2_moe_guards.py:98-99,108-117` parameterizes `{None, 0} x {False, True}` instead of `{None, 1} x {False, True}`. |
| `#40` | `#62` (`820d8dcd`) | `FIX_INCOMPLETE` | `FIX_VERIFIED` | `gpt-6.3-astra` (low) / `archlinux` + `gpt-6-luna` (medium) / `Mac M4` | Both `[0,-1]` (`n_experts=4`) and `[0,-1,-1]` (`n_experts=2`) raise `PackageError` before flushing or mutating host state (`0` flush calls, `package.py:172-180,630-648`). Mac M4 `pytest -q tests/test_s2_moe_guards.py` -> `10 passed`. |
| `#48` | `#65` (`79f0015d`) | `FIX_VERIFIED` (interior gap) | `FIX_VERIFIED` (within 128B threshold) | `gpt-6.3-astra` (medium) / `archlinux` | Extracted `_overlap_guard` (`ce_ruler.py:94,607-686,706-717`): 500-byte interior-only overlap with distinct prefixes/suffixes now raises `OverlapError`; containment & 20000/20001 rejected; disjoint allowed. Note: 5/6 overlapping bytes pass due to documented 128-byte minimum partial-overlap threshold. |
| `#54` | `#66` (`6a0b5b2b`) | `FIX_INCOMPLETE` | `FIX_INCOMPLETE` | `gpt-6.3-astra` (medium) / `archlinux` | R1 self-attestation removed; ordinary custom paths & symlinks require explicit SHA or opt-in in both modes (`run_phase4b_moe.py:829-850,860-865,898-933`). Remaining edge-case bypass: in tiny mode, a local file literally named like a built-in alias (e.g. `phase3-window-final-step061035`) loads with `expected_sha256=None, verify_sha=False` because the resolver prefers local files while the model builder classifies by alias string. |
| `#59` | `#66` (`6a0b5b2b`) | `FIX_INCOMPLETE` | `FIX_VERIFIED` | `gpt-6.3-astra` (medium) / `archlinux` | Extracted `--eval-only` caller & validator (`run_phase4b_moe.py:1477-1504,1806-1821`): 9/9 invalid packages (missing/None/empty/whitespace/wrong tag; missing/empty/whitespace/mismatched core hash) rejected before `apply_adapter_package`; only matching package applied, with live hash forwarded in every case. |

### Minimal Follow-Up for Remaining 2 `FIX_INCOMPLETE` Items
- **`#37` (`PR #62`):** Include sequence length in `_check_early_exit_parity` cache key (`src/tmt3/moe/experts.py:1299-1304`) or document fixed-seq-len assumption. *(Resolved in `V1-R3` at `e803f4a2`.)*
- **`#54` (`PR #66`):** In `tools/run_phase4b_moe.py:898-933`, classify local files resolved from alias strings as local checkpoints requiring digest/opt-in (not as built-in remote aliases). *(Resolved in `V1-R3` at `d263f91d`.)*

## Round-3 Final Re-Verification (`V1-R3`)

Re-verified updated PR heads after `S2-10`:
- PR `#62` (`origin/wip/fix-37-38-39-40-moe-guards` @ `e803f4a26171f8aeb0de3f3cb05d68a6aaa98e4d`, prior R2 `820d8dcd`)
- PR `#66` (`origin/wip/fix-59-54-55-slop` @ `d263f91dc9de2e5a6a2d6d879b3d4f0c87ca5162`, prior R2 `6a0b5b2b`)

### Final Tally After `V1-R3` (All 18 Open Issues)
- **Issue Verdicts (18):** `16 CONFIRMED_REAL`, `1 PARTIAL` (`#36`), `1 ALREADY_FIXED` (`#29`), `0 FALSE_POSITIVE`
- **PR Fix Verdicts (18):** **`17 FIX_VERIFIED`** (incl. `#36` pending `RIMA-03` MX150 GPU smoke, `#48` within documented 128-byte threshold), **`0 FIX_INCOMPLETE`**, **`1 NO_PR`** (`#29`)

### `V1-R3` Verdict Table

| Issue | PR (SHA) | Prior R2 Verdict | R3 Verdict | Verifier Model/Host | Evidence (exact command/result) |
|---|---|---|---|---|---|
| `#37` | `#62` (`e803f4a2`) | `FIX_INCOMPLETE` | **`FIX_VERIFIED`** | `gpt-6.3-astra` (med) / `archlinux` + `gpt-6-luna` (med) / `Mac M4` | `experts.py:1299-1310` includes full input shape in cache key. Negative control substituting R2 `experts.py` failed `assert 1 == 2`; R3 passed. Minor non-blocking type annotation at `experts.py:717` still describes a 2-tuple key. Mac M4 suite (`test_s2_moe_guards.py` + `test_mixed_rank_dispatch.py`): exit `0`, **`26 passed`**. |
| `#39` | `#62` (`e803f4a2`) | `FIX_VERIFIED` (test gap) | **`FIX_VERIFIED`** | `gpt-6.3-astra` (med) / `archlinux` + `gpt-6-luna` (med) / `Mac M4` | `tests/test_s2_moe_guards.py:118-137` now parameterizes all 6 combinations `rslot in [None, 0, 1] x update in [False, True]` on empty active mask (`7 passed, 6 deselected` with `#37` seq_len test). Mac M4 suite: exit `0`, **`26 passed`**. |
| `#54` | `#66` (`d263f91d`) | `FIX_INCOMPLETE` | **`FIX_VERIFIED`** | `gpt-6.3-astra` (med) / `archlinux` + `gpt-6-luna` (med) / `Mac M4` | `run_phase4b_moe.py:860-864,897-929`: all 16 local-file variants (both aliases, whitespace-padded names, symlinks, normal & tiny modes) rejected without explicit SHA or opt-in; explicit SHA & opt-in work; genuine remote aliases keep existing pinned behavior (`:871-877,908-909`). Mac M4 suite (`test_s2_05_phase4b_integrity.py` + `test_phase4b_moe.py`): exit `0`, **`82 passed`**. |

### `V1-R3` Cleanup Verification
- Both temporary Mac M4 worktrees (`/tmp/tmt3_swarm_wt/v1-r3-pr62`, `/tmp/tmt3_swarm_wt/v1-r3-pr66`) were removed cleanly.
- All `V1-R3` hub locks (`v1-r3-astra`, `v1-r3-mac-luna`) were released cleanly.

## Round-4 Test-Only Delta Certification (`V1-R4`)

Certified test-only delta commits on top of `V1-R3` (`17/17 FIX_VERIFIED`) via `codex/gpt-6.3-astra` (low) on `archlinux` (`0.00 CU`, zero `Mac M4` slots, zero PR/issue mutations):
- **PR `#62` (`wip/fix-37-38-39-40-moe-guards`):** `e803f4a2..d8b8e8b0`
- **PR `#65` (`wip/fix-48-50-53-bench`):** `79f0015d..e69af8a1`
- **PR `#66` (`wip/fix-59-54-55-slop`):** `d263f91d..0f55efc9`

### `V1-R4` Certification Table — **`3/3 CERTIFIED`** (`17/17 FIX_VERIFIED` preserved)

| PR | Range | `src/` & `tools/` Diff | Test Rigor Verdict | Verifier | Evidence |
|---|---|---|---|---|---|
| `#62` | `e803f4a2..d8b8e8b0` | `0 bytes` | **`CERTIFIED`** | `gpt-6.3-astra` (low) / `archlinux` | 1 test file (`tests/test_phase4b_moe.py:1418,1421`), `+2/-2`. Both lookups match production 3-tuple key at `experts.py:1299`; preserves `1e-6` parity threshold, output shape, and cache stats for `#37`. |
| `#65` | `79f0015d..e69af8a1` | `0 bytes` | **`CERTIFIED`** | `gpt-6.3-astra` (low) / `archlinux` | 1 test file (`tests/test_t0_cache.py:27-30`), `+3/-2`. Disjoint deterministic head/tail synthetic docs preserve exact cold/warm equality, tensor comparisons, immutable cache publication, and fingerprint invalidation without weakening `#48`. |
| `#66` | `d263f91d..0f55efc9` | `0 bytes` | **`CERTIFIED`** | `gpt-6.3-astra` (low) / `archlinux` | 1 test file (`tests/test_s2_05_phase4b_integrity.py`), `+91/-0`. Strengthens CLI propagation, malformed SHA rejection, mismatch handling, uppercase normalization, and anti-self-attestation for `#54`. Extracted integrity suite executed from isolated Git archive: **`22/22 passed` in `0.34s`**. |

### Final Certified State (`V1-R4`)
- **All 18 open issues:** `16 CONFIRMED_REAL`, `1 PARTIAL` (`#36`), `1 ALREADY_FIXED` (`#29`), `0 FALSE_POSITIVE`
- **PR Fix Verdicts:** **`17/17 FIX_VERIFIED`** (incl. `#36` pending `RIMA-03` MX150 GPU smoke, `#48` within documented 128-byte threshold), **`0 FIX_INCOMPLETE`**, **`1 NO_PR`** (`#29`)
- **Final Certified PR SHAs:** `#61` `6b88d192` | `#62` `d8b8e8b0` | `#64` `adc680c0` | `#65` `e69af8a1` | `#66` `0f55efc9`
- **Cleanup:** Hub lock `v1-r4-astra` released cleanly; zero `V1` locks active.
