# Wave-2 Independent Verification Report (`2026-12-29`)

**Domain:** `D1-V1` (`issue-verifier`, task `V1-W2`)  
**Source Audit:** `origin/wip/swarm-s2-bugs-slop:docs/bug_and_slop_audit_wave2_2026-12-29.md` (`c8ece85`)  
**Verified Baseline:** `origin/main` = `3ff68a86ffc682acd41fef19f2c1dc71016c7e23`  
**Mode:** Strictly read-only verification (`0.00 CU`; zero GitHub Issues filed, zero Draft PRs opened, zero repo/branch mutations).

## Tally (17 Verified Candidates: 4 P1 + 13 P2)

- **`CONFIRMED_REAL`:** `13` (`W2-02, W2-03, W2-04` [P1]; `W2-05, W2-07, W2-08, W2-09, W2-10, W2-11, W2-12, W2-13, W2-17, W2-18` [P2])
- **`PARTIAL`:** `3` (`W2-01` [P1 — join/background exception genuine], `W2-16` [P2 — CPU eager passes, CUDA autocast untested], `W2-19` [P3 — conditional on ONNX])
- **`INTENTIONAL`:** `1` (`W2-06` [P3 — locked decision rule at `check_phase35_separability.py:8-12`])
- **`FALSE_POSITIVE`:** `0`

## Verification Table

| ID | File:Line | Verdict | Rec. Priority | Verifier Model/Host | Repro Command & Actual Output | Minimal Fix |
|---|---|---|---|---|---|---|
| `W2-01` | `src/tmt3/train/sync_hook.py:83-89`, `src/tmt3/consolidate/sync.py:293-294` | `PARTIAL` | **P1** | `gpt-6.3-astra` (med) / `archlinux` | `h.drain_at_exit(0)` with blocked upload -> `slow True UPLOADING True 0`; background exception -> `exit True`, subsequent `check RuntimeError('thread')`. Nuance: local-only mode is supported, `latest_error` is best-effort, and documented failure contract covers exhausted retries. | Reject unsuccessful joins, propagate drainer errors, and require completed uploads on strict remote exit. |
| `W2-02` | `src/tmt3/consolidate/sync.py:351-357,526,640-649` | `CONFIRMED_REAL` | **P1** | `gpt-6.3-astra` (med) / `archlinux` | Genuine remote hash mismatch fsyncs `CORRUPT` before 2nd upload; interrupting there then `SyncQueue("crash").drain(Mirror())` -> `CORRUPT True 0 0 0`. | Recover persisted `CORRUPT` into retryable state while preserving the one-reupload limit. |
| `W2-03` | `src/tmt3/data/corpus.py:181-185` | `CONFIRMED_REAL` | **P1** | `gpt-6.3-astra` (med) / `archlinux` | `corpus.build_sample(out)` with previous manifest key `../victim.txt` -> `victim exists False` (public API deletes outside `out`). | Validate all manifest paths before deletion, rejecting absolute paths, traversal, and symlink escapes. |
| `W2-04` | `tools/smoke_phase3_resume_hub.py:394-405` | `CONFIRMED_REAL` | **P1** | `gpt-6.3-astra` (med) / `archlinux` | `smoke.main(["--out-dir", mode, "--split", "0"])` -> `skip 2 False`, `invalid 1 False`, `interrupt 1 False` (catches `BaseException`); with `--keep-local` -> `keep 1 True`. | Create an invocation-owned scratch directory and remove only that directory. |
| `W2-05` | `tools/calibrate_phase4b_router.py:888-896` | `CONFIRMED_REAL` | **P2** | `gpt-6.3-astra` (med) / `archlinux` | `missing=['a','b']; max_new_keys=1` -> prints `writing partial summary`, returns `0` without writing `--out`. | Write a `PARTIAL` summary containing missing-key counts before returning. |
| `W2-06` | `tools/check_phase35_separability.py:247-255` | `INTENTIONAL` | P3 (no issue) | `gpt-6.3-astra` (med) / `archlinux` | `layers=[6]; accuracy=.8; threshold=.9` -> `8`, `fallback to L8`. Follows locked decision rule documented at lines `8-12`. | No code change needed; optionally clarify `--layers` docs. |
| `W2-07` | `tools/run_phase3.py:467-476` | `CONFIRMED_REAL` | **P2** | `gpt-6.3-astra` (med) / `archlinux` | Both fields `float('nan')`, 2h elapsed, 1h cap -> `validated nan False False` (NaN elapsed defeats wall-clock stop; NaN `max_wall_hours` already rejected). | Require `math.isfinite()` alongside budget-field range checks. |
| `W2-08` | `tools/run_phase3.py:2196-2199` | `CONFIRMED_REAL` | **P2** | `gpt-6.3-astra` (med) / `archlinux` | `parse_colab_usage('balance: N/A\nusage rate: 1.32 CU/hr')` -> `{'balance_cu': 1.32, 'usage_rate_cu_per_hour': 1.32}`. | Parse each line independently and restrict separators to expected characters. |
| `W2-09` | `src/tmt3/core/window_attn.py:773-789,850-911` | `CONFIRMED_REAL` | **P2** | `gpt-6-luna` (med) / `Mac M4` | `WindowAttention.forward(torch.randn(1,1,8), ring)` -> `forward accepted ring: (1, 1, 8); input pos: 1; returned ring: False; returned cache length: 3`. `decode.step` routes ring caches to this path. | Reject `ring=True` in `forward`; direct ring callers to `serving_step` / `forward_ring_`. |
| `W2-10` | `src/tmt3/train/tracer.py:475-496` | `CONFIRMED_REAL` | **P2** | `gpt-6.3-astra` (med) / `archlinux` | `list(map(count_core_tokens, split_slots('界'*256)))` -> `[192]` with cap 64; `'!'*256` -> `[256]`. | Hard-split at the largest prefix satisfying `count_core_tokens(prefix) <= cap`. |
| `W2-11` | `src/tmt3/core/pretrained.py:402-420` (vs `:179`) | `CONFIRMED_REAL` | **P2** | `gpt-6-luna` (med) / `Mac M4` | `PretrainedConfig.from_dict(..., head_dim=3)` -> `input head_dim: 3; parsed head_dim: 4` (property recomputes `hidden_size // num_attention_heads`). | Store an optional explicit `head_dim` field and use it when supplied. |
| `W2-12` | `src/tmt3/train/pretrain.py:1136-1155,1181-1182` | `CONFIRMED_REAL` | **P2** | `gpt-6-luna` (med) / `Mac M4` | `_restore_resume_checkpoint` with 1-elem `weight.exp_avg`, bogus `weight.not_a_real_adam_key`, and `data_order=[-1,99]` succeeded; negative lookup on 3 rows yielded `2`. | Validate optimizer state keys/tensor shapes and `data_order` indices against dataset bounds. |
| `W2-13` | `src/tmt3/data/contamination.py:101-105` | `CONFIRMED_REAL` | **P2** | `gpt-6.3-astra` (med) / `archlinux` | Files `b'a'*16`, `b'b'*16`, concatenated 32-byte probe -> joined membership `True`, individual `[False, False]`. | Exclude windows crossing file boundaries in both corpus and probe scans. |
| `W2-16` | `src/tmt3/core/window_attn.py:229-239` | `PARTIAL` | **P2** | `gpt-6-luna` (med) / `Mac M4` | CPU autocast forward `torch.bfloat16`, backward grads `torch.float32 torch.float32` (no eager CPU failure). Matching `_triton_tmt0.FusedLinearNN` explicitly wraps backward GEMMs in `_autocast_off`; this path omits it. | Add `_autocast_off` around backward GEMMs for parity; verify compiled CUDA autocast behavior. |
| `W2-17` | `tools/calibrate_phase35_l6_router.py:287-321` | `CONFIRMED_REAL` | **P2** | `gpt-6.3-astra` (med) / `archlinux` | All 3 topic modes with `k_pre=3` -> `IndexError: list assignment index out of range`; with `5` -> counts `[1,1,1,1,0]`, last valid `True`. | Require `k_pre == 4` for seeded topic modes and preserve unseeded path. |
| `W2-18` | `tools/calibrate_phase35_l6_router.py:1036-1045` | `CONFIRMED_REAL` | **P2** | `gpt-6.3-astra` (med) / `archlinux` | Changing checkpoint, both data dirs, `seq_len`, `batch_size`, `grad_accum`, `val_frac` -> identical `cache/base_L6_n256_p0_s600_val64_seed0.npz`. Nuance: `load_base_weights` records SHA & file identities, but cache hits never validate them. | Fingerprint checkpoint, input contents, and extraction settings; validate fingerprint on cache hits. |
| `W2-19` | `tools/check_embedder.py:659-672` | `PARTIAL` | P3 (no issue) | `gpt-6.3-astra` (med) / `archlinux` | `build_report(False)` with offline model and missing ONNX -> `MEASURED PENDING` (overall, CPU). CPU latency is explicitly conditional on ONNX availability. | Optional: report `PARTIAL` when CPU latency is pending or scope overall status to offline checks. |

## Recommended Issue & Draft PR Grouping (Staying Inside Caps)

Global remaining budget at verification time: **`8/20` issues** (`12/20` reserved), **`3/10` Draft PRs** (`7/10` reserved).

### Recommended GitHub Issues (`6` issues -> `18/20`, leaving 2 spare)
1. **P1 (`W2-01`):** `sync_hook.drain_at_exit` ignores failed joins and background drainer exceptions.
2. **P1 (`W2-02`):** `SyncQueue` strands persisted `CORRUPT` entries after crash between fsync and second upload.
3. **P1 (`W2-03`):** `corpus._write_sample` unlinks previous manifest entries without path-containment check.
4. **P1 (`W2-04`):** `smoke_phase3_resume_hub.py` deletes pre-existing `--out-dir` on skip/error/interrupt.
5. **P2 Umbrella A (`W2-09, W2-11, W2-12, W2-16`):** Core/train safety guards (`window_attn` ring=True & `_autocast_off`, `pretrained.head_dim`, `pretrain` resume bounds).
6. **P2 Umbrella B (`W2-05, W2-07, W2-08, W2-10, W2-13, W2-17, W2-18`):** Tools/eval/data correctness fixes.

*(Do NOT file issues for `W2-06` [`INTENTIONAL`] or `W2-19` [`PARTIAL`/P3].)*

### Recommended Draft PRs (`2` Draft PRs -> `9/10`, leaving 1 spare)
1. **`wip/fix-w2-p1-sync-corpus-smoke`:** Fixes `W2-01, W2-02, W2-03, W2-04` (all 4 P1s) + focused unit tests.
2. **`wip/fix-w2-p2-core-tools`:** Fixes `W2-05, W2-07, W2-08, W2-09, W2-10, W2-11, W2-12, W2-13, W2-16, W2-17, W2-18` (all 11 actionable P2s) + focused unit tests.

## Cleanup Verification
- Temporary Mac M4 worktree `/tmp/tmt3_swarm_wt/v1-w2-base` and all `/tmp` scratch dirs on `archlinux` were removed cleanly.
- All `V1-W2` hub locks (`v1-w2-p1-astra`, `v1-w2-p2-astra`, `v1-w2-mac-luna`) were released cleanly.

## Draft PR `#74` Verification (`V1-PR74` @ `66a0de61`)

**Scope:** PR `#74` (`origin/wip/fix-w2-p1-sync-corpus-smoke` @ `66a0de616438dccc0db8cff69c641c864982cda8`, `5 files changed, +231/-9`, zero `*.jsonl`, `git diff --check` clean) vs baseline `origin/main` (`3ff68a86`).  
**Verifiers:** `codex/gpt-6.3-astra` (medium, `archlinux`) completed adversarial verification + `54/54` targeted tests passed. `Mac M4` `codex/gpt-6-luna` failed immediately due to **Codex usage limit** (`try again at Jan 28th, 2027 1:12 PM`); lock released cleanly, and 8-PR stack + pairwise mergeability checks were run on `archlinux`.

### `V1-PR74` Verdict Table (`2 FIX_VERIFIED`, `2 FIX_INCOMPLETE`)

| Issue | ID | File | Verdict | Adversarial Repro Result (`3ff68a86` vs `66a0de61`) | Edge Cases / Notes |
|---|---|---|---|---|---|
| `#68` | `W2-01` | `src/tmt3/train/sync_hook.py` | **`FIX_VERIFIED`** | Baseline silently returned on failed join, background exception, and pending remote uploads. PR raises in all 3 cases. | Offline pending and clean exits succeed; non-strict pending remains allowed. |
| `#69` | `W2-02` | `src/tmt3/consolidate/sync.py` | **`FIX_INCOMPLETE`** | Baseline stranded `CORRUPT`. PR recovers `PENDING` with attempts preserved, **but** persistent mismatch performs **3 uploads instead of 2**. | A remote accepting only the 3rd upload incorrectly reaches `SYNCED` (replay resets the one-reupload allowance). |
| `#70` | `W2-03` | `src/tmt3/data/corpus.py` | **`FIX_VERIFIED`** | Baseline deleted external victims via traversal, absolute paths, and directory symlinks. PR rejects all tested escapes and preserves victims. | Leaf symlinks and escaped writes rejected; normal in-dir deletion still succeeds. |
| `#71` | `W2-04` | `tools/smoke_phase3_resume_hub.py` | **`FIX_INCOMPLETE`** | PR preserves pre-existing dirs on skip, invalid split, and `KeyboardInterrupt` (propagates `BaseException`). **However**, both revisions delete a directory independently created during the CUDA availability check. | `--keep-local` and invocation-created cleanup work; initial existence check does not establish directory ownership. |

### Pairwise & 8-PR Stack Mergeability (`archlinux` git check, cleaned up)
- **Pairwise `#74` vs `#61–#67`:** **`7/7 CLEAN`** (`#61, #62, #63, #64, #65, #66, #67` all merge cleanly with `66a0de61`).
- **Sequential 8-PR stack (`#64 -> #62 -> #63 -> #61 -> #65 -> #66 -> #67 -> #74` on `3ff68a86`):** `#64`, `#62`, `#63`, `#61`, `#65` merged `CLEAN`; **`#66` (`0f55efc9`) hit a pre-existing conflict in `tools/run_phase4b_moe.py`** (unrelated to `#74`).
- **Device Note:** `Mac M4` pytest + Bash 3.2 `check_secrets.sh` could not be executed via `gpt-6-luna` due to Codex usage limit (pending alternate non-Codex runner if needed).

### `V1-PR74` Cleanup Verification
- Temporary stack worktree `/tmp/tmt3_swarm_wt/v1-stack8-arch` and all `/tmp/v1_pr74_*` scratch dirs removed cleanly.
- Hub locks `v1-pr74-astra` and `v1-pr74-mac-luna` released cleanly; zero `V1` locks active.

## Draft PR `#74` Round-2 Re-Verification (`V1-PR74-R2` @ `bc949a63`)

**Scope:** PR `#74` (`origin/wip/fix-w2-p1-sync-corpus-smoke` @ `bc949a63852ae69486e178a73b4929074d5721bf`, delta vs `66a0de61`: `3 files, +95/-4`) verified by `codex/gpt-6.3-astra` (medium, `archlinux`; zero `Mac M4` Codex used).

### `V1-PR74-R2` Verdict Table (`3 FIX_VERIFIED`, `1 FIX_INCOMPLETE`)

| Issue | ID | Prior R1 | R2 Verdict | Evidence |
|---|---|---|---|---|
| `#68` | `W2-01` | `FIX_VERIFIED` | **`FIX_VERIFIED`** | Empty diff for `src/tmt3/train/sync_hook.py`; regression tests passed. |
| `#69` | `W2-02` | `FIX_INCOMPLETE` | **`FIX_INCOMPLETE`** | 4/5 crash points pass (`CORRUPT` #3->`FAILED 2`, #2->`SYNCED 2`; `UPLOADING` before retry #3->`FAILED 2`, #2->`SYNCED 2`). **Remaining gap:** `KeyboardInterrupt` after upload #2 mismatches and immediately before `_append(FAILED)` leaves `UPLOADING` with 2 attempts; reopen executes a **3rd upload** (`UPLOADING 2 -> SYNCED 3`), violating the strict 2-upload cap. |
| `#70` | `W2-03` | `FIX_VERIFIED` | **`FIX_VERIFIED`** | Empty diff for `src/tmt3/data/corpus.py`; corpus tests passed. |
| `#71` | `W2-04` | `FIX_INCOMPLETE` | **`FIX_VERIFIED`** | `12/12` independent probes passed across existing, concurrently-created, invocation-created, and `--keep-local` dirs with skip, invalid split, and `KeyboardInterrupt`. |

- **Targeted pytest** (extracted archive of `bc949a63`): **`56 passed in 0.31s`**.
- **Pairwise Mergeability (`bc949a63` vs `#61–#67`):** **`7/7 CLEAN`**.
- **Cleanup:** `v1-pr74-r2-astra` released; all `/tmp/v1_pr74_r2_*` and pairwise worktrees removed cleanly.
- **Recommendation:** Retain `#69` as blocking until the durable `UPLOADING` state distinguishes a retry awaiting execution from one that has already run. *(Resolved in `V1-PR74-R3` at `77105d66`.)*

## Draft PR `#74` Round-3 Final Certification (`V1-PR74-R3` @ `77105d66`)

**Scope:** PR `#74` (`origin/wip/fix-w2-p1-sync-corpus-smoke` @ `77105d666fe34e8355c1561d7d9918dd54050f2c`, delta vs `bc949a63`: `2 files, +89/-10`) verified by `codex/gpt-6.3-astra` (medium, `archlinux`; zero `Mac M4` Codex used).

### `V1-PR74-R3` Verdict Table — **`4/4 FIX_VERIFIED`**

| Issue | ID | Prior R2 | R3 Verdict | Evidence |
|---|---|---|---|---|
| `#68` | `W2-01` | `FIX_VERIFIED` | **`FIX_VERIFIED`** | Empty diff vs `bc949a63`; regression tests passed. |
| `#69` | `W2-02` | `FIX_INCOMPLETE` | **`FIX_VERIFIED`** | `5/5` required crash points `PASS`; edge case #6 is `FAIL-CLOSED` (zero 3rd upload ever). |
| `#70` | `W2-03` | `FIX_VERIFIED` | **`FIX_VERIFIED`** | Empty diff vs `bc949a63`; corpus tests passed. |
| `#71` | `W2-04` | `FIX_VERIFIED` | **`FIX_VERIFIED`** | Empty diff vs `bc949a63`; smoke tests passed. |

### `#69` Crash-Injection Matrix (`77105d66`)

| # | Interruption Point | Remote Accepts | Final State | Uploads | Result |
|---|---|---|---|---:|---|
| 1 | Persisted `CORRUPT` | #3 | `FAILED` | 2 | **PASS** |
| 2 | Persisted `CORRUPT` | #2 | `SYNCED` | 2 | **PASS** |
| 3 | Legacy `UPLOADING` before retry | #3 | `FAILED` | 2 | **PASS** |
| 4 | Legacy `UPLOADING` before retry | #2 | `SYNCED` | 2 | **PASS** |
| 5 | Second mismatch before `_append(FAILED)` | #3 | `FAILED` | 2 | **PASS** |
| 6 | Retry marker persisted before remote upload #2 | #2 | `FAILED` | 1 | **FAIL-CLOSED** |

- **Note on #6:** Recovery sacrifices the unused retry (`attempts=2` despite 1 actual upload); cases #5 and #6 retain `UPLOADING` on disk but replay as terminal `FAILED` across two consecutive reopens and drains (no 3rd upload permitted).
- **Targeted pytest** (extracted archive of `77105d66`): **`57 passed in 0.32s`**.
- **Pairwise Mergeability (`77105d66` vs `#61–#67`):** **`7/7 CLEAN`**.
- **Cleanup:** `v1-pr74-r3-astra` released; all `/tmp/v1_pr74_r3_*` and pairwise worktrees removed cleanly.

## V1-S3-08: Round-5 Fuzz `src/` Observations (`origin/main` @ `3ff68a86`)

**Verifier:** `codex/gpt-6.3-astra` (medium, `archlinux`). Strictly read-only (`0` issues/PRs filed, `0` edits to `src/` or `main`).  
**Tally (6 observations):** **`4 CONFIRMED_REAL`**, **`1 PARTIAL`**, **`1 INTENTIONAL`**, **`0 FALSE_POSITIVE`**.

| # | Observation | File:Line (`3ff68a86`) | Verdict | Rec. Priority | Repro Command & Actual Output | Minimal Fix |
|---|---|---|---|---|---|---|
| 1 | Custom `key_dim` conflicts with fixed record dimensions | `src/tmt3/store/slot_store.py:123-129,154,181`; `formats/lifelog.py:57,144-145,222` | **`PARTIAL`** | P3 | `SlotStore(key_dim=2).append(slot(1,2))` -> `SlotValidationError key_vector must have 384 dimensions, got 2`. Record format explicitly specifies 384; defect is the constructor contract. | Reject unsupported dimensions at construction using `KEY_DIM`. |
| 2 | Quarantined entries consume buffer capacity | `src/tmt3/store/slot_store.py:362-374,382-387` | **`CONFIRMED_REAL`** | P2 | `b=SurpriseBuffer(1,s); b.add(1,10); s.quarantine([1]); b.add(2,1); print(len(b),b.items())` -> `1 []` (permanent loss of eligible candidate). | Purge blocked entries before capacity eviction and length reporting. |
| 3 | Inconsistent `format_version` validation | `src/tmt3/formats/lifelog.py:175,214,278,309,333` | **`CONFIRMED_REAL`** | P2 | Both records, `validate()` then `from_dict(to_dict())` -> `True ok FormatVersionError` and `1.0 ok ok`. | Share strict integer version validation across constructors and readers, excluding `bool`. |
| 4 | Episode digest & numeric validation incomplete | `src/tmt3/moe/sleep.py:61-71,81-84,103` | **`CONFIRMED_REAL`** | P2 | `replace(e,payload_sha256='z'*64).validate()` -> `None`; `[0]*64` -> `None`; NaN loss and Inf surprise -> `None`. | Require 64-char hex string and finite, non-boolean numeric metrics. |
| 5 | Coercive sleep config permits regression bypass | `src/tmt3/moe/sleep.py:208-214,358,393-408` | **`CONFIRMED_REAL`** | **P1** | `SleepConfig(max_candidates=-.5,max_promotions=True,max_gate_bytes='1',regression_tol_bpb=float('nan'))` accepted; gate control -> `T3 nan 1 promoted T2` vs `T3 0 1 rolled_back None`. | Require finite thresholds and strictly typed nonnegative integer caps, excluding `bool`. |
| 6 | T3 evidence produces T2 promoted metadata | `src/tmt3/moe/sleep.py:7-9,310,366,402-403,427` | **`INTENTIONAL`** | P3 | `run('T3',0,0)` -> `T3 0 0 promoted T2`; `run('T2',0,0)` -> `T2 0 0 quarantined None`. Per `docs/adr/0010-trust-tiers.md:23-24`, T2 = verified and T3 = documented-provenance corpora (`min_trust_tier` filters evidence, promoted expert gets verified status). | Document evidence-vs-expert trust distinction and add a regression test. |

- **Cleanup:** `v1-s3-08-astra` released; temporary archive removed cleanly.

## Draft PR `#79` Adversarial Verification (`V1-PR79` @ `22ff8fef`, `Closes #73`) — **`NEEDS_FIX`**

**Scope:** PR `#79` (`origin/wip/fix-73-tools-eval-data` @ `22ff8fefe4626e6f157a5db3d58fb736652d48e3`, `6 files, +352/-39`) vs `origin/main` (`3ff68a86`).  
**Verifier:** `codex/gpt-6.3-astra` (medium, `archlinux`).  
**Merge-tree check (`git merge-tree --write-tree`):** **`CLEAN`** vs `origin/main` (`3ff68a86`), PR `#61` (`6b88d192`), and PR `#65` (`e69af8a1`).  
**Tally:** **`5 FIX_VERIFIED`**, **`2 FIX_INCOMPLETE`** (`W2-13`, `W2-17`).

| ID | File:Line (`22ff8fef`) | Verdict | Adversarial Repro Result |
|---|---|---|---|
| `W2-05` | `tools/calibrate_phase4b_router.py:894-916` | **`FIX_VERIFIED`** | Two mocked runs returned `0` and wrote valid `PARTIAL` JSON (`missing/cached`: `2/1 -> 1/2`). Non-blocking: `write_text()` overwrites in place (non-atomic). |
| `W2-07` | `tools/run_phase3.py:463-489` | **`FIX_VERIFIED`** | All 12 non-finite (`NaN`/`Inf`/`-Inf`) combinations rejected across config & CLI. Non-blocking: `bool` values pass direct config checks. |
| `W2-08` | `tools/run_phase3.py:2210-2221` | **`FIX_VERIFIED`** | Missing, empty, `N/A`, and `unavailable` balances remained `None` alongside valid usage rate; normal parsing passed. |
| `W2-10` | `src/tmt3/train/tracer.py:475-505` | **`FIX_VERIFIED`** | Emoji, CJK, supplementary Unicode, mixed text, and 256 punctuation chars respected caps `1, 2, 3, 16, 64`. |
| `W2-13` | `src/tmt3/data/contamination.py:103-117` | **`FIX_INCOMPLETE`** | **Blocking:** Both directory inputs receive identical 84-byte synthetic separators. Disjoint dirs (`[b"c"*16, b"c"*16]` vs `[b"p"*16, b"p"*16]`) produced **`39.62%` fabricated overlap** (`probe_ngrams=53, ngram_hits=21, flagged=True`). `_exact_metrics()` (`:523`) also merged adjacent probe lines through the separator, dropping a genuine 50-byte exact-line hit from `1` to `0`. |
| `W2-17` | `tools/calibrate_phase35_l6_router.py:229-255` | **`FIX_INCOMPLETE`** | **Blocking:** Seeded modes reject `k_pre=3` and `5` and produce 4 unit centroids for `4`, **but** the `k_pre=0` shortcut at `:229` precedes seeded-mode validation at `:251`, silently returning `mode="unseeded", centroids.shape=(0, d_model)` for `mode="topic_4", k_pre=0`. |
| `W2-18` | `tools/calibrate_phase35_l6_router.py:1011-1085,1124-1227` | **`FIX_VERIFIED`** | Checkpoint and all 10 data files invalidated fingerprints after same-size, restored-mtime content changes; dir, mtime, size, and all 4 config changes invalidated fingerprints. |

- **Minimal fixes:**
  - `W2-13`: Process file boundaries structurally (window per file, union distinct n-grams, evaluate probe lines separately per corpus file; eliminate synthetic separator bytes).
  - `W2-17`: Validate named 4-topic modes before the `k_pre == 0` shortcut while preserving explicit `mode="unseeded"`.
- **Exact pytest output:** requested pair **`70 passed in 19.01s`**; combined (incl. `test_run_phase3.py` & `test_tracer.py`) **`145 passed, 13 skipped in 20.29s`** (skips need PyTorch).
- **Cleanup:** `v1-pr79-astra` released; temporary archive removed cleanly.

## Draft PR `#79` Round-2 Final Certification (`V1-PR79-R2` @ `fc8851b7`, `Closes #73`) — **`CERTIFIED`**

**Scope:** PR `#79` (`origin/wip/fix-73-tools-eval-data` @ `fc8851b7ca1ace0ae199b5123103540224e2d604`, delta vs R1 `22ff8fef`: `5 files, +218/-74`).  
**Verifier:** `codex/gpt-6.3-astra` (medium, `archlinux`).  
**Merge-tree check (`git merge-tree --write-tree`):** **`CLEAN`** vs `origin/main` (`3ff68a86`), PR `#61` (`6b88d192`), and PR `#65` (`e69af8a1`).  
**Tally:** **`7/7 FIX_VERIFIED`** (`CERTIFIED`).

| ID | File:Line (`fc8851b7`) | Prior R1 | R2 Verdict | Evidence |
|---|---|---|---|---|
| `W2-13` | `src/tmt3/data/contamination.py:582-677` | Failed | **`FIX_VERIFIED`** | Disjoint overlap `0.0`, hits `0`, flagged `False`; exact 50B hit preserved; both boundary directions & positive controls passed. |
| `W2-17` | `tools/calibrate_phase35_l6_router.py:229-235` | Failed | **`FIX_VERIFIED`** | All 9 invalid seeded combos raised `ValueError`; all 3 valid seeded modes & unseeded `0` succeeded. |
| `W2-05` | `tools/calibrate_phase4b_router.py:914-932` | Failed | **`FIX_VERIFIED`** | Atomic sibling temp + `os.replace`; injected `fsync`/`replace` failures left zero temp files; hard-linked inode & contents preserved. |
| `W2-07` | `tools/run_phase3.py:463-478` | Failed | **`FIX_VERIFIED`** | All 20 `bool` and non-finite direct config cases rejected. |
| `W2-08` | `tools/run_phase3.py:2199-2209` | Passed | **`FIX_VERIFIED`** | Newline isolation, normal text, and JSON parsing preserved. |
| `W2-10` | `src/tmt3/train/tracer.py:469-505` | Passed | **`FIX_VERIFIED`** | All 9 token-cap regression combos passed. |
| `W2-18` | `tools/calibrate_phase35_l6_router.py:1011-1148` | Passed | **`FIX_VERIFIED`** | Fingerprint sensitivity to checkpoint & extraction params preserved. |

- **Pytest** (`tests/test_fix_73_tools_eval_data.py tests/test_contamination.py tests/test_run_phase3.py tests/test_tracer.py` on extracted archive with detached Git metadata): **`171 passed, 0 failures, exit 0`**.
- **Cleanup:** `v1-pr79-r2-astra` released; scratch dirs removed cleanly.

## Draft PR `#80` Adversarial Verification (`V1-PR80` @ `5f86da7d`, `Closes #72`) — **`NEEDS_FIX`**

**Scope:** PR `#80` (`origin/wip/fix-72-core-training-guards` @ `5f86da7d4f6388f99dfe06f68ee011eb5be265e0`, `4 files, +374/-20`) vs `origin/main` (`3ff68a86`).  
**Verifier:** `codex/gpt-6.3-astra` (medium, `archlinux` PyTorch `2.16.0+cpu`; `rima` MX150 CUDA previously passed `19 passed in 11.39s`).  
**Merge-tree check (`git merge-tree --write-tree`):** **`10/10 CLEAN`** vs `origin/main` (`3ff68a86`) and `#61–#67, #74, #79`.  
**Tally:** **`2 FIX_VERIFIED`**, **`2 FIX_INCOMPLETE`** (`W2-11`, `W2-12`).

| ID | File:Line (`5f86da7d`) | Verdict | Evidence |
|---|---|---|---|
| `W2-09` | `src/tmt3/core/window_attn.py:798-802` | **`FIX_VERIFIED`** | Direct and `decode.step` ring-cache rejection confirmed; non-ring cached decode matched full prefill within `3.17e-08`. |
| `W2-16` | `src/tmt3/core/window_attn.py:250-255` | **`FIX_VERIFIED`** | All 10 CPU grad comparisons matched FP32 ref across eager, BF16, and FP16 (incl. backward inside autocast). |
| `W2-11` | `src/tmt3/core/pretrained.py:402-419,454` | **`FIX_INCOMPLETE`** | Explicit positive ints & omission work; explicit `head_dim=None` (JSON `null`) silently falls back to `16` instead of rejecting. |
| `W2-12` | `src/tmt3/train/pretrain.py:1157-1194,1222-1246` | **`FIX_INCOMPLETE`** | Reproduced partial optimizer mutation, missing parameter state acceptance, and acceptance of non-sequence iterables. |

### Blocking Defects (`5f86da7d`)
1. `pretrain.py:1194,1222-1246`: Invalid `data_order` (`[-1]`, `[3]`, `[False]`, `["1"]`) raises *after* all 3 optimizer entries are mutated.
2. `pretrain.py:1191-1194`: String-valued `exp_avg_sq` raises `TypeError` *after* `step` & `exp_avg` are written.
3. `pretrain.py:1168`: Checkpoint missing bias optimizer state is accepted for a 2-parameter AdamW model.
4. `pretrain.py:1222`: `dict`, `set`, and iterators are accepted as `data_order` (require `Sequence`, excluding `str`/`bytes`).
5. `pretrained.py:454`: Check key presence (`"head_dim" in raw`) before omitted-field fallback so JSON `null` is rejected.
6. `tests/test_fix_72_core_training_guards.py:69`: CPU-only `_triton_tmt0` lacks `transpose_2d`, failing `test_w2_16_fused_linear_bias_backward_calls_autocast_off` — use `monkeypatch.setattr(..., raising=False)`.

*(Non-blocking: `pretrain.py:1157` accepts `step` shaped `(1, 1)` despite scalar docs.)*

- **Pytest** (`tests/test_fix_72_core_training_guards.py tests/test_window_attn.py tests/test_pretrained.py tests/test_pretrain.py`): **`3 failed, 108 passed, 4 skipped in 13.64s`** (only `test_w2_16_*` is PR-specific; the other 2 failures reproduce identically on `3ff68a86` baseline: missing `safetensors` and `test_grad_accum_one_*` fp32 tolerance).
- **Cleanup:** `v1-pr80-astra` released; scratch dirs removed cleanly.
