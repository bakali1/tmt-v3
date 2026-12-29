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
