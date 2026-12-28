# `p5-o1` 4-Anomaly Forensics — 2026-12-28

- **Subject run:** `origin/wip/p5-o1-reserve-het @ 243cffe96f77c7e8610391301b9c8a18ed4db89e`
- **Experiment code:** `f2eb1d7cb52b4479d1afaa4e11aa841b4d3f1883` (arms `CL_rsv_s2`, `CL_rsv_rev_s0`, `CL_rsv_s0`)
- **Driver:** `tools/p5_o1_driver.py @ 504b3a1aa187e0812de69c1d73e5d1a238c690c1`
- **Baseline compared:** `adr0006-gap-to-joint @ e55c323d32825bc5a2af9d5e460f93ae1954e43a` (`max_eval_bytes=120000`)
- **Mode:** zero-CU, read-only on code and HF; **no secrets/tokens accessed or printed**
- **Line numbers** below refer to files at `243cffe9` unless noted otherwise.

## Evidence Boundary (why some items are `NEEDS_PRIVATE_HF_JSON`)

The 15 result artifacts for this run are claimed to live under `bakali1/p4b-verify-scratch/phase5_o1_reserve_het/`. The repo is a **model** repo (`repo_type="model"` in `tools/p5_o1_driver.py:38-39,259-263,431-439`), and it is private: unauthenticated `GET` on `/api/models/bakali1/p4b-verify-scratch/tree/main/phase5_o1_reserve_het`, `/api/datasets/...`, and `/resolve/main/...` all return `HTTP 401` with `{"error":"Invalid username or password."}`.

Therefore, this report resolves everything provable from:

1. the code diff `e55c323d..243cffe9` and exact source lines at `243cffe9`,
2. the tracked results tables in `docs/p5-o1-reserve-het_results.md:43-65`, `docs/adr0006-gap-to-joint_results.md:24-51`, `docs/p5-prereq-0cu_results.md:20-36`, and `tests/test_p5_o1_reserve_het.py`, and
3. arithmetic that is over-determined by those tracked values.

Exact per-slice/per-task JSON values that can only be read from the private run JSONs are explicitly marked `NEEDS_PRIVATE_HF_JSON` with the exact key paths to inspect.

---

## Verdict Summary

| # | Anomaly | Verdict | Root cause in one line |
|---|---|---|---|
| (a) | `T1` drops `-0.052..-0.054 bpb` across all 3 arms | **`HIGH_LIKELIHOOD`** (training cause); exact split **`NEEDS_PRIVATE_HF_JSON`** | `--reserve-replay-slot --exclude-replay-slots-from-freeze` isolates pure task slots instead of letting `fw_replay`/`synth` claim slot 0/1 and contaminate task training; `max_eval_bytes 120000→128000` is a confirmed slice-offset confound (`T0` `+0.0141`), not an easing of the comparison. |
| (b) | `BWT_unp = +0.0657 (s2) / +0.0671 (s0)` | **`CONFIRMED_ROOT_CAUSE`** (mechanism); raw per-slice values **`NEEDS_PRIVATE_HF_JSON`** | `BWT_unp` averages 3 tasks × 3 slices; `1/3` final `T1_eval` slices route unpinned to slot 3 (T3) instead of slot 0, while pinned/majority `T1` (`BWT_maj=0.0000`) scores all 3 slices on slot 0. It is a routing-instability diagnostic, not a metric bug. |
| (c1) | `ce_v1_legacy` overlaps or duplicates v2 | **`CONFIRMED_ROOT_CAUSE`** | At `max_eval_bytes=128000`, `legacy_overlap` and `disjoint` both use `stride=(128000-20000)//3=36000 >= 20001`, producing bit-identical disjoint windows. The second pass duplicates v2 and outputs no new information. |
| (c2) | `FW_RET == 1.3850` on all 3 arms | **`HIGH_LIKELIHOOD`**; exact equality **`NEEDS_PRIVATE_HF_JSON`** | `fw_retain_eval` is pinned to reserved slot 1, which is trained exclusively on `fw_replay`/`synth`; the same seed-0 forward/reverse arms see the same slot-1 stream by construction. Reported `se_bpb` differs (`0.0234` vs `0.0238`), so the `1.3850` match is 4-dp rounding, not a shared cached result; bit-equality is unproven without JSON. |
| (d) | Extra `~650–830 s`/arm (`2913.6–3021.8 s` vs `2111.8–2285.0 s`) | **`HIGH_LIKELIHOOD`**; exact split **`NEEDS_PRIVATE_HF_JSON`** | `_record_ce_v1_legacy` adds a full second CE pass over 7 sets at all 4 eval points (`T0` + 3 stages). It is the only new full eval pass added relative to `e55c323d`; training time cannot be exact without JSON `training.elapsed_s`. |

---

## (a) `T1` Drop: `-0.052` to `-0.054 bpb` Across All 3 Arms

### Observed numbers

Tracked table `docs/p5-o1-reserve-het_results.md:45-50`:

| Arm | Ref `T1` (120k) | New `T1` (128k) | Δ (new − ref) |
|---|---:|---:|---:|
| seed 2, `T1,T2,T3` | `CL_frozen_s2` `1.3057` | `CL_rsv_s2` `1.2534 ± 0.0660` | **`-0.0523`** |
| seed 0, `T1,T2,T3` | `CL_frozen_s0` `1.3143` | `CL_rsv_s0` `1.2599 ± 0.0681` | **`-0.0544`** |
| seed 0, `T3,T2,T1` | `CL_frozen_rev_s0` `1.3164` | `CL_rsv_rev_s0` `1.2624 ± 0.0667` | **`-0.0540`** |

The forward/reverse seed-0 arms agree on `T1` to `0.0025 bpb` (`1.2599` vs `1.2624`), and all three arms converge to `1.2534–1.2624`. `T0` also confirms the eval-surface change: at `128k`, `T0 T1_eval = 1.9935` vs `1.9794` at `120k` (`+0.0141`, `docs/p5-o1-reserve-het_results.md:65`). `ACQUIRE.T1` reached `-0.7311..-0.7401`, i.e. the training improvement is genuine even though the new `128k` slices are harder at `T0`.

### Confound 1 (confirmed): eval slice offsets changed `120000 → 128000`

- Driver passes `--max-eval-bytes 128000` (`tools/p5_o1_driver.py:395`); the CLI default remains `120000` (`tools/run_phase35_upcycle.py:4042`).
- The CE ruler computes `stride = (len(raw) - n_bytes) // n_slices` for both disjoint and legacy modes (`src/tmt3/eval/ce_ruler.py:410,423`), with `n_slices=3`, `n_bytes=20000`, `win=20001` (`src/tmt3/eval/ce_ruler.py:389-431`; defaults `src/tmt3/cl/eval.py:49-51`).
  - `120000` → stride `33333` → slice starts `0, 33333, 66666`.
  - `128000` → stride `36000` → slice starts `0, 36000, 72000`.
- Thus the same token positions are not being scored across `adr0006` vs `p5-o1`; `T0 T1` shifts by `+0.0141 bpb` at the unchanged anchor. This contributes an offset to every cross-run delta and must be removed before exact decomposition. It works *against* the observed improvement, so it cannot explain away the drop.

### Confound 2 / primary training cause: replay-slot reservation isolates task slots

New training behavior (`f2eb1d7` / `243cffe9`):

- `src/tmt3/moe/router.py:451-479`: in `proto_assign(..., update=True)`, `replay_sources=("fw_replay","synth")` are forced to `rslot` (default slot `1` for `B2_PROTO`, set in `tools/run_phase35_upcycle.py:2933-2951`); all other docs route over `task_mask` with `task_mask[rslot]=False` (`router.py:457-460,481-485`).
- The reserved slot is never centroid-locked (`router.py:362-367`) and never locked at stage end (`router.py:612-621`); stage-freeze selection excludes it and also excludes replay-dominated slots (`tools/run_phase35_upcycle.py:3537-3552`, `src/tmt3/moe/router.py` `end_stage`).
- Driver enables both flags on all executed arms (`tools/p5_o1_driver.py:392`: `--reserve-replay-slot --exclude-replay-slots-from-freeze`).

Old baseline trace (`docs/p5-prereq-0cu_results.md:24-27`) shows why old `T1` training was not clean:

- `CL_frozen_s0` `proto.claims`: `fw@0 / fw@16 / T2@767 / T3@1208` — `fw_replay` claimed slots `0` and `1` before task stages finished; `T2` routed `[17, 959, 2126, 0]` (959 docs to slot 1).
- `CL_frozen_s2`: `fw_replay` claimed slot `1` at step 4, `T2` routed `[33, 2326, 797, 0]`, and stage-end froze slot `1` as `T2`'s slot (`frozen=[0,1,3]`), causing `1,115 fw_replay` / `451 synth` / `234 task` skips.
- `CL_frozen_rev_s0`: `T2` made no claim and routed `[387, 2715, 0, 0]` into replay slot `1`; `SYNTH` jumped `5.7541→6.2168` (`+0.4628 bpb`), and `1,177 fw_replay` / `499 synth` skips occurred.

New trace (`docs/p5-o1-reserve-het_results.md:59-61`):

- Task stage routings:
  - `CL_rsv_s2`: `T1 [3100,0,0,0]`, `T2 [15,0,3141,0]`, `T3 [20,0,167,2881]`
  - `CL_rsv_s0`: `T1 [3127,0,0,0]`, `T2 [16,0,3086,0]`, `T3 [23,0,184,2915]`
  - `CL_rsv_rev_s0`: `T3 [3127,0,0,0]`, `T2 [25,0,3077,0]`, `T1 [6,0,20,3096]`
- `fw_replay` and `synth` are exclusively slot `1` in every stage; `frozen=[0,2,3]` on all arms; `0` `fw_replay`/`synth` skips. `fw` and `synth` no longer claim slot `0` before `T1` or drift task slots, so the `T1` expert sees a much purer `T1` stream and no skipped task batches.

### Non-causes checked and ruled out

- **`--task-order` bug?** No. `_parse_task_order` validates an exact permutation (`tools/run_phase35_upcycle.py:83-92`); `StageStream` indexes `task_order` for the stage's task/prior sources (`src/tmt3/cl/data.py:561-587`); `compute_derived_metrics` computes `final_stage=f"after_{order[-1]}"` and `RETAIN_i=bpb(after_final)-bpb(after_task_i)` (`src/tmt3/cl/eval.py:686-780`). Tested by `tests/test_p5_o1_reserve_het.py:75-139` (`test_task_order_parsing_and_stage_stream_permutation`, `test_compute_derived_metrics_reverse_order`). Forward and reverse seed-0 arms produce nearly identical `T1` values, which would not happen if order handling corrupted eval/training.
- **LR/optimizer change?** No; same constant AdamW `lr=3e-4`, `weight_decay=0.01`, no decay (`docs/adr0006-gap-to-joint_results.md:30`).
- **Eval overlap/leak?** `assert_split_disjoint` still checks scored slices against training bytes (`src/tmt3/cl/data.py:470-483` and related); no overlap failure reported. Not the cause.

### Verdict and required confirmation

**`HIGH_LIKELIHOOD`**: reserve-slot isolation is the causal training mechanism; the `max_eval_bytes` shift is a confirmed confound. Exact numeric split needs **`NEEDS_PRIVATE_HF_JSON`**:

- Per-arm JSON keys: `eval.T0.T1_eval.bpb`, `eval.after_T1.T1_eval.bpb`, `eval.after_T3.T1_eval.bpb` (or `after_T1` for the reverse arm), `derived.ACQUIRE.T1`, `derived.RETAIN.T1`, `training.stages.<stage>.router.source_routing.task`, `training.stages.<stage>.router.proto.claims`, `prereg.max_eval_bytes`/`eval.*.T1_eval.bounds`.
- To decompose cleanly without a training run: re-score saved old adapters (`CL_frozen_s2`, `CL_frozen_s0`, `CL_frozen_rev_s0`) and new adapters on the **same** slice spec (`128k` vs `120k`, or fixed explicit offsets) and compare `T1` after each stage. That isolates the eval offset from training.

### Pre-CU fix/check

1. Standardize `max_eval_bytes` (and ideally explicit slice start offsets) in one config for all Phase 5 comparisons; record `bounds`/`slice_starts` in JSON.
2. Do not spend GPU CU re-running arms to "confirm" `T1`: one cheap fixed-slice rescore of saved adapters will settle the offset; the training gain is already supported by `ACQUIRE.T1 ≈ -0.73..-0.74` and 3/3 arms.

---

## (b) `BWT_unp = +0.0657 (s2) / +0.0671 (s0)`

### Exact definition and code path

- `_add_unpinned_derived` (`tools/run_phase35_upcycle.py:2115-2163`):
  - `per_task_BWT_unpinned[task] = _unpinned_bpb(eval_points, final_label, f"{task}_eval") - _unpinned_bpb(eval_points, f"after_{task}", f"{task}_eval")` (`:2124-2132`)
  - `BWT_unpinned = mean(vals)` over tasks (`:2133-2134`); `delta_pinning = BWT_unpinned - BWT_majority` (`:2135-2140`).
- Unpinned final eval (`_record_unpinned_eval_point`, `tools/run_phase35_upcycle.py:1922-1954`) calls `_evaluate_unpinned_per_query(...)` with `prefix_len=seq_len` (1024 at runtime, `:1951`).
- `_evaluate_unpinned_per_query` splits each set with `ce_ruler._split_slices(bounded, n_slices, slice_bytes)` (`:1750-1756`), routes each **slice independently** from its first 1024 bytes via `_unpinned_route_prefix` (`:1779-1785`; implementation uses `extract_keys` + `proto_assign(update=False)`, see `tools/run_phase4b_moe.py:1406-1417`), pins `_proto_idx` to that slot, and scores the slice (`:1786-1791`).
- `proto_assign(..., update=False)` is read-only nearest-filled-slot routing over `active_mask` (`src/tmt3/moe/router.py:518-524`).
- Pinned/majority `evaluate_stage_moe` routes the **whole** `T_i_eval` blob once (`_proto_eval_policy` on up to 8×1024-byte windows, `tools/run_phase4b_moe.py:1385-1417`) and then scores all 3 slices with that one slot (`:1496-1520`).

### Arithmetic from tracked values proves the mechanism

Tracked `docs/p5-o1-reserve-het_results.md:59-61,46,50`:

| Arm | Final pinned `T1` (`BWT_maj=0.0000`) | Final unpinned `T1` (`slot_counts`) | Unpinned `BWT_unp` |
|---|---:|---|---:|
| `CL_rsv_s2` | `1.2534` | `T1:{0:2,3:1}`, `pur=0.667`, `bpb_unp=1.4506` | `+0.0657` |
| `CL_rsv_s0` | `1.2599` | `T1:{0:2,3:1}`, `pur=0.667`, `bpb_unp=1.4612` | `+0.0671` |
| `CL_rsv_rev_s0` (final=`T1`) | `1.2624` | `T1:{0:1,3:2}`, `pur=0.667`, `bpb_unp=1.4593` | `0.0000` |

For the forward arms, `T2` and `T3` retain unchanged unpinned slots at final (`T2{2:3}`, `T3{3:3}`), so their `RETAIN_unp = 0`; the final task's own `RETAIN_unp` is `0` by definition (`after_final == after_task` for the final task). Thus the whole `BWT_unp` is `RETAIN_unp(T1)/3`:

- `CL_rsv_s2`: `(1.4506 - 1.2534) / 3 = 0.1972 / 3 = 0.065733 → 0.0657`.
- `CL_rsv_s0`: `(1.4612 - 1.2599) / 3 = 0.2013 / 3 = 0.067100 → 0.0671`.
- Reverse arm: `T1` is final (`after_final == after_T1`), and retained `T3/T2` route to `slot 0/2` both before and after (`T3:{0:3}`, `T2:{2:3}`), so `BWT_unp = 0.0000` even though `T1` is impure at final.

The `1.2534`/`1.2599` values in those subtractions are the pinned `T1` values, implying `after_T1.unpinned_per_query.T1_eval` routed all 3 slices to slot 0 (so unpinned `T1` at `after_T1` equals pinned `T1`); this is the expected state when slot 3 (T3) does not exist yet and `T1` is the only filled task slot. Exact per-slice confirmation is `NEEDS_PRIVATE_HF_JSON`.

### Where the cross-slot route comes from

At `after_T3`, one of the 3 `T1_eval` slices (`offsets 0, 36000, 72000` under 128k) has its first-1024-byte causal prefix closer in cosine similarity to slot 3's centroid (`T3`) than to slot 0's centroid, so read-only nearest-slot routing picks slot 3 (`slot_confusion`/`per_query` will show which slice; exact index/value `NEEDS_PRIVATE_HF_JSON`). Scoring that slice with T3's adapter raises the 3-slice mean from ~`1.26` to `1.45–1.46`; under equal weighting this is a roughly `+0.59–0.60 bpb` penalty on the single misrouted slice (inferred from the mean shift; exact per-slice `bpb` in JSON). `BWT_maj` is `0.0000` because pinned majority routing scores all 3 slices on slot 0.

This is **not** a data leak or a bug in `BWT`; it is a real unpinned routing instability caused by evaluating 20 kB slices from only a 1,024 B prefix with a hard nearest-centroid decision and no probation/threshold fallback for eval. `probes_eval`/`probes_eval_shift` show the same instability (`3:6`/`3:3`, i.e. 9/9 prose slices route to T3 slot 3, `docs/p5-o1-reserve-het_results.md:59-61`), which is why `fw_slot` diagnostics remain `0.053–0.068 bpb` better (`:68-71`).

### Verdict

**`CONFIRMED_ROOT_CAUSE`** for the mechanism and formula. Exact slice IDs, offsets, and raw per-slice `bpb`/`n_new_bytes` remain **`NEEDS_PRIVATE_HF_JSON`**:
- `derived.unpinned_per_query.BWT_unpinned`, `.BWT_majority`, `.delta_pinning`, `.per_task_BWT_unpinned` (expect `T1` ≈ `+0.1972`/`+0.2013`, `T2=T3=0.0`, reverse all `0.0`)
- `eval.after_T1.unpinned_per_query.T1_eval.per_query` and `.slot_counts`
- `eval.after_T3.unpinned_per_query.T1_eval.per_query[]` fields `domain`, `slot`, `expected_slot`, `n_bytes`, `nats_per_byte`, `bpb`
- `eval.after_T3.unpinned_per_query.T1_eval.slot_confusion`, `.purity`, `.routing_accuracy`

### Pre-CU fix/check

1. Treat `BWT_unp` as a **diagnostic**, not a training-quality gate; report `BWT_maj`, per-set purity, and the actual `slot_counts` beside it. Do not misread `+0.067` as T1 forgetting.
2. If a stable unpinned metric is needed for Phase 5, decide the policy explicitly before running: either (i) keep `prefix_len=1024` but add a margin/threshold abstain-or-majority rule for eval, or (ii) route each slice using more context (e.g. the full slice or deterministic first 8×1024 windows, matching `_proto_eval_policy`), or (iii) report both majority and per-slice unpinned with a pre-registered acceptance rule. Any change must be applied identically to baselines before comparing.
3. No new CU is needed to diagnose this; a zero-CU JSON check of `per_query` suffices.

---

## (c) `FW_RET == 1.3850` on All 3 Arms, and `ce_v1_legacy` vs v2

### (c1) `ce_v1_legacy`: confirmed duplicate, not overlap

`_record_ce_v1_legacy` (`tools/run_phase35_upcycle.py:2167-2240`) performs a full secondary `evaluate_ce_sets` pass over the same 6 text sets + synth? (it iterates `probes_eval`, `probes_eval_shift`, `T1_eval`, `T2_eval`, `T3_eval`, `fw_retain_eval`; `:2185-2193`), reusing the primary point's `routed_expert` (`:2200-2204`) and passing `slice_mode=ce_ruler.SLICE_MODE_LEGACY_OVERLAP` (`:2208-2215`). It is called at `T0` and after every stage (`:3233-3237`, `:3619-3623`), writing `eval.<stage>.ce_v1_legacy.<set>`.

The slicing code uses the **same stride formula** in both modes (`src/tmt3/eval/ce_ruler.py:402-428`):

- `win = n_bytes + 1 = 20001`.
- `disjoint` (`:402-415`): requires `stride >= win`, uses `stride = (len(raw)-n_bytes)//n_slices` (`:410`).
- `legacy_overlap` (`:416-428`): only relaxes the minimum-length guard and requires `stride >= 1`; it still computes `stride = (len(raw)-n_bytes)//n_slices` (`:423`) and emits identical windows (`:429-432`).

At `max_eval_bytes=128000`, `n_slices=3`, `n_bytes=20000`:

- `bounded_blob` keeps the first `128000` bytes (`src/tmt3/cl/eval.py:49-51,231-245`).
- `stride = (128000 - 20000) // 3 = 36000 >= 20001`.
- Both modes produce the same windows: starts `0, 36000, 72000`, spans `[i*36000, i*36000 + 20001)` — strictly disjoint (`20001 < 36000`).
- At the old `120000`: `stride = (120000 - 20000)//3 = 33333 >= 20001`, also disjoint. Legacy overlap only triggers for short blobs (`stride < 20001`, i.e. approximately `len(raw) < 80003`); `tests/test_ce_ruler.py:439-454` exercises that short-blob overlap behavior. The synthetic `max_eval_bytes` test `tests/test_p5_o1_reserve_het.py` only asserts the CLI default `>= 80003` (it does not disable legacy).

Because the adapter, `routed_expert` pin, and slice windows are identical, `ce_v1_legacy` is **bit-identical to primary v2** on all 6 text splits at 128k, exactly as `docs/p5-o1-reserve-het_results.md:64` records. It adds no coverage and no correctness value; it only doubles CE scoring work (see (d)).

**Verdict: `CONFIRMED_ROOT_CAUSE` (duplicate, not overlap).** Exact JSON check per arm/stage: `eval.<T0|after_T1|after_T2|after_T3>.ce_v1_legacy.<set>.ce_slice_mode == "legacy_overlap"`, `.status`, `.n_slices == 3`, `.n_bytes == 60000`, `.bpb`, `.se_bpb`, `.routed_expert` compared with the same set under `eval.<stage>.<set>.bpb`/`.se_bpb`; exact equality is `NEEDS_PRIVATE_HF_JSON` (tracked doc already states bit-identical).

**Pre-CU fix:** remove or gate the legacy pass. E.g. only run it if `(len(bounded)-20000)//3 < 20001` (actual overlap), or record `ce_v1_legacy` as a mode/config field without re-scoring. Add a unit test asserting `evaluate_ce_sets(..., slice_mode=legacy)` is skipped or produces zero duplicate windows when `stride >= win`, and fix the misnamed test assertion for `max_eval_bytes` so it asserts both `>= min_disjoint_bytes` and the no-duplicate-window condition.

### (c2) `FW_RET == 1.3850` across all 3 arms

Why all arms land on the same value:

- Primary eval routes `fw_retain_eval` through `_proto_eval_policy` and pins the returned `routed_expert` (`tools/run_phase4b_moe.py:1527-1542`).
- With `--reserve-replay-slot`, slot 1 is reserved for `("fw_replay","synth")` (`src/tmt3/moe/experts.py:91-92`; `tools/run_phase35_upcycle.py:2950-2951`), forced during update (`src/tmt3/moe/router.py:451-479`), and kept unfrozen (`router.py:362-367,612-621`). In all arms `fw_retain_eval` routes `3/3` to slot 1 (`docs/p5-o1-reserve-het_results.md:59-61`, final `slot_counts` `fw:{1:3}`), and `source_routing.fw_replay`/`synth` are all channeled to slot 1 in every stage (`:59-61`).
- For same-seed seed-0 arms (`CL_rsv_s0` forward vs `CL_rsv_rev_s0` reverse), `StageStream` draws source choices and byte offsets from RNGs keyed on `(seed, stage_index, source_idx)` (`src/tmt3/cl/data.py:613,630-632`), **not** on task name. The `fw_replay`/`synth` stream mixed across the 3 stages is therefore identical for a given seed regardless of task order, and slot 1's expert only trains on those docs. Hence forward and reverse seed-0 arms can yield exactly the same slot-1 weights and `FW_RET` (`docs/p5-o1-reserve-het_results.md:48,50`, both `1.3850 ± 0.0238`).
- `CL_rsv_s2` (different seed 2) also rounds to `1.3850` to 4 decimal places, but its `se_bpb` differs (`0.0234` vs `0.0238`), which is strong evidence the underlying slice-level values are **not** bit-identical across seeds; this is a rounding coincidence/different-stream convergence at 4 dp, not a shared cached output.
- Old `CL_frozen_s0` scored `1.3808 ± 0.0406` (`docs/adr0006-gap-to-joint_results.md:47`) with a similar small improvement vs its `T0` (`1.3869`); new `T0` is `1.3919` at 128k and `FW_RET` is `1.3850`, so the qualitative `-0.007` retention-slot improvement is consistent across both eval configurations. The new slot-1 purity/non-freezing is the intended behavior, not a bug.

**Verdict: `HIGH_LIKELIHOOD`** for reserved-slot-1 explanation; exact bit-equality and per-slice values are **`NEEDS_PRIVATE_HF_JSON`**:
- `eval.after_T3.fw_retain_eval.bpb`, `.se_bpb`, `.per_domain_bpb`, `.per_domain_se_bpb`, `.routed_expert`, `.n_slices`, `.n_bytes`, `.bounds`
- `eval.after_T1/after_T2/after_T3.fw_retain_eval.*` for trajectories
- `eval.after_T3.unpinned_per_query.fw_retain_eval.per_query[]` (`slot`, `expected_slot`, `bpb`, `nats_per_byte`)
- `training.stages.<T1|T2|T3>.router.source_routing.fw_replay` and `.synth`, `.router.proto.claims`, `training.stages.*.frozen_slots_after`, `eval.*.fw_retain_eval.routed_expert`
- `adapter.npz` slot-1 tensors (or their hashes) if bit-equality is to be proven.

**Pre-CU check:** before touching any code, pull the private JSON and confirm (1) `fw_retain_eval.routed_expert == 1` at all stages/arms; (2) exact `bpb`/`se_bpb` equality for seed-0 forward vs reverse (expected exact) and seed-2 vs seed-0 (expected not exact); (3) `source_routing.fw_replay/synth` only slot 1. If all hold, this is expected behavior; no fix required, but log per-slice values to avoid future 4-dp coincidence alarms.

---

## (d) Extra `~650–830 s`/Arm (`2913.6–3021.8 s` vs `2111.8–2285.0 s`)

### Observed times (`docs/p5-o1-reserve-het_results.md:45-50`, `docs/adr0006-gap-to-joint_results.md:31,47`)

| Arm | `elapsed_s` | Reference | Δ vs corresponding ref |
|---|---:|---|---:|
| `CL_rsv_s2` | `3021.8` | `CL_frozen_s2` `2111.8` | `+910.0 s` |
| `CL_rsv_rev_s0` | `2919.8` | no `CL_frozen_rev_s0` elapsed in table | n/a; `+634.8` vs `CL_frozen_s0` |
| `CL_rsv_s0` | `2913.6` | `CL_frozen_s0` `2285.0` | `+628.6 s` |
| old range | `2111.8–2285.0` | — | new range `2913.6–3021.8` ⇒ `+628.6..+910.0 s` |

`adr0006` training-only times: `CL_frozen_s0` `743.9 s` of `2285.0 s` total (eval+overhead `1541.1 s`); `CL_frozen_s1` `671.4 s` of `2115.2 s` (eval+overhead `1443.8 s`) (`docs/adr0006-gap-to-joint_results.md:31`). The new JSON records `training.elapsed_s` and per-stage `training.stages.<stage>.elapsed_s` (`tools/run_phase35_upcycle.py:3837-3853,3597-3598`) plus `elapsed_seconds` (`:3865`) but the tracked results doc does not publish those new splits, so they are **`NEEDS_PRIVATE_HF_JSON`**.

### What changed in code between `e55c323d` and `f2eb1d7`/`243cffe9`

- **New:** `_record_ce_v1_legacy` (`tools/run_phase35_upcycle.py:2167-2240`) and its two call sites: once for `T0` (`:3233-3237`) and once after every stage (`:3619-3623`). That is **4 additional full CE eval passes** per arm, each over `probes_eval`, `probes_eval_shift`, `T1_eval`, `T2_eval`, `T3_eval`, `fw_retain_eval` (`:2185-2193`), using the same `ArmLogprobs` adapter (`:3234`, `:3620`). Each pass rescoring 6 sets × 3×20,000-byte slices is the largest new compute block.
- **Not new:** `_record_unpinned_eval_point` and `_record_proto_eval_routing` already existed at `e55c323d` (compare `/tmp/upcycle_e55.py` line refs: `_record_proto_eval_routing:1156`, `_record_unpinned_eval_point:1781`, and calls at `e55` `T0` `2888-2891` and per-stage `3250-3253`); the new branch only adds `task_order` wiring and `ce_v1_legacy`.
- `max_eval_bytes 120000→128000` changes slice offsets but not the number of slices/bytes scored (`3 × 20,000` scored bytes per domain blob either way; `src/tmt3/cl/eval.py:49-51,231-252`), so its runtime effect is negligible.
- Reserved-slot branches add tiny host-side routing work; `zero_locked_grads` (`tools/run_phase35_upcycle.py:3474`) and extra `task_order` handling are negligible relative to eval.
- Driver `elapsed_s` measures the whole subprocess from `Popen` to `wait` (`tools/p5_o1_driver.py:409-420`), i.e. training + all eval + save/upload preparation.

The observed delta (`+628.6..+910.0 s`; `+600..+900 s` eval-dominated) is consistent with one duplicate full CE pass × 4 eval points on T4. Exact attribution is **`NEEDS_PRIVATE_HF_JSON`** via `training.elapsed_s`, `training.stages.<stage>.elapsed_s`, `elapsed_seconds`, and `eval.<stage>.proto_eval_timing_ms` / `eval.<stage>.proto_eval_timing_ms` (per-set `key_extract_ms`/`proto_assign_ms` only; no per-block wall-clock field exists today).

### Verdict and pre-CU fix

**`HIGH_LIKELIHOOD`** that `_record_ce_v1_legacy` (duplicate pass) is the dominant cause; exact split `NEEDS_PRIVATE_HF_JSON`.

1. **Before Phase 5:** delete/guard `ce_v1_legacy` as described in (c1). That alone should recover most of the `~630–900 s`/arm; at the tracked T4 rate (`1.32 CU/hr`, `docs/p5-o1-reserve-het_results.md:16`) that is roughly `0.23–0.33 CU`/arm saved.
2. Instrument wall-clock durations in the artifact JSON: add `eval_seconds` around each `evaluate_stage_moe` / `_record_unpinned_eval_point` / `ce_v1_legacy`, and keep `training.elapsed_s`. Then future anomalies can be decomposed from JSON alone without touching HF private data.
3. If legacy comparison is truly needed, re-score only a subsample or short blobs where `legacy_overlap` actually differs; at `max_eval_bytes >= 80003` the legacy and disjoint windows are identical, so there is nothing to compare.

---

## Action Order Before Any Further Phase 5 CU

1. **Zero-CU code cleanup (no GPU):**
   - Skip `ce_v1_legacy` when `stride >= 20001` (or remove the call); add regression test at `128000`/`120000` proving zero duplicate scoring. Fix `test_max_eval_bytes_disjoint_minimum` to assert the actual `>20000` stride guard too.
   - Optionally add per-block wall-clock fields to the artifact schema and an `active_eval_policy` schema field documenting `max_eval_bytes`, `prefix_len`, unpinned routing mode.
2. **Zero-CU JSON audit (private read on an authorized host, never print token contents):**
   - Pull `CL_rsv_s0.json`, `CL_rsv_rev_s0.json`, `CL_rsv_s2.json` from `bakali1/p4b-verify-scratch/phase5_o1_reserve_het/`.
   - Check the exact keys listed in (a)–(d): `derived.unpinned_per_query.per_task_BWT_unpinned`, `eval.after_T3.unpinned_per_query.T1_eval.per_query[]`, `eval.after_T1.unpinned_per_query.T1_eval.slot_counts`, `eval.*.ce_v1_legacy.*` vs `eval.*.*`, `eval.*.fw_retain_eval.*`, `training.elapsed_s`, `training.stages.*.elapsed_s`, `training.stages.*.router.source_routing`, `training.stages.*.router.proto.claims`, `prereg.max_eval_bytes`.
   - Confirm whether `T1` after_T1 unpinned `slot_counts == {0:3}` and whether `ce_v1_legacy` equality is exact; if yes, all four anomalies are closed by the report's mechanism plus these values, with no new training run.
3. **Fixed-eval rescore only if needed:** evaluate saved `adr0006` + `p5-o1` adapters on identical slice offsets (128k slice offsets or explicit 120k offsets) to numerically split the `max_eval_bytes` offset from the reserve-slot training gain. No new training arm is justified for (a).
4. **Do not use CU** to "fix" `FW_RET` or `BWT_unp`; they are expected/read-only diagnostics at current eval settings. Fix eval reporting and `ce_v1_legacy` first, then re-check Phase 5 budget with the recovered per-arm time.
