# `p5-prereq-0cu` Results — `s1` Freeze Root Cause, `0-CU` Blend Sweep, `E49` Byte-ID Closure & `P5-O1` Recommendation

- **Branch:** `wip/p5-prereq-fixes` (base: `origin/main @ a3fdd201aefeea83d862c9f77e8cfb6c7f3234c3`)
- **Code Commit Reviewed:** `caa4aa2843b84d2e06f017cea40e6197aa3c1c63`
- **Budget Spent:** **`0.00 CU`** (`210.46 CU` untouched, `Active assignments: 0`)
- **Reviews:** Tier-1 (`agroaudit`, `deepseek-v4.1-flash-free` `high`): **`PASS`**; Tier-2 (`rima`, `gemini-helium` `high`): **`PASS_WITH_NITS`** (0 blockers).

---

## Task (a) — `s1` Freeze Root-Cause Trace (Read-Only HF JSONs)

Pulled into `/tmp/p5_prereq_jsons/` on `agroaudit` (zero repo edits) from `bakali1/p4b-verify-scratch`:
- `CL_frozen_s2.json` (seed 2, `T1 -> T2 -> T3`)
- `CL_frozen_rev_s0.json` (seed 0, `T3 -> T2 -> T1`)
- `CL_frozen_s0.json` (seed 0, contrast) and `CL_frozen_s1.json` (seed 1, contrast)

### Plain Answer
**In BOTH `CL_frozen_s2` and `CL_frozen_rev_s0`, `T2` did NOT claim slot `s1`.** `fw_replay` claimed slot `1` during the first stage (`T1 step 4` in `s2`; `T3 step 80` in `rev_s0`). Then during `T2`, task routing landed predominantly on slot `1` (`2,326` vs `797` in `s2`; `2,715` vs `0` in `rev_s0`), so the stage-end rule `dominant_task_slot_at_stage_end` froze `s1` as `T2`'s slot.

### Exact Trace Comparison

| Run | Order | `proto.claims` (s0 / s1 / s2 / s3) | `T2` `source_routing.task` | `frozen_slots_final` | `T3`/`T1` Skips (`fw_replay` / `synth` / `task`) | `T2_eval` (after_T2 -> final) | `SYNTH` trajectory | `BWT` |
|---|---|---|---|---|---|---:|---|---:|
| `CL_frozen_s0` | `T1->T2->T3` | fw@0 / fw@16 / T2@767 / T3@1208 | `[17, 959, 2126, 0]` | `[0, 2, 3]` | `120 / 0 / 112` | `1.4240 -> 1.4240` | `6.80 -> 5.83 -> 6.02 -> 5.84` | `0.0000` |
| `CL_frozen_s1` | `T1->T2->T3` | fw@0 / synth@3 / T2@752 / T3@1205 | `[17, 824, 2302, 0]` | `[0, 2, 3]` | `151 / 0 / 150` | `1.4233 -> 1.4233` | `6.80 -> 5.60 -> 5.60 -> 5.65` | `0.0000` |
| `CL_frozen_s2` | `T1->T2->T3` | T1@0 / fw@4 / T2@1041 / T3@1212 | `[33, 2326, 797, 0]` | `[0, 1, 3]` | `1,115 / 451 / 234` (s1: `1,114 / 451 / 198`) | `1.4455 -> 1.5235` | `6.80 -> 5.86 -> 5.85 -> 5.85` | `+0.0260` |
| `CL_frozen_rev_s0` | `T3->T2->T1` | fw@0 / fw@80 / T1@1201 / none | `[387, 2715, 0, 0]` | `[0, 1, 2]` | `1,177 / 499 / 84` (s1: `1,089 / 499 / 80`) | `1.4269 -> 1.4269` | `6.80 -> 5.75 -> 6.22 -> 6.22` | `0.0000` |

### Why `--exclude-replay-slots-from-freeze` Alone Is Insufficient
On `CL_frozen_rev_s0`, `T2` made **no** slot claim and routed `[387, 2715, 0, 0]` (`s0` already frozen, `s1` replay-dominated, `s2=0`, `s3=0`). Therefore `--exclude-replay-slots-from-freeze` alone returns **`selected_slot=None`**, failing to freeze `T2` AND failing to prevent `2,715` `T2` docs from overwriting `s1` (which caused `SYNTH` to jump **`5.7541 -> 6.2168`, `+0.4628 bpb` forgetting**).

### Chosen Fix (Implemented in This PR)
**`--reserve-replay-slot` + `--exclude-replay-slots-from-freeze`** (`src/tmt3/moe/router.py`, `src/tmt3/moe/experts.py`, `tools/run_phase35_upcycle.py`):
- Reserves an unfrozen slot (default `1` for `B2_PROTO`, `k_pre` for `B2_COSINE_PROTO`; rejects `< k_pre` on `B2_COSINE_PROTO`) exclusively for `("fw_replay", "synth")` during training updates.
- Excludes that slot from task matching/claiming during training (`proto_assign(update=True)`), from `_maybe_lock`, and from `end_stage` locking, while keeping eval routing (`update=False`) 100% label-free over all filled slots.
- Pairs with `--exclude-replay-slots-from-freeze` defense-in-depth at stage end. Verified by unit tests reproducing both `s2`-style (`T1->T2->T3`) and `rev_s0`-style (`T3->T2->T1`) collisions with `0` `synth`/`fw_replay` skips and `s1` permanently unfrozen.

---

## Task (b) — `0.00 CU` Saved-Adapter Blend Sweep (`P5-O2`)

Run on `rima` MX150 (`flock /tmp/rima_mx150.lock`) with exact fast-path parity verified against `ExpertStack.delta_hook` (`hard_s3` max diff `5.12e-08 bpb`, `blend_3_1_0.3` max diff `2.32e-08 bpb`) using strictly disjoint `16 × 4096 B` slices per domain (`65,536` scored bytes/domain).

### Completed Checkpointed Pairs (16 / 28 — `T1`, `T2`, `T3`, `FW_RET`, `bpb`)

| Adapter | Domain | `base` | `α=0.1` | `α=0.2` | `α=0.3` | `α=0.5` | `τ=0.05` | `τ=0.1` | `τ=0.2` | `τ=0.5` | `τ=1.0` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s0` | `T1` | `1.3231` | `1.3285` | `1.3443` | `1.3710` | `1.4597` | `1.3225` | `1.3230` | `1.3276` | `1.3417` | `1.3706` |
| `s0` | `T2` | `1.4483` | `1.4482` | `1.4502` | `1.4543` | `1.4684` | `1.4483` | `1.4489` | `1.4518` | `1.4594` | `1.4644` |
| `s0` | `T3` | `1.4904` | `1.4903` | `1.4932` | `1.4995` | `1.5236` | `1.4904` | `1.4908` | `1.4915` | `1.4998` | `1.5106` |
| `s0` | `FW_RET` | `1.3370` | `1.3347` | `1.3328` | `1.3311` | `1.3284` | `1.3304` | `1.3278` | `1.3268` | `1.3294` | `1.3317` |
| `s1` | `T1` | `1.3220` | `1.3270` | `1.3422` | `1.3684` | `1.4565` | `1.3214` | `1.3225` | `1.3271` | `1.3407` | `1.3687` |
| `s1` | `T2` | `1.4483` | `1.4484` | `1.4507` | `1.4552` | `1.4701` | `1.4482` | `1.4489` | `1.4518` | `1.4598` | `1.4651` |
| `s1` | `T3` | `1.4927` | `1.4923` | `1.4952` | `1.5016` | `1.5266` | `1.4928` | `1.4932` | `1.4933` | `1.5008` | `1.5118` |
| `s1` | `FW_RET` | `1.3365` | `1.3342` | `1.3322` | `1.3305` | `1.3282` | `1.3306` | `1.3278` | `1.3260` | `1.3273` | `1.3289` |
| `s2` | `T1` | `1.3152` | `1.3221` | `1.3394` | `1.3679` | `1.4581` | `1.3145` | `1.3154` | `1.3204` | `1.3361` | `1.3664` |
| `s2` | `T2` | `1.5500` | `1.5367` | `1.5240` | `1.5120` | `1.4900` | `1.5484` | `1.5413` | `1.5261` | `1.5064` | `1.4982` |
| `s2` | `T3` | `1.4916` | `1.4915` | `1.4951` | `1.5026` | `1.5313` | `1.4917` | `1.4922` | `1.4931` | `1.5018` | `1.5121` |
| `s2` | `FW_RET` | `1.3307` | `1.3302` | `1.3299` | `1.3296` | `1.3293` | `1.3282` | `1.3261` | `1.3238` | `1.3224` | `1.3222` |
| `rev_s0` | `T1` | `1.3298` | `1.3344` | `1.3509` | `1.3803` | `1.4843` | `1.3297` | `1.3296` | `1.3332` | `1.3451` | `1.3718` |
| `rev_s0` | `T2` | `1.4824` | `1.4776` | `1.4730` | `1.4686` | `1.4610` | `1.4725` | `1.4690` | `1.4732` | `1.4896` | `1.5010` |
| `rev_s0` | `T3` | `1.4934` | `1.4937` | `1.4978` | `1.5060` | `1.5364` | `1.4931` | `1.4939` | `1.4982` | `1.5095` | `1.5185` |
| `rev_s0` | `FW_RET` | `1.3387` | `1.3387` | `1.3387` | `1.3387` | `1.3387` | `1.3374` | `1.3359` | `1.3334` | `1.3301` | `1.3299` |

*Note:* The remaining 12/28 pairs (`probes_eval`, `probes_eval_shift`, `SYNTH`) were interrupted by a server restart at `12:25Z` and `/tmp/p5_prereq_adapters/blend_sweep_results.json` was not preserved on the post-restart host.

### Verdict: **`P5-O2: NO-GO`**
- Label-free blending **already clearly hurts `T1`** across all 4 adapters at `α_fw >= 0.2` (**`+0.020 to +0.155 bpb`**) and `τ >= 0.5` (**`+0.015 to +0.051 bpb`**), and hurts `T3` (`+0.033–0.043 bpb` at `α=0.5`, `+0.019–0.025 bpb` at `τ=1.0`).
- `s2` `T2` only improved under blending because `s1` absorbed most of `T2` training during its premature `s1` freeze.
- Only `FW_RET` improves modestly (`-0.008 to -0.010 bpb`), while `probes_eval`/`probes_eval_shift`/`SYNTH` remain unverified after restart. Do **not** spend `2.00 CU` on `P5-O2`.

---

## Task (d) — `E49` Byte-ID Embedding Closure

Inspected `/tmp/adr0006_data/phase3-window-final-step061035.npz` (`sha256: 3003b015c73cc62e341d6933c1570c504f31b6ffa05cf34b19a9f2675e09dd7f`), key `param/frontend.embedding.weight` (`[256, 640]`, float32; weight-tied with `head.weight`).

- **Pairwise cosine similarity (`i < j`):** `>0.85`: `1,738` | `>0.90`: **`1,614`** (`C(57,2)=1,596` + `18` extra edges) | `>0.95`: **`1,597`** (`1,596` + `0xeb–0xec`) | `>0.99`: `1,483`.
- **Main `>0.90` component (58 bytes):** core 57-byte clique (`min cos = 0.974709`) + bridge byte `0xd2`.
  - Controls `0x00–0x09, 0x0b–0x1f` (31 bytes; all controls except LF `0x0a`)
  - DEL `0x7f` (1 byte)
  - Printable ASCII **`0x7b` (`{`)** (1 byte!)
  - Non-ASCII `0xc0, 0xc1, 0xd2, 0xd3, 0xd4, 0xdc, 0xdd, 0xde, 0xdf, 0xee, 0xf1–0xff` (25 bytes)
- **Other `>0.90` components:** `0xe5–0xe9` (5), `0xeb–0xed` (3), `0xd0–0xd1` (2) → union of 68 bytes.
- **L2 norms:** core 57 mean `4.0812` (`[3.2987, 4.1125]`) vs complement 199 mean `1.6462` (`[1.2227, 2.4180]`).
- **Corpus occurrences (63,517,048 bytes scanned across canonical tarballs):**
  - `phase4a.tar.gz` (12,802,637 B): core 57 = `786` | main 58 = `786` (`0.0061%`) | union 68 = `2,100` (`0.0164%`)
  - `phase35_data.tar.gz` (50,321,195 B): core 57 = `126,313` | main 58 = `126,316` (`0.2510%`) | union 68 = `131,518` (`0.2614%`)
  - `probes_128k.tar.gz` (393,216 B): **`0` (`0%`)**
- **Conclusion:** **NOT purely unused-byte drift.** Because `head.weight = embedding.weight` (tied), active bytes **`0x7b` (`{`, 125,175 hits — mostly `phase35` coding)**, **`0x09` (tab, 1,886 hits)**, **`0x0d` (CR, 34 hits)**, and several UTF-8 leading bytes share the high-norm collapsed cluster. Aggregate impact is small (`<= 0.2614%` of any split, `0%` in probes), so it does **not** explain probes/shift drag, but warrants noting for coding-heavy workloads.

---

## Revised CU-Realistic `P5-O1` Recommendation

With **`210.46 CU`** balance (**`10.46 CU`** headroom above the `200.00 CU` floor) and **`P5-O2: NO-GO`**:

| Option | Estimated CU | Remaining Headroom | Scope |
|---|---:|---:|---|
| Option A: `1,200` steps/task × 3 CL arms | `~4.3–5.0 CU` | `~5.5–6.2 CU` | Higher step budget before validating replay-slot protection |
| **Option B (Recommended): `1× s2 + rev_s0` replay-slot verification + `T1=r32` heterogeneous rank (`10.58% <= 15%`)** | **`~2.5–3.5 CU`** | **`~7.0–8.0 CU`** | Directly tests both proven root causes (`s1` freeze collision in both orders + `T1` capacity) inside the ADR-0027 `15%` cap |

**Recommended next Paid-CU order:** Execute **Option B (`~2.5–3.5 CU`)** with `--freeze-locked-slots --reserve-replay-slot --exclude-replay-slots-from-freeze` and disjoint CE evaluation, skipping blind `P5-O2` blending (`NO-GO`).
