# ADR-0006 Gap-to-Joint Results (`adr0006-gap-to-joint`)

- **Branch:** `wip/adr0006-gap-to-joint` (base `origin/main @ cf70d1d060d25c8dde280ca47e1131766b5019d6`, PR #16 merged)
- **Run Commit:** `e55c323d32825bc5a2af9d5e460f93ae1954e43a`
- **Anchor Checkpoint (immutable):** `phase3-window-final-step061035.npz` (`595,332,396` B, `sha256: 3003b015c73cc62e341d6933c1570c504f31b6ffa05cf34b19a9f2675e09dd7f`)
- **HF Scratch Prefix (exclusive):** `bakali1/p4b-verify-scratch/adr0006_gap_to_joint/`
- **Execution Window:** `2026-12-26T23:55:50Z` → `2026-12-27T02:17:30Z` (hard GPU stop `2026-12-27T02:40:28Z`, cutoff `2026-12-27T00:25:28Z`)
- **Hardware:** Single Paid Colab Tesla T4 (`adr0006-t4`), `torch 2.14.1+cu130`, `fp16-amp`, `torch.compile`
- **Budget:** `217.51 → 214.43 CU` (**`3.08 CU` spent** vs `4.50 CU` cap / `4.30 CU` watchdog / `201.00 CU` abort / `200.00 CU` floor)
- **Supervisor:** `adr0006-gap-to-joint.service` on `agroaudit` (`exit_reason=completed_all_processed_arms`, `vm_stop_ok=true`, `vm_stop_verified=true`, `final_active_assignments=0`)

## 1. Stage 1 Preflights (`0.00 CU`)
- Drafted on `agroaudit` (`03bc1c4c5cf54356c0d2e7b4b15276fb283f8058`):
  - `--order-free-joint` (`OrderFreeJointStream` + `JOINT` single-adapter arm)
  - Dual eval logging: `file_majority` (unchanged) + causal `unpinned_per_query` (`prefix_len=1024`, matching `seq_len=1024`, passed via `prefix_len=seq_len` in `tools/run_phase35_upcycle.py:1810` and defaulting to `1024` at line `1432`; `n_slices=3` × `slice_bytes=20,000` = `60,000` scored bytes per CE set, `bounded_bytes=120,000` per `src/tmt3/cl/eval.py:49-51`; `6` `probes_eval` slices, `3` `probes_eval_shift` slices, and `256` prompt-only `synth_fact_eval` queries)
  - Note on `slice_bytes`: `eval.py` and all run JSONs record `slice_bytes=20,000` (not `4096`), `n_slices=3` per CE set (`T1_eval`, `T2_eval`, `T3_eval`, `fw_retain_eval`). Because `n=3` slices per CE set is small, `BWT_maj = BWT_unp = 0.0000` and `Δ_pinning = 0.000000` reflect routing consistency on 3 fixed slices per task (not an exhaustive large-sample bound).
  - Compact adapter + prototype bundle export & guarded HF upload (`bakali1/tmt3-check-points` and non-`adr0006_gap_to_joint/` prefixes hard-rejected)
- Fixed on `rima` (`e55c323d32825bc5a2af9d5e460f93ae1954e43a`): renamed local `routing` variable shadowing policy string in `run_cl_eval`.
- `pytest`: **89 passed, 0 failed** (`test_adr0006_gap_to_joint.py`: 9, `test_phase35_upcycle.py`: 18, `test_phase4b_moe.py`: 62); `check_secrets.sh`: OK.
- MX150 FP32 smokes (`b2 × 4`, real 50M base): `CL_frozen` (`690.9 MiB`) and `joint_4x` (`708.3 MiB`, `4,177,920` = exact `4 × 1,044,480`) both COMPLETED cleanly.
- Free-Colab T4 `fp16-amp` `fullgraph=True` smoke (`0.00 CU`): `graph_breaks=0`, `recompiles=0`, `overflow_skips=0`, `loss_finite=true`, released (`Active assignments: 0`).

## 2. Pre-Registered Gate Verdicts
1. **Stability & Anti-Collapse — PASS (both seeds `s0`, `s1`)**
   - `4/4` active slots in both `CL_frozen_s0` & `CL_frozen_s1`.
   - `AGG max_share`: `s0 = 0.4153` (`[3159, 5980, 2407, 2854]`), `s1 = 0.4001` (`[3101, 5761, 2693, 2845]`), gate `< 0.70` PASS.
   - Distinct task slots `T1→0, T2→2, T3→3` in both seeds; slot `1` (`fw_replay`/`synth`) unfrozen (`0` `T3` `synth` skips in both seeds).
   - All 5 arms: `graph_breaks=0`, `recompiles=0`, `overflow_skips=0`, `skipped_steps=0`, `dropped_fraction=0.0`, `max_abs_diff=0.0` on frozen slots in `T2` & `T3`.
   - Exact param parity: `CL_frozen` `4 × 1,044,480 = 4,177,920`, `joint_4x` `4,177,920`, `joint_1x` `1,044,480` (`trainable_adapter_params` exact match; `router_params=0` trainable). See Section 5 for the `+641` frozen linear oracle router param in `joint_*` `manifest.param_count`.
   - Optimizer & stream schedule: constant AdamW `lr=0.0003` (`betas=[0.9, 0.95]`, `weight_decay=0.01`, `grad_clip=1.0`, **no LR schedule/decay**; `weight_decay=0.01` applies to the expert/adapter group) for all 5 arms. `OrderFreeJointStream` permutes the identical slot plan via `perm_seed = seed + 100003` (`100003` for `s0`, `100004` for `s1`).
   - Runtime overhead: `CL_frozen` takes `~1.69×` the **total elapsed** time (including eval) of `joint_4x` (`2285.0s / 1347.1s = 1.696×` on `s0`, `2115.2s / 1253.7s = 1.687×` on `s1`; mean `1.692×`). Training-only elapsed ratios are higher (`743.9s / 379.5s = 1.960×` on `s0`, `671.4s / 318.0s = 2.112×` on `s1`).
2. **Pinning-Honesty Gate — PASS (`Δ_pinning = 0.000000`)**
   - Both `CL_frozen_s0` & `CL_frozen_s1`: `BWT_majority = 0.0`, `BWT_unpinned = 0.0`, `Δ_pinning = 0.0` (small-sample caveat: `n=3` fixed `20,000`-byte slices per CE set, `prefix_len=1024`).
   - `unpinned_per_query` causal-prefix routing accuracy (`after_T3`): `T1_eval=1.0` (`3/3→0`), `T2_eval=1.0` (`3/3→2`), `T3_eval=1.0` (`3/3→3`), `fw_retain_eval=1.0` (`3/3→1`); purity `1.0` on `probes_eval` (`6/6→3`), `probes_eval_shift` (`3/3→3`), `synth_fact_eval` (`256/256→1`).
   - **`9/9` prose-to-`s3` caveat:** all `6` `probes_eval` slices (`tinystories_valid.txt`: 3, `wiki_tinystories_005.txt`: 3) and all `3` `probes_eval_shift` slices (`tinystories_v2gpt4_valid.txt`: 3) route to `T3` slot `3` instead of `FW` slot `1`, explaining 100% of the probe gap below.
   - All 7 `unpinned_per_query` `bpb` & `se_bpb` values are bit-identical to `file_majority`.
3. **ADR-0006 Gap-to-Joint Verdict (`CL_frozen - joint_4x`, pooled `s0, s1`)**
   - **NULL (matched Joint-4x)** on `T2`, `T3`, `FW_RET`, and `SYNTH`.
   - **SIG probe gap** on `probes_eval` (`+0.0498`, `z=+5.70`) and `probes_eval_shift` (`+0.0383`, `z=+2.69`) is **100% probe routing to `T3` slot `3` instead of `FW` slot `1`** (`9/9` prose slices routed to `s3`): under `probes_eval_fw_slot` diagnostic (`slot 1`), `CL_frozen` matches `joint_4x` (**`-0.0013`, `z=-0.15` NULL**; shift **`-0.0001`, `z=-0.004` NULL**).
   - **SIG `T1` gap** (`+0.0712`, `z=+1.61` pooled; single-run `s0: +0.0740 ± 0.0621, z=+1.192`, `s1: +0.0684 ± 0.0630, z=+1.086`): `CL_frozen` freezes slot `0` after `T1` (`BWT=0.0`), while `joint_4x` keeps training on `T1` for all 3 stages (`joint_4x_s0` `T1`: `1.9794 [T0] → 1.3347 [after_T1] → 1.2817 [after_T2] → 1.2404 [after_T3]`, `RETAIN_T1 = -0.0943`; `joint_4x_s1`: `1.9794 → 1.3402 → 1.2776 → 1.2458`, `RETAIN_T1 = -0.0944`). Compare capacity-matched `T1` at `after_T3`: `CL_frozen_s0 1.3143` vs `joint_1x_s0 1.3053` vs `joint_4x_s0 1.2404`.
   - **`FW_RET` vs `T0` (`1.3869`):** `CL_frozen_s0` slightly improves (`1.3808`, `Δ_T3-T0 = -0.0060`; `s1`: `1.3832`, `-0.0037`), whereas `joint_4x_s0` drifts up slightly (`1.4015`, `Δ_T3-T0 = +0.0147`; `s1`: `1.4004`, `+0.0135`), and `joint_1x_s0` drifts up (`1.3957`, `Δ_T3-T0 = +0.0088`).

## 3. Five-Arm Summary (`after_T3`, `bpb ± se_bpb`)

| Arm | `elapsed_s` | `BWT_maj` | `BWT_unp` | `Δ_pin` | `T1` | `T2` | `T3` | `FW_RET` | `SYNTH` | `probes_eval` | `probes_shift` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CL_frozen_s0` | 2285.0 | `0.0000` | `0.0000` | `0.0000` | 1.3143 ± 0.0427 | 1.4240 ± 0.0679 | 1.4901 ± 0.0538 | 1.3808 ± 0.0406 | 5.8429 ± 0.0624 | 1.3240 ± 0.0084 | 1.3327 ± 0.0136 |
| `CL_frozen_s1` | 2115.2 | `0.0000` | `0.0000` | `0.0000` | 1.3142 ± 0.0450 | 1.4233 ± 0.0689 | 1.4903 ± 0.0509 | 1.3832 ± 0.0413 | 5.6486 ± 0.0518 | 1.3292 ± 0.0077 | 1.3416 ± 0.0136 |
| `joint_4x_s0` | 1347.1 | `-0.0317` | — | — | 1.2404 ± 0.0450 | 1.4310 ± 0.0674 | 1.4831 ± 0.0535 | 1.4015 ± 0.0382 | 5.8393 ± 0.0618 | 1.2734 ± 0.0094 | 1.2959 ± 0.0155 |
| `joint_4x_s1` | 1253.7 | `-0.0327` | — | — | 1.2458 ± 0.0441 | 1.4282 ± 0.0651 | 1.4802 ± 0.0528 | 1.4004 ± 0.0366 | 5.6511 ± 0.0536 | 1.2802 ± 0.0093 | 1.3018 ± 0.0141 |
| `joint_1x_s0` | 1290.0 | `-0.0357` | — | — | 1.3053 ± 0.0445 | 1.4408 ± 0.0684 | 1.5140 ± 0.0525 | 1.3957 ± 0.0402 | 6.0685 ± 0.0626 | 1.2771 ± 0.0084 | 1.2961 ± 0.0149 |

`CL_frozen` `fw_slot` probe diagnostic (`slot 1`):
- `s0`: `probes_eval_fw_slot = 1.2754 ± 0.0074`, `probes_eval_shift_fw_slot = 1.2984 ± 0.0147`
- `s1`: `probes_eval_fw_slot = 1.2757 ± 0.0079`, `probes_eval_shift_fw_slot = 1.2991 ± 0.0144`

## 4. Pairwise Contrasts (`|diff| > sqrt(se_a² + se_b²)`, else `NULL`; negative = first arm lower/better bpb)

### `CL_frozen - joint_4x` (single-run `s0`, `s1`, and pooled `/√2` `s0, s1`)

> **Pooled-SE caveat:** Pooled `comb_se` divides by `√2` assuming independent eval noise across seeds. Because all arms are scored on the **same fixed eval slices** (`n=3` per CE set, `n=6` `probes_eval`, `n=3` `probes_eval_shift`), the pooled `/√2` `comb_se` can understate true uncertainty (especially for `T1` where `s0`/`s1` diffs are correlated on the same slices). Single-run per-seed `diff ± comb_se` is reported alongside pooled values below.

| Metric | `s0` diff ± SE (`z`) | `s1` diff ± SE (`z`) | Pooled `diff` | Pooled `comb_se` (`/√2`) | Pooled `z` | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `T1` | `+0.0740 ± 0.0621` (`+1.192`) | `+0.0684 ± 0.0630` (`+1.086`) | `+0.0712` | `0.0442` | `+1.610` | SIG (joint better; `RETAIN_T1 ≈ -0.0943/-0.0944`) |
| `T2` | `-0.0070 ± 0.0957` (`-0.073`) | `-0.0049 ± 0.0948` (`-0.052`) | `-0.0059` | `0.0673` | `-0.088` | NULL |
| `T3` | `+0.0070 ± 0.0758` (`+0.092`) | `+0.0101 ± 0.0734` (`+0.137`) | `+0.0085` | `0.0528` | `+0.161` | NULL |
| `FW_RET` | `-0.0207 ± 0.0557` (`-0.372`) | `-0.0172 ± 0.0552` (`-0.312`) | `-0.0190` | `0.0392` | `-0.484` | NULL |
| `SYNTH` | `+0.0036 ± 0.0878` (`+0.041`) | `-0.0025 ± 0.0745` (`-0.033`) | `+0.0006` | `0.0576` | `+0.010` | NULL |
| `probes_eval` | `+0.0506 ± 0.0126` (`+4.005`) | `+0.0490 ± 0.0121` (`+4.053`) | `+0.0498` | `0.0087` | `+5.696` | SIG (9/9 prose routed to slot 3) |
| `probes_eval_shift` | `+0.0368 ± 0.0206` (`+1.786`) | `+0.0398 ± 0.0197` (`+2.023`) | `+0.0383` | `0.0142` | `+2.688` | SIG (9/9 prose routed to slot 3) |
| `probes_eval_fw_slot` | `+0.0020 ± 0.0120` (`+0.169`) | `-0.0045 ± 0.0122` (`-0.372`) | `-0.0013` | `0.0086` | `-0.147` | NULL (matches `joint_4x`) |
| `probes_eval_shift_fw_slot` | `+0.0026 ± 0.0214` (`+0.120`) | `-0.0027 ± 0.0202` (`-0.133`) | `-0.0001` | `0.0147` | `-0.004` | NULL (matches `joint_4x`) |

### `joint_4x_s0 - joint_1x_s0` (capacity effect, `s0`)

| Metric | `diff` (bpb) | `comb_se` | `z` | Verdict |
|---|---:|---:|---:|---|
| `T1` | `-0.0650` | `0.0633` | `-1.026` | SIG (4× better) |
| `T2` | `-0.0098` | `0.0960` | `-0.102` | NULL |
| `T3` | `-0.0309` | `0.0749` | `-0.412` | NULL |
| `FW_RET` | `+0.0059` | `0.0554` | `+0.106` | NULL |
| `SYNTH` | `-0.2292` | `0.0879` | `-2.607` | SIG (4× better) |
| `probes_eval` | `-0.0037` | `0.0126` | `-0.295` | NULL |
| `probes_eval_shift` | `-0.0002` | `0.0215` | `-0.009` | NULL |

## 5. HF Adapter & Run Manifest Verification (`bakali1/p4b-verify-scratch/adr0006_gap_to_joint/`)
Verified remotely (no `.npz` downloaded onto `agroaudit`; only `<650 B` `manifest.json` + `config.json` fetched):

| Arm | Run JSON (B) | `adapter.npz` (B) | `param_count` | `adapter.npz` SHA-256 |
|---|---:|---:|---:|---|
| `CL_frozen_s0` | 1,020,912 | 16,748,566 | 4,177,920 | `93ac7c5b9b53d1296ee951cc00bf6bf6535970eaa70a2e5e68df3ab8e9b4a7e2` |
| `joint_4x_s0` | 328,226 | 16,737,446 | 4,178,561 | `91cd8830973364042a2825c9ae74d8eb5d0001c182880665f34d023190333888` |
| `joint_1x_s0` | 328,061 | 4,203,686 | 1,045,121 | `eb0d63f71624aab64dbd92b961b6fe789849a6e92ef2777562b00a400a3ba5e5` |
| `CL_frozen_s1` | 1,021,048 | 16,748,566 | 4,177,920 | `c95b7f199897f58c499c45258145e09fa9b00e3a704cfc4f9068b37936bb95f1` |
| `joint_4x_s1` | 328,221 | 16,737,446 | 4,178,561 | `c766dced1c749c23249513e27290f67f1cf577aafc3e0b8f1c30b4d11b4da81e` |

**`+641` `manifest.param_count` & `+11,120 B` `adapter.npz` reconciliation:**
- `manifest.param_count` sums all `moe.*` tensors from `model.named_parameters()` (`tools/run_phase35_upcycle.py:619-628, 721`).
- For `joint_4x` and `joint_1x` (`mode="oracle"`), `src/tmt3/moe/router.py:298` allocates `self.proj = torch.nn.Linear(self.d_model, self.config.n_experts, bias=True)` (instantiated as `Linear(640, 1)` here): `moe.router.proj.weight` (`[1, 640]` = `640`) + `moe.router.proj.bias` (`[1]` = `1`) = **`641`** parameters. These are frozen (`requires_grad=False`, `tools/run_phase35_upcycle.py:2657`) and excluded from the optimizer.
- `trainable_adapter_params` (and optimizer `n_elements`) match **exactly**: `4,177,920` for both `CL_frozen` (`4 × 1,044,480`) and `joint_4x` (`r=64` split-L6), and `1,044,480` for `joint_1x` (`r=16` split-L6); `router_params = 0` trainable across all 5 arms.
- `CL_frozen` (`mode="proto"`) sets `self.proj = None` (`router_all_params = 0`) and instead saves non-parameter prototype buffers (`proto_centroids [4, 640]` float32, `proto_counts [4]` int64, `proto_filled [4]` bool, `proto_locked [4]` bool, and conditionally `proto_mean [640]` float32 per `tools/run_phase35_upcycle.py:552-557, 631-642`). The **net** `adapter.npz` size difference is **`+11,120 B`** larger for `CL_frozen` than `joint_4x` (`16,748,566 - 16,737,446`, reflecting proto buffers minus frozen oracle router params plus zip header overhead).

## 6. Incidents
- Server restart at `23:08:58Z` interrupted Stage 1 OpenCode draft (resumed cleanly in ordinal 2, pushed `03bc1c4c`).
- `rima` pytest caught 1 shadowing bug (`routing` vs `RouterOutput`) — fixed in `e55c323d` (89/89 passing).
- OpenCode free usage limit hit on Stage 2 launcher; switched to `antigravity/gemini-helium` (`medium`), fixed 2 pre-existing bugs in `/tmp/adr0006_*` at zero CU cost (`217.51 → 217.51`), then ran all 5 arms uninterrupted.
