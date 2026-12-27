# Phase 5 Sprint Results (`phase5-sprint-dec27`)

- **Branch:** `wip/phase5-sprint-dec27` (branched from `origin/wip/adr0006-gap-to-joint @ 9effc9b`)
- **Immutable Anchor:** `phase3-window-final-step061035.npz` (`595,332,396` B, `sha256: 3003b015c73cc62e341d6933c1570c504f31b6ffa05cf34b19a9f2675e09dd7f`)
- **HF Scratch Prefix (exclusive):** `bakali1/p4b-verify-scratch/phase5_sprint_dec27/`
- **Sprint Budget Cap:** `8.00 CU` (watchdog `7.60 CU`, per-batch sub-cap `3.00 CU`, abort `201.00 CU`, hard floor `200.00 CU`)
- **Timebox:** `T0 = 2026-12-27T05:31:12Z` | New-GPU Cutoff: `2026-12-27T09:01:12Z` | Hard Stop: `2026-12-27T09:51:12Z`

## Cumulative CU Ledger

| Batch | Commit | Start UTC | End UTC | Balance Before → After | Spent (CU) | VM Stop Proof |
|---|---|---|---|---|---:|---|
| Batch 1 (`s2`) | `e55c323d` | `2026-12-27T05:41:05Z` | `2026-12-27T06:40:03Z` | `214.43 → 213.23` | `1.20` | `STOP_VERIFIED` (`Active assignments: 0` on `agroaudit` & `archlinux`) |
| Batch 2 (`T1` ablation) | `16a67fc1` | `2026-12-27T06:46:07Z` | `2026-12-27T07:42:15Z` | `213.23 → 212.02` | `1.21` | `STOP_VERIFIED` (`Active assignments: 0` on `agroaudit` & `archlinux`) |
| Batch 3 (`order + r64`) | `16a67fc1` | `2026-12-27T08:04:55Z` | `2026-12-27T09:19:12Z` | `212.02 → 210.46` | `1.56` | `STOP_VERIFIED` (`Active assignments: 0` on `agroaudit` & `archlinux`) |

*(Total sprint spend: **`3.97 / 8.00 CU`** (`214.43 → 210.46 CU`); **`4.03 CU`** remaining under cap; finished `26m 48s` before `09:46:00Z` hard stop.)*

---

## Batch 1 — Seed-2 Replication (`CL_frozen_s2` + `joint_4x_s2`, exact `e55c323d`)

- **Supervisor:** `phase5-b1-driver.service` on `agroaudit` (session `phase5-b1-t4`, Tesla T4, `exit_reason=completed_all_processed_arms`, `vm_stop_ok=true`, `vm_stop_verified=true`, `Active assignments: 0` verified on both `agroaudit` and `archlinux`).
- **Uploader:** External Colab→HF scratch uploader (`--save-adapter --save-adapter-dir <dir>` without `--hf-upload-*`, working around hardcoded `adr0006_gap_to_joint/` in `e55c323d`). All 8 files uploaded on attempt 1 with re-download SHA-256 verification.

### 1. Run Summary (`s0, s1` from ADR-0006 + new `s2`)

| Arm | `elapsed_s` | `BWT_maj` | `BWT_unp` | `Δ_pin` | `T1` | `T2` | `T3` | `FW_RET` | `SYNTH` | `probes_eval` | `probes_shift` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CL_frozen_s0` | 2285.0 | `0.0000` | `0.0000` | `0.0000` | `1.3143 ± 0.0427` | `1.4240 ± 0.0679` | `1.4901 ± 0.0538` | `1.3808 ± 0.0406` | `5.8429 ± 0.0624` | `1.3240 ± 0.0084` | `1.3327 ± 0.0136` |
| `CL_frozen_s1` | 2115.2 | `0.0000` | `0.0000` | `0.0000` | `1.3142 ± 0.0450` | `1.4233 ± 0.0689` | `1.4903 ± 0.0509` | `1.3832 ± 0.0413` | `5.6486 ± 0.0518` | `1.3292 ± 0.0077` | `1.3416 ± 0.0136` |
| `CL_frozen_s2` | 2111.8 | `0.0260` | `0.0260` | `0.0000` | `1.3057 ± 0.0403` | `1.5235 ± 0.0726` | `1.4896 ± 0.0524` | `1.3857 ± 0.0405` | `5.8501 ± 0.0524` | `1.3189 ± 0.0087` | `1.3288 ± 0.0129` |
| `joint_4x_s0` | 1347.1 | `-0.0317` | — | — | `1.2404 ± 0.0450` | `1.4310 ± 0.0674` | `1.4831 ± 0.0535` | `1.4015 ± 0.0382` | `5.8393 ± 0.0618` | `1.2734 ± 0.0094` | `1.2959 ± 0.0155` |
| `joint_4x_s1` | 1253.7 | `-0.0327` | — | — | `1.2458 ± 0.0441` | `1.4282 ± 0.0651` | `1.4802 ± 0.0528` | `1.4004 ± 0.0366` | `5.6511 ± 0.0536` | `1.2802 ± 0.0093` | `1.3018 ± 0.0141` |
| `joint_4x_s2` | 1245.9 | `-0.0322` | — | — | `1.2381 ± 0.0402` | `1.4274 ± 0.0659` | `1.4865 ± 0.0505` | `1.4020 ± 0.0385` | `5.6845 ± 0.0561` | `1.2713 ± 0.0102` | `1.2936 ± 0.0128` |

`CL_frozen_s2` extra diagnostics:
- `graph_breaks=0`, `recompiles=0`, `overflow_skips=0`, `skipped_steps=0`, `dropped_fraction=0.0`, `peak_vram_mib=1509.81`, `active_adapter_params=4,177,920`, `router_params=0`.
- `freeze_locked_slots.stage_checks`: `T2 max_abs_diff=0.0, all_bit_equal=true`; `T3 max_abs_diff=0.0, all_bit_equal=true`.
- `probes_eval_fw_slot` (`slot 1`): `1.2794 ± 0.0078`; `probes_eval_shift_fw_slot` (`slot 1`): `1.3020 ± 0.0147`.
- `unpinned_per_query`: bit-identical to `file_majority` on all 7 eval sets (`Δ_pinning=0.0`, all `purity=1.0`).
- `joint_4x_s2`: `graph_breaks=0`, `recompiles=0`, `overflow_skips=0`, `skipped_steps=0`, `dropped_fraction=0.0`, `peak_vram_mib=1584.33`, `trainable_adapter_params=4,177,920`, `router_params=0`.

### 2. Key Scientific Finding in `s2`: `1/3` Seed `slot 1` Premature Freeze
- In `s0` & `s1`, `T1→0, T2→2, T3→3` and `slot 1` (`fw_replay`/`synth`) stayed unfrozen (`0` `T3` `synth` skips).
- In **`s2`**, `T2` routed heavily into `slot 1` (`3,944` vs `823` in `slot 2` during `T2`; aggregate counts `[3115, 7462, 1030, 2793]`, `max_share=0.5182`, `active_filled_experts=4`).
- Consequently, the `dominant_task_slot_at_stage_end` policy **froze `slot 1` at `end_T2`**.
- During `T3`, `frozen=[0, 1]` skipped **`451` `synth` docs (`461,824` tokens)** and **`1,114` `fw_replay` docs** (plus `234` `task` docs and `1` `fw_replay`→slot0), causing `BWT=+0.0260` (`RETAIN_T2=+0.0779`), **`T2` +0.0960 bpb** vs `joint_4x_s2`, and **`SYNTH` +0.1656 bpb** vs `joint_4x_s2`.

### 3. Pooled `n=3` Contrast: `CL_frozen - joint_4x` (negative = `CL_frozen` better)

Reporting both conservative correlated-eval `comb_se = sqrt(mean(se_cl)^2 + mean(se_jt)^2)` and between-seed paired difference `sd` / `paired_se = sd/sqrt(3)` (plus `adr0006`-convention `adr_comb = sqrt(sum(se_cl^2) + sum(se_jt^2)) / 3`):

| Metric | `diff` (bpb) | `comb_se` | `z_cons` | Verdict | `paired_diffs [s0, s1, s2]` | `paired_sd` | `adr_comb` |
|---|---:|---:|---:|---|---|---:|---:|
| `T1` | `+0.0700` | `0.0607` | `+1.153` | SIG (`joint` better) | `[+0.0739, +0.0684, +0.0676]` | `0.0034` | `0.0351` |
| `T2` | `+0.0280` | `0.0961` | `+0.292` | NULL (note `s2` slot-1 freeze!) | `[-0.0070, -0.0049, +0.0960]` | `0.0589` | `0.0555` |
| `T3` | `+0.0067` | `0.0740` | `+0.091` | NULL | `[+0.0070, +0.0101, +0.0031]` | `0.0035` | `0.0427` |
| `FW_RET` | `-0.0181` | `0.0556` | `-0.325` | NULL | `[-0.0207, -0.0172, -0.0163]` | `0.0023` | `0.0321` |
| `SYNTH` | `+0.0556` | `0.0797` | `+0.697` | NULL (note `s2` slot-1 freeze!) | `[+0.0036, -0.0025, +0.1656]` | `0.0954` | `0.0461` |
| `probes_eval` | `+0.0491` | `0.0127` | `+3.868` | SIG (routed to slot 3) | `[+0.0506, +0.0490, +0.0476]` | `0.0015` | `0.0073` |
| `probes_eval_shift` | `+0.0373` | `0.0195` | `+1.915` | SIG (routed to slot 3) | `[+0.0368, +0.0398, +0.0352]` | `0.0023` | `0.0113` |
| `probes_eval_fw_slot` | `+0.0019` | `0.0123` | `+0.151` | NULL (matches `joint_4x`) | `[+0.0020, -0.0045, +0.0081]` | `0.0063` | `0.0071` |
| `probes_eval_shift_fw_slot` | `+0.0027` | `0.0203` | `+0.135` | NULL (matches `joint_4x`) | `[+0.0025, -0.0027, +0.0084]` | `0.0056` | `0.0118` |

### 4. Batch 1 HF Verification (`bakali1/p4b-verify-scratch/phase5_sprint_dec27/batch1_s2/`)

| Arm | File | Bytes | SHA-256 |
|---|---|---:|---|
| `CL_frozen_s2` | `CL_frozen_s2.json` | 1,016,921 | `d22739dc77326aecb941c5665ca5ce1dbe63a2899bd2f6e2441c2d07cb7a9bc9` |
| `CL_frozen_s2` | `adapter.npz` | 16,748,566 | `051709143539e77fec579843f1f374625397fab4d0c08cc9d7e6cf0af88027db` |
| `CL_frozen_s2` | `config.json` | 633 | `d86447c623fa1c9cdadcb67ac7ef194b30640188ad47a955e7fd5716a7174df4` |
| `CL_frozen_s2` | `manifest.json` | 366 | `4be7f68c7a276fa94cfbdd497cb30d4e23d6ca9527d5ce889de302b94e71867d` |
| `joint_4x_s2` | `joint_4x_s2.json` | 324,294 | `0e7033a9e731eeb1a292f18d80f7fd42fa65f0e7aa646c1f0e1a8e8686da2c06` |
| `joint_4x_s2` | `adapter.npz` | 16,737,446 | `6d3ea790d94735b8d1088da12cf6075f52e82653ae84ee76f268c4e5bbd45200` |
| `joint_4x_s2` | `config.json` | 609 | `a29310c43f0109b67c523f8cd44143dbf08ad4575bbdbdb2462a775aed4a007` |
| `joint_4x_s2` | `manifest.json` | 366 | `3765929803f3d8805f0def743d3009541681bd4c73336adc71b38a9c89b69048` |

---

## Batch 2 — Stage-1-Only `T1` Rank-vs-Horizon Ablation (`16a67fc109e1e97794b603a7b2b17e76eb34ece7`)

- **Supervisor:** `phase5-b2-driver.service` on `agroaudit` (session `phase5-b2-t4`, Tesla T4, `exit_reason=completed_all_processed_arms`, `vm_stop_ok=true`, `vm_stop_verified=true`, `Active assignments: 0` verified on both `agroaudit` and `archlinux`, settled balance `212.02 CU`).
- **Config parity:** exact `CL_frozen_s2` geometry/hyperparameters (`B2_PROTO`, `--centered-l6-proto --proto-mean-source cl_train --sim-threshold 0.20 --freeze-locked-slots --split-layer 6 --adapter-lr 3e-4 --batch-size 8 --grad-accum 1 --centroid-windows-per-file 256 --centroid-seed 0 --max-eval-bytes 120000 --precision fp16-amp --compile`), with `--max-stage 1 --seed 0`.
- **Stability:** all 3 arms `COMPLETED`, `graph_breaks=0`, `recompiles=0`, `overflow_skips=0`, `skipped_steps=0`, `dropped_fraction=0.0`, `has_nonfinite=false`.
- **Shared `T0` baseline:** `T1=1.9794 ± 0.0175`, `T2=1.6235 ± 0.0650`, `T3=1.7145 ± 0.0457`, `FW_RET=1.3869 ± 0.0416`, `SYNTH=6.8049 ± 0.0641`, `probes_eval=1.2942 ± 0.0075`, `probes_shift=1.3128 ± 0.0139`.

### 1. `T1` Rank-vs-Horizon Table (`after_T1`, `bpb ± se_bpb`)

| Arm | Rank (`α`) | Steps | Active / Allocated (% core) | ADR-0027 15% cap | `T1` | `ΔT1` vs `CL_s0` | `ACQUIRE.T1` | `SYNTH` | `FW_RET` | `probes_eval` | `probes_shift` | `elapsed_s` |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CL_frozen_s0` (ref) | 16 (32) | 600 | `2.12%` / `8.46%` (4-slot) | PASS | `1.3143 ± 0.0427` | `0.0000` | — | `5.8429` | `1.3808` | `1.3240` | `1.3327` | — |
| `joint_4x` (ref, `n=3`) | 16 (32) | 1800 | `8.46%` / `8.46%` | PASS | `1.2414 ± 0.0431` | `-0.0729` | — | `5.7250` | `1.4013` | `1.2750` | `1.2971` | — |
| `T1_r16_1200_s0` | 16 (32) | 1200 | `4.23%` / `8.46%` | **PASS** | `1.2558 ± 0.0440` | **`-0.0585`** | `-0.7236` | `5.9458 ± 0.0599` | `1.3831 ± 0.0447` | **`1.2764 ± 0.0069`** | **`1.3002 ± 0.0142`** | 1195.9 |
| `T1_r32_600_s0` | 32 (64) | 600 | `8.46%` / `16.93%` | alloc FAIL (2-slot active PASS) | `1.2726 ± 0.0429` | **`-0.0417`** | `-0.7068` | `5.8733 ± 0.0558` | `1.3856 ± 0.0420` | `1.2877 ± 0.0066` | `1.3102 ± 0.0147` | 983.3 |
| `T1_r64_600_s0` | 64 (128) | 600 | `16.93%` / `33.85%` | **FAIL (ceiling)** | **`1.2341 ± 0.0413`** | **`-0.0802`** | **`-0.7453`** | **`5.7433 ± 0.0568`** | `1.3846 ± 0.0421` | `1.2870 ± 0.0067` | `1.3098 ± 0.0151` | 992.1 |

*(Note: `CL_frozen_s0` `T1=1.3143` is at `after_T3` and equals `after_T1` because `slot 0` is frozen with `BWT_T1=0.0`; `SYNTH`/`probes` references are at `after_T3`. `T1_r64_600_s0` explicitly exceeds the ADR-0027 15% cap at both 2-slot active `16.93%` and 4-slot allocated `33.85%`. `T1_r32_600_s0` and `T1_r64_600_s0` produced identical `assignment_counts=[3105, 1695, 0, 0]`; `T1_r16_1200_s0` had `[6145, 3455, 0, 0]`.)*

### 2. Honest Verdict
- **Both step horizon AND LoRA rank close the `T1` gap** — the `CL_frozen - joint_4x` `T1` deficit (`+0.0700` pooled `n=3`) is **under-training + capacity**, not purely a rank ceiling.
- **`T1_r16_1200_s0` (2× steps, ADR-0027 PASS)** closes **~80%** of the `T1` gap (`1.3143 → 1.2558`, `-0.0585 bpb`) with zero extra parameters and achieves the best `probes_eval` (`1.2764`) and `probes_shift` (`1.3002`).
- **`T1_r32_600_s0` (2× rank)** closes ~57% (`-0.0417 bpb`), while **`T1_r64_600_s0` (4× rank ceiling, ADR-0027 FAIL)** closes **110%** (`-0.0802 bpb`, beats `joint_4x` in 600 steps, `ACQUIRE_synth = -1.0616`).
- Both `r=32` and `r=64` exceeded the `> 0.03 bpb` trigger; optional `T1_r64_600_s1` is deferred to the Leader's Midpoint order (remaining: `5.59 CU`, ~`76m` before `09:01:12Z` cutoff).

### 3. Batch 2 HF Verification (`bakali1/p4b-verify-scratch/phase5_sprint_dec27/batch2_t1_ablation/`)

| Arm | File | Bytes | SHA-256 |
|---|---|---:|---|
| `T1_r64_600_s0` | `T1_r64_600_s0.json` | 456,140 | `44b4609bf3bc25dc38999e543f7caeaf9dc6953f032f00aa31de4b7c0cf618cc` |
| `T1_r64_600_s0` | `adapter.npz` | 66,883,606 | `f6dd332c575d22a5fec0c71736f978b82816b7f23948c888a0cf780a26e66944` |
| `T1_r64_600_s0` | `config.json` | 620 | `7db0e993bc51fe7b19f2a438d87938ba98ce9fc1460bdd3ac6a6569d6a94cda` |
| `T1_r64_600_s0` | `manifest.json` | 367 | `bc4a304b03f4caf3e711b196323d710924240f355df333eb03fb0c2e13e70792` |
| `T1_r16_1200_s0` | `T1_r16_1200_s0.json` | 456,116 | `c3620a95eb8db5e13323c80799a8f86dea8e76e3aef1fa3d6e5b7d3b906eda1f` |
| `T1_r16_1200_s0` | `adapter.npz` | 16,748,566 | `90be7b7e77c7bf03922d3a6b812254d35454041b02682474986d61638dd3f4fb` |
| `T1_r16_1200_s0` | `config.json` | 619 | `030122223e12ed9ac56dd9f60e06fb6c6d15e092fa84ea83bcac970b4775a827` |
| `T1_r16_1200_s0` | `manifest.json` | 366 | `43f1b4c6f02476dc512f12ddd00534191fd0a17a17d45556f03b81e2b2542a6e` |
| `T1_r32_600_s0` | `T1_r32_600_s0.json` | 456,122 | `71a0f848a2ab5a005a9514b6fc7d056cc19ae1f5fbfcf8a585a9587f8dcaad8b` |
| `T1_r32_600_s0` | `adapter.npz` | 33,460,246 | `a8e4f8e2bde4da8b92f89f467b561a16748420f03fd89d5bff23dec0d8980486` |
| `T1_r32_600_s0` | `config.json` | 619 | `7820476ec0d30a20116cfee551a863f3dbb52b6df3e0d1df54aee0d4aa7b685f` |
| `T1_r32_600_s0` | `manifest.json` | 366 | `4f801ddbcb6c235b97583a822792fc5ab1015fda77d550d2930fab88769298e1` |

---

## Batch 3 — Reverse Task-Order & `r=64` Diagnostic Ceiling (`16a67fc109e1e97794b603a7b2b17e76eb34ece7`)

- **Supervisor:** `phase5-b3-driver.service` on `agroaudit` (session `phase5-b3-t4`, Tesla T4, `exit_reason=completed_all_processed_arms` at `09:19:12Z`, `vm_stop_ok=true`, `vm_stop_verified=true`, `Active assignments: 0` on both `agroaudit` & `archlinux`, settled balance `210.46 CU`).
- **Stability:** both arms `COMPLETED`, `graph_breaks=0`, `recompiles=0`, `overflow_skips=0`, `skipped_steps=0`, `dropped_fraction=0.0`, `max_abs_diff=0.0` (`all_bit_equal=true`), `BWT_maj = BWT_unp = 0.0`, `Δ_pinning = 0.0`.
- **Note:** Mission C confirmed `CL_frozen_routerfix_s0` is `NO-GO`, so Batch 3 ran without router-fix code. `CL_frozen_r64_s0` is an explicit diagnostic ceiling (**`33.85%` of core, exceeds ADR-0027 `15%` cap**).

### 1. Final-Stage Summary (`bpb ± se_bpb`)

| Arm | Order | `r (α)` | Active / % core | ADR-0027 15% | Frozen | `T3`/`final` `synth` skips | `BWT` (`Δ_pin`) | `T1` | `T2` | `T3` | `FW_RET` | `SYNTH` | `probes` (`fw_slot`) | `shift` (`fw_slot`) |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CL_frozen_s0` (ref) | `T1,T2,T3` | 16 (32) | 4 / `8.46%` | PASS | `[0,2,3]` | 0 | `0.0000` (`0.0`) | `1.3143` | `1.4240` | `1.4901` | `1.3808` | `5.8429` | `1.3240` (`1.2754`) | `1.3327` (`1.2984`) |
| `joint_4x` (ref, `n=3`) | interleaved | 16 (32) | 1 / `8.46%` | PASS | — | — | `-0.0322` | `1.2414` | `1.4289` | `1.4833` | `1.4013` | `5.7250` | `1.2750` | `1.2971` |
| `CL_frozen_rev_s0` | `T3,T2,T1` | 16 (32) | 3 / `6.35%` | PASS | `[0,1,2]` | `499` (`T1`)* | `0.0000` (`0.0`) | `1.3164 ± 0.0412` | `1.4269 ± 0.0686` | `1.4916 ± 0.0510` | `1.3953 ± 0.0410` | `6.2168 ± 0.0675` | `1.3112` (`1.2887`) | `1.3250` (`1.3102`) |
| `CL_frozen_r64_s0` | `T1,T2,T3` | 64 (128) | 4 / `33.85%` | **FAIL (ceiling)** | `[0,2,3]` | `0` (`T3`) | `0.0000` (`0.0`) | **`1.2341 ± 0.0413`** | **`1.4113 ± 0.0639`** | **`1.4568 ± 0.0532`** | **`1.3896 ± 0.0408`** | **`5.7238 ± 0.0584`** | `1.3459` (`1.2791`) | `1.3574` (`1.3034`) |

*(\*In `CL_frozen_rev_s0`, `T3` skipped `0` synth docs because nothing was frozen yet; `T2` landed on `slot 1` (`2,715` vs `387`), freezing `slot 1` at `end_T2` and skipping `499` `synth` docs / `510,976` tokens during the final stage `T1`, driving `synth BWT=+0.1543` and `SYNTH=6.2168`. `CL_frozen_r64_s0` had `max_share=0.4153`, `counts=[3159, 5980, 2407, 2854]`, `peak_vram_mib=1734.56`, `elapsed_s=2108.15`.)*

### 2. Verdicts
- **Reverse Task-Order (`CL_frozen_rev_s0`):** **PASS on task invariance & `BWT`** (`T1 +0.0021`, `T2 +0.0029`, `T3 +0.0015` vs forward `s0`, `BWT_maj = BWT_unp = Δ_pin = 0.0`); **EXPOSED 2nd instance of `slot 1` premature freeze (`2/4` CL runs: `s2` and `rev_s0`)** — protecting the shared `fw_replay`/`synth` slot from `dominant_task_slot_at_stage_end` freezing is the single clear Phase 6 fix.
- **`r=64` Ceiling (`CL_frozen_r64_s0`, exceeds ADR-0027 15% cap):** **beats `joint_4x` (`n=3`) on every task & `FW_RET` and matches `SYNTH`** (`T1 -0.0073`, `T2 -0.0176`, `T3 -0.0265`, `FW_RET -0.0117`, `SYNTH -0.0012`) with `BWT=0.0`, `Δ_pin=0.0`, `0` `T3` `synth` skips, and `probes_fw_slot=1.2791` (unpinned `probes` `1.3459` widens because stronger `T3` specialization pulls probes into `slot 3`).

### 3. Batch 3 HF Verification (`bakali1/p4b-verify-scratch/phase5_sprint_dec27/batch3_order_followup/`)

| Arm | File | Bytes | SHA-256 |
|---|---|---:|---|
| `CL_frozen_rev_s0` | `CL_frozen_rev_s0.json` | 996,879 | `b8a900894f81592c9aafdc00994b8198fc5e948528eec9a1b2fd30b8ff66f555` |
| `CL_frozen_rev_s0` | `adapter.npz` | 16,748,566 | `59ef3b2377fa5ecc4f59d3cabd825a68dff1f2a62e6f1496781f485d8ebddfb0` |
| `CL_frozen_rev_s0` | `config.json` | 633 | `1050b8e91dc9fa718c8a3ac79c806621a94e26320a493348e3e8a3b9f86b0193` |
| `CL_frozen_rev_s0` | `manifest.json` | 366 | `0defc6cdf011a88bd8702fee8a5957a1773d16ddd2c001ff677cc0738a28748a` |
| `CL_frozen_r64_s0` | `CL_frozen_r64_s0.json` | 1,017,013 | `2dc71a0c8edcf8c4664d89e61684d08f6780f0b37de5b222be73a7c2e6ef6e8c` |
| `CL_frozen_r64_s0` | `adapter.npz` | 66,883,606 | `1271650503ee8699a7a8edfcd1d0d51982b5ff11befe533ebff25c0e9d85409d` |
| `CL_frozen_r64_s0` | `config.json` | 634 | `4ef0be7b87a187c8e46a21e36edc49256d9435823553a96abb96370df3a2a06a` |
| `CL_frozen_r64_s0` | `manifest.json` | 367 | `52955a8f040e8572d8fa43e1f4b777c52b7804d8b32162f4ee1d31f03f6d57e4` |

---

## Batch 2 & Batch 3 Code Preflights (`0.00 CU`, commit `16a67fc109e1e97794b603a7b2b17e76eb34ece7`)

- **Flags added:** `--max-stage`, `--stage1-steps`, `--lora-rank {16,32,64}`, `HF_UPLOAD_PREFIX_ROOTS` allowlisting `phase5_sprint_dec27/` (still hard-rejecting `bakali1/tmt3-check-points`), and opt-in `--task-order` (e.g. `T3,T2,T1`).
- **`pytest` (`rima`):** **36/36 passed** (`test_phase5_sprint_dec27.py`: 7/7; `test_adr0006_gap_to_joint.py` + `test_phase35_upcycle.py`: 29/29); `check_secrets.sh` exit `0`.
- **Batch 2 MX150 FP32 smokes (`flock /tmp/rima_mx150.lock`):** `r=64` (`779.76 MiB`) & `r=16` (`690.90 MiB`) `COMPLETED`, `skipped_steps=0`.
- **Batch 2 Free-Colab T4 `fp16-amp --compile` smoke (`r=64, alpha=128`):** `COMPLETED`, `graph_breaks=0`, `recompiles=0`, `overflow_skips=0`, `loss_finite=true`, `peak_vram_mib=1619.55`, session stopped (`Active assignments: 0`).
- **Batch 3 MX150 FP32 reverse-order smoke (`--task-order T3,T2,T1`):** `COMPLETED`, `skipped_steps=0`, `peak_vram_mib=705.92`, `final_stage_label=after_T1`.
