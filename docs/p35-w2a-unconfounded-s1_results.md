# Phase 3.5 Wave 2a Unconfounded Seed-1 (`p35-w2a-unconfounded-s1`) Results

- **Branch / Code Commit:** `wip/p35-w2a-unconfounded-s1` based strictly on `4dc39a0732e160cc90f3b653ed8b8b72e6451cc5` (zero code changes; `git diff 4dc39a07 -- src/ tools/ tests/ configs/` empty)
- **HF Scratch Prefix (exclusive):** `bakali1/p4b-verify-scratch/phase35_w2a_unconfounded_s1/` (`--upload` strictly OFF; zero writes to `bakali1/tmt3-check-points`; inputs pulled read-only from `phase35_wave2b_synthfix/inputs/`)
- **Supervisor Host:** `agroaudit` (`9c10c78c-037e-44b4-b754-9d4facdf97ee`, thin-host, `Linger=yes`, `systemd --user` unit `p35-w2a-unconf-s1.service`, `~3.6M` RAM; NO `.venv`, NO local `data/`, NO `.npz` downloads)
- **Config:** `seed=1`, `--mode cl_eval --cl-arm B2_PROTO --centered-l6-proto --proto-mean-source cl_train --split-layer 6 --sim-threshold 0.20 --freeze-locked-slots`, `steps_per_task=600`, `batch_size=8`, `grad_accum=1`, `max_eval_bytes=120000`, `fp16-amp`, `torch.compile(fullgraph=True)`
- **Checkpoints (reused, SHA-verified, `PREREG_X2_MATCH=3/3`):**
  - `core_v2.npz`: `2d2c8290990f669525d69b9ec81524fddbc6ad6791befb827b2fc819ad519baa` (`197,484,437 B`) — `prereg=492cb0b1…`
  - `core_v1_cpt_rebuilt.npz`: `074925f0e1fef855f07c32d404b5603564f062f6f2c8b196baa7f28eb98351a9` (`197,483,497 B`) — `prereg=21f66bf9…`
  - `phase3-window-final-step061035` (`raw_base`, 500M): `prereg=cee3bc49…` (never mixed with Path 3 `window-49m` 100M)

## 1. Stage 0 Read-Only Audit (`0.00 CU`)

- **`W2b` `att1` failure (`0.25 CU`):** Timed out at `600s` during `STAGE_TARBALL phase35_data` (`15.6 MB`) over the slow Colab SSH proxy (`16:51:05Z → 17:01:05Z`); fixed in `att2` via direct Colab → HF HTTPS pull (`7s`).
- **`W2b` `SYNTH` z-scores (`T1 -3.33`, `T2 -3.26`, `T3 -3.22` vs combined `-5.65σ`):** Those three values are **per-domain** `after_T3` `SYNTH` z-scores (`SE = 0.1192 / 0.1144 / 0.1354`, each ~1/3 of facts). Pooling all 3 domains reduces SE by `~sqrt(3)` to `0.0712`, giving `z = -5.65σ`. Stage-by-stage `after_T2` and `after_T3` `SYNTH` (overall + per-domain) are bit-identical (`core_v2: 6.044714871020328 → 6.044714871020328`, `core_v1_cpt: 6.446759314270599 → 6.446759314270599`), confirming zero `SYNTH` drift during `T3` with `s1` frozen.
- **Cached HF input tarballs:** All 16 files across `phase4a.tar.gz`, `probes_128k.tar.gz`, and `phase35_data.tar.gz` verified (`TARBALL_VERIFY checked=16 bad=0`).

## 2. Main Results (`after_T3`, `bpb ± SE`, seed=1)

| Arm | Status | Active / Max Share | `RETAIN[T1/T2]` | `BWT`* | `ACQUIRE[T1/T2/T3]` | `FW_RET` (`s1`) | `SYNTH` (`s1`) | `probes_eval` (`s3` / `fw s1`) | `probes_shift` (`s3` / `fw s1`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `core_v2` | COMPLETED (`2141s`) | `4/4` / `0.3497` | `+0.0000` / `+0.0000` | `+0.0000` | `-0.1901 / -0.1893 / -0.0888` | `1.3899 ± 0.0390` | `5.8984 ± 0.0551` | `1.2459 ± 0.0071` / `1.2203 ± 0.0071` | `1.2591 ± 0.0169` / `1.2392 ± 0.0168` |
| `core_v1_cpt` | COMPLETED (`2033s`) | `4/4` / `0.3507` | `+0.0000` / `+0.0000` | `+0.0000` | `-0.1979 / -0.1856 / -0.0944` | `1.3870 ± 0.0389` | `6.2037 ± 0.0556` | `1.2360 ± 0.0076` / `1.2233 ± 0.0075` | `1.2500 ± 0.0164` / `1.2426 ± 0.0155` |
| `raw_base` (`step061035`) | COMPLETED (`2036s`) | `4/4` / `0.4001` | `+0.0000` / `+0.0000` | `+0.0000` | `-0.6652 / -0.2003 / -0.2242` | `1.3832 ± 0.0413` | `5.6477 ± 0.0518` | `1.3292 ± 0.0077` / `1.2757 ± 0.0079` | `1.3416 ± 0.0136` / `1.2991 ± 0.0144` |

*`BWT` uses file-majority `_proto_eval_policy`, **NOT** unpinned per-query eval.

### Stability, Anti-Collapse & `T3` Skipped-Update Telemetry
- All 3 arms: `4/4` active slots, `max_share <= 0.4001 < 0.70`, distinct `T1(s0) != T2(s2) != T3(s3)` leaving `slot 1` (`fw_replay` / `synth_train`) **unfrozen**, `frozen_slots_final=[0, 2, 3]`, `all_locked_steps_total=0`, `graph_breaks=0`, `recompiles=0`, `overflow_skips=0`, `dropped_fraction=0.0`, bit-exact immutability (`all_bit_equal=true`, `max_abs_diff=0.0` on `T2=[0]` and `T3=[0, 2]`).
- `agg_counts`: `core_v2=[3240, 5036, 2977, 3147]`, `core_v1_cpt=[3224, 5050, 2967, 3159]`, `raw_base=[3101, 5761, 2693, 2845]`.

| Arm | `T3` `synth` skipped (total / `s1`) | `T3` `fw_replay` skipped (total / `s1`) | `T3` `task` skipped (total / `s1`) |
| --- | --- | --- | --- |
| `core_v2` | `0 / 479` (`0.0%`) / `0` | `224 / 1,170` (`19.1%`) / `0` (`s2=216`, `s0=8`) | `59 / 3,151` (`1.9%`) / `0` |
| `core_v1_cpt` | `0 / 479` (`0.0%`) / `0` | `212 / 1,170` (`18.1%`) / `0` (`s2=207`, `s0=5`) | `74 / 3,151` (`2.3%`) / `0` |
| `raw_base` | `0 / 479` (`0.0%`) / `0` | `151 / 1,170` (`12.9%`) / `0` (`s2=150`, `s0=1`) | `150 / 3,151` (`4.8%`) / `0` |

## 3. Matched-Null & Anchor Gates (`after_T3`, `|diff| > sqrt(se_a² + se_b²)`)

| Metric | `core_v2 - core_v1_cpt` | `z` | Gate | `core_v2 - raw_base` (`step061035`) | `z` | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| `probes_eval` (`s3`) | `+0.0099 ± 0.0104` | `+0.95` | NULL | `-0.0833 ± 0.0105` | `-7.95` | SIG |
| `probes_eval_fw_slot` (`s1`) | `-0.0030 ± 0.0104` | `-0.29` | NULL | `-0.0554 ± 0.0106` | `-5.22` | SIG |
| `probes_eval_shift` (`s3`) | `+0.0091 ± 0.0236` | `+0.38` | NULL | `-0.0825 ± 0.0218` | `-3.79` | SIG |
| `probes_eval_shift_fw_slot` (`s1`) | `-0.0034 ± 0.0228` | `-0.15` | NULL | `-0.0599 ± 0.0221` | `-2.71` | SIG |
| `fw_retain_eval` (`s1`) | `+0.0029 ± 0.0550` | `+0.05` | NULL | `+0.0067 ± 0.0568` | `+0.12` | NULL |
| `T1_eval` (`s0`) | `-0.0026 ± 0.0457` | `-0.06` | NULL | `-0.1201 ± 0.0551` | `-2.18` | SIG |
| `T2_eval` (`s2`) | `+0.0013 ± 0.0964` | `+0.01` | NULL | `-0.0055 ± 0.0971` | `-0.06` | NULL |
| `T3_eval` (`s3`) | `-0.0006 ± 0.0697` | `-0.01` | NULL | `-0.0734 ± 0.0710` | `-1.03` | SIG |
| **`synth_fact_eval` (`s1`)** | **`-0.3053 ± 0.0783`** | **`-3.90`** | **SIG** | **`+0.2507 ± 0.0756`** | **`+3.32`** | **SIG (raw better)** |

Per-domain `SYNTH` (`after_T3`, `s1`):
- `T1`: `core_v2 5.9070 ± 0.0924` vs `v1 6.2038 ± 0.0945` (`z = -2.25`) vs `raw 5.6280 ± 0.0787` (`z = +2.30`)
- `T2`: `core_v2 5.9582 ± 0.0892` vs `v1 6.2797 ± 0.1002` (`z = -2.40`) vs `raw 5.6956 ± 0.0890` (`z = +2.09`)
- `T3`: `core_v2 5.8295 ± 0.1049` vs `v1 6.1275 ± 0.0949` (`z = -2.11`) vs `raw 5.6205 ± 0.1017` (`z = +1.43`)

`SYNTH` trajectory (`T0 → after_T1 → after_T2 → after_T3`):
- `core_v2`: `7.2293 → 6.2536 → 5.7093 → 5.8984`
- `core_v1_cpt`: `7.1842 → 6.4975 → 5.9473 → 6.2037`
- `raw_base`: `6.8049 → 5.6013 → 5.6021 → 5.6477`

## 4. CU Ledger & Cleanup Proof

- **Start balance:** `219.75 CU` → **Settled balance:** `217.51 CU`
- **Spent:** **`2.24 CU`** vs **`3.00 CU` cap** (`2.85 CU` watchdog never hit; `elapsed_s=6362s`, `STOP_VERIFIED=true`, `EXIT_REASON=vm_all_done`)
- **Post-stop verification:** `agroaudit` `Active assignments: 0` (`217.51 CU`), `archlinux` `Active assignments: 0` (`217.51 CU`), `rima` `Active assignments: 0` (`0.00 CU`).
- **Artifacts:** `bakali1/p4b-verify-scratch/phase35_w2a_unconfounded_s1/` (3 arm JSONs + logs, `vm_manifest_w2a_s1.json`, `vm_artifacts_w2a_s1.jsonl`, `vm_run_w2a_s1.log`).
