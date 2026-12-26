# Phase 3.5 Wave 2b (`p35-wave2b-synthfix`) Results

- **Branch / Code Commit:** `wip/p35-wave2b-synthfix` @ `4dc39a0732e160cc90f3b653ed8b8b72e6451cc5` (base `397dc13` / `cbae9786`)
- **HF Scratch Prefix (exclusive):** `bakali1/p4b-verify-scratch/phase35_wave2b_synthfix/` (`--upload` strictly OFF; zero writes to `bakali1/tmt3-check-points`)
- **Config:** `seed=0`, `--mode cl_eval --cl-arm B2_PROTO --centered-l6-proto --proto-mean-source phase35 --split-layer 6 --sim-threshold 0.50 --freeze-locked-slots`, `steps_per_task=600`, `batch_size=8`, `grad_accum=1`, `max_eval_bytes=120000`, `fp16-amp`, `torch.compile(fullgraph=True)`
- **Stage-2 Supervisor Host:** `archlinux` (documented fallback because `data/phase4a` (13M), `data/probes` (trimmed 3x128KB), and `results/phase35/data` (48M) were local-only and not hosted on HF; thin-host rule forbade mirroring `data/` onto `agroaudit`). Dual-host Paid Colab mutex verified clean before both attempt 1 and attempt 2.
- **Checkpoints (reused, SHA-verified):**
  - `core_v2.npz`: `2d2c8290990f669525d69b9ec81524fddbc6ad6791befb827b2fc819ad519baa` (`197,484,437 B`)
  - `core_v1_cpt_rebuilt.npz`: `074925f0e1fef855f07c32d404b5603564f062f6f2c8b196baa7f28eb98351a9` (`197,483,497 B`)
  - `phase3-window-final-step061035` (`raw_base`, `arm3`): **UNMEASURED** (wall-cap stopped at `18:22:43Z` right after `arm2` finished at `18:19:14Z`; `~33m` runtime would cross `18:45:30Z` hard GPU stop).

## 1. Stage-1 Code Fixes & Preflight (`0.00 CU`)

1. **`tools/run_phase4b_moe.py`:** Fixed `synth_fact_eval` so `_proto_eval_policy(..., corpus.synth_eval_file_bytes, ...)` runs **before** `cl_eval.score_synth_fact_eval(...)` with `try/finally` restoration of `_proto_idx` (previously scored with `fw_retain`'s stale `_proto_idx`).
2. **`tools/run_phase4b_moe.py`:** Kept primary `probes_eval` / `probes_eval_shift` routing unchanged for parity with `r3b` and `W2a`; added eval-only secondary diagnostics `probes_eval_fw_slot` / `probes_eval_shift_fw_slot` routed through `fw_retain`'s slot (`routing_policy: "fw_retain_slot_diagnostic"`).
3. **`tools/run_phase35_upcycle.py`:** Added Python-side (outside compiled forward graph) per-stage `locked_slot_skipped_by_source` and `locked_slot_skipped_slot1_by_source` telemetry (docs + tokens) plus `freeze_locked_slots.locked_slot_skipped_by_stage`.
4. **Preflight on `rima` (`0.00 CU`, attempt 1/1 PASS):**
   - `check_secrets.sh`: OK
   - Local `pytest`: `2 passed` (`test_phase4b_moe.py`), `5 passed` (`test_phase35_upcycle.py`)
   - MX150 FP32 smoke (`b2×4`, `--max-steps 1`, `--max-eval-bytes 2048`): PASS (`67.67s`, `peak_vram_mib=679.8`, `overflow_skips=0`, `graph_breaks=0`, `recompiles=0`, `synth_fact_eval=MEASURED`)
   - Free-Colab T4 `fp16-amp` `fullgraph=True` smoke: PASS (`graph_breaks=0`, `recompiles=0`, `overflow_skips=0`, `loss_finite=true`, Colab `pytest` 2+5 passed), `Active assignments: 0`.

## 2. Main Results (`after_T3`, `bpb ± SE`)

| Arm | Status | Active / Max Share | `RETAIN[T1]` / `RETAIN[T2]` | `BWT`* | `FW_RET` (`s1`) | `SYNTH` (`s1`, fixed) | `probes_eval` (`s3` / `fw_slot s1`) | `probes_shift` (`s3` / `fw_slot s1`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `core_v2` | COMPLETED (`2132s`) | `4/4` / `0.5665` | `+0.0000` / `+0.0000` | `+0.0000` | `1.3962 ± 0.0386` | `6.0447 ± 0.0496` | `1.2408 ± 0.0076` / `1.2248 ± 0.0071` | `1.2541 ± 0.0165` / `1.2450 ± 0.0179` |
| `core_v1_cpt` | COMPLETED (`1985s`) | `4/4` / `0.5697` | `+0.0000` / `+0.0000` | `+0.0000` | `1.3920 ± 0.0394` | `6.4468 ± 0.0511` | `1.2344 ± 0.0078` / `1.2261 ± 0.0078` | `1.2482 ± 0.0168` / `1.2465 ± 0.0178` |
| `raw_base` (`step061035`) | UNMEASURED | — | — | — | — | — | — | — |

*`BWT` uses file-majority `_proto_eval_policy`, **NOT** unpinned per-query eval.

### Stability & Anti-Collapse
- Both completed arms: `4/4` active slots, `max_share < 0.70`, distinct `T1(s0) != T2(s1) != T3(s3)`, `graph_breaks=0`, `recompiles=0`, `overflow_skips=0`, `frozen_slots_final=[0, 1, 3]`, bit-exact immutability (`all_bit_equal=true`, `max_abs_diff=0.0` on `T2=[0]` and `T3=[0, 1]`).
- `core_v2` `agg_counts=[2853, 8158, 220, 3169]`, `all_locked_steps_total=2`.
- `core_v1_cpt` `agg_counts=[2814, 8203, 230, 3153]`, `all_locked_steps_total=7`.

## 3. Stage-3 (`T3`) Frozen `slot 1` Skipped-Update Telemetry (Key Mechanistic Finding)

Freezing `slot 1` at the end of `T2` silently dropped **100% of `synth_train`** and **~90% of `fw_replay`** updates in Stage 3:

| Arm | `fw_replay` on `s1` (skipped) | `synth` on `s1` (skipped) | `task` on `s1` (skipped) | Total `s1` skipped |
| --- | --- | --- | --- | --- |
| `core_v2` | `1,082 / 1,179` (`91.8%`, `1,107,968` tok) | `499 / 499` (`100.0%`, `510,976` tok) | `47 / 3,122` (`1.5%`, `48,128` tok) | `1,628` docs (`1,667,072` tok) |
| `core_v1_cpt` | `1,053 / 1,179` (`89.3%`, `1,078,272` tok) | `499 / 499` (`100.0%`, `510,976` tok) | `91 / 3,122` (`2.9%`, `93,184` tok) | `1,643` docs (`1,682,432` tok)† |

† Additionally, `1` `fw_replay` doc (`1,024` tok) was skipped on frozen `s0` (`1,644` docs / `1,683,456` tok total across `s0 + s1`).

- **Consequence:** `SYNTH` literally froze flat from `after_T2` to `after_T3` (`6.0447 → 6.0447` on `core_v2`, `6.4468 → 6.4468` on `core_v1_cpt`). Compared to `r3b` (`5.899 / 6.174 / 6.117`), freezing `slot 1` degraded `SYNTH` by **`+0.146`** on `core_v2` and **`+0.273`** on `core_v1_cpt`.

## 4. Matched-Null Gate (`core_v2 - core_v1_cpt`, `after_T3`)

| Metric | `core_v2` | `core_v1_cpt` | Diff ± SE | `z` | Gate |
| --- | --- | --- | --- | --- | --- |
| `probes_eval` (`s3`) | `1.2408 ± 0.0076` | `1.2344 ± 0.0078` | `+0.0063 ± 0.0108` | `+0.59` | NULL |
| `probes_eval_fw_slot` (`s1`) | `1.2248 ± 0.0071` | `1.2261 ± 0.0078` | `-0.0013 ± 0.0105` | `-0.13` | NULL |
| `probes_eval_shift` (`s3`) | `1.2541 ± 0.0165` | `1.2482 ± 0.0168` | `+0.0059 ± 0.0235` | `+0.25` | NULL |
| `probes_eval_shift_fw_slot` (`s1`) | `1.2450 ± 0.0179` | `1.2465 ± 0.0178` | `-0.0015 ± 0.0252` | `-0.06` | NULL |
| `fw_retain_eval` (`s1`) | `1.3962 ± 0.0386` | `1.3920 ± 0.0394` | `+0.0042 ± 0.0551` | `+0.08` | NULL |
| `T1_eval` (`s0`) | `1.1948 ± 0.0326` | `1.1982 ± 0.0340` | `-0.0034 ± 0.0471` | `-0.07` | NULL |
| `T2_eval` (`s1`) | `1.4174 ± 0.0662` | `1.4163 ± 0.0655` | `+0.0011 ± 0.0931` | `+0.01` | NULL |
| `T3_eval` (`s3`) | `1.4152 ± 0.0510` | `1.4165 ± 0.0507` | `-0.0012 ± 0.0719` | `-0.02` | NULL |
| **`synth_fact_eval` (`s1`)** | **`6.0447 ± 0.0496`** | **`6.4468 ± 0.0511`** | **`-0.4020 ± 0.0712`** | **`-5.65`** | **SIG** |

Per-domain `SYNTH` (`after_T3`, `s1`):
- `T1`: `6.0614 ± 0.0821` vs `6.4583 ± 0.0864` (`-0.3969 ± 0.1192`, `z = -3.33`)
- `T2`: `6.1440 ± 0.0763` vs `6.5168 ± 0.0852` (`-0.3728 ± 0.1144`, `z = -3.26`)
- `T3`: `5.9280 ± 0.0975` vs `6.3646 ± 0.0939` (`-0.4367 ± 0.1354`, `z = -3.22`)

`SYNTH` trajectory (`T0 → after_T1 → after_T2 → after_T3`):
- `core_v2`: `7.2293 (s0) → 6.0594 (s1) → 6.0447 (s1) → 6.0447 (s1)`
- `core_v1_cpt`: `7.1842 (s0) → 6.1818 (s1) → 6.4468 (s1) → 6.4468 (s1)`

The `probes_eval` slot-3 artifact is confirmed: routing `probes_eval` to `fw_retain`'s slot (`s1`) improves `core_v2` by `-0.0160 bpb` (`1.2408 → 1.2248`) and collapses the `+0.0063` (`s3`) difference to `-0.0013` (`s1`, NULL).

## 5. CU Ledger & Cleanup Proof

- **Start balance:** `221.57 CU`
- **Attempt 1 (SSH proxy tarball timeout on `phase35_data`):** `221.57 → 221.32` (**`0.25 CU`**, `STOP_VERIFIED`)
- **Attempt 2 (direct HF HTTPS pull — 7s staging; `arm1` + `arm2` completed; `arm3` stopped cleanly at `18:22:43Z` before `18:45:30Z` hard stop):** `221.32 → 219.75` (**`1.57 CU`**, `STOP_VERIFIED`)
- **Total Paid CU spent:** **`1.82 CU`** vs **`3.00 CU` cap** (`1.18 CU` under budget; `2.85 CU` watchdog never hit)
- **Free Colab (`rima`):** `0.00 CU`
- **Post-stop verification:** `archlinux` `Active assignments: 0` (`219.75 CU`), `agroaudit` `Active assignments: 0` (`219.75 CU`, `0` `p3*`/`p35*` units), `rima` `Active assignments: 0` (`0.00 CU`).
