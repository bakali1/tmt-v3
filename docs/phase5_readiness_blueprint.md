# Phase 5 Readiness Blueprint (`wip/phase5-prep-0cu`)

- **Date:** 2026-12-27 (finalized with Batch 3 `STOP_VERIFIED` results in §1.5)
- **Branch:** `wip/phase5-prep-0cu` (merges Mission C `4ecc13b` + Mission A `1fe3971`)
- **Sprint Cost of This Blueprint + Prototypes:** **`0.00 CU`** (zero Paid or Free Colab GPU launches)
- **Immutable Anchor:** `phase3-window-final-step061035.npz` (`595,332,396` B, `sha256: 3003b015c73cc62e341d6933c1570c504f31b6ffa05cf34b19a9f2675e09dd7f`)
- **Grounding Note:** Grounded strictly in verified repo files (`README.md`, `docs/adr/*`, `docs/notes/*`, `src/tmt3/*`, `tools/*`), open GitHub issues (`#19–#29`), PR `#18` (`173aaae`), Mission C diagnostics (`docs/diagnostics/adr0006_*.json`), and live `origin/wip/phase5-sprint-dec27` results (`9d86228`). Note that `TMT-3-VISION.md` and `TMT-3-MASTER-PLAN.md` are **not** present in this repo checkout; ADR references below cite `docs/adr/0006-goal-continual-learning-gap.md`, `docs/adr/0007-wake-read-only.md`, and `docs/adr/0027-d9-expert-configuration.md` directly.

---

## 1. Honest Sprint Synthesis (`0.00 CU` Prep + Batches 1–3)

### 1.1 Mission A — Repo, Worktree, HF & ADR Drift Audit (`1fe3971`, PR `#18 @ 173aaae`)
- **Unmerged PR `#18`:** `wip/adr0006-gap-to-joint @ 173aaae → main @ cf70d1d0` (`4` commits, run commit `e55c323d`), adding `--order-free-joint`, dual causal eval (`unpinned_per_query`, `prefix_len=1024`), compact checksummed adapter bundles, `+641` `manifest.param_count` reconciliation (`router.py:298` frozen `nn.Linear`), and `+11,120 B` net `adapter.npz` delta (5 saved proto buffers, excluding `proto_probation`). **DO NOT MERGE** until reviewed as a mainline step.
- **Three-host worktree sprawl:** `33` worktrees on shared `archlinux`/`rima` (`3` detached, `31` dirty; root `main @ 083effc` is ahead `1` with 2 untracked result dirs `results/path3_bakeoff/` and `results/phase35/` — left untouched); `5` clean thin worktrees on `agroaudit` (`main @ e403969`, behind `12`).
- **HF footprint:** `bakali1/p4b-verify-scratch` holds `106` files / `1,352.2 MB` (`phase35_l6fix_stage/` is `394.97 MB` staging; `adr0006_gap_to_joint/` is `74.21 MB`); `bakali1/tmt3-check-points` (read-only, untouched) holds `101` files / `19.05 GB` (`49` blobs).
- **ADR drift:** ADRs `0001–0018` are `accepted`; ADRs `0019–0028` remain `proposed` despite Phase 0–3.5 gates having already selected windowed-transformer + split-L6 proto routing. `src/tmt3/experts/` and `src/tmt3/serve/` are empty `__init__.py` scaffolds (active code lives in `src/tmt3/moe/`). ADR-0027 draft has both geometry drift (`430,080` vs `1,044,480` vs `2,088,960`) and a minor arithmetic typo (`16 × 430,080 = 6,881,280`, not `6,880,000`).

### 1.2 Mission B — Open Bug Audit (Issues `#19–#29`, `e55c323d`)

| Issue | Severity | Area | Verified Impact |
|---|---|---|---|
| **#19** | **P0/Phase-5** | `experts.py:1634-1709`, `run_phase35_upcycle.py:3109-3131` | Non-freeze locked-slot path (invoked by default `tools/phase35_t4_run.sh:108-119`) skips `zero_locked_grads` and leaves nonzero AdamW `exp_avg`/`exp_avg_sq` on locked pretrain rows after step 1. |
| **#20** | **P0/Phase-5** | `ce_ruler.py:350-436`, `cl/data.py:423-431` | CE ruler accepts overlapping slices (`60,003 B` gives `6,667 B` overlap between `3×20,000 B` slices instead of true disjoint min `80,003 B`); overlap guard catches exact duplicates only. |
| **#21** | **P0/Phase-5** | `run_phase35_upcycle.py:82,249-252,3373-3385` | L6 `B2_COSINE_PROTO` allocates `8` live experts (`8 × 1,044,480 / 49,362,560 = 16.93% > 15%` ADR-0027 cap) while artifact reports active-only compliance (`7` active = `14.81%`). |
| **#22** | P1/Eval | Unpinned Phase 3.5 eval | Converts short/too-small blobs into 1-slice `MEASURED` results with `SE = 0.0`. |
| **#23** | P1/Integrity | `cl_eval` prereg | Binds local base-checkpoint path string as `base_checkpoint_sha256` and disables SHA verification. |
| **#24** | P1/Eval | Split-layer separability gate | Samples windows with replacement / repeats identical windows across split-half and LOO, risking inflated L6 `>= 90%` passes. |
| **#25** | P1/Packaging | `package.py:433-497` | `apply_adapter_package` on slot-mode stack without `slot_state` writes raw physical rows `(param, int(expert))` without updating `assignment`/`slot_of`; omits base SHA / LoRA / split-layer validation. |
| **#26** | P2/Serving | `experts.py:1038-1052` | `ExpertStack.restore_proto_state_` leaves stale nonzero `proto_mean` when package omits optional `proto_mean`. |
| **#27** | P2/Bundle | `run_phase35_upcycle.py:569-885` | `load_adapter_bundle` checks hashes/shapes but never verifies `config.json` compatibility (`core_version_hash`, `alpha`, `sim_threshold`, `arm`, `prereg_hash`) against live model/stack. |
| **#28** | P2/Reporting | `run_phase35_upcycle.py:3307-3346` | Truncated `--max-steps` order-free `JOINT` runs emit full planned stream identity instead of actual executed counts. |
| **#29** | P3/API | `cl/data.py:637-841`, `run_phase35_upcycle.py:183-193` | `counts_for_steps` slices out-of-range inputs silently; `UpcycleStream.batch_for_step` omits bounds checks. |

### 1.3 Mission C — `0-CU` Router, `SYNTH`, `T1` Trajectory & `E49` Diagnostics (`4ecc13b`)
- **Batch 3 `routerfix` verdict: `NO-GO`.** On `CL_frozen_s0` (`docs/diagnostics/adr0006_router_anatomy.json`), in-domain accuracy rises sharply with causal `prefix_len`:

| `prefix_len` | `T1` acc | `T2` acc | `T3` acc | `FW` acc | `probes(std)` `s1/s3` | `shift(std)` `s1/s3` |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.781 | 0.781 | 0.781 | 0.594 | 0.00 / 0.83 | 0.00 / 1.00 |
| 128 | 0.625 | 0.875 | 0.812 | 0.812 | 0.00 / 0.83 | 0.00 / 1.00 |
| 256 | 0.906 | 0.906 | 0.906 | 0.938 | 0.00 / 1.00 | 0.00 / 1.00 |
| 512 | **1.000** | **1.000** | **1.000** | 0.938 | 0.00 / 1.00 | 0.00 / 1.00 |
| 1024 | **1.000** | **1.000** | **1.000** | 0.906 | 0.00 / 1.00 | 0.00 / 1.00 |

- **Why probes route to `s3` (`T3`):** At `prefix_len=1024` (`CL_frozen_s0`), `probes_eval` (`n=6`) has `margin=0.482` (`top1=0.507`, `6/6→s3`) and `probes_eval_shift` (`n=3`) has `margin=0.520` (`top1=0.489`, `3/3→s3`) — **higher** margin than in-domain `T3_train` (`0.459`) and `fw_retain_eval` (`0.181`). Train-calibrated margin fallback moves `0%–3%` of probes to `s1`; aggressive `cos_p20` (`thr=+0.513` on `s1`) still only moves `50%/67%` (`std`) while degrading `T1/T2/T3/FW` to `0.906/0.844/0.938/0.875`. Balanced re-centering (`plen=256`, `CL_frozen_s1`) moves `0%–3%` of probes while hurting `T2` (`0.906→0.844`) and `FW` (`0.938→0.844`).
- **`SYNTH` `s0→s1` shift:** Caused by **training-seed coupling via shared `StageStream` (`synth_train` window draws)**, not eval resampling. All arms share bit-identical `synth_fact_eval.txt` (`T0=6.8049 ± 0.0641`), and `CL_frozen` and `joint_4x` move together (`Δ=-0.1942`, `r=0.8894` vs `Δ=-0.1882`, `r=0.9084`).
- **`T1` trajectory:** `CL_frozen` finishes `after_T1` **ahead** of `joint_4x` (`1.3143` vs `1.3347`), then freezes slot `0` (`600` steps total), while `joint_4x` keeps training `T1` across `1,800` steps (`RETAIN_T1=-0.0943`).
- **`E49` byte-embedding anisotropy (CONFIRMED):** `param/frontend.embedding.weight` (`256×640`) has `pairs>0.9 = 1,614 / 32,640` (`4.94%`), `pairs>0.95 = 1,597` (`≈ C(57,2)=1,596` unused byte tokens collapsed at `cos > 0.9999`), `effective_rank_energy = 6.40` (raw) / `11.55` (mean-centered), `sv_top1_energy_frac = 0.6994`.
- **LoRA orthogonality:** Within-seed slot cosines are `0.011–0.038`; cross-seed diagonal alignment is `0.380–0.515`; proto centroids match `0.9986–0.9990` across seeds.

### 1.4 Live GPU Track — Batch 1 (`n=3`, `s2` Slot-1 Freeze) & Batch 2 (`T1` Rank-vs-Horizon)
- **Batch 1 (`1.20 CU`, `e55c323d`, `214.43→213.23 CU`, `STOP_VERIFIED`):**
  - `s0` & `s1` froze cleanly (`T1→0, T2→2, T3→3`, `BWT=0.0000`, `Δ_pin=0.0000`).
  - **`s2` exposed a `1/3`-seed premature replay-slot freeze bug:** during `T2`, `3,944` task docs routed to `slot 1` vs `823` to `slot 2` (aggregate `[3115, 7462, 1030, 2793]`, `max_share=0.5182`). `dominant_task_slot_at_stage_end` froze `slot 1` at `end_T2`, causing `T3` to skip **`451` `synth` docs (`461,824` tokens)** and **`1,114` `fw_replay` docs** (plus `234` `task` docs and `1` `fw_replay`→slot0). Result: **`BWT=+0.0260`** (`RETAIN_T2=+0.0779`), **`T2 +0.0960 bpb`** vs `joint_4x_s2`, **`SYNTH +0.1656 bpb`** vs `joint_4x_s2`.
  - **Pooled `n=3` contrast (`CL_frozen - joint_4x`, negative = `CL_frozen` better):**

| Metric | `diff` (bpb) | `comb_se` (cons.) | `z_cons` | Verdict | `paired_diffs [s0, s1, s2]` | `paired_sd` | `adr_comb` |
|---|---:|---:|---:|---|---|---:|---:|
| `T1` | `+0.0700` | `0.0607` | `+1.153` | SIG (`joint` better) | `[+0.0739, +0.0684, +0.0676]` | `0.0034` | `0.0351` |
| `T2` | `+0.0280` | `0.0961` | `+0.292` | NULL (`s2` slot-1 freeze!) | `[-0.0070, -0.0049, +0.0960]` | `0.0589` | `0.0555` |
| `T3` | `+0.0067` | `0.0740` | `+0.091` | NULL | `[+0.0070, +0.0101, +0.0031]` | `0.0035` | `0.0427` |
| `FW_RET` | `-0.0181` | `0.0556` | `-0.325` | NULL | `[-0.0207, -0.0172, -0.0163]` | `0.0023` | `0.0321` |
| `SYNTH` | `+0.0556` | `0.0797` | `+0.697` | NULL (`s2` slot-1 freeze!) | `[+0.0036, -0.0025, +0.1656]` | `0.0954` | `0.0461` |
| `probes_eval` | `+0.0491` | `0.0127` | `+3.868` | SIG (routed to `s3`) | `[+0.0506, +0.0490, +0.0476]` | `0.0015` | `0.0073` |
| `probes_eval_shift` | `+0.0373` | `0.0195` | `+1.915` | SIG (routed to `s3`) | `[+0.0368, +0.0398, +0.0352]` | `0.0023` | `0.0113` |
| `probes_eval_fw_slot` | `+0.0019` | `0.0123` | `+0.151` | NULL (matches `joint_4x`) | `[+0.0020, -0.0045, +0.0081]` | `0.0063` | `0.0071` |
| `probes_eval_shift_fw_slot` | `+0.0027` | `0.0203` | `+0.135` | NULL (matches `joint_4x`) | `[+0.0025, -0.0027, +0.0084]` | `0.0056` | `0.0118` |

  - **Runtime overhead (`CL_frozen / joint_4x`):** `s0: 2285.0/1347.1 = 1.696×`, `s1: 2115.2/1253.7 = 1.687×`, `s2: 2111.8/1245.9 = 1.695×` → **`~1.693×` total elapsed (incl. eval)**; train-only **`1.960× / 2.112×` (`~2.0×`)** per PR `#18`.

- **Batch 2 (`1.21 CU`, `16a67fc1`, `213.23→212.02 CU`, `STOP_VERIFIED`, Stage-1-only `T1` ablation):**

| Arm | Rank (`α`) | Steps | Active / Alloc (% core) | ADR-0027 15% cap | `T1` (`after_T1`) | `ΔT1` vs `CL_s0` | Gap Closed | `SYNTH` | `probes_eval` | `elapsed_s` |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `CL_frozen_s0` (ref) | 16 (32) | 600 | `2.12%` / `8.46%` | PASS | `1.3143 ± 0.0427` | `0.0000` | `0%` | `5.8429` | `1.3240` | — |
| `joint_4x` (ref, `n=3`) | 16 (32) | 1800 | `8.46%` / `8.46%` | PASS | `1.2414 ± 0.0431` | `-0.0729` | `100%` | `5.7250` | `1.2750` | — |
| `T1_r16_1200_s0` | 16 (32) | 1200 | `4.23%` / `8.46%` | **PASS** | `1.2558 ± 0.0440` | **`-0.0585`** | **`~80%`** | `5.9458 ± 0.0599` | **`1.2764 ± 0.0069`** | 1195.9 |
| `T1_r32_600_s0` | 32 (64) | 600 | `8.46%` / `16.93%` | alloc FAIL | `1.2726 ± 0.0429` | `-0.0417` | `~57%` | `5.8733 ± 0.0558` | `1.2877 ± 0.0066` | 983.3 |
| `T1_r64_600_s0` | 64 (128) | 600 | `16.93%` / `33.85%` | **FAIL (ceiling)** | **`1.2341 ± 0.0413`** | **`-0.0802`** | **`110%`** | **`5.7433 ± 0.0568`** | `1.2870 ± 0.0067` | 992.1 |

  - **Key takeaway:** Under-training **and** capacity both contribute to the `T1` gap. **`T1_r16_1200_s0`** closes **~80%** inside ADR-0027 with **zero extra parameters** and yields the best `probes_eval` (`1.2764`) and `probes_shift` (`1.3002`), whereas `r=64` hits a `110%` ceiling only by breaching the 15% cap on both active (`16.93%`) and 4-slot allocated (`33.85%`) counts.

### 1.5 Batch 3 — Reverse Task-Order & `r=64` Diagnostic Ceiling (`COMPLETE & STOP_VERIFIED`, `9d86228`, run commit `16a67fc1`)

- **Supervisor:** `phase5-b3-driver.service` on `agroaudit` (session `phase5-b3-t4`, Tesla T4, `exit_reason=completed_all_processed_arms` at `2026-12-27T09:19:12Z`, `vm_stop_ok=true`, `vm_stop_verified=true`, `Active assignments: 0` on both `agroaudit` & `archlinux`).
- **Stability:** both arms `COMPLETED`, `graph_breaks=0`, `recompiles=0`, `overflow_skips=0`, `skipped_steps=0`, `dropped_fraction=0.0`, `max_abs_diff=0.0` (`all_bit_equal=true`), `BWT_maj = BWT_unp = 0.0`, `Δ_pinning = 0.0`.
- **Note:** Mission C confirmed `CL_frozen_routerfix_s0` is `NO-GO`, so Batch 3 ran without router-fix code. `CL_frozen_r64_s0` is an explicit diagnostic ceiling (**`33.85%` of core, exceeds ADR-0027 `15%` cap**).

| Arm | Order | `r (α)` | Active / % core | ADR-0027 15% | Frozen | `T3`/`final` `synth` skips | `BWT` (`Δ_pin`) | `T1` | `T2` | `T3` | `FW_RET` | `SYNTH` | `probes` (`fw_slot`) | `shift` (`fw_slot`) |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CL_frozen_s0` (ref) | `T1,T2,T3` | 16 (32) | 4 / `8.46%` | PASS | `[0,2,3]` | 0 | `0.0000` (`0.0`) | `1.3143` | `1.4240` | `1.4901` | `1.3808` | `5.8429` | `1.3240` (`1.2754`) | `1.3327` (`1.2984`) |
| `joint_4x` (ref, `n=3`) | interleaved | 16 (32) | 1 / `8.46%` | PASS | — | — | `-0.0322` | `1.2414` | `1.4289` | `1.4833` | `1.4013` | `5.7250` | `1.2750` | `1.2971` |
| `CL_frozen_rev_s0` | `T3,T2,T1` | 16 (32) | 3 / `6.35%` | PASS | `[0,1,2]` | `499` (`T1`)* | `0.0000` (`0.0`) | `1.3164 ± 0.0412` | `1.4269 ± 0.0686` | `1.4916 ± 0.0510` | `1.3953 ± 0.0410` | `6.2168 ± 0.0675` | `1.3112` (`1.2887`) | `1.3250` (`1.3102`) |
| `CL_frozen_r64_s0` | `T1,T2,T3` | 64 (128) | 4 / `33.85%` | **FAIL (ceiling)** | `[0,2,3]` | `0` (`T3`) | `0.0000` (`0.0`) | **`1.2341 ± 0.0413`** | **`1.4113 ± 0.0639`** | **`1.4568 ± 0.0532`** | **`1.3896 ± 0.0408`** | **`5.7238 ± 0.0584`** | `1.3459` (`1.2791`) | `1.3574` (`1.3034`) |

*(\*In `CL_frozen_rev_s0`, `T3` skipped `0` synth docs because nothing was frozen yet; `T2` landed on `slot 1` (`2,715` vs `387`), freezing `slot 1` at `end_T2` and skipping `499` `synth` docs / `510,976` tokens during the final stage `T1`, driving `synth BWT=+0.1543` and `SYNTH=6.2168`. `CL_frozen_r64_s0` had `max_share=0.4153`, `counts=[3159, 5980, 2407, 2854]`, `peak_vram_mib=1734.56`, `elapsed_s=2108.15`.)*

- **Batch 3 Verdicts:**
  - **Reverse Task-Order (`CL_frozen_rev_s0`):** **PASS on task-order symmetry & `BWT`** (`T1 +0.0021`, `T2 +0.0029`, `T3 +0.0015` vs forward `s0`, `BWT_maj = BWT_unp = Δ_pin = 0.0`); **EXPOSED 2nd instance of `slot 1` premature freeze (`2/4` CL runs: `s2` and `rev_s0`)** skipping `499` `synth` docs (`510,976` tokens) and pushing `SYNTH=6.2168` (`synth BWT=+0.1543`).
  - **`r=64` Diagnostic Ceiling (`CL_frozen_r64_s0`, ADR-0027 FAIL `33.85% > 15%`):** **beats `joint_4x` (`n=3`) on every task & `FW_RET` and matches `SYNTH`** (`T1 -0.0073`, `T2 -0.0176`, `T3 -0.0265`, `FW_RET -0.0117`, `SYNTH -0.0012`) with `BWT=0.0`, `Δ_pin=0.0`, `0` `T3` `synth` skips, and `probes_fw_slot=1.2791` (unpinned `probes=1.3459` widens as stronger `T3` specialization pulls probes into `slot 3`).
- **Batch 3 CU Ledger:** `2026-12-27T08:04:55Z` → `09:19:12Z`; balance `212.02 → 210.46 CU` (spent **`1.56 CU`**, `STOP_VERIFIED`).
- **Final Total Sprint Spend:** **`3.97 / 8.00 CU`** (`214.43 → 210.46 CU`; **`4.03 CU`** remaining under sprint cap; finished `26m 48s` before `09:46:00Z` hard stop).
- **Post-Sprint Remaining Headroom:** **`10.46 CU` above the `200.00 CU` hard floor** (`210.46 CU` final settled Paid balance).

---

## 2. Phase 5 Gap Matrix

| Gap | Current State / Verified Evidence | Phase 5 Target / Required Fix | Linked Issues / Prototypes |
|---|---|---|---|
| **1. `K>4` scaling & `s2`-style replay-slot freeze protection** | `dominant_task_slot_at_stage_end` froze `slot 1` in **`2/4` CL runs** (`s2`: skipped `451` `synth` / `1,114` `fw_replay` docs, `BWT=+0.0260`, `T2 +0.0960`, `SYNTH +0.1656`; `rev_s0`: skipped `499` `synth` docs / `510,976` tokens, `SYNTH=6.2168`, `synth BWT=+0.1543`). Scaling to `K>4` increases slot-collision probability without explicit replay-role protection. | Reserve dedicated replay/shared slot(s) or exclude dominant `fw_replay`/`synth` slots at freeze time; enforce dynamic birth/merge/prune under ADR-0027 cap before `K>4` runs. | Prototype: `select_freeze_slot_excluding_replay(...)` in `tools/benchmark_causal_router.py` (opt-in; zero change to production defaults). |
| **2. `package.py` resumability + per-expert AdamW moments** | Non-freeze path skips `zero_locked_grads` and leaves AdamW moments on locked pretrain rows (`#19`). `apply_adapter_package` writes raw physical rows when `slot_state` is absent and skips base/LoRA/split-layer checks (`#25`). `restore_proto_state_` retains stale nonzero `proto_mean` (`#26`). `load_adapter_bundle` omits `config.json` compatibility checks (`#27`). | Patch `#19` (P0) before any non-freeze run; harden `package.py` to reject/migrate missing `slot_state` and validate base SHA/LoRA/split-layer; persist/restore per-expert AdamW `(m, v)` states for resumable sleep cycles; zero `proto_mean` when omitted. | Issues `#19` (P0), `#25` (P1), `#26` (P2), `#27` (P2). |
| **3. CE ruler overlap & `n=3` statistical power** | `_split_slices` accepts `60,003 B` (`6,667 B` overlap on `3×20,000 B` instead of `80,003 B` disjoint minimum); `_overlap_guard` catches exact duplicates only (`#20`). Short blobs become 1-slice `SE=0.0` (`#22`). Separability gate samples with replacement (`#24`). With `n=3` slices, `comb_se ≈ 0.056–0.096 bpb` masks real `0.02–0.05 bpb` effects. | Fix `#20` (P0), `#22`, `#24`; move Phase 5 headline CE ruler to `n >= 16` strictly disjoint slices (requires `>= 16 × 20,001 + 20,000 = 340,016 B` at `20 KB/slice`, or `>= 16 × 4,097 + 4,096 = 69,648 B` at `4 KB/slice`) to shrink within-domain SE by `~2.3×` (`√(16/3)`). Also fix `#23` prereg SHA verification. | Issues `#20` (P0), `#22` (P1), `#23` (P1), `#24` (P1); Prototype: `validate_disjoint_slices` / `generate_disjoint_slices` in `tools/benchmark_causal_router.py`. |
| **4. Causal short-prefix & prose/OOD routing** | At `plen=64`, in-domain accuracy drops to `0.594–0.781` (`plen=512+` hits `1.000` on `T1–T3`). `TinyStories` probes sit deep inside `s3` (`margin=0.482–0.520`, **above** `T3_train=0.459` and `fw_retain_eval=0.181`). Heuristic threshold/centering `routerfix = NO-GO`. | Stop threshold hacking. Test **top-2 soft/residual blending** (e.g., always blend or gate with `fw`/shared expert `s1`, respecting ADR-0007 read-only wake) or a **multi-prefix / learned lightweight gating head** evaluated causally at `plen={64,128,256,512,1024}` on held-out prose/OOD. | Mission C `adr0006_router_anatomy.json`; Prototype: `evaluate_causal_prefixes` + `summarize_router_anatomy_json` in `tools/benchmark_causal_router.py`. |
| **5. `~1.7×` runtime overhead (`~2.0×` train-only)** | `CL_frozen` averages `2,171 s` vs `joint_4x` `1,282 s` (`1.693×` total incl. eval; `1.96–2.11×` train-only). Extra wall time comes from per-example routing/scatter across 4 expert slots, masked/frozen-slot step overhead, and per-stage evals. | Profile & batch routed microbatches by expert slot (bucketed GEMM / sorted dispatch) before scaling to `K=8–16` or `1200+` steps/task; track `tok/s` efficiency ratio (`CL / joint`) as a Phase 5 engineering gate (target `<= 1.35×`). | PR `#18` + Batch 1 timing ledger. |
| **6. Per-task rank/horizon & ADR-0027 15% cap** | `B2_COSINE_PROTO` allocates `8` resident experts (`16.93% > 15%`, `#21`). Batch 2 shows `T1_r16_1200_s0` closes `~80%` gap with **zero** extra params (`8.46%`), whereas `r=64` hits `110%` only by violating ADR-0027 (`16.93%` active / `33.85%` alloc). | Adopt ADR-0027 amendment: enforce **dual** accounting (`active_routed` AND `allocated_resident`), default to **horizon-before-rank** (`r=16`, `1,200` steps/task or dynamic compute), and evaluate `split_layer=8` (`696,320/expert`, `8` slots = `11.28%` PASS) for `K >= 8`. | Issue `#21` (P0); Draft: `docs/adr/ADR-0027-amendment-draft.md`. |
| **7. `E49` byte-embedding collapse (~57 unused bytes)** | `param/frontend.embedding.weight` (`256×640`) has `1,597 / 32,640` pairs `cos > 0.95` (`≈ C(57,2)=1,596`), `effective_rank_energy=6.40` (raw), `sv_top1_energy_frac=0.6994`. Low-byte / control / unused UTF-8 continuation bytes share collapsed representations. | Confirm whether collapse affects only unseen bytes or bleeds into OOD code/multilingual inputs; for any future Core-v2 pretraining/re-anchoring, add embedding-norm / isotropic regularization or explicit unused-byte init freeze (do **not** alter immutable `step061035` anchor retroactively). | Mission C `docs/diagnostics/adr0006_e49_isotropy.json`. |
| **8. Minor hygiene & reporting** | Truncated `--max-steps` `JOINT` identity (`#28`); stream bounds checks (`#29`); `ADRs 0019–0028` still `proposed`. | Bundle `#28` + `#29` into the P0/P1 bugfix PR; lock ADRs `0019–0028` after PR `#18` merges. | Issues `#28`, `#29`; Mission A `docs/repo_state_audit_2026-12-27.md`. |

---

## 3. Pre-Registered Phase 5 Experiment Table

Cost model grounded in live Paid-T4 actuals (`~0.75–0.85 CU/CL arm` at `~2,112–2,285 s`, `~0.46–0.49 CU/joint arm` at `~1,246–1,347 s`; Batch 1 pair = `1.20 CU`, Batch 2 3-arm Stage-1 = `1.21 CU`). Note: **`r=16, 1,200 steps/task`** (~`2×` training time on CL) is estimated at `~1.35–1.55 CU/CL arm` on T4.

### (a) Fits Inside Remaining Headroom Above `200.00 CU` Hard Floor (`10.46 CU` remaining; `210.46 CU` settled)

| ID | Hypothesis / Purpose | Arms | Prereq (0 CU) | Est. CU | Cumulative CU | Primary Pass/Fail Gate |
|---|---|---|---:|---:|---:|---|
| **P5-E1** | **Replay-slot freeze guard + `n=3` unconfounded replication (`r=16, 1,200` steps/task)** — verify `s2` failure disappears (`0` skipped `synth`/`fw_replay`) AND horizon closes `>= 65%` of `T1` gap across `T1→T2→T3` within ADR-0027 (`8.46%`). | `CL_frozen_guard_1200_{s0,s1,s2}` (3 CL arms @ ~`1.40 CU`) + `joint_4x_s0` ref check (or reuse `n=3` `joint_4x`) | Fix `#19`, `#20`, wire opt-in replay exclusion | **`4.20 CU`** | `4.20 CU` | `0` `T3` `synth`/`fw_replay` skips in `3/3` seeds; `BWT_maj = BWT_unp <= 0.005`; pooled `T1 <= 1.270` (`>= 60%` gap closed); ADR-0027 `PASS`. |
| **P5-E2** | **Soft Top-2 / Shared-Expert (`fw` `s1`) Residual Blending** — test whether wake-read-only blending with `s1` eliminates the `probes_eval` (`+0.0491`) & `probes_shift` (`+0.0373`) gap without hurting `T1–T3` or `SYNTH`. | `CL_frozen_guard_blend_{s0,s1}` (2 CL arms @ `~0.80 CU`, eval at `plen={64,128,256,512,1024}`) + `0-CU` offline sweep first | `benchmark_causal_router.py` + opt-in top-2/residual eval hook | **`1.60 CU`** | `5.80 CU` | `probes_eval <= 1.285` AND `probes_shift <= 1.305` (within `0.01 bpb` of `joint_4x`), with `T1/T2/T3` regression `<= +0.015 bpb` and `Δ_pinning <= 0.005`. |
| **P5-E3** | **Split-L8 (`696,320/expert`) `K=8` Resident Compliance Check** — verify ADR-0027-compliant `8`-slot allocation (`11.28% <= 15%`) matches L6 retention/acquisition quality on `T1→T2→T3`. | `CL_l8_guard_s0` + `CL_l8_guard_s1` (2 CL arms @ `~0.75 CU`) | `#21` dual-accounting fix | **`1.50 CU`** | `7.30 CU` | `allocated_pct_of_core <= 15.0%` (`11.28%`), `BWT_unp <= 0.005`, `T1–T3` mean within `+0.025 bpb` of L6 `CL_frozen`. |
| **P5-E4** | **High-Power `n>=16` Disjoint Eval + `E49` OOD Byte Sanity** — re-score existing HF adapters (`0.00 CU` on `rima`/Free T4) + 1 fresh `CL_frozen_guard_600_s2` seed check confirming `s2` fix at `600` steps matched-budget. | `CL_frozen_guard_600_s2` (1 CL arm @ `~0.80 CU`) + `0-CU` re-eval of HF bundles | `#20`, `#22`, `#24` fixed | **`0.80 CU`** | **`8.10 CU`** | `CL_frozen_guard_600_s2`: `BWT=0.0000`, `T2 <= 1.435` (reversing `1.5235`), `SYNTH <= 5.80` (vs `5.8501`). |

*(Total Tier (a) package: **`8.10 CU`**, leaving **`2.36 CU` safety buffer** above the `200.00 CU` hard floor!)*

### (b) Requires Explicit User Relaxation of the `200.00 CU` Floor

| ID | Hypothesis / Purpose | Arms | Est. CU | Incremental Below `200 CU` | Primary Pass/Fail Gate |
|---|---|---|---:|---:|---|
| **P5-E5** | **`K=8` Sequential Multi-Task Scale-Up (6 Tasks, `T1..T6`)** — test replay-slot exclusion, expert birth/merge/prune, and router scaling past `K=4` with `n=16` disjoint CE slices. | 3 CL arms (`split_layer=8`, ~`1.50 CU` each) + 2 `joint_8x` baselines (`~0.95 CU` each) | **`6.40 CU`** | `~-4.0 to -5.0 CU` (balance `~195–196`) | `BWT_unp <= 0.01`, `0` replay-slot freezes, `max_share < 0.45`, `CL` matches `joint_8x` within `0.03 bpb` on `T2..T6`. |
| **P5-E6** | **Per-Task `r=64` vs `r=16@1200` Matched-Wall-Time Ablation (`n=3` full 3-stage)** — establish clean statistical separation between rank scaling (requiring ADR-0027 waiver) vs horizon scaling (ADR-0027 compliant) across full `T1→T2→T3`. | 3 `CL_r64_600` (`~2.40 CU`) + 2 `joint_4x_r64` (`~1.00 CU`) + 1 `CL_r16_1200_s2` check (`~1.40 CU`) | **`4.80 CU`** | `~-8.8 to -9.8 CU` | Report full pareto curve `(bpb, params%, wall_s, CU)` with `n>=16` slice SEs. |
| **P5-E7** | **Core-v2 Pretraining Re-Anchor with `E49` Byte-Isotropy Fix + Slot-Bucketed Dispatch** — eliminate unused-byte collapse at source and verify `CL/joint` runtime ratio drops `1.69× → <= 1.35×`. | 1 Core-v2 short pretrain (`~8–15 CU`) + 2 CL/joint pairs (`~2.50 CU`) | **`10.50–17.50 CU`** | `~-19 to -27 CU` | `pairs>0.9 < 1.0%` on active bytes, `effective_rank_energy >= 30`, `CL/joint` runtime `<= 1.35×`. |

---

## 4. Top 2 Recommended Next Paid-CU Orders (Ready to Launch)

> [!IMPORTANT]
> Before launching either order, run a **`0-CU` prereq PR** fixing `#19`, `#20`, `#21` dual-accounting, and wiring the opt-in `--exclude-replay-slots-from-freeze` flag (referencing `select_freeze_slot_excluding_replay(...)` from `tools/benchmark_causal_router.py`), and verify `pytest` on `rima` + a `0-CU` Free-T4 `fp16-amp --compile` smoke.

### Order 1 — `P5-O1`: Replay-Slot Freeze Guard + Horizon-1200 Replication (`cap: 4.50 CU`, `watchdog: 4.20 CU`, `abort: 201.00 CU`)
- **Goal:** Fix the `1/3`-seed `s2` failure (`BWT=+0.0260`, `451` `synth` / `1,114` `fw_replay` skips) AND verify that `r=16, 1,200` steps/task closes `>= 60%` of the `T1` gap across `3` seeds inside ADR-0027 (`8.46%` allocated).
- **Exact CLI (per seed `S ∈ {0, 1, 2}`, exact sprint flags + prereq opt-in flag):**
  ```bash
  python tools/run_phase35_upcycle.py \
    --mode cl_eval --cl-arm B2_PROTO \
    --centered-l6-proto --proto-mean-source cl_train \
    --sim-threshold 0.20 --freeze-locked-slots \
    --exclude-replay-slots-from-freeze \  # prereq opt-in (uses select_freeze_slot_excluding_replay)
    --split-layer 6 --lora-rank 16 --alpha 32 \
    --steps-per-task 1200 --adapter-lr 3e-4 \
    --batch-size 8 --grad-accum 1 \
    --centroid-windows-per-file 256 --centroid-seed 0 \
    --max-eval-bytes 120000 --precision fp16-amp --compile \
    --seed $S --save-adapter \
    --hf-upload-repo bakali1/p4b-verify-scratch \
    --hf-upload-prefix phase5_sprint_dec27/p5_o1_guard_1200/s${S}/
  ```
- **Note on current flags:** All flags except `--exclude-replay-slots-from-freeze` already exist on `wip/phase5-sprint-dec27` (`16a67fc1`). Run on `s2` first (`~1.40 CU`) as an early gate: if `slot 1` is still frozen or `T2` regresses `> 0.03 bpb`, abort before `s0`/`s1`.
- **Pre-registered Pass/Fail Gates:**
  - **PASS:** `0` skipped `synth` and `fw_replay` docs in `T3` across `3/3` seeds; `BWT_maj = BWT_unp <= 0.005`; `Δ_pinning = 0.0000`; pooled `T1 <= 1.270` (`>= 60%` of `+0.0700` gap closed); `T2/T3/FW_RET/SYNTH` NULL vs `joint_4x` (`|diff| <= 0.025 bpb`); ADR-0027 `allocated_pct_of_core = 8.46% <= 15%`.
  - **FAIL:** Any seed freezes a dominant `fw_replay`/`synth` slot, OR `BWT_unp > 0.01`, OR pooled `T1 > 1.290`.

### Order 2 — `P5-O2`: Causal Soft Top-2 / `fw`-Expert Residual Blending (`cap: 2.00 CU`, `watchdog: 1.80 CU`, `abort: 201.00 CU`)
- **Goal:** Directly resolve the `probes_eval` (`+0.0491`, `z=+3.868`) & `probes_eval_shift` (`+0.0373`, `z=+1.915`) routing gap that Mission C proved **cannot** be fixed by threshold/centering hacks (`NO-GO`), while remaining strictly read-only at wake (ADR-0007).
- **Exact CLI (preflight `0-CU` offline sweep first via `tools/benchmark_causal_router.py`, then 2-seed Paid-T4 confirmation using saved `P5-O1` or `ADR-0006` adapters — zero retraining required if running eval-only, or 2 fresh `600`-step guard runs if retraining):**
  ```bash
  # Step A (0.00 CU, local rima): verify multi-prefix causal sweep & baseline anatomy
  python tools/benchmark_causal_router.py \
    --anatomy-json docs/diagnostics/adr0006_router_anatomy.json

  # Step B (Paid T4, <= 2.00 CU): 2-seed eval+train confirmation with opt-in blend
  python tools/run_phase35_upcycle.py \
    --mode cl_eval --cl-arm B2_PROTO \
    --centered-l6-proto --proto-mean-source cl_train \
    --sim-threshold 0.20 --freeze-locked-slots \
    --exclude-replay-slots-from-freeze \  # prereq opt-in
    --eval-soft-top2-fw-blend \           # prereq opt-in (wake read-only blend with s1)
    --split-layer 6 --lora-rank 16 --alpha 32 \
    --steps-per-task 600 --adapter-lr 3e-4 \
    --batch-size 8 --grad-accum 1 \
    --centroid-windows-per-file 256 --centroid-seed 0 \
    --max-eval-bytes 120000 --precision fp16-amp --compile \
    --seed $S --save-adapter \
    --hf-upload-repo bakali1/p4b-verify-scratch \
    --hf-upload-prefix phase5_sprint_dec27/p5_o2_soft_blend/s${S}/
  ```
- **Pre-registered Pass/Fail Gates:**
  - **PASS:** `probes_eval <= 1.285` AND `probes_shift <= 1.305` (closing `>= 75%` of the probe gap vs `joint_4x`), `T1/T2/T3/SYNTH` mean regression `<= +0.015 bpb`, `Δ_pinning <= 0.005`, `BWT_unp <= 0.005`.
  - **FAIL:** `probes_eval > 1.300`, OR any in-domain task (`T1/T2/T3`) regresses `> +0.025 bpb`.
- **Budget check:** `P5-O1 (4.50) + P5-O2 (2.00) = 6.50 CU`, fitting comfortably inside the settled **`10.46 CU`** remaining headroom (`210.46 CU` settled above `200.00 CU` hard floor) with **`3.96 CU` remaining** for `P5-E3` (`split_layer=8`) or `P5-E4` (`n>=16` guard check).
