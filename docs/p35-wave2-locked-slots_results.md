# Phase 3.5 Wave 2 — Locked-Slot Freezing Results (`p35-wave2-locked-slots`)

- **Branch:** `wip/p35-wave2-locked-slots` (branched from `origin/wip/p35-overnight-main` at `bf05984`, built on `ca77808`)
- **HF artifact namespace (exclusive):** `bakali1/p4b-verify-scratch/phase35_wave2_locked_slots/`
  - Wave 2a: `wave2a_cltrain_th020_frozen_s0/`
  - Wave 2b: `wave2b_phase35_th050_frozen_s0/`
- **Raw base anchor (immutable):** `phase3-window-final-step061035` (`sha256: 3003b015c73cc62e341d6933c1570c504f31b6ffa05cf34b19a9f2675e09dd7f`, 500M anchor; read-only `bakali1/tmt3-check-points`)
- **Pre-staged checkpoints (no CPT rebuild):**
  - `phase35_l6fix_stage/core_v2.npz` (`2d2c8290…`)
  - `phase35_l6fix_stage/core_v1_cpt_rebuilt.npz` (`074925f0…`)
- **Timebox (UTC):** `T0 = 2026-12-26T11:32:34Z`, GPU launch cutoff `14:47:34Z` (`T0+3h15m`), Hard GPU stop `15:32:34Z` (`T0+4h00m`), Final closeout `16:02:34Z` (`T0+4h30m`)
- **Budget Cap:** `5.50 CU` total (`3.00 CU` per wave; stop-before-2b if remaining cap `< 2.20 CU`; watchdog `201.00 CU`, hard balance floor `200.00 CU`)

---

## Stage 0 — Read-Only `SYNTH` & `_proto_idx` Audit (`0.00 CU`)

### Code Diff (`8f1dbb9` vs `ca77808`, `tools/run_phase4b_moe.py:1553-1560`)
In **both** `8f1dbb9` (`r3b`) and `ca77808` (`W1`), `evaluate_stage_moe` calls `cl_eval.score_synth_fact_eval(...)` **before** calling `_proto_eval_policy(..., corpus.synth_eval_file_bytes, device)`. Therefore:
- During `score_synth_fact_eval`, `stack.router._proto_idx` is **still set to the slot routed by `fw_retain_eval`**.
- `ca77808` fixed only the **logged** `synth_fact_eval.routed_expert` field (restoring `prev_idx` afterward) — it did **not** move `_proto_eval_policy` ahead of `score_synth_fact_eval`.
- Per the mission charter, eval-time routing (`probes_eval`, `probes_eval_shift`, `synth_fact_eval`) is left **unchanged** in Wave 2 for apples-to-apples comparison against `r3b` and `W1`.

### Verdict on `r3b` and `W1` `SYNTH` Results
1. **`r3b` (`8f1dbb9`) — REAL eval gap on slot `1`, NOT a stale `_proto_idx` artifact:**
   - In all 3 `r3b` arms, `fw_retain_eval` and `synth_fact_eval` (per `_record_proto_eval_routing`) routed to the **exact same slot** at every stage: `0` at `T0`, and `1` (`11/11` synth windows) at `after_T1`, `after_T2`, and `after_T3`.
   - Furthermore, all 3 arms routed virtually all `synth_train` docs into slot `1` (`T1`: `474–476`, `T2`: `469`, `T3`: `499`).
   - Thus `r3b`'s `after_T3` `core_v2` vs `core_v1_cpt` `SYNTH` gap (`5.899008 ± 0.053854` vs `6.173956 ± 0.053509`, Δ=`-0.274948 ± 0.075917`, `z=-3.622σ`) is genuine eval behavior on slot `1` (improving `-1.3303` vs `-1.0102` from `T0`).
2. **`W1` (`ca77808`) — CONFOUNDED on `core_v1_cpt` by stale `_proto_idx = 1`:**
   - In `W1` `core_v2` and `raw_base`, both `fw_retain_eval` and `synth_fact_eval` routed to slot `1` (`11/11`).
   - In `W1` `core_v1_cpt`, `synth_fact_eval` routed to slot **`2`** (`[0,0,11,0]`, logged accurately as `routed_expert=2` by `ca77808`), **but `score_synth_fact_eval` actually scored using stale `_proto_idx=1` from `fw_retain_eval`**!
   - `W1` `core_v1_cpt` routed only `57 / 72 / 3` (`132` total) `synth_train` docs to slot `1` (sending `420` to slot `0` in `T1` and `292 + 458 = 750` to slot `2` in `T2–T3`), versus `451 / 469 / 499` (`1419` total) to slot `1` in `core_v2`. That directly explains the inflated `W1` `core_v1_cpt` `SYNTH` score (`6.653049 ± 0.045493`, `z=-11.631σ` vs `core_v2`).

### Exact `r3b` and `W1` `SYNTH` Table (`status=MEASURED`, `n_queries=256`, `n_bytes=2073`; note: `se` key absent, `se_bpb` reported)

| Wave / Arm | Commit | `T0` `bpb ± se_bpb` | `after_T1` `bpb ± se_bpb` | `after_T2` `bpb ± se_bpb` | `after_T3` `bpb ± se_bpb` | `after_T3` `nats/byte` | Logged `routed_expert` | `eval_routing` `synth` (`fw`) | `synth_train` → slot `1` (`T1/T2/T3`) |
|---|---|---|---|---|---|---|---|---|---|
| `r3b` `core_v2` | `8f1dbb9` | `7.229323 ± 0.057821` | `6.059564 ± 0.053692` | `6.044856 ± 0.049590` | `5.899008 ± 0.053854` | `4.088881` | `1` | `1 [0,11,0,0]` (`1 [0,14,0,2]`) | `476 / 469 / 499` |
| `r3b` `core_v1_cpt` | `8f1dbb9` | `7.184173 ± 0.055546` | `6.181976 ± 0.052716` | `6.447604 ± 0.051087` | `6.173956 ± 0.053509` | `4.279460` | `1` | `1 [0,11,0,0]` (`1 [0,13,0,3]`) | `476 / 469 / 499` |
| `r3b` `raw_base` | `8f1dbb9` | `6.804921 ± 0.064058` | `6.049019 ± 0.056062` | `6.303278 ± 0.064278` | `6.116765 ± 0.062909` | `4.239819` | `1` | `1 [0,11,0,0]` (`1 [0,14,0,2]`) | `474 / 469 / 499` |
| `W1` `core_v2` | `ca77808` | `7.229323 ± 0.057821` | `6.004522 ± 0.054415` | `5.918073 ± 0.054833` | `5.818584 ± 0.055476` | `4.033135` | `1` | `1 [0,11,0,0]` (`1 [0,13,1,2]`) | `451 / 469 / 499` |
| `W1` `core_v1_cpt` | `ca77808` | `7.184173 ± 0.055546` | `6.315621 ± 0.048181` | `6.611540 ± 0.050828` | `6.653049 ± 0.045493` | `4.611542` | `2` (scored on `1`!) | `2 [0,0,11,0]` (`1 [0,13,1,2]`) | `57 / 72 / 3` |
| `W1` `raw_base` | `ca77808` | `6.804921 ± 0.064058` | `5.826420 ± 0.055070` | `6.015990 ± 0.061891` | `5.842694 ± 0.062378` | `4.049847` | `1` | `1 [0,11,0,0]` (`1 [0,14,1,1]`) | `457 / 469 / 499` |

### Pairwise `after_T3` `SYNTH` Diffs & Z-Scores (`SE = sqrt(se_a² + se_b²)`)

| Wave | Pair | `Δ bpb` | Combined `SE` | `z (σ)` | `|diff| > SE` | Interpretation |
|---|---|---:|---:|---:|---|---|
| `r3b` | `core_v2 - core_v1_cpt` | `-0.274948` | `0.075917` | `-3.622σ` | `True` | Real on slot `1` (both arms aligned) |
| `r3b` | `core_v2 - raw_base` | `-0.217757` | `0.082812` | `-2.630σ` | `True` | Real on slot `1` |
| `r3b` | `core_v1_cpt - raw_base` | `+0.057191` | `0.082588` | `+0.692σ` | `False` | Noise (`NULL`) |
| `W1` | `core_v2 - core_v1_cpt` | `-0.834465` | `0.071744` | `-11.631σ` | `True` | Confounded: `core_v1_cpt` scored on stale slot `1` (`132` synth docs vs `1419`) |
| `W1` | `core_v2 - raw_base` | `-0.024110` | `0.083478` | `-0.289σ` | `False` | Noise (`NULL`) |
| `W1` | `core_v1_cpt - raw_base` | `+0.810355` | `0.077205` | `+10.496σ` | `True` | Confounded: `core_v1_cpt` scored on stale slot `1` |

---

## Stage 1 — `--freeze-locked-slots` Semantics & Preflights (`0.00 CU`)

### Critical Slot-Locking Semantics (`fw_replay` Interaction Discovery)
Inspecting actual `r3b` and `W1` `proto.claims` and `source_routing` revealed that **naively freezing `stack.router.proto_locked` at stage end would catastrophically break Wave 2b (`r3b`)**:
- In **`r3b` (`phase35`, `th=0.50`)**, slot `1` is claimed during `T1` (`fw_replay` + `67–182` stray `T1` task docs) and locked in `router.proto_locked` at `end_stage("T1")`, **but `T2` then routes `3097–3099 / 3102` (99.9%) of its task docs to slot `1`!** Freezing all `proto_locked` slots after `T1` would freeze `T2` completely (`ACQUIRE[T2] ≈ 0`).
- In **`W1` (`cl_train`, `th=0.20`)**, slot `1` is `fw_replay`'s own active replay slot across all 3 stages (`T1`: `1151–1173`, `T2`: `1013–1143`, `T3`: `905–1023`).

Therefore, `--freeze-locked-slots` implements **dominant-task-slot freezing at stage end** (`policy: "dominant_task_slot_at_stage_end"`), leaving `router.proto_locked` (and all routing decisions) **100% unchanged** for an exact controlled ablation:
- After stage `S` completes, `dom_task = argmax(source_routing["task"])` is added to `frozen_slots` (initialized from `locked_slots`, i.e., pretrain slots `{0..k_pre-1}` for `B2_COSINE_PROTO`, empty `{}` for `B2_PROTO`).
- **`W1` (`cl_train`, `th=0.20`):** `T1` freezes `{0}` (`fw_replay` slot `1` stays trainable so `FW_RET` cannot stall); `T2` freezes `{0, 2}`; `T3` freezes `{0, 2, 3}`.
- **`r3b` (`phase35`, `th=0.50`):** `T1` freezes `{0}` (slot `1` stays trainable entering `T2`); `T2` freezes `{0, 1}` (**locks `T2`'s slot `1` right after `T2`**, blocking all `1628–1805` leaked docs in `T3`!); `T3` freezes `{0, 1, 3}`.

### Implementation Invariants (`src/tmt3/moe/experts.py`, `tools/run_phase35_upcycle.py`)
1. **Bit-exact AdamW immutability (`torch.equal`):** `stack.zero_locked_grads(frozen_slots)` zeroes locked-slot `.grad` rows via `index_fill_` *before* `clip_grad_norm_` (so leaked docs cannot skew unlocked grad clipping), AND `stack.protect_unselected(..., locked=frozen_slots)` / `stack.restore_unselected(optimizer)` snapshot & restore locked weights AND AdamW `exp_avg` / `exp_avg_sq` verbatim (neutralizing decoupled weight decay and primed momentum, even under fused CUDA AdamW).
2. **All-locked batch safety:** When `selected_union - frozen_slots` is empty, `_apply_freeze_step_guard` skips `unscale_`, `clip_grad_norm_`, and `step`, clears grads with `optimizer.zero_grad(set_to_none=True)`, and increments `all_locked_steps` (zero NaNs, zero div-by-zero, zero `GradScaler` state transitions, zero AdamW step increment).
3. **`torch.compile` compatibility:** All locking logic lives strictly outside the compiled `forward_model(...)` graph; no `requires_grad` toggles, no `no_grad` wrappers on `forward_model`, no tensor reallocation (`data_ptr` stable).
4. **Runtime verification:** Stage-end CPU snapshots verify `torch.equal` (`max_abs_diff == 0.0`) for every previously frozen slot at `T2` and `T3`, raising on any drift and logging results to `freeze_locked_slots.stage_checks`.
5. **Backwards compatibility:** Omitting `--freeze-locked-slots` preserves exact legacy prereg hashes and behavior. Eval routing (`probes_eval`, `probes_eval_shift`, `synth_fact_eval`) is untouched.

### Preflight Results (ALL PASSED — `0.00 CU`)
- **Commit:** `cbae9786644626974957109ff4512c1288c6a685` on `wip/p35-wave2-locked-slots` (pushed to `origin`).
- **Targeted `pytest`:** `tests/test_phase35_upcycle.py` + `tests/test_phase4b_moe.py` → **`79 passed`** (`0` failed, incl. new AdamW immutability with `wd=0.1` + primed momentum, all-locked batch skip, `W1`/`r3b` `fw_replay` semantics, mixed-rank `zero_locked_grads`, end-to-end tiny CL, prereg hash invariance).
- **Secrets check:** `bash tools/check_secrets.sh` → exit **`0`**.
- **`rima` MX150 FP32 smoke (`b2 × accum 4`, `--freeze-locked-slots`, real `phase4a` stream, 50M model):** PASS in `33.55s`, `peak_vram_mib=707.6`, `loss_step0_mean=5.569116`, `loss_all_locked=5.569325`, `frozen_slot0_bit_equal=true`, `frozen_slot0_max_abs_diff=0.0`, `slot1_updated_max_abs_diff=0.0003`, `all_locked_skipped=true`. *(Note: `tools/run_phase4_cl.py:243` enforces `--max-eval-bytes >= 80003` for disjoint CE slices; full eval suite verified on Free-Colab T4 below.)*
- **`rima` Free-Colab T4 `fp16-amp` + `torch.compile(fullgraph=True)` smoke (`0.00 CU`, PyTorch `2.14.1+cu130`):**
  - `FULLGRAPH_SMOKE_OK`: `fullgraph=true`, `graph_breaks=0`, `recompiles=0`, `recompiles_after_prime=0`, `overflow_skips=0`, `loss_finite=true`, `bit_equal_locked_slot0=true`, `max_abs_diff_locked_slot0=0.0`, `all_locked_step_skipped=true`, `scaler_scale=65536.0→65536.0`.
  - `T4_50M_SMOKE_OK` (full 50M `run_phase35_upcycle.py --mode cl_eval --cl-arm B2_PROTO --centered-l6-proto --proto-mean-source cl_train --sim-threshold 0.20 --freeze-locked-slots --steps-per-task 2 --max-steps 6 --max-eval-bytes 80100 --precision fp16-amp --compile`): `status=COMPLETED`, `prereg_hash=b2eb204c…`, `graph_breaks=0`, `recompiles=0`, `overflow_skips=0`, `skipped_steps=0`, `dropped_fraction=0.0`, `peak_vram_mib=1506.1`, `stage_losses={T1:1.0913, T2:1.1811, T3:1.1572}`, `stage_checks={T2: bit_equal/0.0, T3: bit_equal/0.0}`, `RETAIN={T1:0.0, T2:0.0, T3:0.0}`, `BWT=0.0`.
  - `rima` Free Colab cleanup: `colab sessions` empty, `GET /tun/m/assignments` = `{"assignments":[]}` (note: `ccu-info` cache lagged showing `assignmentsCount:1` at `0.00 CU` balance; will re-check at closeout).

---

## Stage 2 — Paid T4 Waves on `archlinux`

### Wave 2a (`p35-w2a-frozen-s0`, `cl_train`, `th=0.20`, `--freeze-locked-slots`, `seed=0`) — **COMPLETED**
- **Code SHA:** `cbae9786644626974957109ff4512c1288c6a685` (`wip/p35-wave2-locked-slots`)
- **HF prefix:** `bakali1/p4b-verify-scratch/phase35_wave2_locked_slots/wave2a_cltrain_th020_frozen_s0/` (`HF_SYNC_MANIFEST_VERIFIED count=9`, `upload_enabled=false`, `PREREG_X2_MATCH=3/3`)
- **Prereg hashes:** `core_v2` `20681e3754051d86…` | `core_v1_cpt` `0017e6be8d8b1f72…` | `raw_base` `f6f848a141b59f82…`
- **Runtime:** launched `12:55:45Z`, `vm_run_w2a.sh` finished `14:25:10Z` (`5169s`), `driver_w2a.log` exited `rc=0` (`elapsed_s=5439s`, `STOP_VERIFIED=true`, `EXIT_REASON=vm_all_done`).
- **Exact Routing Parity vs `W1`:** `core_v2`: `True` | `core_v1_cpt`: `True` | `raw_base`: `True` — **perfect controlled ablation** of `--freeze-locked-slots` with identical routing decisions.
- **Runtime Stability (all 3 arms):** `graph_breaks=0`, `recompiles=0`, `overflow_skips=0`, `skipped_steps=0`, `dropped_fraction=0.0`, `peak_vram_mib=1506.1`, `all_locked_steps_total=0`.
- **Runtime Immutability Proof (all 3 arms):** `policy="dominant_task_slot_at_stage_end"`, `frozen_slots_final=[0, 2, 3]` (`fw_replay` slot `1` left trainable), `zeroed_grad_rows={T1:0, T2:50400, T3:100800}`, `stage_checks={T2: all_bit_equal=true max_abs_diff=0.0, T3: all_bit_equal=true max_abs_diff=0.0}`.

#### Exact Wave 2a Results Table (vs `W1` unfrozen and `r3b` unfrozen references)

| Arm | `AGG` Counts (`max_share`) | `after_T3` Eval Routing (`purity`) | `BWT`* (vs `W1` / `r3b`) | `RETAIN` (`T1 / T2 / T3`) | `ACQUIRE` (`T1 / T2 / T3`) | `T1_eval` / `T2_eval` / `T3_eval` (`bpb ± se_bpb`) | `fw_retain` / `probes` / `shift` (`bpb ± se_bpb`, `ΔT0`) | `SYNTH` (`bpb ± se_bpb`, logged slot) | Gate 1 / 2 / 3 |
|---|---|---|---:|---|---|---|---|---|---|
| `W2a` `core_v2` | `[3224,5022,3015,3139]` (`0.3488`) | `T1→0 (1.0)`, `T2→2 (.9375)`, `T3→3 (1.0)`, `fw→1 (.8125)` | **`+0.000000`** (`+0.0339` / `+0.0226`) | **`0.0 / 0.0 / 0.0`** | `-0.1913 / -0.1924 / -0.0901` | `1.1929±0.0313` / `1.4146±0.0658` / `1.4156±0.0513` | `1.3871±0.0381 (-0.0027)` / `1.2439±0.0075 (+0.0348)` / `1.2569±0.0167 (+0.0313)` | `5.8188±0.0555` (`1`) | **PASS / PASS / NULL** |
| `W2a` `core_v1_cpt` | `[3762,4001,3553,3084]` (`0.2778`) | `T1→0 (1.0)`, `T2→2 (.875)`, `T3→3 (1.0)`, `fw→1 (.8125)` | **`+0.000000`** (`+0.0499` / `+0.0241`) | **`0.0 / 0.0 / 0.0`** | `-0.1886 / -0.1791 / -0.0952` | `1.2060±0.0327` / `1.4230±0.0659` / `1.4166±0.0510` | `1.3756±0.0404 (-0.0063)` / `1.2393±0.0077 (+0.0298)` / `1.2530±0.0171 (+0.0263)` | `6.6527±0.0455` (`2`, scored on `1`!) | **PASS / PASS** (null) |
| `W2a` `raw_base` | `[3159,5980,2407,2854]` (`0.4153`) | `T1→0 (.9375)`, `T2→2 (1.0)`, `T3→3 (1.0)`, `fw→1 (.875)` | **`+0.000000`** (`+0.0739` / `+0.0319`) | **`0.0 / 0.0 / 0.0`** | `-0.6650 / -0.1995 / -0.2244` | `1.3144±0.0427` / `1.4240±0.0679` / `1.4901±0.0538` | `1.3808±0.0406 (-0.0060)` / `1.3240±0.0084 (+0.0298)` / `1.3327±0.0136 (+0.0199)` | `5.8428±0.0624` (`1`) | **PASS / PASS** (anchor) |

*`BWT` uses file-majority `_proto_eval_policy`, **NOT** unpinned per-query eval.

#### Wave 2a Pairwise `after_T3` Significance (`SE = sqrt(se_a² + se_b²)`)

| Pair | `T1_eval` | `T2_eval` | `T3_eval` | `fw_retain` | `probes` | `shift` | `SYNTH` |
|---|---|---|---|---|---|---|---|
| `core_v2 - core_v1_cpt` | `-0.0131 (-0.29σ) NULL` | `-0.0084 (-0.09σ) NULL` | `-0.0010 (-0.01σ) NULL` | `+0.0115 (+0.21σ) NULL` | `+0.0046 (+0.43σ) NULL` | `+0.0039 (+0.16σ) NULL` | `-0.8339 (-11.62σ) CONFOUNDED`† |
| `core_v2 - raw_base` | `-0.1214 (-2.29σ) SIG` | `-0.0094 (-0.10σ) NULL` | `-0.0745 (-1.00σ) SIG` | `+0.0063 (+0.11σ) NULL` | `-0.0801 (-7.10σ) SIG` | `-0.0758 (-3.52σ) SIG` | `-0.0241 (-0.29σ) NULL` |
| `core_v1_cpt - raw_base` | `-0.1084 (-2.02σ) SIG` | `-0.0010 (-0.01σ) NULL` | `-0.0735 (-0.99σ) NULL` | `-0.0052 (-0.09σ) NULL` | `-0.0847 (-7.42σ) SIG` | `-0.0797 (-3.64σ) SIG` | `+0.8098 (+10.49σ) CONFOUNDED`† |

† Same stale `_proto_idx = 1` confound identified in Stage 0: `W2a` `core_v1_cpt` logged `routed_expert=2` while `score_synth_fact_eval` scored using `fw_retain_eval`'s slot `1` (`132` `synth_train` docs vs `1419` in `core_v2`).

#### Pre-Registered Gate Verdicts (Wave 2a)
- **Gate 1 (Stability & Anti-Collapse): PASS** — `4/4` active slots, `AGG max_share = 0.2778–0.4153 < 0.70`, distinct dominant slots (`T1→0`, `T2→2`, `T3→3`, `fw→1`), `0` graph breaks / recompiles / overflow skips / dropped tokens, and locked-slot weights verified bit-for-bit immutable (`max_abs_diff = 0.0`) at both `T2` and `T3`.
- **Gate 2 (Forgetting Mechanism): PASS** — `RETAIN[T1] = 0.0`, `RETAIN[T2] = 0.0`, `RETAIN[T3] = 0.0`, `BWT* = +0.000000` (file-majority `_proto_eval_policy`, **NOT** unpinned per-query eval) on ALL 3 arms (beating `r3b` `+0.0226/+0.0241/+0.0319` and `W1` `+0.0339/+0.0499/+0.0739`), with zero `ACQUIRE` or `FW_RET` regression (`fw_retain ΔT0 = -0.0027 / -0.0063 / -0.0060`).
- **Gate 3 (Matched-Null `core_v2` vs `core_v1_cpt`): STRICT `NULL`** — With cross-stage forgetting eliminated, `W1`'s tentative `-1.10σ` `T1_eval` difference (`-0.0460`) **vanished** to `-0.29σ` (`-0.0131`), confirming it was purely leakage-driven (`180` vs `39` leaked docs in `W1`). All 6 unconfounded `after_T3` metrics lie within `[-0.29σ, +0.43σ]`. `SYNTH` remains confounded by the unchanged eval-side `_proto_idx` bug (Stage 0).

### Wave 2b (`p35-w2b-frozen-s0`, `phase35`, `th=0.50`, `--freeze-locked-slots`, `seed=0`) — **SKIPPED**
- **Reason:** Per Leader Directive (`<= 14:00Z` 2a → 2b gate to preserve strict `15:30Z` hard GPU stop without cutting off an ~84-min 3-arm run mid-flight). Wave 2a completed at `14:25:10Z` (`14:28Z` settled) and timers coalesced to `15:21:55Z`. Scripts remain prepared and syntax-verified at `/tmp/p35_wave2b_phase35_th050_frozen_s0/` on `archlinux` for an immediate future session.

---

## CU Ledger

| Item | Machine / Account | Start | Post-Stop / Settled | CU Spent | Cap Check | Stop Proof |
|---|---|---:|---:|---:|---|---|
| Stage 0 audit + Stage 1 pytest & MX150 smoke | `rima` local | `0.00 CU` | `0.00 CU` | `0.00 CU` | PASS | N/A |
| Stage 1 Free-Colab T4 preflight (`rima-w2-preflight`) | `rima` Free Colab | `0.00 CU` | `0.00 CU` | `0.00 CU` | PASS (free) | `Active assignments: 0`, `0.00/hr`, empty `sessions` |
| **Wave 2a** (`p35-w2a-frozen-s0`, `cbae9786…`) | `archlinux` Paid T4 | `223.55 CU` | `221.57 CU` | **`1.98 CU`** | PASS (`<= 3.00` wave, `<= 5.50` total) | `STOP_VERIFIED=true`, `driver_rc=0`, `Active assignments: 0` |
| Wave 2b (`p35-w2b-frozen-s0`) | `archlinux` Paid T4 | — | — | `0.00 CU` | SKIPPED (`<= 14:00Z` gate) | Never launched |
| **MISSION TOTAL** | | `223.55 CU` | **`221.57 CU`** | **`1.98 CU` / `5.50 CU`** | **PASS (`> 200.00` floor)** | **Both `rima` & `archlinux`: `Active assignments: 0`, `0.00/hr`, no units** |

---

## Incidents & Hygiene
- `rima` experienced a host poweroff at `12:16:07Z` during an initial uncompiled MX150 smoke (which was stalling on uncompiled `probes_eval`); recovered cleanly, re-armed timers, and ran a fast 33.55s 50M MX150 FP32 smoke + full T4 `fullgraph=True` & 6-step 50M `cl_eval` smoke on Free Colab (`0.00 CU`).
- OpenCode free models (`deepseek-v4.1-flash-free`, `muse-ember-1.1-free`) hit the account-wide free usage limit on `archlinux`; switched remote recon/prep/launch/verification delegates to `antigravity` / `gemini-helium` (not on the banned list).
- `rima` Free Colab `ccu-info` briefly cached `assignmentsCount:1` right after stop while `/tun/m/assignments` returned `[]`; confirmed cleared to `Active assignments: 0`, `Usage rate: 0.00/hr` at `15:22:11Z`.
- Wave 2a completion timers (`~13:34Z`, `~14:21Z`) coalesced to `15:21:55Z`; Wave 2a itself completed cleanly on its own at `14:25:10Z` (`driver_rc=0`, `STOP_VERIFIED=true`, `HF_SYNC_MANIFEST_VERIFIED count=9`).
- **Git / HF hygiene:** Only `wip/p35-wave2-locked-slots` pushed to `origin` (NO PR, NO merge, NO push to `main`). Existing HF prefixes and `bakali1/tmt3-check-points` untouched. `archlinux` main repo untouched.

---

## Recommended Next Options (Max 2)
1. **Option 1 (Immediate, ~`2.0 CU` / ~`84 min`):** Run **Wave 2b** (`phase35`, `th=0.50`, `--freeze-locked-slots`, seed=0 — scripts already prepared at `/tmp/p35_wave2b_phase35_th050_frozen_s0/` on `archlinux`) **plus** move `_proto_eval_policy` *before* `score_synth_fact_eval` (and optionally fix `probes_eval` / `probes_eval_shift` routing so they don't hit `T3`'s slot `3`).
2. **Option 2 (Confirmation, ~`2.0 CU` / ~`84 min`):** Run **seed-1 confirmation** of Wave 2a (`cl_train`, `th=0.20`, `--freeze-locked-slots`) with the eval-side `synth_fact_eval` `_proto_idx` bug fixed, confirming `BWT = 0.000` and testing whether `core_v2` vs `core_v1_cpt` remains strict `NULL` across seeds.
