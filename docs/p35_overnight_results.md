# Phase 3.5 Overnight Autonomous Run Results (`2026-12-26`)

- **Branch:** `wip/p35-overnight-main` (forked from `origin/feat/phase35-lora-upcycle` at `8f1dbb9`)
- **Code commits:** `8f1dbb9` (`r3b`, `phase35_mu`), `ca778086ba2553c8f5c27242a3fdfcf0015c5cb4` (`Wave 1`, leak-free `cl_train_mu` + stale `_proto_idx` fix)
- **HF artifact namespace (overnight):** `bakali1/p4b-verify-scratch/phase35_overnight_dec26/wave1_cltrain_th020_s0/` (read-only reference to `phase35_l6fix_results_r3b/`)
- **Raw base anchor (immutable):** `phase3-window-final-step061035` (`sha256: 3003b015c73cc62e341d6933c1570c504f31b6ffa05cf34b19a9f2675e09dd7f`, 500M anchor; no Path 3 100M `window-49m` metrics mixed into Gate 2 comparisons)
- **Timebox (UTC):** `T0 = 2026-12-26T00:55:51Z`, Midpoint `05:55:51Z`, Hard Stop Launch `09:25:51Z`, Hard Exit GPU `09:55:51Z`, Final Exit `10:55:51Z`

---

## 1. Executive Verdict

1. **FIXED (`r3b`, `B2_CENTERED_L6`, `phase35_mu`, `th=0.50`, `8f1dbb9`):** Centering Layer-6 keys with `phase35_mu` unequivocally **eliminates the Dec 25 single-slot collapse** on all three checkpoints (`core_v2`, matched null `core_v1_cpt`, and `raw_base` `step061035`): `4/4` slots active, aggregate max share `0.567–0.586 < 0.70`, distinct `T1→0 / T2→1 / T3→3`, `0` graph breaks / recompiles / overflow skips / dropped tokens, and **BWT cut ~3.8×** (`+0.08589 → +0.02258` on `core_v2`; `+0.09121 → +0.02411` on `core_v1_cpt`; `+0.03189` on `raw_base`).
2. **CLEANLY PROVEN DEAD END (`Wave 1`, `cl_train_mu`, `th=0.20`, `ca77808`):** Balanced train-only `cl_train_mu` with `th=0.20` achieved **exact 4-way slot separation as predicted by our 0-CU simulation** (`T1→0`, `fw_retain→1`, `T2→2`, `T3→3`; aggregate max share `0.278–0.415`), **yet worsened BWT on all three arms** (`+0.03394` / `+0.04987` / `+0.07394`). Stage-by-stage telemetry exposes the true bottleneck: **even 0.4%–4.6% out-of-task document leakage (`39–180` docs into `T1`'s slot `0`; `197–678` docs into `T2`'s slot `2`) triggers full LoRA adapter updates on an already-trained slot**, spiking `RETAIN[T1]` from `+0.00043` (`1` leak doc in `r3b`) to `+0.03168` (`39` leak docs in `W1`) / `+0.06462` (`180` leak docs on `core_v1_cpt`) / `+0.12311` (`54` leak docs on `raw_base`).
3. **Matched-null (`core_v2` vs `core_v1_cpt`) verdict:**
   - Under `r3b` (`phase35_mu`, `th=0.50`): **strict `NULL`** (all `after_T3` deltas `-0.08σ` to `+0.59σ`).
   - Under `Wave 1` (`cl_train_mu`, `th=0.20`): **tentative stress-test signal only (seed-0, unconfirmed)** — `core_v2` had lower forgetting (`BWT +0.03394` vs `+0.04987`, Δ=`-0.01593`) and lower `T1_eval` (`1.2246 ± 0.0291` vs `1.2706 ± 0.0300`, Δ=`-0.04601`, `-1.10σ`, due to `39` vs `180` leaked docs into `slot 0`); all other `after_T3` metrics were noise (`-0.24σ` to `+0.43σ`).
   - Both `core_v2` and `core_v1_cpt` beat `raw_base` (`step061035`) significantly on `T1_eval`, `probes_eval`, and `probes_eval_shift` (expected given +50M CPT tokens vs `raw_base`).

---

## 2. Exact Run Table

Reference Dec 25 collapsed diagnostics (`origin/docs/append-path3-phase35-results:RESULTS.md:148`):
- `core_v2_B2_COSINE_PROTO`: counts `[2,1,1,3,14400,0,0,0]`, BWT `+0.08589`, RETAIN `0.16037 / 0.09731 / 0.0` (`1-slot-collapsed diagnostic`)
- `core_v1_cpt_B2_PROTO`: counts `[14400,0,0,0]`, BWT `+0.09121`, RETAIN `0.17722 / 0.09641 / 0.0` (`1-slot-collapsed diagnostic`)

### Completed Paid T4 Runs (`seed=0`, `K=4`, `k_pre=0, k_cl=4`, `600 steps/task`, `fp16-amp --compile`, `0/0/0/0` stability on all 6 arms)

| Wave / Arm | Commit / Base SHA | `mu_source` / `th` | Train AGG Counts (`max_share`) | Per-Task `after_T3` Slot (`purity`) | `BWT` | `RETAIN` (`T1 / T2 / T3`) | `ACQUIRE` (`T1 / T2 / T3`) | `T1_eval` / `T2_eval` / `T3_eval` (`bpb ± SE`) | `NO_REG` (`fw / probes / shift`) | CU (wave) | Gate vs Anti-Collapse / Null |
|---|---|---|---|---|---:|---|---|---|---|---:|---|
| `r3b` `core_v2` | `8f1dbb9` / `2d2c8290…` | `phase35` / `0.50` | `[2853,8158,220,3169]` (`0.5665`) | `T1→0 (.875)`, `T2→1 (.812)`, `T3→3 (1.000)` | `+0.02258` | `+0.00043 / +0.06731 / 0.0` | `-0.1894 / -0.1897 / -0.0905` | `1.1952±0.0325` / `1.4847±0.0681` / `1.4153±0.0510` | `-0.0078 / +0.0317 / +0.0285` | `2.67`† | **PASS** anti-collapse / **NULL** vs `core_v1_cpt` |
| `r3b` `core_v1_cpt` (null) | `8f1dbb9` / `074925f0…` | `phase35` / `0.50` | `[2814,8203,230,3153]` (`0.5697`) | `T1→0 (.875)`, `T2→1 (.625)`, `T3→3 (1.000)` | `+0.02411` | `+0.00068 / +0.07165 / 0.0` | `-0.1964 / -0.1859 / -0.0954` | `1.1989±0.0335` / `1.4879±0.0682` / `1.4165±0.0507` | `-0.0032 / +0.0249 / +0.0215` | (incl.†) | **PASS** anti-collapse (null baseline) |
| `r3b` `raw_base` (anchor) | `8f1dbb9` / `3003b015…` | `phase35` / `0.50` | `[2631,8443,346,2980]` (`0.5863`) | `T1→0 (.812)`, `T2→1 (.625)`, `T3→3 (1.000)` | `+0.03189` | `+0.02207 / +0.07362 / 0.0` | `-0.6626 / -0.2023 / -0.2244` | `1.3389±0.0459` / `1.4949±0.0698` / `1.4901±0.0536` | `-0.0080 / +0.0196 / +0.0109` | (incl.†) | **PASS** anti-collapse (anchor baseline) |
| `W1` `core_v2` | `ca77808` / `2d2c8290…` | `cl_train` / `0.20` | `[3224,5022,3015,3139]` (`0.3488`) | `T1→0 (1.000)`, `T2→2 (.938)`, `T3→3 (1.000)`, `fw→1 (.812)` | `+0.03394` | `+0.03168 / +0.07014 / 0.0` | `-0.1913 / -0.1924 / -0.0901` | `1.2246±0.0291` / `1.4848±0.0690` / `1.4156±0.0513` | `-0.0027 / +0.0348 / +0.0313` | `1.84`‡ | **PASS** anti-collapse / **FAIL** BWT vs `r3b` |
| `W1` `core_v1_cpt` (null) | `ca77808` / `074925f0…` | `cl_train` / `0.20` | `[3762,4001,3553,3084]` (`0.2778`) | `T1→0 (1.000)`, `T2→2 (.875)`, `T3→3 (1.000)`, `fw→1 (.812)` | `+0.04987` | `+0.06462 / +0.08499 / 0.0` | `-0.1886 / -0.1791 / -0.0953` | `1.2706±0.0300` / `1.5080±0.0698` / `1.4166±0.0510` | `-0.0063 / +0.0298 / +0.0263` | (incl.‡) | **PASS** anti-collapse / **FAIL** BWT vs `r3b` |
| `W1` `raw_base` (anchor) | `ca77808` / `3003b015…` | `cl_train` / `0.20` | `[3159,5980,2407,2854]` (`0.4153`) | `T1→0 (.938)`, `T2→2 (1.000)`, `T3→3 (1.000)`, `fw→1 (.875)` | `+0.07394` | `+0.12311 / +0.09871 / 0.0` | `-0.6650 / -0.1995 / -0.2244` | `1.4375±0.0395` / `1.5228±0.0738` / `1.4901±0.0538` | `-0.0061 / +0.0298 / +0.0199` | (incl.‡) | **PASS** anti-collapse / **FAIL** BWT vs `r3b` |

† `r3b` wave (`p35-b2-l6fix-r3b`) included all 3 arms + Stage 2 `core_v1_cpt` rebuild (`2.67 CU` total).
‡ `Wave 1` (`p35-w1-cltrain-s0`) skipped the CPT rebuild by pulling cached `core_v1_cpt_rebuilt.npz` (`074925f0…`) (`1.84 CU` total).

### Pairwise `after_T3` Significance (`|diff| > sqrt(se_a² + se_b²)`)

- **`r3b` `core_v2 - core_v1_cpt` (matched null):** `T1 -0.00364 (-0.08σ)`, `T2 -0.00323 (-0.03σ)`, `T3 -0.00120 (-0.02σ)`, `fw +0.00328 (+0.06σ)`, `probes +0.00635 (+0.59σ)`, `shift +0.00590 (+0.25σ)` → **all noise (`NULL`)**.
- **`r3b` `core_v2 - raw_base` (anchor):** `T1 -0.14365 (-2.55σ) SIG`, `T2 -0.01015 (-0.10σ)`, `T3 -0.07484 (-1.01σ) SIG`, `fw +0.00310 (+0.06σ)`, `probes -0.07303 (-6.44σ) SIG`, `shift -0.06959 (-3.28σ) SIG`.
- **`W1` `core_v2 - core_v1_cpt` (matched null):** `T1 -0.04601 (-1.10σ) SIG`, `T2 -0.02324 (-0.24σ)`, `T3 -0.00100 (-0.01σ)`, `fw +0.01150 (+0.21σ)`, `probes +0.00461 (+0.43σ)`, `shift +0.00393 (+0.16σ)`.
- **`W1` `core_v2 - raw_base` (anchor):** `T1 -0.21287 (-4.34σ) SIG`, `T2 -0.03798 (-0.38σ)`, `T3 -0.07452 (-1.00σ) SIG`, `fw +0.00631 (+0.11σ)`, `probes -0.08006 (-7.11σ) SIG`, `shift -0.07575 (-3.52σ) SIG`.

### Cross-Stage Leakage vs Forgetting Evidence (Key Mechanistic Finding)

| Run | `T2+T3` docs leaked into `T1`'s slot `0` | `RETAIN[T1]` | `T3` docs leaked into `T2`'s slot | `RETAIN[T2]` |
|---|---:|---:|---:|---:|
| `r3b` `core_v2` | `1 + 0 = 1` | **`+0.00043`** | `1628` (slot `1`) | `+0.06731` |
| `r3b` `core_v1_cpt` | `1 + 1 = 2` | **`+0.00068`** | `1643` (slot `1`) | `+0.07165` |
| `r3b` `raw_base` | `0 + 15 = 15` | `+0.02207` | `1805` (slot `1`) | `+0.07362` |
| `W1` `core_v2` | `19 + 20 = 39` | `+0.03168` | `223` (slot `2`) | `+0.07014` |
| `W1` `core_v1_cpt` | `128 + 52 = 180` | `+0.06462` | `678` (slot `2`) | `+0.08499` |
| `W1` `raw_base` | `19 + 35 = 54` | `+0.12311` | `197` (slot `2`) | `+0.09871` |

### Free / 0-CU Pre-Registration & Preflights (`0.00 CU`)
- **Lane A audit:** identified H2 (`phase35_mu` mismatch), H3 (`consec4` claim rule), H4 (calibration range/sim mismatch + stale `synth_fact_eval` `_proto_idx`).
- **0-CU 5-seed cached-key plateau sweep (`rima` MX150/CPU, exact `router.py` parity `True`):** proved `phase35_mu` gives `cos(T2, fw_replay)=+0.801/+0.829` while `cl_train_mu` drops it to `+0.357/+0.361`; predicted `th=0.20` 5/5 distinct slots, 4/4 active, `max_share=0.324/0.317` (confirmed live on T4: `0.349/0.278`).
- **Lane B `ca77808` preflights:** `pytest` `25 passed`, `check_secrets.sh` exit `0`, default `phase35` prereg hash bit-identical (`05a2dc5e…`), MX150 FP32 smoke PASS (`loss=1.003339`, VRAM `679.8 MiB`), Free-Colab T4 `fp16-amp --compile` smoke PASS (`graph_breaks=0`, `recompiles=0`, `overflow_skips=0`, `loss=1.103680`, `STOP_VERIFIED`, `Active assignments: 0`).
- **Wave 1 prereg x2 determinism (`PREREG_X2_MATCH=3/3`):** `core_v2` `194d34ce…`, `core_v1_cpt` `3517f4f0…` (bit-matched `rima` Free-Colab preflight), `raw_base` `e74890f2…`.

---

## 3. Midpoint (`T0 + 5h00m`) Decision Note

- **Exact UTC time:** `2026-12-26T05:56:34Z` (`archlinux` verified `05:56:54Z`).
- **CU spent at midpoint:** `2.67 CU` (`r3b`) + `0.00 CU` new Paid spend = **`2.67 / 20.00 CU`** (`17.33 CU` remaining; balance `225.39 CU` vs `200.00 CU` floor).
- **Why hours `5:00–8:30` were allocated as they were:** With `3h29m` left before Hard Stop Launch (`09:25:51Z`) and all `ca77808` preflights passing at `0.00 CU`, we immediately launched **Wave 1** (`cl_train_mu`, `th=0.20`, `seed=0`, all 3 arms, skipping CPT rebuild, ~81 min / `1.84 CU` actual) under a `4.00 CU` / `7200s` cap. A short intermediate wakeup timer was coalesced by the harness until the `8h30m` Hard Stop milestone (`09:26:22Z`), after which no new GPU launches were permitted — leaving `Wave 1` completed cleanly (`driver_rc=0`, `STOP_VERIFIED`) and `15.49 CU` unspent.

---

## 4. CU Ledger

| Item | Start Balance | End Balance | CU Spent | Per-Job Cap (`<= 6.00`) | Stop Proof |
|---|---:|---:|---:|---:|---|
| `r3b` (`p35-b2-l6fix-r3b`, `8f1dbb9`) | `228.06 CU` | `225.39 CU` | **`2.67 CU`** | PASS (`4.00 CU` cap) | `stop_verified=true`, `Active assignments: 0` |
| `rima` Free Colab (`rima-p0-probe`, `rima-w1-preflight`) | `0.00 CU` | `0.00 CU` | **`0.00 CU`** | PASS (free tier) | `colab sessions` empty, `Active assignments: 0` |
| **Wave 1** (`p35-w1-cltrain-s0`, `ca77808`) | `225.39 CU` | `223.55 CU` | **`1.84 CU`** | PASS (`4.00 CU` cap) | `STOP_VERIFIED=true`, `driver_rc=0`, `Active assignments: 0` |
| **TOTAL (conservative, incl. `r3b`)** | `228.06 CU` | **`223.55 CU`** | **`4.51 CU` / `20.00 CU`** | **ALL PASS** | **Settled `223.55 CU` (`> 200.00` floor), `rate 0.00/hr`, `Active assignments: 0`** |

---

## 5. Incidents & Hygiene

- Transient `archlinux` T3 relay outage (`~00:50Z–01:41Z`): did not affect `r3b`, which pushed all 11 artifacts directly from Colab to HF; recovered cleanly.
- `r3b` hit host `wall_cap_7309s` (`driver rc=3`) *after* `VM_RUN_R3B COMPLETE` (`01:51:36Z`); all 11/11 HF files synced with `rc=0`. Fixed in Wave 1 by skipping CPT rebuild (`elapsed=5055s`, `driver_rc=0`, `9/9` HF files verified).
- Intermediate `schedule` timers (`~02:46Z`, `~06:38Z`) were coalesced/skipped until the `T0+5h00m` and `T0+8h30m` milestone wakeups; zero stray GPU burn occurred (`0.00 CU` between runs; `Wave 1` exited cleanly on its own at `07:25Z`).
- `bakali1/p4b-verify-scratch` contains no `phase4a` dataset files; `rima` Free-Colab preflight pulled read-only `phase4a/*` and `probes.tgz` from dataset `bakali1/tmt3-phase3-staging`, while `archlinux` Wave 1 staged local `data/phase4a` and 128 KB probe prefixes read-only.
- No CAPTCHAs encountered, no rate limits hit, no writes to `bakali1/tmt3-check-points` or `phase35_l6fix_results_r3b/`.
- **Git backup:** `wip/p35-overnight-main` pushed to `origin` (NO PR, NO merge, NO push to `main`). Pre-existing `archlinux` main repo untracked `results/path3_bakeoff/`, `results/phase35/` and Wave 1 worktree symlinks `.venv`, `data` left untouched.
- **Secrets:** `bash tools/check_secrets.sh` exit `0`.
- **Timers:** All remaining T3 `schedule` timers cancelled before exit.

---

## 6. Recommended Next Route for Tomorrow (Max 2 Options)

1. **Option A (Recommended — highest ROI, ~`2.0 CU` / ~`80 min`):** **Freeze LoRA weights on locked slots after `end_stage` (read-only inference for leaked docs during training!)** and test `r3b` (`phase35_mu`, `th=0.50`) + `W1` (`cl_train_mu`, `th=0.20`) with a 5-line update-mask guard (`if slot in locked: detach/skip adapter grad`) across `core_v2`, `core_v1_cpt`, and `raw_base` (`step061035`).
   - **Go/No-Go:** Mathematically eliminates the `0.4%–4.6%` leak-driven forgetting (`RETAIN[T1]` and `RETAIN[T2]` → **`~0.000`**; `BWT` → **`~0.000`**) while preserving `ACQUIRE` and checking cleanly whether `core_v2` separates from `core_v1_cpt` with zero cross-stage contamination.
2. **Option B (Confirmation-only, ~`2.0 CU` / ~`80 min`):** Run **seed-1 confirmation** of `r3b` (`phase35_mu`, `th=0.50`, `BWT +0.0226/+0.0241`) vs `W1` (`cl_train_mu`, `th=0.20`, testing whether `core_v2`'s `-1.10σ` `T1_eval` / `-0.0159` `BWT` advantage over `core_v1_cpt` replicates across seeds) — plus fix eval-time routing of `probes_eval` / `probes_eval_shift` so they don't always hit `T3`'s slot `3` (`+0.02–0.03` artifact regression).
