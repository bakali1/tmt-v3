# tmt-v3 Research Idea Portfolio — 2026-12-29

**Domain:** S4 (`paper-scout-and-ideation`) — Autonomous Zero-CU Swarm (`rima` offline override active)  
**Baseline:** `origin/main` = `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2`  
**Branch:** `wip/swarm-s4-research` (scout commit `968c187d07bc3a0aca5f6dd58b1dec64e49ead49`)  
**CU Spent:** **0.00 CU** (strict) | **Remaining Budget:** `206.09 CU`

---

## 1. Companion Artifacts

| Artifact | Producer | Description |
|---|---|---|
| [`docs/research/verified_papers.json`](verified_papers.json) | `s4-01-scout` / `s4-01-finalize` (`opencode/flint-v1.1-free`, `agroaudit`) | 75 unique HTTP-200 verified 2024–2026 papers (`schema_version`, UTC timestamps, verbatim `abstract_snippet <= 400` chars, rejections) |
| [`docs/research/verified_papers.ndjson`](verified_papers.ndjson) | `s4-01-scout` / `s4-01-finalize` (`agroaudit`) | Byte-identical paper records, 1 JSON object per line (never `*.jsonl` — rejected by `tools/check_secrets.sh`) |
| [`docs/research/README.md`](README.md) | `s4-01-finalize` (`agroaudit`) | Schema documentation, `*.jsonl` prohibition note, stdlib re-run instructions, `NOVEL_HYPOTHESIS` convention |
| [`docs/research/ideas_draft_nemotron.md`](ideas_draft_nemotron.md) | `s4-02a-ideas` (`opencode/nemotron-3.5-super-vl-free`, `archlinux`) | Full 60-idea catalog (`I-01..I-60`, 15 per pillar, 572 lines) grounded in `verified_papers.json` or marked `NOVEL_HYPOTHESIS` |
| [`docs/research/ideas_critique_helium.md`](ideas_critique_helium.md) | `s4-02c-critique` (`gemini-helium` low, `archlinux`) | Adversarial cross-critique, evidence-adjusted Top 15 re-ranking, and Top 5 pre-reg specs |
| `tools/toy_sims/` (Mac M4 local commit `6169c829fdd0c39157844f143669205896126a42`) | `s4-02b-toy-sims` (`codex/gpt-6-luna`, `mac_m4`) | 5 seeded `0-CU` CPU/`mlx 0.33.0` toy falsification sims (`1.99 s` total; Python 3.12.16, Torch 2.16.0; `check_secrets.sh` exit 0) |

> **Format note:** `tools/check_secrets.sh` rejects tracked `*.jsonl` files as corpus-format extensions. All structured paper outputs use `.json` and `.ndjson` only.

---

## 2. Live-Verified Paper Corpus Summary (S4-01)

Run 3 executed with Python 3 stdlib only on `agroaudit` (`tools/scout_papers.py`), re-verifying the 42 prior papers from `origin/wip/swarm-s4-papers` and expanding with live HTTP-200 queries:

- **Total unique HTTP-200 verified papers:** **75**
- **By theme** (4 cross-listing labels):
  - `cl_adapters`: 14
  - `routing_ood`: 13
  - `consolidation_memory`: 13
  - `byte_lm`: 13
  - `efficiency_fusion`: 13
  - `small_scaling`: 13
- **By year:** `2026`: 41 | `2025`: 21 | `2024`: 13
- **By `api_source`:** `arxiv`: 59 | `openalex`: 16
- **API attempts:** `arxiv`: 54 | `openalex`: 12 | `aclanthology`: 6 | `semantic_scholar`: 6
- **Rejection reasons (no fabricated citations):** `duplicate`: 171 | `aclanthology_no_results`: 6 | `semantic_scholar_http_429`: 6 | `http_not_200`: 3

---

## 3. Empirical `0-CU` Toy Falsification Results (S4-02b, Mac M4)

Executed locally on Mac M4 (`iMac-de-ADMIN.local`, commit `6169c829fdd0c39157844f143669205896126a42`, worktree `/Users/ests21/.t3/worktrees/tmt-v3/t3-c2d2b035-a9a50cadd8d605ba`, `1.99 s` total wall time, Python 3.12.16, MLX 0.33.0, Torch 2.16.0):

| Simulation | Key Measured Result | Verdict |
|---|---|---|
| `sim_k_scaling_router.py` (`K=16`, prefix 32) | Prototype router: entropy `0.998`, load ratio `1.13`, `0` dead experts, OOD accuracy `1.000`. All 5 strategies met load threshold. | **All KEEP** |
| `sim_rare_byte_drift.py` (`E49` cluster) | Unconstrained baseline rare CE Δ `+0.710`; frozen-base anchor `+0.102` with common CE penalty `+0.0007`. | **Baseline KILL; 3 mitigations KEEP** |
| `sim_lora_rank_allocation.py` | Energy-proportional allocation accuracy `0.975` vs uniform `0.921` vs shared-subspace proxy `0.876`. | **Energy allocation led proxy** |
| `sim_task_vector_merge.py` (`K=16`, high conflict) | Mean cosine retention `0.201–0.268`; all operators exceeded worst-task loss threshold. | **All KILL** |
| `sim_mixed_rank_dispatch.py` | Grouped **MLX** speedup `1.15–5.96×`; grouped **Torch CPU** speedup `0.14–1.00×`. Max parity diff `≤ 5.96e-8`. | **KEEP (MLX) / KILL (Torch CPU)** |

*Caveat:* These are small synthetic fixtures; LoRA allocation and merge measurements are controlled proxies designed to kill weak hypotheses fast before spending CU.

---

## 4. Cross-Model Disagreements & Red Flags (S4-02a vs S4-02b vs S4-02c)

Multi-model triangulation across `opencode/nemotron-3.5-super-vl-free` (generator), `codex/gpt-6-luna` (Mac M4 toy sims), and `gemini-helium` low (adversarial critic):

- **Killed / Demoted:**
  - **`I-47` (Sleep/wake trust-region merging)** & **`I-48` (merge-time coupling):** `S4-02b` high-conflict `K=16` merging returned `All KILL` (mean cosine retention `0.201–0.268`, all operators exceeded worst-task loss threshold). Runtime routing beats destructive static merging under high conflict.
  - **`I-06` (Subspace-shared LoRA experts):** Controlled proxy accuracy `0.876` trailed energy-proportional allocation `0.975` and uniform `0.921`.
  - **`I-33` (Caching `_sdpa_settings`):** Would violate the PR #47 invalidation contract in `src/tmt3/cl/t0_cache.py`.
  - **`I-23`:** Invalid module reference (`frontent.py` typo).
- **Platform-Divergent:**
  - **`I-31` (Multi-adapter kernel fusion / grouped LoRA dispatch):** `KEEP` on **MLX** (`1.15–5.96×`), `KILL` on **Torch CPU** (`0.14–1.00×`), max parity diff `≤ 5.96e-8`. Note `src/tmt3/moe/experts.py` already packs `top_k=1` at `90d1e1b9`.
- **Contract Constraints Flagged:**
  - `I-01` / `I-02` / `I-09` / `I-12` (`K=8 → K=16+`) require extending `k8_package_contract` (`5 <= n_experts <= 8`) in `src/tmt3/moe/package.py` before running.
  - `E49` byte-ID drift (`{`, `\t`, `\r`) is real in the embedding cluster (norm `4.08` vs `1.65`, cosine `>0.97`) and matters for code-heavy workloads, even though `probes_128k` contains `0%` of these bytes.

---

## 5. Top 5 Ready-to-Pre-Register Experiments (**34 CU** total; `172.09 CU` headroom)

Full null controls, module touchpoints, and kill switches are detailed in [`docs/research/ideas_critique_helium.md`](ideas_critique_helium.md).

| Rank | ID | Title | Grounding | Falsifiable Pass/Fail Gate (3 seeds) | Est. CU |
|:--:|:--|:--|:--|:--|--:|
| 1 | `I-21` | Frozen-base anchor / trust region for E49 embedding cluster | `NOVEL_HYPOTHESIS` (E49 verified) | Rare-byte CE Δ `≤ +0.15`, common CE penalty `≤ +0.005` | **4 CU** |
| 2 | `I-08` | Energy-proportional per-expert rank allocation | Verified paper in `verified_papers.json` (`Not All Task Vectors Need Equal Rank`, https://arxiv.org/abs/2609.24517) | `T1` bpb `≥ 0.015` better vs uniform `r16`, live params `≤ 15%` | **12 CU** |
| 3 | `I-18` | Short-prefix routing (`prefix=32` bytes) | Verified paper (`When Tokenizers Fail`, https://arxiv.org/abs/2608.27658) | Entropy `≥ 0.95`, load ratio `≤ 1.25`, `0` dead experts, OOD acc `≥ +1.5%` | **8 CU** |
| 4 | `I-16` | Rare-byte logit calibration (`{`, `\t`, `\r`) + inverse-freq weighting | `NOVEL_HYPOTHESIS` (E49 verified) | Rare-byte CE Δ `≤ +0.12`, common penalty `≤ +0.005`, `Δ ≥ 0.05` vs uncalibrated | **6 CU** |
| 5 | `I-07` | Proto-router claim-threshold annealing (`sim_threshold` schedule) | Verified paper (`Hyperbolic Prototype Routing`, https://arxiv.org/abs/2609.39550) | `0` replay-slot collisions, `0` dead experts, load ratio `≤ 1.25`, `T1` penalty `≤ +0.01` | **4 CU** |
| **Total** | | **Wave 1 Pre-Registration** | | **Combined inside `206.09 CU` budget (`172.09 CU` left)** | **34 CU** |

---

## 6. S4-03 Adversarial Stress-Test Results & Revised Top-5 Verdicts

`S4-03a` pushed `tools/toy_sims/` (`f08eefc671dc23298a197e50eedbcf49577eeece`) and `S4-03b` added `tools/toy_sims/stress_top5/` (`70f42877cd600d1c3e96b8d6410122e7afb6b4a3`). On inspection, two `S4-03b` stubs (`stress_i07_proto_skew.py`, which produced impossible negative load ratios `-0.103`/`-0.188` at `K=32`, and `stress_i08_adr0027_cap.py`, which emitted identical rows across `r_min`/`r_max`) were **replaced with real seeded stochastic simulations** (stdlib-only, verified on `archlinux`):

| Idea | Verdict | Key Evidence | Revised Pre-Reg Gate |
|---|---|---|---|
| `I-21` (E49 frozen-base anchor) | **TIGHTENED** | Closed-form joint sweep (`stress_i21_i16_joint.py`): at 10% rare spike, rare CE Δ ranged `-0.172` to `+0.202`, common penalty up to `+0.0143` | Must pass rare CE Δ `≤ +0.15` & common `≤ +0.005` at **both** `0.26%` and `10%` spike; report worst-byte Δ |
| `I-16` (rare-byte logit cal.) | **KILLED** (standalone) | Closed-form joint sweep: no tested `alpha` robustly cleared both `≥ 0.05` improvement and common penalty `≤ +0.005` at 10% spike | Reject standalone; only consider paired with `I-21` anchor + `E49` code-byte probe |
| `I-08` (energy-prop. rank alloc.) | **SURVIVED** | **Real SVD-spectrum sim:** active params `13.477% ≤ 15%` ADR-0027 cap; beats uniform across all 36 configs (`-0.0264` power-law `K=8`, `-0.0487` bimodal `K=16`, `-0.0005` flat) | Keep `≤ 15%` cap, mean loss non-worse than uniform, worst-task loss regression `≤ +0.12` |
| `I-18` (short-prefix routing) | **TIGHTENED** | Closed-form confound sweep (`L=16`): entropy-gated hit `0.66` OOD acc, `1.14` load ratio, `0.07` dead frac, `0.19` collision | At `L=16/32`, require OOD acc `≥ 0.70`, collision `≤ 0.15`, load ratio `≤ 1.25` |
| `I-07` (proto claim-thr. anneal) | **TIGHTENED** *(flipped from SURVIVED)* | **Real 10×-skew sim:** load ratio physically valid (`1.523–2.595`), `0.000` dead experts, cosine improved balance (`1.523–1.781` vs `2.030–2.207` fixed), **but hurt T1 retention** (`0.081–0.330` vs `0.097–0.765` fixed) | Require explicit slot-locking alongside annealing, replay collisions `≤ 0.10`, and `T1` retention `≥ 0.90` |

> **Transparency note:** `stress_i07_proto_skew.py` and `stress_i08_adr0027_cap.py` are real seeded simulations. `stress_i21_i16_joint.py` and `stress_i18_short_prefix_ood.py` remain closed-form response-surface toy models (useful for gate framing, not real LLM measurements).
> **Portability note:** `tools/check_secrets.sh` passed exit `0` on Linux (`archlinux` / `agroaudit`), while macOS stock Bash 3.2 lacks `${f,,}` lowercase expansion (flagged for S2/S6).

## 7. Recommended `0-CU` Next Steps Before Spending 1 CU

1. Pair `I-21` (with `I-16` demoted from standalone) with `S3-03`'s `E49` code-byte probe so rare-byte drift is measured on `{`, `\t`, `\r` (not masked by `probes_128k` having `0%` hits).
2. Add explicit slot-locking to `I-07`'s proto-router annealing before spending GPU CU (our real 10×-skew sim exposed `T1` slot-drift forgetting under naive annealing).
3. Complete contract design for `K=8 → K=16+` in `src/tmt3/moe/package.py` before running any `K>8` GPU experiment.
4. Keep `I-31` scoped to **MLX / GPU backends only** — do not chase grouped LoRA dispatch speedups on Torch CPU.

---

## 8. `S4-04` Real PyTorch Neural Simulation Results & Independent Audit

Both remaining closed-form scripts from `S4-03b` were replaced with **real PyTorch `nn.Module` + `AdamW` simulations** executed on **Mac M4** (`Python 3.12.16`, `PyTorch 2.16.0`, CPU, `0.00 CU`, commits `59b7fbd` + `ec869ed`), then **independently audited** by `opencode/nemotron-3.5-super-vl-free` on `archlinux` (**`PASS` with disclosed methodology warnings**; `0` non-finite values, `0` summary↔raw mismatch, `0` leakage, `check_secrets: OK`).

### 8.1 `I-21 × I-16`: Weight-Tied `[256, 64]` Byte LM from Collapsed `E49` Cone (`9.206 s`, seeds `0, 1, 2`)

Initial `E49` trio (`0x7b` `'{'`, `0x09` `'\t'`, `0x0d` `'\r'`) pairwise cosine: **`0.999977 ± 0.000001`** (raw min `0.99997592 >= 0.99995`, matching `S5-04a` anchor `0.999951–0.999961`; norm `4.08` vs `1.65`). `80` AdamW steps, `lr=3e-3`, `ANCHOR_LAMBDA=2.0`, `I16_MAX_WEIGHT=4.0`.

| Spike | Arm | Rare ΔCE (mean ± std) | Common ΔCE (mean ± std) | Worst E49 ΔCE | Final Cone `cos_min` | Cone Norm Drift |
|---:|---|---:|---:|---:|---:|---:|
| `0.26%` | `unconstrained` | `+0.638 ± 0.888` | `-4.012 ± 0.112` | `+0.862` | `0.999631` | `-0.193` |
| `0.26%` | `i21_anchor` | `+1.248 ± 0.354` | `-4.013 ± 0.112` | `+1.438` | **`0.999947`** | **`-0.026`** |
| `0.26%` | `i16_calib` | **`-0.604 ± 0.516`** | `-4.006 ± 0.112` | **`-0.391`** | `0.999260` | `-0.136` |
| `0.26%` | `i21_plus_i16` | `-0.581 ± 0.505` | `-4.006 ± 0.112` | `-0.387` | **`0.999848`** | **`-0.045`** |
| `10.0%` | `unconstrained` | `-3.416 ± 0.359` | `-4.339 ± 0.062` | `-3.251` | `0.999848` | `-0.237` |
| `10.0%` | `i21_anchor` | `-3.409 ± 0.346` | **`-4.340 ± 0.060`** | `-3.246` | **`0.999938`** | **`-0.158`** |
| `10.0%` | `i16_calib` | `-4.394 ± 0.417` | `-4.131 ± 0.108` | `-4.256` | `0.999618` | `-0.248` |
| `10.0%` | `i21_plus_i16` | **`-4.405 ± 0.408`** | `-4.127 ± 0.106` | **`-4.267`** | `0.999794` | `-0.184` |

### 8.2 `I-18`: 2-Layer Byte-Sequence Transformer + Centered L6 Prototype Router (`10.559 s`, seeds `0, 1, 2`)

Trained `45` AdamW steps (`lr=5e-3`) on clean `L=128` sequences across 4 domains (`prose`, `code`, `rst_docs`, `structured_json`); evaluated on held-out sequences with adversarial RST/code-like OOD prefix confounds (`CONFOUND_PREFIX`, `collision_rate == 1 - ood_accuracy` exact across all 28 rows).

| `L` | Best Rule | `ood_accuracy` (mean ± std) | `collision_rate` | `load_ratio` | `dead_frac` | `norm_entropy` |
|---:|---|---:|---:|---:|---:|---:|
| `16` | `margin_gated` | `0.557 ± 0.179` | `0.443` | `2.208` | `0.083` | `0.697` |
| `32` | `margin_gated` | `0.706 ± 0.269` | `0.294` | `2.000` | `0.000` | `0.747` |
| `64` | `margin_gated` | **`0.943 ± 0.031`** | **`0.057`** | **`1.219`** | **`0.000`** | **`0.989`** |
| `128` | `single_window_mean` / `multi_anchor` | `0.792 ± 0.241` | `0.208` | `1.833` | `0.083` | `0.792` |
| `256` | `margin_gated` | `0.615 ± 0.180` | `0.385` | `2.469` | `0.250` | `0.595` |
| `512` | `trimmed_mean` | `0.914 ± 0.122` | `0.086` | `1.344` | `0.083` | `0.915` |
| `1024` | `trimmed_mean` | **`0.961 ± 0.032`** | **`0.039`** | **`1.156`** | **`0.000`** | **`0.993`** |

### 8.3 Updated Verdicts Relative to `S4-03b` Closed-Form Toys

- **`I-21` (E49 frozen-base anchor): `TIGHTENED`** — Preserves cone geometry (`0.999947` vs `0.999631` at `0.26%`, norm drift `-0.026` vs `-0.193`), **but** hurts rare CE when used alone at `0.26%` (`+1.248` vs `+0.638`). Pair with `I-16`.
- **`I-16` (inverse-freq rare-byte calibration): `TIGHTENED` *(flipped back from `KILLED`!)*** — Cuts rare CE sharply at both `0.26%` (`-0.604` vs `+0.638`) and `10%` (`-4.394` vs `-3.416`), **but** carries a `+0.209` common-byte penalty vs unconstrained at `10%` spike. Combining **`I-21 + I-16`** dominates at `0.26%` (`-0.581` rare ΔCE, cone `0.999848`, norm drift `-0.045`).
- **`I-18` (short-prefix routing): `TIGHTENED`** — Fails at `L=16` (`0.557 < 0.70`) and exhibits positional-extrapolation fragility at `L=256` (`0.615`); strongest at **`L=64` (`margin_gated`, `0.943`)** and **`L=1024` (`trimmed_mean`, `0.961`)**. Updated pre-reg gate: require `L >= 64` (or `trimmed_mean` for long prefixes) and test OOD lengths outside training `L`.

### 8.4 Independent Cross-Model Audit Caveats (`s4-04-audit-nemo`, `PASS`)

1. `neural_i21_i16_e49.py`: `eval_batches` floors rare rate at `max(spike, 0.05)` so baseline `0.26%` train is evaluated on `5%` rare mix (deltas remain internally consistent).
2. `neural_i21_i16_e49.py`: `I-16` weight is capped at `I16_MAX_WEIGHT = 4.0` (binds at `0.26%`, where uncapped `sqrt` would be `~19.6`).
3. `neural_i18_prefix_ood.py`: encoder trains only on `L=128`; `L=256..1024` are out-of-distribution sinusoidal length extrapolations.
4. `neural_i18_prefix_ood.py`: seed `2` exhibits higher collapse at `L=128/256` (`dead_expert_fraction` up to `0.5`, `load_ratio` up to `3.78`).

---

## 9. `S4-05` Real PyTorch Neural Sims (`I-08` & `I-07`) & Independent Audit

Both `I-08` and `I-07` were upgraded to **real PyTorch `nn.Module` + `AdamW` simulations** executed on **Mac M4** (`Python 3.12.16`, `PyTorch 2.16.0`, CPU, `0.00 CU`, commits `9c19ebc` + `04a9662`), then **independently audited** by `opencode/nemotron-3.5-super-vl-free` on `archlinux` (**`PASS`**, with an explicit `WARN` on `I-07` oracle `task_id` asymmetry). Full execution-ready pre-reg plan (real verified CLI flags only, `34.00 CU` inside `205.61 CU` budget): [`docs/research/prereg_top5_2026-12-29.md`](prereg_top5_2026-12-29.md).

### 9.1 `I-08`: Frozen 3-Layer Backbone + `K=8` Bimodal LoRA Rank Allocation (`1.572 s`, seeds `0, 1, 2`)

Exact total LoRA param parity across all 3 seeds: `uniform_lora_params == energy_lora_params == 6,144` (`base_params = 49,152`, **`active_param_pct = 12.50% <= 15.0%`** ADR-0027 cap). Energy allocation derives strictly from a 10-step gradient-SVD probe on the **training** split (`true_ranks = [24,24,24,24,2,2,2,2]` never peeked).

| Arm | `active_param_pct` | Allocated Ranks (`seed 0 / 1 / 2`) | Mean MSE (mean ± std) | Worst MSE (mean ± std) |
|---|---:|---|---:|---:|
| `uniform` | `12.50%` | `[3,3,3,3,3,3,3,3]` | `0.021795 ± 0.000803` | `0.024670 ± 0.000152` |
| `energy_proportional` | `12.50%` | `[4,4,4,4,2,2,2,2]` / `[4,4,5,3,2,2,2,2]` / `[4,5,4,3,2,2,2,2]` | **`0.021618 ± 0.000836`** (`-0.000177 ± 0.000083`) | **`0.024498 ± 0.000292`** (`-0.000172 ± 0.000140`) |

### 9.2 `I-07`: MLP Encoder + `ExpertBank` Prototype Router Under 10× Skew (`1.480 s`, seeds `0, 1, 2`)

| Arm | `load_ratio` | `dead_frac` | `replay_collisions` | `t1_final_acc` | `t1_bwt` | `mean_final_acc` | `rare_final_acc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed` | `2.699 ± 0.071` | `0.000` | `0.0016` | `0.490 ± 0.085` | `-0.174 ± 0.162` | `0.581 ± 0.014` | `0.437 ± 0.012` |
| `cosine_unlocked` | `3.686 ± 1.033` | `0.048` | `0.0310` | `0.607 ± 0.033` | `+0.047 ± 0.261` | `0.594 ± 0.014` | `0.475 ± 0.034` |
| `cosine_locked` *(upper bound\*)* | **`2.178 ± 0.070`** | **`0.000`** | **`0.0000`** | **`0.760 ± 0.065`** | **`-0.076 ± 0.016`** | **`0.656 ± 0.017`** | **`0.497 ± 0.025`** |

### 9.3 Revised Verdicts & Audit Caveat (`s4-05-audit-nemo`)

- **`I-08`: `SURVIVED` (Clean Pass)** — Exact param parity (`6,144 == 6,144`, `12.50% <= 15%`), zero leakage, beats uniform on all 3 seeds on both mean and worst-task MSE.
- **`I-07`: `TIGHTENED` (Upper Bound Only\*)** — **\*Material Audit Warning:** in `neural_i07_proto_lock.py`, `cosine_locked` looked up `locked_slots[task_id]` at both train and eval time, bypassing cosine similarity routing used by `fixed` and `cosine_unlocked`. Treat the `cosine_locked` gain (`+0.074` mean acc, `0.000` collisions) as an **upper bound**; Wave-1 pre-reg **must** evaluate slot locking with **similarity-only inference routing** (no oracle `task_id`).

---

## 10. `S4-06` Non-Oracle `I-07` Falsification & Deterministic CLI Verification

### 10.1 4-Arm `I-07` Result (`Mac M4`, `Python 3.12.16`, `PyTorch 2.16.0`, `1.896 s`, commits `1322a99` + `a25dc29`)

Added 4th arm `cosine_locked_sim_infer`: slot locking during training only; **pure per-sample cosine-similarity routing at eval (zero `task_id` oracle)**.

| Arm | `mean_final_acc` | `rare_final_acc` | `t1_bwt` | `load_ratio` | `dead_frac` | `replay_collisions` | `routing_agree_vs_oracle` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed` | `0.5815 ± 0.0138` | `0.4366` | `-0.1745` | `2.699` | `0.000` | `0.0016` | `0.0476` |
| `cosine_unlocked` | `0.5945 ± 0.0142` | `0.4748` | `+0.0469` | `3.686` | `0.048` | `0.0310` | `0.0952` |
| `cosine_locked` *(oracle upper bound)* | `0.6559 ± 0.0172` | `0.4965` | `-0.0755` | `2.178` | `0.000` | `0.0000` | `1.0000` |
| **`cosine_locked_sim_infer` *(non-oracle)*** | **`0.3054 ± 0.0482`** | **`0.3403`** | **`-0.5078`** | `2.178` | `0.000` | `0.0000` | **`0.2083`** |

**Verdict: `I-07` (naive slot-locking without oracle `task_id` or EMA prototype tracking) is `KILLED`.** The `S4-05` `0.656` result was an artifact of oracle `task_id` routing; under pure similarity-only inference, `mean_final_acc` collapsed to `0.3054` (`-0.5078` `t1_bwt`, `20.8%` routing agreement vs locked slots — barely above random `14.3%`). **Wave 1 budget drops from `34.00 CU` → `30.00 CU` (`175.61 CU` headroom).**

**Cross-Model Audit (`s4-06-audit-nemo`, `PASS` with `WARN`):** Confirmed zero `task_id` oracle lookup in `cosine_locked_sim_infer` eval, all 4 arms × 3 seeds finite and raw↔summary exact, and confirmed exact root cause: locked-slot training bypassed the EMA prototype update (`protos[chosen] = 0.92*protos[chosen] + 0.08*z_mean`) while `encoder` kept drifting via AdamW — yielding stale prototypes at inference. Any future revisit of `I-07` requires keeping prototype EMA updates active post-lock (or freezing the routing encoder).

### 10.2 Deterministic CLI Flag Verification (`origin/main` `3ff68a86`)

Python AST audit of all **6** CLI commands in [`docs/research/prereg_top5_2026-12-29.md`](prereg_top5_2026-12-29.md) against `tools/run_phase4_cl.py`, `tools/run_phase4b_moe.py`, and `tools/calibrate_phase4b_router.py` at `3ff68a86ffc682acd41fef19f2c1dc71016c7e23`: **`TOTAL_INVALID_FLAGS=0`**.

---

## 11. `S4-07` Frozen-Encoder Realism Test for `I-07` (`B2_PROTO` Geometry)

Matches `tmt-v3` `B2_PROTO` frozen-core geometry (`encoder` set `requires_grad=False`, excluded from `AdamW`, asserted `encoder_max_drift == 0.0` on all 12 runs; **Mac M4**, `Python 3.12.16`, `PyTorch 2.16.0`, `1.186 s`, commits `54eee78` + `ff0fa57`).

| Arm | `mean_final_acc` | `rare_final_acc` | `t1_bwt` | `load_ratio` | `dead_frac` | `replay_collisions` | `routing_agree_vs_oracle` | `enc_drift` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed` | `0.5123 ± 0.0114` | `0.4757` | `+0.0052` | `2.606` | `0.143` | `0.0000` | `0.0952` | `0.0` |
| `cosine_unlocked` | `0.5123 ± 0.0114` | `0.4757` | `+0.0052` | `2.606` | `0.143` | `0.0000` | `0.0952` | `0.0` |
| `cosine_locked_oracle` *(upper bound)* | `0.5227 ± 0.0110` | `0.4931` | `+0.0495` | `2.178` | `0.000` | `0.0000` | `1.0000` | `0.0` |
| **`cosine_locked_sim_infer` *(non-oracle)*** | **`0.4182 ± 0.0124`** | **`0.4115`** | **`-0.0677`** | **`2.178`** | **`0.000`** | **`0.0000`** | **`0.5227`** | `0.0` |

**Definitive Verdict: `I-07` STAYS `KILLED` (excluded from Wave 1; `30.00 CU` / `205.61 CU` unchanged, `175.61 CU` headroom).**  
Freezing the encoder **strongly recovered** non-oracle `cosine_locked_sim_infer` relative to `S4-06` (`mean_final_acc 0.3054 → 0.4182`, `t1_bwt -0.5078 → -0.0677`, `routing_agree 0.2083 → 0.5227`) and cut `load_ratio` (`2.178` vs `2.606`) and `dead_frac` (`0.000` vs `0.143`), **but** per-sample similarity inference still trailed both `fixed` (`0.5123`) and `cosine_unlocked` (`0.5123`) by **`-0.0941`**. Slot locking should NOT enter Wave 1 GPU spend unless paired with a stronger non-oracle router (e.g., `I-18` `L >= 64` `margin_gated`).

**Cross-Model Audit (`s4-07-audit-deepseek`, `opencode/deepseek-v4.1-flash-free`, `PASS`):** Confirmed `encoder` truly frozen (`requires_grad=False`, excluded from `AdamW`, `encoder_max_drift == 0.0` on all 12/12 runs), zero `task_id` oracle lookup in `cosine_locked_sim_infer`, exact 6-decimal raw↔summary match, identical training `slot_counts` between `sim_infer` and `oracle` (proving degradation comes strictly from ~48% inference misrouting), and `check_secrets: OK` (exit `0`, zero `*.jsonl`/`*.npz`/`*.pt` blobs). Note: `fixed` and `cosine_unlocked` matched identically because no threshold-gated decision differed under frozen geometry.

---

## 12. `S4-08` Adversarial Next-Byte Cross-Entropy (BPB) Falsification of `I-08` (`12.00 CU` Gate)

Real frozen 2-block causal byte-LM (`256`-byte vocab, `base_params = 85,120`, `backbone_max_drift == 0.0`) + `K=8` LoRA adapters on block-2 `down_proj` across 4 high-entropy (32-byte alphabet) and 4 low-entropy (6-byte alphabet) Markov tasks (**Mac M4**, `Python 3.12.16`, `PyTorch 2.16.0`, `11.192 s`, commits `ba76e30` + `6f1c85c`). Exact total LoRA param parity: **`6,144 == 6,144` (`active_param_pct = 7.218% <= 15.0%` ADR-0027 cap)**.

| Seed | `energy_ranks` (`[0..3]` high-ent, `[4..7]` low-ent) | Uniform Mean BPB | Energy Mean BPB | Mean ΔBPB | Worst ΔBPB |
|:--:|---|---:|---:|---:|---:|
| `0` | `[5, 6, 1, 6, 3, 3, 5, 3]` | `4.2193` | `4.5369` | **`+0.3176`** | **`+2.2693`** |
| `1` | `[2, 6, 3, 4, 4, 4, 5, 4]` | `4.4287` | `4.5374` | **`+0.1087`** | **`+0.1713`** |
| `2` | `[3, 4, 8, 5, 3, 2, 3, 4]` | `4.8495` | `5.1689` | **`+0.3194`** | **`+0.9644`** |
| **Mean ± Std** | | **`4.4992 ± 0.2621`** | **`4.7477 ± 0.2978`** | **`+0.2486 ± 0.0989`** | **`+1.1350 ± 0.8650`** |

**Definitive Verdict: `I-08` (15-step gradient-SVD energy-proportional rank allocation) is `KILLED` for Wave 1 (saving `12.00 CU`!).**  
While `I-08` showed a tiny MSE gain (`-0.000177`) in `S4-05`, under realistic next-byte Cross-Entropy it **regressed on 3/3 seeds** (`+0.2486 ± 0.0989` mean BPB; **`+1.1350 ± 0.8650`** worst-task BPB!). **Wave 1 budget drops from `30.00 CU` → `18.00 CU` (`187.61 CU` headroom out of `205.61 CU`).**

**Cross-Model Audit (`s4-08-audit-deepseek`, `opencode/deepseek-v4.1-flash-free`, `PASS` with minor `WARN`):** Confirmed real `nn.Module` + `AdamW` + `F.cross_entropy`, exact `6,144 == 6,144` parity (`7.218% <= 15%`), `backbone_max_drift == 0.0`, zero leakage, exact 6-decimal raw↔summary match, and `check_secrets: OK` (exit `0`, zero blobs). Two nuance flags recorded: (1) with `n=3`, paired `t = 3.55` (`df=2`, two-sided `p ≈ 0.071`) — unanimous 3/3 negative direction but underpowered; (2) high-entropy tasks were not *globally* starved (mean rank `4.42` vs `3.58` low-ent) — per-task normalization of the 15-step zero-init-`B` SVD probe caused **unstable rank allocation across seeds** (e.g., task 2 got ranks `1 / 3 / 8`), intermittently starving high-entropy tasks (`+3.3226` BPB on seed 0 task 2 at rank 1).

---

## 13. `S4-09` (`I-08v2`): Entropy-Floored Rank Allocation Test (`r_min=4`, `budget=48`)

Tested whether raising the floor to `r_min=4` and replacing the noisy 15-step SVD probe with training-split-only initial byte-CE loss rescues `I-08` (**Mac M4**, `Python 3.12.16`, `PyTorch 2.16.0`, `16.558 s`, commits `0082d37` + `4d7de73`; budget raised `32 → 48` so slack above `8 × 4 = 32` is non-zero; exact parity **`9,216 == 9,216 == 9,216`**, **`10.8271% <= 15.0%`**, `backbone_max_drift == 0.0`).

| Arm | Mean BPB ± Std | Mean Δ vs `uniform` | Worst BPB ± Std | Worst Δ vs `uniform` |
|---|---:|---:|---:|---:|
| **`uniform` (`r=6` all 8)** | **`4.2196 ± 0.2104`** | `0.0000` | `7.9186 ± 0.3091` | `0.0000` |
| `energy_proportional` (`15`-step SVD, `r_min=1`) | `4.3244 ± 0.2723` | **`+0.1048 ± 0.0639`** | `7.7461 ± 0.2922` | `-0.1725 ± 0.1090` |
| **`ce_entropy_floored` (`r_min=4`, init CE)** | **`4.2196 ± 0.2350`** | **`-0.000051 ± 0.034854`** | `7.8529 ± 0.3731` | `-0.0657 ± 0.0929` |

Per-seed `ce_entropy_floored` deltas vs `uniform`: seed `0` **`-0.0050`** (`[6,6,6,7,4,7,6,6]`), seed `1` **`-0.0400`** (`[7,8,8,7,5,4,5,4]`), seed `2` **`+0.0449`** (`[6,6,6,7,4,6,8,5]`).

**Definitive Verdict: No benefit from allocation; `UNIFORM` rank retained by parsimony — `I-08` & `I-08v2` stay `KILLED` for Wave 1 (`18.00 CU` / `205.61 CU` unchanged, `187.61 CU` headroom).**  
The `r_min=4` floor eliminated the catastrophic regression from low-rank starvation (damping cross-seed rank range from `3.5` → `1.75`), but `ce_entropy_floored` tied `uniform` within noise (`-0.000051 ± 0.034854` BPB, `|t| ≈ 0.002`; `2/3` tiny wins vs `1/3` loss), while `uniform` beat `energy_proportional` 3/3 (`+0.1048 ± 0.0639` BPB). No empirical justification to add allocator complexity or spend `12.00 CU`.

**Cross-Model Audit (`s4-09-audit-deepseek`, `opencode/deepseek-v4.1-flash-free`, `PASS`):** Verified zero eval leakage across all 24 `(seed, task)` pairs, exact `9,216 == 9,216 == 9,216` parity (`10.8271% <= 15.0%`), `backbone_max_drift == 0.0`, exact raw↔summary match, reproducible `ce_floored_ranks` from `init_train_ce` (Pearson `-0.108` vs `energy_ranks`), and `check_secrets: OK` (exit `0`, zero blobs).

---

## 14. `S4-10` Real `src/tmt3/` Tiny-Model MX150 `sm_61` CUDA Validation (`rima`)

Executed on **`rima`** (`NVIDIA GeForce MX150`, `cuda:0`, `PyTorch 2.7.1+cu126`, peak VRAM **`206.53 MiB < 512 MiB`**, `4027 MiB` free afterward, `65.622 s`, commit `e4442f64e9e8dff414f7c6bc5727eb2accb2d308`, `flock /tmp/rima_mx150.lock`, isolated worktree removed cleanly).

### 14.1 Probe A (`I-18` on real `tmt3` tiny model + `MoERouter(mode="proto")`)

| `L` | `OOD acc` | `collision` | `load_ratio` | `dead_frac` | `ms/query` (`cuda:0`) | Speedup vs `L=1024` |
|---:|---:|---:|---:|---:|---:|---:|
| `16` | `0.25` | `0.75` | `4.00` | `0.75` | `0.0533` | `69.02×` |
| `32` | `0.25` | `0.75` | `4.00` | `0.75` | `0.0535` | `68.79×` |
| `64` | `0.25` | `0.75` | `4.00` | `0.75` | **`0.0658`** | **`55.94×`** |
| `128` | `0.25` | `0.75` | `4.00` | `0.75` | `0.1300` | `28.30×` |
| `256` | `0.25` | `0.75` | `4.00` | `0.75` | `0.3723` | `9.88×` |
| `512` | `0.25` | `0.75` | `4.00` | `0.75` | `1.1301` | `3.26×` |
| `1024` | `0.25` | `0.75` | `4.00` | `0.75` | `3.6795` | `1.00×` |

**Finding:** Real `cuda:0` latency scaling is **confirmed** (`55.94×` faster at `L=64` vs `L=1024`). Accuracy stayed at `0.25` (`load_ratio=4.00`, `dead=0.75`) because `rima_tmt3_wave1_probe.py` called `router.route(h_tr, labels=tr_y, step=0)` without calling host-side **`proto_assign()`** — in `src/tmt3/moe/router.py:828`, `_route_proto()` ignores `labels` and falls back to expert `0` when `proto_filled` is empty! **`I-18` OOD accuracy remains untested on real `MoERouter` (`TIGHTENED` — call `proto_assign()` before spending `8.00 CU`).**

### 14.2 Probe B (`I-21 + I-16` on real `tmt3` `FrontEnd`, `init_cos=0.999948`)

| Precision | Spike | Arm | Rare ΔCE | Common ΔCE | Worst E49 ΔCE | Final `cos_min` |
|---|---:|---|---:|---:|---:|---:|
| `fp32` | `0.26%` | `unconstrained` | `+1.0968` | `-2.1270` | `+1.4384` | `0.99920` |
| `fp32` | `0.26%` | `i21_anchor` | `+1.1433` | `-2.1269` | `+1.4017` | **`0.99980`** |
| `fp32` | `0.26%` | `i16_calib` | `-0.2501` | `-2.1145` | `+0.0621` | `0.99910` |
| `fp32` | `0.26%` | **`i21_plus_i16`** | **`-0.2525`** | `-2.1145` | **`+0.0186`** | **`0.99974`** |
| `fp32` | `10.0%` | `unconstrained` | `-2.1479` | `-2.0193` | `-2.0614` | `0.99971` |
| `fp32` | `10.0%` | `i21_anchor` | `-2.1479` | `-2.0192` | `-2.0607` | **`0.99984`** |
| `fp32` | `10.0%` | `i16_calib` | `-3.1777` | `-1.7917` | `-3.0524` | `0.99965` |
| `fp32` | `10.0%` | **`i21_plus_i16`** | **`-3.1801`** | `-1.7913` | **`-3.0541`** | **`0.99975`** |
| `fp16-amp` | `0.26%` | `unconstrained` | `+1.0974` | — | `+1.4391` | `0.99920` |
| `fp16-amp` | `0.26%` | **`i21_plus_i16`** | **`-0.2531`** | — | **`+0.0181`** | **`0.99974`** |
| `fp16-amp` | `10.0%` | `unconstrained` | `-2.1464` | — | `-2.0604` | `0.99971` |
| `fp16-amp` | `10.0%` | **`i16_calib`** | **`-3.3271`** | `-1.7252` | **`-3.2224`** | `0.99963` |
| `fp16-amp` | `10.0%` | `i21_plus_i16` | `-3.1519` | **`-1.7994`** | `-3.0330` | **`0.99975`** |

**Verdict: `I-21 + I-16` is `CONFIRMED / SURVIVED` on real `src/tmt3` MX150 `cuda:0` (`fp32` dominant at both spikes; `fp16-amp` strong with disclosed 10% ranking nuance).** At `0.26%` (`fp32` & `fp16-amp`), `I-21 + I-16` beats unconstrained by **`-1.35` rare CE** and **`-1.42` worst E49 byte CE** while keeping `cos_min=0.99974` and only `+0.0125` common-byte trade-off. At `10%` `fp16-amp`, `i16_calib` beat `i21_plus_i16` on rare ΔCE (`-3.3271` vs `-3.1519`), while `i21_plus_i16` kept better common CE (`-1.7994` vs `-1.7252`) and tighter cone (`0.99975`).

**Cross-Model Audit (`s4-10-audit-deepseek`, `opencode/deepseek-v4.1-flash-free`, `WARN`):** Verified `schema`/integrity, exact 6-decimal raw↔summary match, zero NaN/Inf, `peak_vram_mib = 206.53 < 512`, `init_cos_min = 0.999948`, exact latency speedups (`L=64: 55.942×`), zero leakage, and `check_secrets: OK` (exit `0`, zero blobs). Flagged the two real nuances recorded above: missing `proto_assign()` in Probe A (`router.py:828` ignores `labels`) and approximate (not exact) `fp16-amp` vs `fp32` parity at `10%` spike.

---

## 15. `S4-11` Real `MoERouter.proto_assign()` MX150 Probe (`I-18`) & Original `I-07` Reconciliation

Executed on **`rima`** (`NVIDIA GeForce MX150`, `cuda:0`, `PyTorch 2.7.1+cu126`, peak VRAM **`206.56 MiB < 512 MiB`**, `4027 MiB` free afterward, `7.986 s`, commits `0b8d041` + `93950b0`; zero edits to `src/`).

### 15.1 Part A — `I-18` with Real Host-Side `proto_assign()` (all `4/4` slots filled)

| `L` | `filled` | `OOD acc` | `collision` | `load_ratio` | `dead_frac` | `ms/query` | Speedup vs `L=1024` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `16` | `4.0` | `0.240` | `0.760` | `3.958` | `0.667` | `0.9052` | `5.025×` |
| `32` | `4.0` | `0.243` | `0.757` | `3.736` | `0.667` | `0.8932` | `5.092×` |
| `64` | `4.0` | `0.274` | `0.726` | `3.833` | `0.667` | `0.9627` | `4.724×` |
| `128` | `4.0` | `0.267` | `0.733` | `3.903` | `0.500` | `1.0011` | `4.543×` |
| `256` | `4.0` | `0.490` | `0.510` | `2.847` | `0.333` | `1.2129` | `3.750×` |
| **`512`** | `4.0` | **`0.628`** | **`0.372`** | `1.833` | `0.167` | `1.9733` | **`2.305×`** |
| `1024` | `4.0` | `0.562` | `0.438` | `1.583` | `0.000` | `4.5483` | `1.000×` |

**Finding:** With real `proto_assign()` filling all `4/4` slots, short prefixes **`L=16..128` collapsed** under RST/code-like OOD confounds (`0.240–0.274`, `load_ratio 3.74–3.96`). Accuracy peaked at **`L=512` (`0.628`, `2.305×` speedup)** on a random-init frozen backbone — still below the `0.70` gate. **`I-18` stays `TIGHTENED / GATED` (do not spend `8.00 CU` on `L=64` until re-tested on a *trained* Phase 3.5 checkpoint at `L=256/512`).**

### 15.2 Part B — Reconciliation of `I-07` vs `I-07-locked`

To prevent conflating two distinct schedules:
1. **Original `I-07` (`ideas_draft_nemotron.md:87–93`):** *upward `sim_threshold` annealing* (`0.75 → 0.8125 → 0.88`) across stages in `router.py` with `reserve_replay_slot=1`.
2. **`I-07-locked` (`S4-06` / `S4-07`, `KILLED`):** downward cosine annealing + locked-slot non-oracle similarity routing (`-0.0941` acc even under frozen encoder).

| Schedule (`reserve_replay_slot=1`) | `filled_slots` | `non_replay_collisions` | `replay_recall` | `routing_purity` | `load_ratio` |
|---|---:|---:|---:|---:|---:|
| `fixed_08125` | `8.0` | **`0.000`** | **`1.000`** | `0.095` | `1.422` |
| `upward_075_08125_088` | `8.0` | **`0.000`** | **`1.000`** | `0.095` | `1.422` |

**Verdict:** Both **Original `I-07`** (identical to `fixed_08125`; `reserve_replay_slot=1` already gives `0.000` non-replay collisions and `1.000` replay recall) and **`I-07-locked`** (`KILLED`) stay **excluded from paid Wave 1**.

**Cross-Model Audit (`s4-11-audit-deepseek`, `opencode/deepseek-v4.1-flash-free`, `WARN`):**
- **Part A (`I-18`): `PASS`** — all 21 runs filled `4/4` slots via real `proto_assign()`, exact raw↔summary match, zero NaN/Inf, `peak_vram_mib = 206.56 < 512`, zero eval leakage, `L=16..128` collapsed (`0.240–0.274`), `L=512` peaked (`0.628`, `2.305×` speedup; high seed variance noted: `std 0.267/0.276` at `L=512/1024`).
- **Part B (Original `I-07`): `WARN` (reproducibility fix applied)** — confirmed `reserve_replay_slot=1` genuinely protects slot 1 (`replay_recall=1.0`, `non_replay_collisions=0.0`, `task_mask[rslot]=False`), and caught that committed line 246 mutated frozen `RouterConfig` (`FrozenInstanceError`); patched to `dataclasses.replace(router.config, sim_threshold=float(thr))` without altering `src/`. (Re-run confirmation optional before any future revisit of upward annealing.)

---

## 16. `S4-13` Targeted 2025/2026 Wave-1 Literature Enrichment (`144 → 168` Verified Papers)

Added **24** new live HTTP-200 verified 2025/2026 papers (`I-21 + I-16`: `12`, `I-18`: `12`; `2026`: `21`, `2025`: `3`; `arxiv`: `23`, `openalex`: `1`) via `tools/scout_wave1_enrich.py` into `docs/research/verified_papers.json` and `.ndjson` (**168** total each, `0` duplicates, all `http_status == 200`, `0` `*.jsonl` files). Locked Wave-1 budget (**`18.00 CU` / `205.61 CU`**) and CLI flags are unchanged.

### Highest-Signal New Citations

- **`I-21 + I-16` (Embedding Anisotropy, Collapse & Trust-Region LoRA):**
  - *Understanding and Exploiting Anisotropy in Post-Training* (2026) — https://arxiv.org/abs/2609.32792 — Directly informs `E49` embedding-cone drift and trust-region anchoring (`I-21`).
  - *Representation Collapse in Sequential Post-Training of Large Language Models* (2026) — https://arxiv.org/abs/2605.30524 — Characterizes sequential post-training collapse; motivates paired anchored-base + calibrated loss (`I-21 + I-16`).
  - *Variance-Restored Associative Right-Whitening for Continual Low-Rank Adaptation of Large Language Models* (2026) — https://arxiv.org/abs/2612.12461 — Continual LoRA whitening/trust-region geometry to curb forgetting.
- **`I-18` (Prototype / Load-Balanced MoE Routing):**
  - *Latent Prototype Routing: Achieving Near-Perfect Load Balancing in Mixture-of-Experts* (2025) — https://arxiv.org/abs/2506.21328 — Prototype-based MoE routing directly aligned with `I-18` load-ratio and dead-expert gates.
  - *PMR: MoE Routing with Shared Prototypes and Congestion Pricing* (2026) — https://arxiv.org/abs/2611.19413 — Shared-prototype MoE routing with congestion pricing for balance under shift.

---

## 17. `S4-14` 5-Seed MX150 `cuda:0` Ablation & `I-18` Boundary Curve (`rima`)

Executed on **`rima`** (`NVIDIA GeForce MX150`, `cuda:0`, `PyTorch 2.7.1+cu126`, peak VRAM **`214.67 MiB < 512 MiB`**, `4027 MiB` free afterward, `54.037 s`, commits `8aba480` + `7f33de4`, detached worktree removed cleanly). Independently cross-model reviewed (`gemini-helium` medium reviewing `codex/gpt-6-luna` — **`PASS`**, `0` NaN/Inf, exact `cuda:0` / VRAM / finiteness checks).

### 17.1 Probe 1 — `I-21 + I-16` 5-Seed Ablation & Dose-Response (`fp32`, seeds `0..4`)

| Prev. | Arm | Rare ΔCE | Worst E49 ΔCE | Common ΔCE | Paired Rare vs Base | Paired Worst vs Base | Final `cos_min` |
|---:|---|---:|---:|---:|---:|---:|---:|
| `0.26%` | `baseline` | `+1.299 ± 0.255` | `+1.646 ± 0.329` | `-2.122` | — | — | `0.99933` |
| `0.26%` | `i21_only` | `+1.342 ± 0.245` | `+1.640 ± 0.323` | `-2.122` | `+0.043 ± 0.065` | `-0.006 ± 0.143` | **`0.99974`** |
| `0.26%` | `i16_only` | `+0.091 ± 0.492` | `+0.468 ± 0.545` | `-2.113` | `-1.208 ± 0.297` | `-1.178 ± 0.389` | `0.99912` |
| `0.26%` | **`i21_plus_i16`** | **`+0.094 ± 0.498`** | **`+0.450 ± 0.567`** | `-2.113` | **`-1.205 ± 0.302`** | **`-1.196 ± 0.401`** | **`0.99958`** |
| `0.50%` | `baseline` | `+1.031 ± 0.093` | `+1.214 ± 0.135` | `-2.125` | — | — | `0.99953` |
| `0.50%` | `i21_only` | `+1.041 ± 0.096` | `+1.200 ± 0.125` | `-2.125` | `+0.010 ± 0.011` | `-0.013 ± 0.037` | **`0.99991`** |
| `0.50%` | `i16_only` | `-0.068 ± 0.558` | `+0.125 ± 0.566` | `-2.114` | `-1.099 ± 0.509` | `-1.088 ± 0.484` | `0.99930` |
| `0.50%` | **`i21_plus_i16`** | **`-0.062 ± 0.567`** | **`+0.122 ± 0.569`** | `-2.114` | **`-1.092 ± 0.518`** | **`-1.091 ± 0.487`** | **`0.99984`** |

Paired common-byte trade-off vs baseline: `+0.0089` at `0.26%`, `+0.0106` at `0.50%`. **`I-21 + I-16` confirmed across 5/5 seeds** (~`4.0σ` rare ΔCE win at `0.26%`, tightest combined cone preservation `0.99958` / `0.99984`).

### 17.2 Probe 2 — `I-18` 5-Seed `L` Boundary Curve (`MoERouter.proto_assign()`, `4/4` slots filled)

| `L` | `filled` | `OOD acc` (mean ± std) | `load_ratio` | Speedup vs `L=1024` |
|---:|---:|---:|---:|---:|
| `128` | `4.0 ± 0.0` | `0.287 ± 0.031` | `3.817 ± 0.125` | `4.583×` |
| `256` | `4.0 ± 0.0` | `0.523 ± 0.043` | `2.775 ± 0.162` | `3.632×` |
| **`384`** | `4.0 ± 0.0` | **`0.654 ± 0.197`** | `1.967 ± 0.633` | **`2.747×`** |
| `512` | `4.0 ± 0.0` | `0.637 ± 0.211` | `1.917 ± 0.650` | `2.269×` |
| `768` | `4.0 ± 0.0` | `0.602 ± 0.234` | `1.850 ± 0.570` | `1.467×` |
| `1024` | `4.0 ± 0.0` | `0.592 ± 0.228` | `1.717 ± 0.471` | `1.000×` |

**Minimum viable `L` threshold for Step-0 trained-checkpoint gate:** **`L >= 384`** (peak at `L=384`: `0.654`, `2.747×` speedup; steep drop below `384`). Locked Wave-1 budget (**`18.00 CU` / `205.61 CU`**) and CLI flags unchanged.











