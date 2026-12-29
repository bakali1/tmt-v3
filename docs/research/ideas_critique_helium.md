# S4-02c Adversarial Cross-Critique & Top 5 Pre-Registration Shortlist

**Worker:** `s4-02c-critique` (Depth-2 Leaf, Domain S4 `paper-scout-and-ideation`, archlinux, `gemini-helium (low)`)  
**Base commit:** `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2` (`Merge pull request #47`)  
**Inputs:**
- 60-idea catalog: `docs/research/ideas_draft_nemotron.md` (`opencode/nemotron-3.5-super-vl-free`)
- `0-CU` Mac M4 toy falsification results (`codex/gpt-6-luna`, commit `6169c829fdd0c39157844f143669205896126a42`, 1.99 s, Python 3.12.16, MLX 0.33.0, Torch 2.16.0)
- Source spot-check at `90d1e1b9`: `src/tmt3/moe/package.py`, `src/tmt3/moe/router.py`, `src/tmt3/cl/t0_cache.py`, `src/tmt3/moe/experts.py`

**Budget context:** Remaining paid-CU settlement `206.09 CU` (strict `0.00 CU` for this critique).  
**Wave 1 target:** Total combined `≤ 60 CU` across Top 5 pre-registered experiments to preserve headroom.

---

## 1. Cross-Model Disagreements & Red Flags

| # | Idea ID | Title | Nemotron Score | Verdict | Cross-Model / Codebase / Toy-Sim Disagreement |
|:-:|---|---|---:|---|---|
| 1 | `I-47` | Sleep/wake consolidation with trust-region merging | 17 | **KILL / Demote (10)** | Over-scored in Top 6. Mac M4 toy sim at `K=16` high conflict killed all merge operators: mean cosine retention `0.201–0.268`, every operator exceeded worst-task loss threshold (`All KILL`). Trust-region task arithmetic (`https://arxiv.org/abs/2501.15065`) does not survive high-conflict `K=16` merging. |
| 2 | `I-06` | Subspace-shared LoRA experts | 16 | **Weakened / Demote (12)** | Nemotron ranked `I-06` in Top 8 above `I-08` (energy-proportional rank allocation). Mac M4 LoRA rank allocation sim decisively favored energy-proportional (`0.975`) over uniform (`0.921`) and **shared-subspace proxy (`0.876`)** — a `9.9 pp` deficit. Do not prioritize shared-subspace proxy over heterogeneous rank allocation. |
| 3 | `I-31` | Multi-adapter kernel fusion (fused LoRA A/B GEMM) | 15 | **Platform-Divergent (13)** | Mac M4 mixed-rank dispatch sim showed **grouped MLX speedup `1.15–5.96×` (`KEEP`)**, but **grouped Torch CPU speedup `0.14–1.00×` (`KILL`)**, max parity diff `≤ 5.96e-8`. Furthermore, `src/tmt3/moe/experts.py` (`_MixedRankBlockExperts`) already implements zero-padded static-tensor gather+einsum for `top_k=1`, keeping `_delta_for_target_grouped` only as a fallback for `top_k > 1` or sub-16 ranks. |
| 4 | `I-08` | Energy-proportional per-expert rank budget | 16 | **Promoted (18)** | Under-scored relative to `I-06` and `I-47`. Mac M4 sim gave energy-proportional allocation the highest accuracy (`0.975` vs uniform `0.921` vs shared-subspace `0.876`), aligning directly with Arm 4 (`CL_rsv_het_r32_s0`, ranks 32/16/16/16, `10.58% ≤ 15%` ADR-0027 cap) and `ExpertConfig.expert_ranks` in `src/tmt3/moe/experts.py`. |
| 5 | `I-21` | Frozen-base anchor / trust region for E49 cluster | 17 | **Confirmed / Top 1 (19)** | Mac M4 E49 rare-byte drift sim killed unconstrained baseline (`+0.710` rare CE delta) and **kept** frozen-base anchor (`+0.102` rare CE delta, common CE penalty `+0.0007`). Low cost (`0–2 CU`) and directly targets E49. |
| 6 | `I-16` | Rare-byte logit calibration for `{`, `\t`, `\r` | 17 | **Confirmed (18)** | Mac M4 E49 sim also kept logit calibration & inverse-freq weighting against the `+0.710` unconstrained drift baseline. Cheap (`2–4 CU`) and complementary to `I-21`. |
| 7 | `I-18` | Short-prefix routing (route on first N bytes) | 17 | **Confirmed (18)** | Mac M4 router sim (`K=16`, **prefix 32**) achieved prototype router entropy `0.998`, load ratio `1.13`, `0` dead experts, OOD accuracy `1.000`. Validates prefix routing at `K=16`. |
| 8 | `I-07` | Proto-router claim-threshold annealing | 17 | **Confirmed (18)** | In `src/tmt3/moe/router.py`, `proto` mode already manages `proto_centroids`, `sim_threshold` (`0.8125`), `proto_locked`, and `reserve_replay_slot`. All 5 router strategies passed load threshold on M4 (`All KEEP`); annealing is a `0-CU` logic/config test. |
| 9 | `I-33` | SDPA backend fast-path cache (post-#47) | 15 | **Red Flag / Demote (10)** | Mis-grounds `src/tmt3/cl/t0_cache.py`. `_sdpa_settings(torch)` is read inside `fingerprint()` specifically to invalidate snapshots when mutable SDPA backend flags change (and raises into cache bypass if missing). Caching away that probe risks silently violating PR #47's invalidation contract. |
| 10 | `I-48` | Energy-proportional rank allocation at sleep (merge-time) | 15 | **Weakened (11)** | Combines a winning rank-allocation rule with the **killed** `I-47` high-conflict `K=16` task-vector merge operator (`cosine retention 0.201–0.268`, `All KILL`). Keep the training/adapter-side version (`I-08`), drop the merge-time coupling. |
| 11 | `I-01` / `I-02` / `I-09` | Hierarchical / virtual expert scaling to `K=16+` | 16 / 16 / 15 | **Contract Gap (14 / 13 / 12)** | Nemotron under-weighted `src/tmt3/moe/package.py`: `k8_package_contract` strictly enforces `5 <= n_experts <= 8`, requires `reserved_replay_slot`, and `resumable=False`. Scaling past `K=8` requires a package-schema and slot-manager upgrade first. |
| 12 | `I-23` | Dynamic byte chunking context-window fix | 15 | **Minor Grounding Error (13)** | Cites non-existent file `src/tmt3/core/frontent.py` (typo for `frontend.py`). High cost (`8–12 CU`) relative to verified `I-21`/`I-16`. |

---

## 2. Evidence-Adjusted Re-Ranking (Top 15)

| Rank | ID | Title | Pillar | Nemotron Score | Adjusted Score (/20) | Toy-Sim Evidence | Key Critique / Rationale |
|---:|---|---|---|---:|---:|---|---|
| 1 | `I-21` | Frozen-base anchor / trust region for E49 cluster | B | 17 | **19** | **KEEP** (`+0.102` vs `+0.710` baseline, common `+0.0007`) | Strongest M4 delta; `0–2 CU`, directly stabilizes E49 rare bytes. |
| 2 | `I-08` | Energy-proportional per-expert rank budget | A | 16 | **18** | **KEEP** (`0.975` vs uniform `0.921` vs subspace `0.876`) | Beats uniform and subspace sharing decisively; matches Arm 4 (`expert_ranks`). |
| 3 | `I-18` | Short-prefix routing (first N bytes) | B | 17 | **18** | **KEEP** (`K=16` prefix 32: ent `0.998`, OOD `1.000`) | Clean empirical backing at `K=16` with `0` dead experts. |
| 4 | `I-16` | Rare-byte logit calibration for `{`, `\t`, `\r` | B | 17 | **18** | **KEEP** (beats `+0.710` unconstrained drift) | Low-risk complement to `I-21`; `2–4 CU`. |
| 5 | `I-07` | Proto-router claim-threshold annealing | A | 17 | **18** | **KEEP** (`load ratio 1.13`, `0` dead experts) | Pure `router.py` config/logic change; `0 CU` to validate first. |
| 6 | `I-03` | Entropy-gated adaptive expert capacity | A | 17 | **16** | **All KEEP** (router load threshold) | Useful at `K=16`, but `capacity_factor=None` is already dropless. |
| 7 | `I-05` | Bounded capacity with replay-safe drop | A | 16 | **16** | **All KEEP** (router load threshold) | Good safety invariant for `reserve_replay_slot`. |
| 8 | `I-20` | Auxiliary byte-frequency regularizer on router logits | B | 16 | **16** | **KEEP** (inverse-freq / calibration family) | Needs `probes_128k` rare-byte coverage fix (0% rare bytes in `probes_128k`). |
| 9 | `I-04` | Aux-loss-free balance bias for learned router | A | 15 | **15** | **All KEEP** (router load threshold) | Ports existing `cosine` bias logic in `router.py` to `learned`. |
| 10 | `I-10` | Replay-free retention via frozen proto-slot + trust region | A | 16 | **15** | Partial (anchor KEEP; no merge) | Safer than `I-47` because it avoids destructive `K=16` weight merging. |
| 11 | `I-01` | Hierarchical coarse-to-fine two-stage routing | A | 16 | **14** | Neutral (`K=16` flat proto already strong) | Flat proto router already hit `1.000` OOD acc & `1.13` load ratio. |
| 12 | `I-12` | K=16 growth gate (claim-rate admission) | A | 16 | **14** | Neutral | Requires extending `k8_package_contract` (`5–8` cap) in `package.py`. |
| 13 | `I-31` | Multi-adapter kernel fusion (MLX path) | C | 15 | **13** | **MLX KEEP** (`1.15–5.96×`), **Torch CPU KILL** (`0.14–1.00×`) | Platform-specific engineering win; `experts.py` already packs `top_k=1`. |
| 14 | `I-06` | Subspace-shared LoRA experts | A | 16 | **12** | **Weakened** (`0.876` vs `0.975` energy-prop) | Dominated by `I-08` in M4 LoRA rank allocation sim. |
| 15 | `I-47` | Sleep/wake trust-region merging | D | 17 | **10** | **KILL** (`cos 0.201–0.268`, all ops failed worst-task loss) | Do not spend CU on high-conflict `K=16` merging. |

---

## 3. Top 5 Ready-to-Pre-Register Experiments (Wave 1 ≤ 60 CU inside `206.09 CU`)

### Exp 1 — `I-21`: Frozen-Base Anchor / Trust Region for E49 Rare-Byte Cluster
- **Grounding:** `NOVEL_HYPOTHESIS` (grounded in E49 findings from `docs/p5-prereq-0cu_results.md`).
- **Hypothesis & Touchpoints:** Freezing the high-norm collapsed embedding cluster rows (or bounding them within a small L2 trust region around the Phase 3 anchor) prevents adapter gradients from worsening `{`, `\t`, `\r` CE drift without hurting common bytes. Touchpoints: `src/tmt3/cl/lora.py` (hook/freeze mask), `src/tmt3/core/pretrained.py` (freeze logic).
- **Null Control / Baseline:** Unconstrained adapter training on the same seed, batch order, and step budget (matched params/FLOPs).
- **Falsifiable Pass/Fail Gate:** Across **3 seeds**, rare-byte CE delta `≤ +0.15` (down from `+0.710` unconstrained toy baseline) **AND** common-byte CE penalty `≤ +0.005` on coding-heavy evaluation slices.
- **Estimated CU Cost:** **4 CU** (fits easily inside `206.09 CU`; tiny freeze-mask delta).
- **Kill Switch / Stop Condition:** Abort immediately after seed 0 step 200 if rare-byte CE delta exceeds `+0.25` or common-byte CE degrades by `> +0.01`.

### Exp 2 — `I-08`: Energy-Proportional Per-Expert Rank Allocation (`r32/r16/r8` vs Uniform `r16`)
- **Grounding:** `Not All Task Vectors Need Equal Rank: Energy-Proportional Allocation for Model Merging` (Cho et al., 2026) — https://arxiv.org/abs/2609.24517.
- **Hypothesis & Touchpoints:** Allocating LoRA rank proportional to task energy (gradient norm / loss reduction, e.g., `T1=r32`, others `r16`/`r8`) under the `≤ 15%` ADR-0027 parameter cap beats uniform `r16` and shared-subspace proxies. Touchpoints: `src/tmt3/moe/experts.py` (`ExpertConfig.expert_ranks`, `_MixedRankBlockExperts`), `src/tmt3/moe/package.py`.
- **Null Control / Baseline:** Uniform `r16` across all experts with matched total live-adapter parameter count and matched training tokens.
- **Falsifiable Pass/Fail Gate:** Across **3 seeds**, energy-proportional allocation improves `T1` eval bpb by `≥ 0.015` (or ≥ +2% accuracy proxy) vs uniform `r16` with zero regression (`≤ +0.005` bpb) on `T2`/`T3` and total adapter params `≤ 15%` of base.
- **Estimated CU Cost:** **12 CU** (Wave 1 total `16 CU` so far; well within `206.09 CU`).
- **Kill Switch / Stop Condition:** Stop if seed 0 total adapter params exceed `15%` cap or `T1` bpb trails uniform `r16` at 50% of training steps.

### Exp 3 — `I-18`: Short-Prefix Routing (`prefix=32` Bytes) at `K=8 → K=16`
- **Grounding:** `When Tokenizers Fail: Byte-Level Chunking for Zero-Shot Transfer to Low-Resource Languages` (Kumar et al., 2026) — https://arxiv.org/abs/2608.27658.
- **Hypothesis & Touchpoints:** Pooling only the first 32 bytes instead of the full sequence concentrates rare-byte/structural cues (`{`, `import`, `#`) and keeps routing balanced and OOD-robust. Touchpoints: `src/tmt3/moe/router.py` (`MoERouter` pooling input), `src/tmt3/moe/experts.py`.
- **Null Control / Baseline:** Full-sequence mean-pooled routing (`router.py` default) with identical `K`, `sim_threshold`, and step budget.
- **Falsifiable Pass/Fail Gate:** Across **3 seeds**, `prefix=32` achieves normalized routing entropy `≥ 0.95`, load ratio `≤ 1.25`, `0` dead experts, and improves code-vs-prose OOD routing accuracy by `≥ +1.5%` (or matches `1.000` toy ceiling without hurting downstream bpb by `> +0.005`).
- **Estimated CU Cost:** **8 CU** (Wave 1 total `24 CU` so far).
- **Kill Switch / Stop Condition:** Stop at first eval window if dead experts `> 0` or load ratio exceeds `1.6`.

### Exp 4 — `I-16`: Rare-Byte Logit Calibration (`{`, `\t`, `\r`) + Inverse-Freq Weighting
- **Grounding:** `NOVEL_HYPOTHESIS` (grounded in E49 verified cluster stats in `docs/p5-prereq-0cu_results.md`).
- **Hypothesis & Touchpoints:** Adding a lightweight per-byte logit bias/calibration for the E49 cluster (`{`, `\t`, `\r`) paired with inverse-frequency weighting suppresses rare-byte drift while keeping common-byte perplexity flat. Touchpoints: `src/tmt3/core/frontend.py` (embedding/head), `src/tmt3/moe/router.py`.
- **Null Control / Baseline:** Uncalibrated tied head/embedding with matched training steps and optimizer config; compare also against `I-21` alone.
- **Falsifiable Pass/Fail Gate:** Across **3 seeds**, rare-byte CE delta `≤ +0.12` on coding slices and common-byte CE penalty `≤ +0.005`, with measurable improvement over uncalibrated baseline (`Δ ≥ 0.05` CE).
- **Estimated CU Cost:** **6 CU** (Wave 1 total `30 CU` so far).
- **Kill Switch / Stop Condition:** Abort if rare-byte ECE/CE worsens vs uncalibrated baseline at step 250 or if common-byte CE degrades by `> +0.01`.

### Exp 5 — `I-07`: Proto-Router Claim-Threshold Annealing (`sim_threshold` Schedule)
- **Grounding:** `Hyperbolic Prototype Routing for Rehearsal-Free Class-Incremental Learning` (Zhao et al., 2026) — https://arxiv.org/abs/2609.39550.
- **Hypothesis & Touchpoints:** Annealing `sim_threshold` upward from `0.8125` across stages allows free slot acquisition early and prevents late-stage slot proliferation / replay-slot (`s1`) collisions. Touchpoints: `src/tmt3/moe/router.py` (`RouterConfig.sim_threshold`, `_claim_slot`), `src/tmt3/moe/package.py` (`k8_package_contract`).
- **Null Control / Baseline:** Static `sim_threshold=0.8125` on the exact same `T1 → T2 → T3` task order and seeds.
- **Falsifiable Pass/Fail Gate:** Across **3 seeds**, `0` replay-slot collisions across all stages, `0` dead experts, load ratio `≤ 1.25`, and retained `T1` bpb penalty `≤ +0.01` vs static threshold.
- **Estimated CU Cost:** **4 CU** (Wave 1 total **`34 CU`**, leaving **`172.09 CU`** headroom out of `206.09 CU`).
- **Kill Switch / Stop Condition:** Abort immediately if any stage drops below `reserve_replay_slot` integrity or dead experts `> 0`.

**Total Wave 1 Pre-Registered Budget:** `4 + 12 + 8 + 6 + 4 = 34 CU` (well under the `60 CU` Wave 1 cap and `206.09 CU` remaining settlement).

---

## 4. Recommended `0-CU` Next Steps (Before Spending 1 CU)

1. **Replay-trace unit test for `I-07` (`sim_threshold` annealing):** Replay `CL_frozen` traces in CPU through `src/tmt3/moe/router.py` with static vs annealed `sim_threshold` and assert `0` replay-slot collisions.
2. **Rare-byte eval slice check for `I-21`/`I-16`:** Add a read-only byte-frequency check to `tools/` or `tests/` confirming coding-heavy eval slices actually contain `{`, `\t`, `\r` (unlike `probes_128k`, which has `0%` rare-byte share).
3. **Platform-gated dispatch benchmark for `I-31`:** Keep `_MixedRankBlockExperts` packed path enabled for MLX (`1.15–5.96×` speedup) and explicitly disable/bypass grouped dispatch on Torch CPU (`0.14–1.00×` slowdown).
4. **Do NOT modify `t0_cache.py` `_sdpa_settings`:** Preserve PR #47's full-fingerprint invalidation contract; only run `I-34` (calibration snapshot reuse) if covered by a unit test asserting `code_hash` + `_sdpa_settings` invalidation.
5. **Pre-extend `k8_package_contract` design note before any `K=16` paid run:** Document the schema bump (`max_experts: 8 -> 16`) and `reserve_replay_slot` invariant in `src/tmt3/moe/package.py` without touching v2 compatibility.
