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

## 6. Recommended `0-CU` Next Steps Before Spending 1 CU

1. Pull Mac M4 `tools/toy_sims/` commit `6169c829fdd0c39157844f143669205896126a42` into `wip/swarm-s4-research` (or a dedicated PR) if permanent archival of the sim scripts is desired.
2. Pair `I-21` and `I-16` with `S3-03`'s `E49` code-byte probe so rare-byte drift is actually measured on `{`, `\t`, `\r` (not masked by `probes_128k` having `0%` hits).
3. Complete contract design for `K=8 → K=16+` in `src/tmt3/moe/package.py` before running any `K>8` GPU experiment.
4. Keep `I-31` scoped to **MLX / GPU backends only** — do not chase grouped LoRA dispatch speedups on Torch CPU.
