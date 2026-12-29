# S4-02a Research Idea Catalog — tmt-v3 (Adapter-MoE Phase 4b / P5)

**Worker:** `s4-02a-ideas` (Depth-2 Leaf, Domain S4 `paper-scout-and-ideation`, archlinux)  
**Base commit:** `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2` (`Merge pull request #47`)  
**Worktree:** `/home/baku/.t3/worktrees/tmt3/t3-a1706a6a-1acd68a5e4a4da9a`  
**Output file:** `docs/research/ideas_draft_nemotron.md` (this file)  
**CU constraint:** `0.00 CU` for this draft — read-only inspection + writing only. No GPU training, no heavy jobs.  
**Budget context:** remaining paid-CU settlement `207.05 → 206.09 CU` (see `docs/p5-o1-reserve-het_results.md`); `P5-O2` (label-free blending) is **NO-GO**; `P5-O1` Option B (replay-slot verification + `T1=r32` heterogeneous rank, `10.58% ≤ 15%` ADR-0027 cap) is the recommended paid next step.

## Method / grounding rules

- Every idea carries a `Grounding` field that is either (a) an exact verified citation from `origin/wip/swarm-s4-papers:docs/research/verified_papers.json` (title + URL, as listed in `paper_scout_summary_2026-12-28.md`) or (b) `NOVEL_HYPOTHESIS` for an original/ungrounded idea.
- Every idea is labelled with its pillar and a `0-CU Toy Falsification Test` — a concrete 1-sentence CPU/MLX toy simulation that can kill/keep the idea fast without CU.
- `Estimated CU if promoted` is a rough bound inside the `206.09 CU` remaining budget; `0 CU` marks pure runtime/engineering wins.
- Scores are 1–5 each for `Impact`, `Feasibility` (0-CU CPU/MLX testable, fits 206.09 CU), `Novelty`, `Falsifiability` (killable fast with a toy sim); `Total = sum, out of 20`.

**Source materials inspected (read-only):**
- `git show origin/wip/swarm-s4-papers:docs/research/verified_papers.json` (42 verified papers, 6 themes)
- `git show origin/wip/swarm-s4-papers:docs/research/paper_scout_summary_2026-12-28.md`
- `src/tmt3/moe/router.py` (MoERouter: learned/oracle/proto/cosine, top-1 locked, switch aux loss, proto centroid bank, `active_mask`, cosine-linear bias)
- `src/tmt3/moe/package.py` (`k8_package_contract`: K bounded at 8, 5–8 logical experts, reserved replay slot, stable UIDs, weights-only, not resumable)
- `src/tmt3/moe/experts.py`, `src/tmt3/moe/arms.py`, `src/tmt3/moe/sleep.py`, `src/tmt3/moe/serving.py`
- `src/tmt3/cl/lora.py` (rank-16, alpha 32, 7 targets, 2,088,960 params/adapter, hotswap `param.data.copy_()`)
- `src/tmt3/cl/t0_cache.py` (T0 snapshot cache: fingerprint + code_hash + `_sdpa_settings`, post-#47)
- `src/tmt3/eval/ce_ruler.py`, `src/tmt3/train/pretrain.py`, `src/tmt3/train/tracer.py` (SLEEP/WAKEr copy curriculum over T1/T2 backlog)
- `src/tmt3/formats/lifelog.py` (`TRUST_TIERS = ("T0","T1","T2","T3")`)
- `docs/p5-prereq-0cu_results.md` (E49 byte-ID closure: embedding `[256,640]` tied to head; collapsed high-norm cluster norm 4.08 vs 1.65; `{`=0x7b 125,175 hits, tab=0x09 1,886, CR=0x0d 34)
- `docs/p5-o1-reserve-het_results.md` (Arm 4: ranks 32/16/16/16, 5,222,400 params = 10.58%, T1 +0.04477 bpb vs uniform reserve; settlement 206.09 CU)
- `docs/p35_overnight_results.md`, `docs/p35-w2a-unconfounded-s1_results.md`, `docs/p35-wave2-locked-slots_results.md` (slot-collapse, leak-driven forgetting, `frozen_slots_final=[0,2,3]`, slot 1 = `fw_replay`/synth)
- `docs/notes/phase4b-adapter-moe-draft.md` (locked K=4 = 1 shared + 3 domain experts, spawn may grow to max_K=8; locked top-1 softmax; resident stack / slot hotswap)
- `git log --oneline -n 15 90d1e1b9` (#44 opt-stage-io-and-sync, #45 opt-eval-pipeline-speed, #46 opt-mixed-rank-dispatch packed rank groups, #47 opt-t0-eval-cache T0 snapshot invalidate-on-SDPA-change)

---

## Pillar A — K=8 → K=16+ Expert Scaling Wins (15 ideas)

**Routing sharpness, load balance, capacity factor, rank/budget allocation, subspace sharing, hierarchical/coarse-to-fine routing, virtual/shared experts, prototype routing, replay-free retention.**

### I-01 — Hierarchical coarse-to-fine two-stage routing
**Pillar:** A  
**Grounding:** `Read-ME: Refactorizing LLMs as Router-Decoupled Mixture of Experts with System Co-Design` (Cai et al., 2024) — https://arxiv.org/abs/2410.19123 (decouples routing from expert compute)  
**Hypothesis / Mechanism:** A cheap cluster router (pooled doc → cluster logits over `C` clusters) selects a small expert subset per cluster, then a second router picks among that subset. In `src/tmt3/moe/router.py` this adds a second `MoERouter` (cluster→expert) gating `top_idx` so most of the 8–16 experts are never materialized per doc, cutting the packed-LoRA dispatch width after #46. Routing sharpness improves because the first stage filters out irrelevant experts.  
**Scores:** Impact 4, Feasibility 4, Novelty 3, Falsifiability 5, **Total 16**  
**0-CU Toy Falsification Test:** Simulate a 4-cluster × 4-expert routing on random pooled vectors in CPU/MLX and verify the two-stage top-1 picks the same expert as flat top-1 within 1% while halving active experts.  
**Estimated CU if promoted:** 6–10 CU (two-stage router wiring + packed-dispatch integration).

### I-02 — Virtual/shared expert bank + residual (decouple routing from expert compute)
**Pillar:** A  
**Grounding:** `Read-ME: Refactorizing LLMs as Router-Decoupled Mixture of Experts with System Co-Design` (Cai et al., 2024) — https://arxiv.org/abs/2410.19123 ; `Expert Upcycling: Shifting the Compute-Efficient Frontier of Mixture-of-Experts` (Dwivedi et al., 2026) — https://arxiv.org/abs/2604.19835 (fixed-active-compute scaling with expert count)  
**Hypothesis / Mechanism:** Keep the resident expert stack small (K=4–8 resident) but route to a larger *virtual* bank (K=16+) whose weights are linear combinations / residuals of resident experts (Read-ME decoupling). Active compute stays fixed while effective expert count grows, addressing the Expert Upcycling fixed-active-compute frontier. Implemented as a virtual-expert projection in `src/tmt3/moe/experts.py` `ExpertStack` combining resident `A`/`B` blocks.  
**Scores:** Impact 5, Feasibility 3, Novelty 4, Falsifiability 4, **Total 16**  
**0-CU Toy Falsification Test:** Build a CPU/MLX toy MoE where virtual experts = convex combos of 4 resident experts and confirm loss on a held-out CL stream matches an 8-expert flat MoE at equal active compute.  
**Estimated CU if promoted:** 8–12 CU.

### I-03 — Entropy-gated adaptive expert capacity
**Pillar:** A  
**Grounding:** `EntropyMoE: Entropy-Aware Sparse Expert Routing for Tokenizer-Free LLMs` (Liu et al., 2026) — https://arxiv.org/abs/2608.06398 (entropy-aware sparse routing)  
**Hypothesis / Mechanism:** Replace fixed `capacity_factor` (router.py `capacity_mask`) with a per-doc capacity scaled by routing entropy: low-entropy (confident) docs use fewer experts / smaller capacity, high-entropy docs get more. This sharpens routing on easy docs and protects hard docs from being dropped, improving load balance under `RepetitionCurse` OOD stress without raising average compute.  
**Scores:** Impact 4, Feasibility 4, Novelty 4, Falsifiability 5, **Total 17**  
**0-CU Toy Falsification Test:** In a CPU/MLX toy router, route 1000 synthetic docs through top-1 with entropy-scaled capacity and check dropped-fraction stays near 0 while expert load variance drops vs fixed capacity.  
**Estimated CU if promoted:** 4–7 CU.

### I-04 — Extend DeepSeek-style aux-loss-free balance bias to the learned router
**Pillar:** A  
**Grounding:** `Router Upcycling: Leveraging Mixture-of-Routers in Mixture-of-Experts Upcycling` (Ran et al., 2025) — https://arxiv.org/abs/2509.00679 (router diversity / balance)  
**Hypothesis / Mechanism:** `router.py` already implements aux-loss-free bias updates (`update_balance_bias`, `cosine_bias`) for the cosine router, but the learned linear router uses `switch_aux_loss` (`alpha * K * sum f_i * P_i`). Port the host-side bias nudges to the learned router so load balance is controlled without a differentiable aux loss, keeping `torch.compile` friendliness and avoiding aux-loss/training-loss interference.  
**Scores:** Impact 3, Feasibility 5, Novelty 2, Falsifiability 5, **Total 15**  
**0-CU Toy Falsification Test:** Run the learned `MoERouter` on a skewed synthetic key distribution in CPU/MLX with and without the bias nudges and confirm expert load variance falls without changing top-1 accuracy.  
**Estimated CU if promoted:** 2–4 CU.

### I-05 — Bounded capacity with replay-safe drop + replay-slot protection
**Pillar:** A  
**Grounding:** `RepetitionCurse: Measuring and Understanding Router Imbalance in MoE LLMs under DoS Stress` (Huang et al., 2025) — https://arxiv.org/abs/2512.23995 (router imbalance under OOD/stress)  
**Hypothesis / Mechanism:** `capacity_factor=None` is dropless (`capacity=B`). Introduce an opt-in bounded capacity where dropped assignments keep weight 0 (already supported) but *never* drop docs routed to the reserved replay slot (`reserve_replay_slot`, package.py K8 contract). This bounds worst-case per-expert compute while guaranteeing replay docs are never capacity-dropped, protecting replay-driven retention under DoS-like routing stress.  
**Scores:** Impact 4, Feasibility 4, Novelty 3, Falsifiability 5, **Total 16**  
**0-CU Toy Falsification Test:** Simulate capacity-constrained routing in CPU/MLX with a reserved replay slot and confirm replay docs are never dropped while total dropped fraction stays bounded.  
**Estimated CU if promoted:** 3–5 CU.

### I-06 — Subspace-shared LoRA experts (shared low-rank subspace + per-expert sparse head)
**Pillar:** A  
**Grounding:** `Shared LoRA Subspaces for almost Strict Continual Learning` (Kaushik et al., 2026) — https://arxiv.org/abs/2602.06043 (subspace sharing to integrate tasks without replay) ; `CLoRA: Parameter-Efficient Continual Learning with Low-Rank Adaptation` (Muralidhara et al., 2025) — https://arxiv.org/abs/2507.19887 (compute-bounded CL LoRA)  
**Hypothesis / Mechanism:** Instead of each of K experts owning a full rank-16 LoRA (2,088,960 params each), share one low-rank subspace `S` (e.g. rank-8, shared across experts) and give each expert only a small sparse head/projection. In `src/tmt3/cl/lora.py` this means `A` is shared (`moe.expert*.blocks.{l}.target_A` shared) and per-expert `B` is tiny. Cuts K=16 expert params roughly in half, fitting the ≤15% live-adapter cap (ADR-0027) with more experts.  
**Scores:** Impact 5, Feasibility 3, Novelty 4, Falsifiability 4, **Total 16**  
**0-CU Toy Falsification Test:** On CPU/MLX, train a shared-subspace LoRA (rank-8 S + per-task head) vs independent rank-16 LoRAs on a 3-task CL split and compare forgetting (BWT) at equal total params.  
**Estimated CU if promoted:** 8–12 CU.

### I-07 — Proto-router claim-threshold annealing (sim_threshold schedule)
**Pillar:** A  
**Grounding:** `Hyperbolic Prototype Routing for Rehearsal-Free Class-Incremental Learning` (Zhao et al., 2026) — https://arxiv.org/abs/2609.39550 (prototype geometry for rehearsal-free retention)  
**Hypothesis / Mechanism:** The proto router (`router.py` `_claim_slot` / `proto_assign`) claims a new slot when max cosine < `sim_threshold` (default 0.8125). Anneal `sim_threshold` upward over stages so early stages spawn freely (acquisition) and later stages become conservative (retention), preventing late-stage slot proliferation that collapses the replay slot. Directly addresses the `s1` freeze-collision root cause in `docs/p5-prereq-0cu_results.md`.  
**Scores:** Impact 4, Feasibility 5, Novelty 3, Falsifiability 5, **Total 17**  
**0-CU Toy Falsification Test:** Replay the `CL_frozen_s2` / `rev_s0` traces in CPU/MLX with an annealed `sim_threshold` and confirm slot 1 stays reserved for replay and `T2` claims its own slot.  
**Estimated CU if promoted:** 0 CU (router config only; pure logic change).

### I-08 — Energy-proportional per-expert rank budget (sleep-time rank reallocation)
**Pillar:** A  
**Grounding:** `Not All Task Vectors Need Equal Rank: Energy-Proportional Allocation for Model Merging` (Cho et al., 2026) — https://arxiv.org/abs/2609.24517 (rank allocation by task energy) ; `Auto-FlexSwitch: Efficient Dynamic Model Merging via Learnable Task Vector Compression` (Gao et al., 2026) — https://arxiv.org/abs/2604.28109  
**Hypothesis / Mechanism:** Allocate per-expert LoRA rank proportional to each task's "energy" (gradient norm / loss reduction) rather than uniform r16. `T1` gets r32 (as in Arm 4 `CL_rsv_het_r32_s0`, ranks 32/16/16/16), rare-byte-heavy tasks get more, easy tasks less. Sum of ranks stays under the 15% cap. Implemented in `src/tmt3/cl/lora.py` per-expert `rank` + `src/tmt3/moe/sleep.py` reallocation at sleep.  
**Scores:** Impact 5, Feasibility 3, Novelty 4, Falsifiability 4, **Total 16**  
**0-CU Toy Falsification Test:** Simulate rank reallocation by energy on a 3-task toy CL in CPU/MLX and confirm T1 loss improves while total params stay ≤ the r16×K baseline.  
**Estimated CU if promoted:** 6–10 CU.

### I-09 — Virtual experts by upcycling frozen base slices
**Pillar:** A  
**Grounding:** `Upcycling Large Language Models into Mixture of Experts` (He et al., 2024) — https://arxiv.org/abs/2410.07524 (dense→MoE conversion / virtual experts)  
**Hypothesis / Mechanism:** Derive K virtual experts from disjoint slices/channels of the frozen Phase 3 base (per-head or per-MLP-channel projections) plus a tiny per-expert LoRA head. Routing picks a virtual expert; active compute stays near the frozen base (no K× multiplier). This gives the scaling benefit of more experts without K× adapter params, directly supporting K=8→K=16+ under a fixed CU budget.  
**Scores:** Impact 4, Feasibility 3, Novelty 4, Falsifiability 4, **Total 15**  
**0-CU Toy Falsification Test:** In CPU/MLX, construct 4 virtual experts from disjoint channel slices of a frozen toy base and route docs to them; verify loss matches a dense fine-tune at equal active compute.  
**Estimated CU if promoted:** 8–14 CU.

### I-10 — Replay-free retention via frozen proto-slot + trust region
**Pillar:** A  
**Grounding:** `Hyperbolic Prototype Routing for Rehearsal-Free Class-Incremental Learning` (Zhao et al., 2026) — https://arxiv.org/abs/2609.39550 ; `Semi-parametric Memory Consolidation: Towards Brain-like Deep Continual Learning` (Liu et al., 2025) — https://arxiv.org/abs/2504.14727  
**Hypothesis / Mechanism:** After a task's proto slot is claimed and locked (`proto_locked`, `end_stage` lock-at-stage-end), freeze its LoRA weights inside a small trust region around the frozen-base anchor (no replay buffer needed). Retention is carried by the locked prototype + centroid rather than replay bytes, directly targeting the replay-slot collision bug (`fw_replay` claiming `s1`) from `docs/p5-prereq-0cu_results.md`.  
**Scores:** Impact 4, Feasibility 4, Novelty 3, Falsifiability 5, **Total 16**  
**0-CU Toy Falsification Test:** Simulate two tasks in CPU/MLX where task-2 training is constrained to a trust region around task-1's locked slot and confirm task-1 loss does not regress without any replay.  
**Estimated CU if promoted:** 4–7 CU.

### I-11 — Router-diversity ensemble (multiple routers vote)
**Pillar:** A  
**Grounding:** `Router Upcycling: Leveraging Mixture-of-Routers in Mixture-of-Experts Upcycling` (Ran et al., 2025) — https://arxiv.org/abs/2509.00679 ; `RouteScan: A Non-Intrusive Approach to Auditing MoE LLMs Safety via Expert Routing Telemetry` (Lv et al., 2026) — https://arxiv.org/abs/2605.24817 (read-only routing telemetry)  
**Hypothesis / Mechanism:** Maintain two routers (learned linear + cosine-linear) and have them vote/average logits; disagreement (telemetry) flags OOD docs for the reserved replay slot. Router diversity reduces collapse to a single dominant slot (the `s1` freeze failure) and gives a read-only audit surface for routing imbalance under stress.  
**Scores:** Impact 3, Feasibility 4, Novelty 3, Falsifiability 5, **Total 15**  
**0-CU Toy Falsification Test:** Run learned + cosine routers on the same synthetic keys in CPU/MLX, average logits, and check expert load variance drops vs either router alone.  
**Estimated CU if promoted:** 4–7 CU.

### I-12 — K=16 growth gate: admit new expert only on sustained proto claim rate
**Pillar:** A  
**Grounding:** `Expert Upcycling: Shifting the Compute-Efficient Frontier of Mixture-of-Experts` (Dwivedi et al., 2026) — https://arxiv.org/abs/2604.19835 (fixed-active-compute scaling with expert count)  
**Hypothesis / Mechanism:** Grow active experts from K=8 toward K=16 only when the proto router's claim rate stays above a threshold for N consecutive windows (evidence the current experts are saturated). Each admitted expert starts seeded from a frozen-base key (`seed_centroid`) and opens probation. Prevents wasteful expert proliferation and keeps active compute fixed until justified.  
**Scores:** Impact 4, Feasibility 4, Novelty 3, Falsifiability 5, **Total 16**  
**0-CU Toy Falsification Test:** Simulate claim-rate-triggered growth in CPU/MLX on a streaming doc sequence and confirm experts are added only when per-expert load is saturated.  
**Estimated CU if promoted:** 5–8 CU.

### I-13 — Cross-expert down_proj / window o_proj weight sharing (ADR-0027 substrate)
**Pillar:** A  
**Grounding:** `Shared LoRA Subspaces for almost Strict Continual Learning` (Kaushik et al., 2026) — https://arxiv.org/abs/2602.06043 ; takeaway in `paper_scout_summary_2026-12-28.md` (ADR-0027 rank-16, `down_proj` + window-`o_proj`, ≤15% live-adapter cap)  
**Hypothesis / Mechanism:** ADR-0027's substrate shares `down_proj` and window `o_proj` across experts. Extend this: share the down-projection (`B` of `down`) across all K experts while keeping per-expert up/gate (`A` of `gate`/`up`). Reduces per-expert params so K=16 fits the 15% cap, with the router choosing which expert's up-path to apply to a shared down-path.  
**Scores:** Impact 4, Feasibility 3, Novelty 4, Falsifiability 4, **Total 15**  
**0-CU Toy Falsification Test:** Build a toy MoE in CPU/MLX with shared down_proj and per-expert up_proj; verify loss on a CL split matches independent down_proj within noise at half the params.  
**Estimated CU if promoted:** 7–11 CU.

### I-14 — Expert stochastic depth / dropout for routing sharpness
**Pillar:** A  
**Grounding:** `RepetitionCurse: Measuring and Understanding Router Imbalance in MoE LLMs under DoS Stress` (Huang et al., 2025) — https://arxiv.org/abs/2512.23995  
**Hypothesis / Mechanism:** Randomly drop (zero-weight) a small fraction of experts per forward during training so the router cannot rely on a single dominant expert. Forces the router to distribute load and sharpens the softmax, combating the `s1` replay-slot dominance observed in `docs/p35-wave2-locked-slots_results.md`. Stochastic depth is compile-friendly (static mask).  
**Scores:** Impact 3, Feasibility 5, Novelty 2, Falsifiability 5, **Total 15**  
**0-CU Toy Falsification Test:** Apply expert dropout to a CPU/MLX toy MoE during training and confirm load variance decreases and no single expert dominates.  
**Estimated CU if promoted:** 0–2 CU.

### I-15 — Top-2 soft gating ablation vs locked top-1 (measure, don't assume)
**Pillar:** A  
**Grounding:** `paper_scout_summary_2026-12-28.md` takeaway ("Locked: top-1 softmax; top-2 is a flag-gated ablation, never the default")  
**Hypothesis / Mechanism:** The draft notes lock top-1 softmax and mark top-2 as a flag-gated ablation. Run the top-2 ablation (already supported in `router.py` `top_k`) against locked top-1 on the same K=8 Phase 4b substrate and measure BWT/ACQUIRE. If top-2 wins on retention without exceeding the compute budget, promote it; otherwise the lock is justified. This is a measurement idea that de-risks the K=8→K=16 path.  
**Scores:** Impact 3, Feasibility 5, Novelty 1, Falsifiability 5, **Total 14**  
**0-CU Toy Falsification Test:** Run top-1 vs top-2 on a CPU/MLX 3-task toy MoE with identical budgets and compare BWT and per-expert load.  
**Estimated CU if promoted:** 2–4 CU.

---

## Pillar B — T1 / Rare-Byte ({, \t, \r}) Drift Fixes (E49) (15 ideas)

**Short-prefix routing, byte-boundary/punctuation-aware gating, rare-byte logit calibration, entropy-aware routing, auxiliary byte-frequency regularizers, frozen-base anchor / trust region, byte-patch / context-window fixes.**

### I-16 — Rare-byte logit calibration for {, \t, \r (E49)
**Pillar:** B  
**Grounding:** `docs/p5-prereq-0cu_results.md` Task (d) E49 Byte-ID Embedding Closure (embedding `[256,640]` tied to head; collapsed high-norm cluster contains `{`=0x7b, tab=0x09, CR=0x0d) — NOVEL_HYPOTHESIS for the calibration mechanism  
**Hypothesis / Mechanism:** The E49 analysis shows active bytes `{`, tab, CR share a collapsed high-norm embedding cluster (norm 4.08 vs 1.65 complement) with the embedding weight-tied to the head. Add a per-byte logit calibration (small bias/lookup) for these rare/special bytes so the router/head doesn't over- or under-confidently route on them. Applied in `src/tmt3/core/frontend.py` (embedding) or at the router logits for byte-class features.  
**Scores:** Impact 4, Feasibility 5, Novelty 3, Falsifiability 5, **Total 17**  
**0-CU Toy Falsification Test:** On CPU/MLX, compute byte cosine-similarity clusters on a toy embedding and confirm a per-byte bias for `{`/tab/CR reduces head-logit variance on coding-like sequences.  
**Estimated CU if promoted:** 2–4 CU.

### I-17 — Byte-boundary / punctuation-aware gating
**Pillar:** B  
**Grounding:** `Byte Patches versus BPE at Matched Data: A Matched-Twin Comparison at 350M Parameters` (Maliyawala et al., 2026) — https://arxiv.org/abs/2611.31790 ; `TOFU: Tokens or Fragments of UTF-8? Inspecting Tokenizer Vocabularies at the Byte Level` (Liang et al., 2026) — https://arxiv.org/abs/2612.35311  
**Hypothesis / Mechanism:** Route on byte-class features (control vs printable vs UTF-8 lead vs `{`/tab/CR) appended to the pooled document vector in `src/tmt3/moe/router.py` `route()`. Punctuation/rare bytes (`{` opens code blocks, tab/CR structure code) are strong document-class signals for coding-heavy Phase 3.5 workloads; making the gate byte-boundary aware improves routing for code tasks without changing the base.  
**Scores:** Impact 4, Feasibility 4, Novelty 3, Falsifiability 5, **Total 16**  
**0-CU Toy Falsification Test:** Append a byte-class histogram to a CPU/MLX toy router input and verify routing accuracy on code vs prose docs improves vs pooled-mean-only input.  
**Estimated CU if promoted:** 3–6 CU.

### I-18 — Short-prefix routing (route on first N bytes, not pooled mean)
**Pillar:** B  
**Grounding:** `When Tokenizers Fail: Byte-Level Chunking for Zero-Shot Transfer to Low-Resource Languages` (Kumar et al., 2026) — https://arxiv.org/abs/2608.27658 ; `H-Net++: Hierarchical Dynamic Chunking for Tokenizer-Free Language Modelling` (Zakershahrak et al., 2025) — https://arxiv.org/abs/2508.05628  
**Hypothesis / Mechanism:** The router currently pools over the whole document (`src/tmt3/moe/router.py` docstring: "mean of the embedding output over the sequence"). For short code snippets, the first bytes (`{`, `import`, `#`) carry most of the class signal. Route on a short prefix (first N bytes / a `[CLS]`-like prefix token) so rare-byte structure at the start of a document drives the expert decision. Reduces dilution of rare-byte signal by long tails.  
**Scores:** Impact 4, Feasibility 5, Novelty 3, Falsifiability 5, **Total 17**  
**0-CU Toy Falsification Test:** In CPU/MLX, route synthetic docs where the class is encoded in the first 4 bytes; compare short-prefix routing vs full-sequence mean pooling accuracy.  
**Estimated CU if promoted:** 3–5 CU.

### I-19 — Entropy-aware routing over byte patches (EntropyMoE port)
**Pillar:** B  
**Grounding:** `EntropyMoE: Entropy-Aware Sparse Expert Routing for Tokenizer-Free LLMs` (Liu et al., 2026) — https://arxiv.org/abs/2608.06398 (sparse routing over byte patches; cross-listed byte_lm/routing_ood)  
**Hypothesis / Mechanism:** Gate compute per byte-patch by routing entropy: low-entropy patches (repetitive whitespace/controls like tab/CR runs) route to a cheap/shared expert; high-entropy patches (code with `{`) route to full experts. Applied at the router (`src/tmt3/moe/router.py`) over byte-patch inputs if a byte-patch front-end (ADR-0019/ADR-0020) is ever adopted. Cuts compute on the very bytes E49 flags as problematic.  
**Scores:** Impact 4, Feasibility 3, Novelty 4, Falsifiability 4, **Total 15**  
**0-CU Toy Falsification Test:** Simulate byte-patch entropy gating in CPU/MLX on a synthetic byte stream and confirm compute saved on low-entropy runs with no loss on high-entropy code patches.  
**Estimated CU if promoted:** 6–10 CU.

### I-20 — Auxiliary byte-frequency regularizer on router logits
**Pillar:** B  
**Grounding:** `docs/p5-prereq-0cu_results.md` E49 (rare bytes `{`, tab, CR are active but clustered) — NOVEL_HYPOTHESIS for the regularizer  
**Hypothesis / Mechanism:** Add an aux loss term to `switch_aux_loss` (`router.py`) that penalizes the router for under-assigning docs containing rare bytes (`{`/tab/CR) to the experts that handle them. Byte-frequency is computed host-side per doc (cheap, no GPU) and fed as a regularizer, so rare-byte docs are not routed to the wrong expert and dropped by capacity. Counters E49 drift at routing time.  
**Scores:** Impact 4, Feasibility 4, Novelty 3, Falsifiability 5, **Total 16**  
**0-CU Toy Falsification Test:** Add the byte-frequency aux term to a CPU/MLX toy router and confirm rare-byte docs get routed to the matching expert at higher rate with no load-collapse.  
**Estimated CU if promoted:** 3–6 CU.

### I-21 — Frozen-base anchor / trust region for the E49 embedding cluster
**Pillar:** B  
**Grounding:** `docs/p5-prereq-0cu_results.md` E49 (embedding `[256,640]` weight-tied to head, high-norm collapsed cluster) — NOVEL_HYPOTHESIS for the trust region  
**Hypothesis / Mechanism:** Since `{`, tab, CR live in a collapsed high-norm cluster tied to the head, freeze that cluster's embedding rows (or constrain them in a small trust region around the immutable Phase 3 anchor `phase3-window-final-step061035`, sha `3003b015`) during adapter training. This stops adapter gradients from further collapsing rare-byte embeddings, protecting coding-heavy workloads where E49 bytes matter. Applied in `src/tmt3/cl/lora.py` hook + `src/tmt3/core/pretrained.py` freeze logic.  
**Scores:** Impact 4, Feasibility 5, Novelty 3, Falsifiability 5, **Total 17**  
**0-CU Toy Falsification Test:** Freeze the top-N high-norm embedding rows in a CPU/MLX toy model and confirm rare-byte (`{`/tab/CR) downstream loss stops drifting during adapter fine-tuning.  
**Estimated CU if promoted:** 0–2 CU (config/freeze only).

### I-22 — Byte-patch front-end ablation (Byte Patches vs BPE)
**Pillar:** B  
**Grounding:** `Byte Patches versus BPE at Matched Data: A Matched-Twin Comparison at 350M Parameters` (Maliyawala et al., 2026) — https://arxiv.org/abs/2611.31790 ; `Decoupling the Benefits of Subword Tokenization for Language Model Training via Byte-level Simulation` (Gigant et al., 2026) — https://arxiv.org/abs/2604.27263  
**Hypothesis / Mechanism:** Replace the BPE byte vocab (256) front-end (`src/tmt3/core/frontend.py` embedding `[256, 640]`) with byte patches (fixed-size byte groups) and compare on the same substrate. Maliyawala shows byte-patches lose ~5.2% relative to BPE at matched bytes; the gap may close with dynamic chunking/entropy gating. This is an ablation to decide whether the E49 byte-cluster problem is intrinsic to the byte vocab.  
**Scores:** Impact 4, Feasibility 3, Novelty 3, Falsifiability 4, **Total 14**  
**0-CU Toy Falsification Test:** Train a tiny CPU/MLX byte-LM with byte patches vs 256-byte BPE on matched bytes and compare loss at equal params/steps.  
**Estimated CU if promoted:** 10–16 CU (largest B item; front-end change).

### I-23 — Dynamic byte chunking context-window fix
**Pillar:** B  
**Grounding:** `H-Net++: Hierarchical Dynamic Chunking for Tokenizer-Free Language Modelling in Morphologically-Rich Languages` (Zakershahrak et al., 2025) — https://arxiv.org/abs/2508.05628 ; `When Tokenizers Fail: Byte-Level Chunking for Zero-Shot Transfer` (Kumar et al., 2026) — https://arxiv.org/abs/2608.27658  
**Hypothesis / Mechanism:** Fixed window=512 / seq=1024 dilutes rare-byte structure. Learn dynamic byte chunk boundaries (H-Net++ style) so code tokens (`{`, tab, CR) form their own chunks and the router sees chunk-level rather than byte-level signals. A context-window fix that makes rare bytes structurally salient instead of diluted. Applied in `src/tmt3/core/frontent.py` chunking.  
**Scores:** Impact 4, Feasibility 3, Novelty 4, Falsifiability 4, **Total 15**  
**0-CU Toy Falsification Test:** Simulate dynamic byte chunking in CPU/MLX on code-like byte sequences and confirm rare bytes co-chunk with their context, improving a downstream classification proxy.  
**Estimated CU if promoted:** 8–12 CU.

### I-24 — Orthonormal re-init of the collapsed embedding cluster
**Pillar:** B  
**Grounding:** `docs/p5-prereq-0cu_results.md` E49 (core 57-byte clique min cos 0.9747, L2 norm 4.08 vs 1.65) — NOVEL_HYPOTHESIS  
**Hypothesis / Mechanism:** The E49 cluster is over-collapsed (cosine >0.97). Re-initialize the cluster's embedding rows to be more orthogonal / spread out (lower intra-cluster cosine, normalized norms) so rare bytes are distinguishable. Since embedding is weight-tied to the head, this also decorrelates head logits for `{`/tab/CR. A one-time fix at adapter attach (`src/tmt3/core/pretrained.py` `attach_lora`).  
**Scores:** Impact 3, Feasibility 5, Novelty 2, Falsifiability 5, **Total 15**  
**0-CU Toy Falsification Test:** Orthonormalize a toy embedding cluster in CPU/MLX and confirm byte classification (which byte is which) improves on a held-out byte set.  
**Estimated CU if promoted:** 0–1 CU (one-time init).

### I-25 — Separate head from embedding for rare bytes (untie selectively)
**Pillar:** B  
**Grounding:** `docs/p5-prereq-0cu_results.md` E49 (`head.weight = embedding.weight` tied) — NOVEL_HYPOTHESIS  
**Hypothesis / Mechanism:** Full weight-tying forces the E49 cluster to serve both input embedding and output head. Selectively untie the head for rare bytes (`{`/tab/CR and the 68-byte union) so the head can emit distinct logits for them without distorting the input cluster. Applied at `src/tmt3/core/frontend.py` / head. Tests whether tying is the root cause of rare-byte drift.  
**Scores:** Impact 4, Feasibility 3, Novelty 3, Falsifiability 5, **Total 15**  
**0-CU Toy Falsification Test:** Untie head vs embedding for a subset of bytes in a CPU/MLX toy LM and confirm rare-byte next-byte loss drops without hurting common bytes.  
**Estimated CU if promoted:** 4–7 CU.

### I-26 — Per-byte temperature scaling on logits
**Pillar:** B  
**Grounding:** `TOFU: Tokens or Fragments of UTF-8? Inspecting Tokenizer Vocabularies at the Byte Level` (Liang et al., 2026) — https://arxiv.org/abs/2612.35311 — NOVEL_HYPOTHESIS for temperature  
**Hypothesis / Mechanism:** Apply a per-byte temperature (learned scalar) to head logits for rare bytes so over-confident collapsed-cluster logits are softened. Cheap (256 scalars), host-computable byte stats inform initialization. Targets E49 over-confidence on `{`/tab/CR at inference.  
**Scores:** Impact 3, Feasibility 5, Novelty 2, Falsifiability 5, **Total 15**  
**0-CU Toy Falsification Test:** Add per-byte temperature scalars to a CPU/MLX toy head and confirm calibration (ECE) improves on rare bytes.  
**Estimated CU if promoted:** 1–3 CU.

### I-27 — Rare-byte replay buffer (oversample {, \t, \r)
**Pillar:** B  
**Grounding:** `docs/p5-prereq-0cu_results.md` E49 (`probes_128k` has 0% rare-byte share; `phase35_data` 0.2614%) — NOVEL_HYPOTHESIS  
**Hypothesis / Mechanism:** Because `probes_128k.tar.gz` contains 0% of the E49 cluster bytes, rare bytes are under-represented in eval. Maintain a tiny replay buffer oversampling `{`/tab/CR docs (coding windows) so the adapter never forgets how to handle them. Host-side byte filter selects docs; replay routed to the reserved slot. Directly counters the 0% rare-byte coverage gap.  
**Scores:** Impact 4, Feasibility 4, Novelty 2, Falsifiability 5, **Total 15**  
**0-CU Toy Falsification Test:** In CPU/MLX, train a toy adapter with and without a rare-byte oversample buffer and confirm rare-byte-doc loss is retained across tasks.  
**Estimated CU if promoted:** 3–6 CU.

### I-28 — Context-window resize for rare-byte sensitivity
**Pillar:** B  
**Grounding:** `H-Net++: Hierarchical Dynamic Chunking ...` (Zakershahrak et al., 2025) — https://arxiv.org/abs/2508.05628 — NOVEL_HYPOTHESIS for resize  
**Hypothesis / Mechanism:** Short code constructs are compressed by a 1024-seq window. Test a smaller context window (e.g. 256–512) so rare-byte structure (`{`…`}` pairs, tab indentation) is not averaged out, measured on the CE ruler `probes_eval`/`probes_eval_shift`. A cheap ablation to find the window where E49 bytes stop diluting.  
**Scores:** Impact 3, Feasibility 5, Novelty 1, Falsifiability 5, **Total 14**  
**0-CU Toy Falsification Test:** Run the CE ruler on CPU with window 256/512/1024 on a code-heavy slice and pick the window minimizing probes bpb.  
**Estimated CU if promoted:** 0–2 CU (config ablation).

### I-29 — E49 byte-similarity guard (unit test / CI)
**Pillar:** B  
**Grounding:** `docs/p5-prereq-0cu_results.md` E49 (cosine >0.90 on 1,614 pairs; norm 4.08 vs 1.65) — NOVEL_HYPOTHESIS  
**Hypothesis / Mechanism:** Add a read-only CI guard that recomputes byte-pair cosine similarity on the immutable anchor snapshot and fails if the high-norm cluster grows beyond the verified baseline (core 57 + bridge 0xd2 + 68-byte union). Catches E49 regression early at 0 CU. Lives in `tools/` or `tests/` alongside `cl/t0_cache.py` fingerprinting.  
**Scores:** Impact 3, Feasibility 5, Novelty 1, Falsifiability 5, **Total 14**  
**0-CU Toy Falsification Test:** Run the byte-similarity computation on the anchor NPZ in CPU and assert cluster stats match the recorded baseline.  
**Estimated CU if promoted:** 0 CI CU.

### I-30 — Tokenizer-free byte-patch ablation on coding subset
**Pillar:** B  
**Grounding:** `HoloByte: Continuous Hyperspherical Distillation for Tokenizer-Free Modeling` (Khasia, 2026) — https://arxiv.org/abs/2603.16917 ; `Byte Patches versus BPE ...` (Maliyawala et al., 2026) — https://arxiv.org/abs/2611.31790  
**Hypothesis / Mechanism:** Run a byte-patch (tokenizer-free) front-end only on the coding subset of Phase 3.5 (where E49 bytes `{`/tab/CR are active) and compare against the BPE front-end. HoloByte-style hyperspherical distillation may stabilize byte-patch training. Determines whether a hybrid byte-patch-for-code / BPE-for-prose front-end fixes E49.  
**Scores:** Impact 4, Feasibility 3, Novelty 4, Falsifiability 4, **Total 15**  
**0-CU Toy Falsification Test:** Train a tiny CPU/MLX tokenizer-free model on code bytes vs BPE on matched bytes and compare code-subset loss.  
**Estimated CU if promoted:** 8–12 CU.

---

## Pillar C — Residual Runtime Bottlenecks Post-#44–#47 (15 ideas)

**Multi-adapter kernel fusion, batched/packed LoRA dispatch, SDPA/attention fast paths, mixed-rank grouping, eval/calibration cache, checkpoint/package I/O, host-device sync elimination.**

### I-31 — Multi-adapter kernel fusion (fused LoRA A/B GEMM across experts)
**Pillar:** C  
**Grounding:** `Gated Task Arithmetic: Controlling Task-Specific Input Information Flow in Model Merging` (Lee et al., 2026) — https://arxiv.org/abs/2612.30663 (task deltas / input-conditioned flow) — NOVEL_HYPOTHESIS for fusion  
**Hypothesis / Mechanism:** Fuse the per-expert LoRA `A`/`B` matmuls across K experts into a single batched/fused GEMM in `src/tmt3/moe/experts.py` (`ExpertStack`) so all expert deltas are computed in one kernel launch instead of K serial hook applications. This is the residual serving/training overhead after #46's packed rank groups. Targets the `unmerged LoRA-hook serving` 67.5 tok/s vs ~135–146 tok/s merged estimate in the Phase 4b draft.  
**Scores:** Impact 5, Feasibility 3, Novelty 3, Falsifiability 4, **Total 15**  
**0-CU Toy Falsification Test:** Time a fused batched LoRA GEMM vs K serial LoRA hooks on CPU/MLX with identical math and confirm wall-clock speedup with bit-identical output.  
**Estimated CU if promoted:** 0 CU (engineering/kernel; no training CU).

### I-32 — Batched/packed LoRA dispatch by mixed-rank groups (#46 extension)
**Pillar:** C  
**Grounding:** #46 `opt-mixed-rank-dispatch` ("Optimize mixed-rank Adapter-MoE dispatch with packed rank groups"); `Not All Task Vectors Need Equal Rank` (Cho et al., 2026) — https://arxiv.org/abs/2609.24517  
**Hypothesis / Mechanism:** Group experts by rank (e.g. r32 T1 experts together, r16 others) and pack their `A`/`B` into contiguous tensors so a single packed dispatch handles a rank group, avoiding per-expert kernel launches. Extends #46 to heterogeneous ranks (Arm 4 `CL_rsv_het_r32_s0`) and reduces host-device sync per expert.  
**Scores:** Impact 4, Feasibility 4, Novelty 3, Falsifiability 4, **Total 15**  
**0-CU Toy Falsification Test:** Simulate packed rank-group dispatch on CPU/MLX and confirm fewer dispatch calls / lower overhead vs per-expert dispatch at equal math.  
**Estimated CU if promoted:** 0 CU (engineering).

### I-33 — SDPA backend fast-path cache (post-#47 invalidate rule)
**Pillar:** C  
**Grounding:** #47 `opt-t0-eval-cache` ("Invalidate T0 snapshots when SDPA backend selection changes on CPU or CUDA"); `src/tmt3/cl/t0_cache.py` `_sdpa_settings`  
**Hypothesis / Mechanism:** Cache the selected SDPA backend (flash/math/mem_efficient/cudnn) per device+precision and reuse it across eval calls; invalidate only when `_sdpa_settings` changes (#47 rule). Avoids re-probing the SDPA backend on every T0 snapshot eval, a residual host-device sync cost after #45's eval-pipeline-speed.  
**Scores:** Impact 3, Feasibility 5, Novelty 2, Falsifiability 5, **Total 15**  
**0-CU Toy Falsification Test:** Instrument `_sdpa_settings` reads on CPU and count redundant probes across repeated `evaluate()` calls; confirm caching cuts them to one.  
**Estimated CU if promoted:** 0 CU (engineering).

### I-34 — T0 snapshot reuse for eval/calibration (post-#47)
**Pillar:** C  
**Grounding:** #47 `opt-t0-eval-cache` ("Reuse immutable T0 evaluation snapshots after checking the full evaluation inputs"); `src/tmt3/cl/t0_cache.py` `evaluate()` / `publish()`  
**Hypothesis / Mechanism:** The T0 cache already stores immutable snapshots keyed by anchor+inputs with a full fingerprint guard. Extend reuse to calibration points (not just full eval) so repeated calibration of the same stack+inputs returns the cached snapshot without recompute. Guard by `code_hash` so any source change invalidates. Largest residual eval win post-#45/#47.  
**Scores:** Impact 4, Feasibility 4, Novelty 2, Falsifiability 5, **Total 15**  
**0-CU Toy Falsification Test:** Run `evaluate()` twice with identical inputs in CPU and confirm the second call hits the cache (returns without `compute()`) and bit-matches the first.  
**Estimated CU if promoted:** 0 CU (engineering; saves eval CU).

### I-35 — Parallel hash-verified package I/O (checkpoint/package)
**Pillar:** C  
**Grounding:** `src/tmt3/moe/package.py` (`weights_sha256`, `router_sha256`, `collect_package_state` re-hashes every tensor) — NOVEL_HYPOTHESIS for parallelism  
**Hypothesis / Mechanism:** `load_adapter_package` re-hashes every expert tensor serially. Parallelize tensor hashing and I/O across experts (the package stores per-expert tensors keyed `moe.expert{e}.*`) so package save/load — a residual bottleneck when swapping many experts — scales with core count. Integrity (`weights_sha256` match) preserved.  
**Scores:** Impact 3, Feasibility 5, Novelty 2, Falsifiability 4, **Total 14**  
**0-CU Toy Falsification Test:** Hash a synthetic multi-tensor package serially vs in parallel on CPU and confirm equal digests with lower wall time.  
**Estimated CU if promoted:** 0 CU (engineering).

### I-36 — Host-device sync elimination (async copy_, pinned memory)
**Pillar:** C  
**Grounding:** `src/tmt3/cl/lora.py` hotswap `param.data.copy_()` (identity storage, no realloc); `src/tmt3/moe/package.py` `apply_adapter_package` host→device — NOVEL_HYPOTHESIS  
**Hypothesis / Mechanism:** Slot hotswap copies host→device synchronously per expert. Use `copy_(non_blocking=True)` into pinned/page-locked host buffers with CUDA streams (or the CPU equivalent) to overlap expert weight loads with compute, eliminating the host-device sync that serializes expert swaps on consumer GPUs (MX150/T4 class).  
**Scores:** Impact 4, Feasibility 4, Novelty 2, Falsifiability 4, **Total 14**  
**0-CU Toy Falsification Test:** Time synchronous vs non-blocking pinned host→device tensor copies on CPU/MLX and confirm overlap reduces wall time.  
**Estimated CU if promoted:** 0 CU (engineering).

### I-37 — Mixed-rank expert grouping (pack rank groups, #46 completion)
**Pillar:** C  
**Grounding:** #46 `opt-mixed-rank-dispatch`; Arm 4 ranks 32/16/16/16 (`docs/p5-o1-reserve-het_results.md`)  
**Hypothesis / Mechanism:** Physically group experts of equal rank into contiguous blocks so packed dispatch (one GEMM per rank group) handles Arm 4's heterogeneous ranks without per-expert shape branching. `src/tmt3/moe/package.py` `lora_config.expert_ranks` already records per-expert ranks; use it to order experts. Reduces launch overhead and padding waste.  
**Scores:** Impact 4, Feasibility 4, Novelty 2, Falsifiability 4, **Total 14**  
**0-CU Toy Falsification Test:** Simulate mixed-rank packing on CPU/MLX and confirm zero padding waste + fewer launches vs interleaved ranks.  
**Estimated CU if promoted:** 0 CU (engineering).

### I-38 — T0 fingerprint staleness guard (code_hash drift detection)
**Pillar:** C  
**Grounding:** `src/tmt3/cl/t0_cache.py` `code_hash(root)` hashes `src/tmt3/*.py` + `tools/*.py`; `evaluate()` guard — NOVEL_HYPOTHESIS for staleness alert  
**Hypothesis / Mechanism:** Add a staleness alert when `code_hash` changes between runs (source edit invalidated all T0 snapshots), surfaced in eval telemetry so the team knows cached results are recomputed. Prevents silent use of stale snapshots after a #45/#47-adjacent edit. Pure telemetry, 0 CU.  
**Scores:** Impact 2, Feasibility 5, Novelty 1, Falsifiability 5, **Total 13**  
**0-CU Toy Falsification Test:** Modify a `src/tmt3` file, recompute `code_hash`, and confirm it differs from the cached snapshot's key.  
**Estimated CU if promoted:** 0 CU.

### I-39 — Fused attention + LoRA delta kernel (SDPA fast path)
**Pillar:** C  
**Grounding:** `src/tmt3/core/window_attn.py`, `src/tmt3/core/_triton_window_attn.py` (Triton window attention) — NOVEL_HYPOTHESIS  
**Hypothesis / Mechanism:** Fuse the window-attention SDPA forward with the LoRA delta (`base(x) + scale*((x@A^T)@B^T)`) into one Triton kernel so the delta is added inside the attention compute instead of a separate hook pass. Cuts memory bandwidth and kernel launches on the eval hot path post-#45.  
**Scores:** Impact 4, Feasibility 2, Novelty 3, Falsifiability 3, **Total 12**  
**0-CU Toy Falsification Test:** Compare fused vs unfused attention+delta on CPU/MLX for bit-identical output and lower wall time on a small window.  
**Estimated CU if promoted:** 0 CU (engineering/kernel).

### I-40 — Packed-sequence LoRA (no padding) for short probes
**Pillar:** C  
**Grounding:** `docs/p5-prereq-0cu_results.md` (16 × 4096 B disjoint slices per domain; 65,536 scored bytes/domain) — NOVEL_HYPOTHESIS  
**Hypothesis / Mechanism:** Eval slices are short and variable-length. Pack multiple short probe slices into one forward with attention masks (no padding waste) so the LoRA hooks and SDPA run on full batches. Reduces per-slice overhead on `probes_eval`/`probes_eval_shift` which dominate eval time.  
**Scores:** Impact 3, Feasibility 4, Novelty 2, Falsifiability 4, **Total 13**  
**0-CU Toy Falsification Test:** Pack 4 short slices into one CPU/MLX forward with masks and confirm per-slice outputs match separate forwards with less padding compute.  
**Estimated CU if promoted:** 0 CU (engineering).

### I-41 — Router-probs precompute / cache (pooled vector reuse)
**Pillar:** C  
**Grounding:** `src/tmt3/moe/router.py` `route()` pools then projects per doc — NOVEL_HYPOTHESIS  
**Hypothesis / Mechanism:** The pooled document vector and router probs are recomputed each forward even when the doc doesn't change. Cache `probs` keyed by the pooled vector digest within an eval batch so repeated routing of the same doc is a lookup. Small but wins on eval where the same docs are re-scored (T0 snapshots, calibration sweeps).  
**Scores:** Impact 2, Feasibility 5, Novelty 1, Falsifiability 5, **Total 13**  
**0-CU Toy Falsification Test:** Cache router probs by pooled-vector hash in CPU/MLX and confirm repeat routing is a cache hit with identical output.  
**Estimated CU if promoted:** 0 CU.

### I-42 — int8/float8 expert weights for inference (stationary size)
**Pillar:** C  
**Grounding:** `docs/notes/phase4b-adapter-moe-draft.md` (K=8 adapter params 16,711,680 = 63.7 MiB fp32) — NOVEL_HYPOTHESIS  
**Hypothesis / Mechanism:** Quantize resident expert weights to int8/float8 at package load (`src/tmt3/moe/package.py` `load_adapter_package`) and dequantize on the fly, halving expert memory and memory-bandwidth on the serving path. Since experts are stationary-size (RASP-style), quantization is safe and the accuracy loss is measurable on the CE ruler.  
**Scores:** Impact 3, Feasibility 3, Novelty 2, Falsifiability 4, **Total 12**  
**0-CU Toy Falsification Test:** Quantize a toy expert stack to int8 in CPU/MLX and confirm downstream loss change is within noise vs fp32.  
**Estimated CU if promoted:** 2–4 CU.

### I-43 — Lazy expert loading (load only active expert from package)
**Pillar:** C  
**Grounding:** `src/tmt3/moe/package.py` `apply_adapter_package` loads all experts; `k8_package_contract` stable UIDs — NOVEL_HYPOTHESIS  
**Hypothesis / Mechanism:** On package apply/load, fetch only the active-expert weights from the package (host RAM) and hotswap them in; keep inactive experts on host until needed. Reduces device memory and load time for K=16 where only top-1 expert is active per doc. Fits the resident-stack/slot-hotswap design (`S < K`).  
**Scores:** Impact 4, Feasibility 3, Novelty 2, Falsifiability 4, **Total 13**  
**0-CU Toy Falsification Test:** Simulate lazy loading in CPU/MLX: load only the top-1 expert's weights per doc and confirm device memory stays bounded while output matches full-load.  
**Estimated CU if promoted:** 4–6 CU.

### I-44 — Eval slice batching (multiple CE slices per forward)
**Pillar:** C  
**Grounding:** `src/tmt3/eval/ce_ruler.py` (CE ruler scores slices); `docs/p5-prereq-0cu_results.md` (16 × 4096 B slices/domain) — NOVEL_HYPOTHESIS  
**Hypothesis / Mechanism:** The CE ruler scores slices one at a time. Batch multiple CE slices per forward (with masks) to amortize the router + LoRA + SDRA kernel launch overhead. Largest per-eval wall-clock win after #45's `Optimize repeated active eval work`.  
**Scores:** Impact 3, Feasibility 4, Novelty 1, Falsifiability 5, **Total 13**  
**0-CU Toy Falsification Test:** Batch 8 CE slices into one CPU forward with masks and confirm per-slice bpb matches single-slice forwards with lower wall time.  
**Estimated CU if promoted:** 0 CU (engineering).

### I-45 — Profile-guided SDPA backend pin (CPU vs CUDA)
**Pillar:** C  
**Grounding:** #47 "Invalidate T0 snapshots when SDPA backend selection changes on CPU or CUDA"; `src/tmt3/cl/t0_cache.py` `_sdpa_settings` — NOVEL_HYPOTHESIS  
**Hypothesis / Mechanism:** Profile the SDPA backend once per device/precision and *pin* it (no re-selection) for the whole run, since backend selection can change results and force T0 cache invalidation (#47). A pinned backend gives stable, fastest eval timings and fewer cache invalidations on consumer hardware where backend choice is dominated by device class.  
**Scores:** Impact 2, Feasibility 5, Novelty 1, Falsifiability 5, **Total 13**  
**0-CU Toy Falsification Test:** Profile SDPA backends on CPU once, pin the fastest, and confirm eval timing is stable across repeated runs.  
**Estimated CU if promoted:** 0 CU.

---

## Pillar D — Paradigm-Shift Alternatives (15 ideas)

**Non-LoRA stationary-size adapters, sleep/wake consolidation with trust-region/energy-proportional merging, semi-parametric episodic store + parametric distillation, looped/weight-tied MoE, wall-clock-optimal arch tweaks for consumer GPUs, dual-timescale fast/slow core.**

### I-46 — Non-LoRA stationary-size adapter (RASP-style fixed-size)
**Pillar:** D  
**Grounding:** `RASP: Read-All, Sparse-Plasticity Continual Learning in a Stationary-Size LoRA` (Liu et al., 2026) — https://arxiv.org/abs/2611.03513 (fixed-size LoRA instead of one branch per session) ; `CLoRA` (Muralidhara et al., 2025) — https://arxiv.org/abs/2507.19887  
**Hypothesis / Mechanism:** Replace the per-task LoRA branch growth with a single stationary-size adapter whose *plasticity* is sparse (only a subset of LoRA rows active per task), as in RASP. Fits the ≤15% live-adapter cap (ADR-0027) and avoids K× growth entirely. `src/tmt3/cl/lora.py` `A`/`B` with a sparse plasticity mask per task instead of new experts.  
**Scores:** Impact 5, Feasibility 3, Novelty 4, Falsifiability 4, **Total 16**  
**0-CU Toy Falsification Test:** Simulate a stationary-size LoRA with sparse per-task plasticity masks in CPU/MLX on a 3-task CL split and compare BWT vs per-task adapters at equal params.  
**Estimated CU if promoted:** 8–12 CU.

### I-47 — Sleep/wake consolidation with trust-region merging
**Pillar:** D  
**Grounding:** `Task Arithmetic in Trust Region: A Training-Free Model Merging Approach to Navigate Knowledge Conflicts` (Sun et al., 2025) — https://arxiv.org/abs/2501.15065 (conflict control without retraining) ; `src/tmt3/train/tracer.py` SLEEP/WAKEr copy curriculum over T1/T2 backlog  
**Hypothesis / Mechanism:** At each SLEEP cycle (`tracer.py` consolidation), merge task adapters into the base using trust-region task arithmetic (limit each task vector's norm so knowledge conflicts are bounded) instead of sleeping the base flat. `src/tmt3/moe/sleep.py` hosts the consolidation. Reduces catastrophic forgetting without replay, and the trust region is a clean kill criterion.  
**Scores:** Impact 5, Feasibility 3, Novelty 4, Falsifiability 5, **Total 17**  
**0-CU Toy Falsification Test:** Merge two toy task vectors with a trust-region norm cap in CPU/MLX and confirm task-1 loss is retained while task-2 is acquired.  
**Estimated CU if promoted:** 4–7 CU.

### I-48 — Energy-proportional rank allocation at sleep (merge-time)
**Pillar:** D  
**Grounding:** `Not All Task Vectors Need Equal Rank: Energy-Proportional Allocation for Model Merging` (Cho et al., 2026) — https://arxiv.org/abs/2609.24517 ; `Auto-FlexSwitch` (Gao et al., 2026) — https://arxiv.org/abs/2604.28109  
**Hypothesis / Mechanism:** At sleep/consolidation, allocate merge rank to each task vector proportional to its "energy" (task loss reduction), not uniformly. High-energy tasks (e.g. T1 coding) keep more rank; low-energy tasks get compressed. Combined with I-47 trust region. Implemented in `src/tmt3/moe/sleep.py`.  
**Scores:** Impact 4, Feasibility 3, Novelty 4, Falsifiability 4, **Total 15**  
**0-CU Toy Falsification Test:** Simulate energy-proportional merge rank in CPU/MLX on two tasks and confirm high-energy task retains more accuracy at equal total merge rank.  
**Estimated CU if promoted:** 5–8 CU.

### I-49 — Semi-parametric episodic store + parametric distillation
**Pillar:** D  
**Grounding:** `Semi-parametric Memory Consolidation: Towards Brain-like Deep Continual Learning` (Liu et al., 2025) — https://arxiv.org/abs/2504.14727 ; `Task-Core Memory Management and Consolidation for Long-term Continual Learning` (Huai et al., 2025) — https://arxiv.org/abs/2505.09952 ; `src/tmt3/store/slot_store.py`, `src/tmt3/cl/retrieval.py` (index T1..T_stage train docs)  
**Hypothesis / Mechanism:** Keep an explicit episodic store (slot store / retrieval index over T1..T_i train docs) for exact recall, and periodically *distill* the store into the parametric adapter (parametric consolidation). Decouples retention (store) from acquisition (adapter), directly testing the ADR-0006 gap-to-joint hypothesis. The store is the escape hatch when parametric capacity saturates.  
**Scores:** Impact 5, Feasibility 3, Novelty 3, Falsifiability 4, **Total 15**  
**0-CU Toy Falsification Test:** Simulate store + periodic distillation in CPU/MLX on a CL stream and confirm exact-recall on old tasks without parametric replay.  
**Estimated CU if promoted:** 6–10 CU.

### I-50 — Looped / weight-tied MoE (SMELT-style)
**Pillar:** D  
**Grounding:** `SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers` (Wang et al., 2026) — https://arxiv.org/abs/2609.01343 (compute-matched MoE looped transformers)  
**Hypothesis / Mechanism:** Loop/re-use the same MoE block multiple times with weight tying (looped transformer) instead of stacking unique blocks. Matched compute to a deeper model at fewer params; combined with the router, this gives effective depth (more expert applications) within the 49.36M substrate. Wall-clock optimal for consumer GPUs where memory, not FLOPs, binds.  
**Scores:** Impact 4, Feasibility 3, Novelty 4, Falsifiability 3, **Total 14**  
**0-CU Toy Falsification Test:** Build a looped 2-block MoE in CPU/MLX with tied weights and compare loss/params to a 4-block untied MoE at equal compute.  
**Estimated CU if promoted:** 6–10 CU.

### I-51 — Wall-clock-optimal architecture tweak for consumer GPU
**Pillar:** D  
**Grounding:** `Time is Not Compute: Scaling Laws for Wall-Clock Constrained Training on Consumer GPUs` (Liu, 2026) — https://arxiv.org/abs/2603.28823 (U-shaped wall-clock optimum, 50M–1B) ; `Scaling Down the Scaling Laws` (Dwyer, 2026) — https://arxiv.org/abs/2610.06387  
**Hypothesis / Mechanism:** On MX150/T4-class hardware wall-clock (not FLOPs) binds; the U-shaped optimum says there's a best model size for a fixed time budget. Tweak d_model/layers/window (currently 640/12/512) toward the wall-clock optimum for a 5–24h budget, measured by tok/s and bpb per hour, not raw FLOPs. `src/tmt3/core/tmt0_block.py` geometry.  
**Scores:** Impact 4, Feasibility 4, Novelty 2, Falsifiability 5, **Total 15**  
**0-CU Toy Falsification Test:** Sweep small model sizes in CPU/MLX under a fixed time budget and confirm the U-shaped wall-clock vs loss curve has a clear optimum.  
**Estimated CU if promoted:** 4–8 CU.

### I-52 — Dual-timescale fast/slow core (fast LoRA experts + slow consolidated base)
**Pillar:** D  
**Grounding:** `RecMem: Recurrence-based Memory Consolidation for Efficient and Effective Long-Running LLM Agents` (Dai et al., 2026) — https://arxiv.org/abs/2605.16045 ; `HiMEM` (Zhao et al., 2026) — https://arxiv.org/abs/2611.09355 (consolidation + pruning)  
**Hypothesis / Mechanism:** Split the model into a fast core (LoRA experts, updated every step) and a slow base (frozen, updated only at sleep/consolidation via trust-region merge). Fast core acquires new tasks; slow base retains long-term knowledge. `src/tmt3/train/tracer.py` SLEEP/WAKEr already separates wake (consume synthetic stream) from sleep (consolidation).  
**Scores:** Impact 5, Feasibility 3, Novelty 4, Falsifiability 4, **Total 16**  
**0-CU Toy Falsification Test:** Simulate fast/split vs slow/base in CPU/MLX on a long CL stream and confirm the slow base retains early tasks while the fast core acquires new ones.  
**Estimated CU if promoted:** 8–12 CU.

### I-53 — Task-vector compression sleep operator (Auto-FlexSwitch)
**Pillar:** D  
**Grounding:** `Auto-FlexSwitch: Efficient Dynamic Model Merging via Learnable Task Vector Compression` (Gao et al., 2026) — https://arxiv.org/abs/2604.28109 ; `DisTaC: Conditioning Task Vectors via Distillation for Robust Model Merging` (Yoshida et al., 2025) — https://arxiv.org/abs/2508.01148  
**Hypothesis / Mechanism:** At sleep, compress each expert's task vector (learnable low-rank + distillation-conditioned) before merging into the base, so the merge fits in a fixed parametric budget and conflicts are controlled. `src/tmt3/moe/sleep.py` consolidation operator. Alternative to I-47 when the store is too large to distill fully.  
**Scores:** Impact 4, Feasibility 3, Novelty 3, Falsifiability 4, **Total 14**  
**0-CU Toy Falsification Test:** Compose compressed task vectors in CPU/MLX and confirm merged loss is within noise of uncompressed at a fraction of the merge rank.  
**Estimated CU if promoted:** 5–8 CU.

### I-54 — Gated task arithmetic at inference (conflict escape hatch)
**Pillar:** D  
**Grounding:** `Gated Task Arithmetic: Controlling Task-Specific Input Information Flow in Model Merging` (Lee et al., 2026) — https://arxiv.org/abs/2612.30663 (input-conditioned gating of task deltas)  
**Hypothesis / Mechanism:** At inference, gate each task delta by the input (router probs) so conflicting task deltas are suppressed per-document rather than merged statically. This is the conflict escape hatch for ADR-0012 arithmetic capacity budget and pairs with the MoE router (`src/tmt3/moe/router.py`).  
**Scores:** Impact 3, Feasibility 4, Novelty 3, Falsifiability 5, **Total 15**  
**0-CU Toy Falsification Test:** Apply input-conditioned gating to task deltas in CPU/MLX and confirm conflicting tasks don't interfere on shared inputs.  
**Estimated CU if promoted:** 3–6 CU.

### I-55 — Distillation-conditioned task vectors (DisTaC merge)
**Pillar:** D  
**Grounding:** `DisTaC: Conditioning Task Vectors via Distillation for Robust Model Merging` (Yoshida et al., 2025) — https://arxiv.org/abs/2508.01148 ; `Revisiting Weight Averaging for Model Merging` (Choi et al., 2024) — https://arxiv.org/abs/2412.12153  
**Hypothesis / Mechanism:** Condition task-vector merging on distillation from a teacher (the joint model), so the merge approximates joint training. Directly addresses the ADR-0006 gap-to-joint: CL_frozen T1 gap (+0.071 bpb) vs joint_4x. A sleep-time distillation-conditioned merge could close the gap without replay.  
**Scores:** Impact 5, Feasibility 2, Novelty 3, Falsifiability 4, **Total 14**  
**0-CU Toy Falsification Test:** Distill-condition a task-vector merge in CPU/MLX on two tasks and confirm the merged model approaches the joint-trained baseline.  
**Estimated CU if promoted:** 6–10 CU.

### I-56 — Reservoir-sampling replay baseline (to beat, not to adopt)
**Pillar:** D  
**Grounding:** `Improvements of Dark Experience Replay and Reservoir Sampling towards Better Balance between Consolidation and Plasticity` (Kobayashi, 2025) — https://arxiv.org/abs/2504.20932 ; `Neuroscience-Inspired Memory Replay ...` (Nalagatla et al., 2025) — https://arxiv.org/abs/2512.00619  
**Hypothesis / Mechanism:** Implement a reservoir-sampling replay buffer as the *baseline* that all no-replay ideas (proto routing, trust region, store) must beat on BWT. Documents the "strong replay baseline to beat" noted in the consolidation_memory takeaway. `src/tmt3/cl/data.py` order-free joint stream is the comparison point.  
**Scores:** Impact 3, Feasibility 5, Novelty 1, Falsifiability 5, **Total 14**  
**0-CU Toy Falsification Test:** Run reservoir replay vs no-replay on a CPU/MLX 3-task CL and record BWT as the bar to beat.  
**Estimated CU if promoted:** 0 CU (baseline only).

### I-57 — Sleep-cycle copy curriculum optimization
**Pillar:** D  
**Grounding:** `src/tmt3/train/tracer.py` (SLEEP copy curriculum over T1/T2 backlog, `consolidate_cycle`) — NOVEL_HYPOTHESIS  
**Hypothesis / Mechanism:** The SLEEP copy curriculum consolidates T1/T2 active text. Optimize which backlog items are consolidated per cycle (e.g. prioritize high-loss or rare-byte docs) and how many cycles per stage, to maximize retention per CU. A tuning idea on the existing consolidation loop, 0-CU testable.  
**Scores:** Impact 3, Feasibility 5, Novelty 2, Falsifiability 5, **Total 15**  
**0-CU Toy Falsification Test:** Simulate copy-curriculum prioritization in CPU/MLX and confirm prioritized consolidation improves retention of rare-byte docs per cycle.  
**Estimated CU if promoted:** 2–4 CU.

### I-58 — Retrieval-only A4 arm revival (semi-parametric store)
**Pillar:** D  
**Grounding:** `paper_scout_summary_2026-12-28.md` (A4 caveat: retrieval-only ran at 80,003 B min slice, not comparable) ; `src/tmt3/cl/retrieval.py` (index T1..T_stage train docs)  
**Hypothesis / Mechanism:** Revive the retrieval-only (A4) arm as a pure semi-parametric baseline: no adapter weights, all knowledge from the retrieval index over T1..T_i docs. Measures how much of CL performance is parametric vs retrieval, informing whether semi-parametric (I-49) is worth the complexity.  
**Scores:** Impact 3, Feasibility 5, Novelty 1, Falsifiability 5, **Total 14**  
**0-CU Toy Falsification Test:** Run retrieval-only scoring on the CE ruler in CPU and compare bpb vs the frozen base (A0).  
**Estimated CU if promoted:** 0–2 CU.

### I-59 — ProbeScale-guided small model sizing
**Pillar:** D  
**Grounding:** `ProbeScale: Probing Analysis to Optimize Neural Scaling Laws for Efficient Small Language Model Inference` (Das, 2026) — https://arxiv.org/abs/2606.01806 ; `Sloth: scaling laws for LLM skills` (Maia Polo et al., 2024) — https://arxiv.org/abs/2412.06540  
**Hypothesis / Mechanism:** Use probing analysis (ProbeScale) on the frozen substrate to find which skills/layers matter most, then resize the model (d_model/layers) to the compute-optimal small size for the target skill set, rather than the generic 640/12/512. Informs I-51 wall-clock sizing with skill-specific evidence.  
**Scores:** Impact 3, Feasibility 4, Novelty 3, Falsifiability 4, **Total 14**  
**0-CU Toy Falsification Test:** Probe a toy model's layers for task-relevant skills in CPU/MLX and confirm pruning low-skill layers loses little accuracy.  
**Estimated CU if promoted:** 3–6 CU.

### I-60 — Sloth multi-benchmark skill scaling for target selection
**Pillar:** D  
**Grounding:** `Sloth: scaling laws for LLM skills to predict multi-benchmark performance across families` (Maia Polo et al., 2024) — https://arxiv.org/abs/2412.06540 ; `Inference Scaling Laws` (Wu et al., 2024) — https://arxiv.org/abs/2408.00724  
**Hypothesis / Mechanism:** Use Sloth-style skill scaling to predict which CL benchmarks (T1/T2/T3, probes, shift, SYNTH) will improve with MoE scaling vs which are bottlenecked by the base. Prioritizes CU spend on ideas that move the right benchmarks. A decision framework, 0 CU.  
**Scores:** Impact 3, Feasibility 5, Novelty 2, Falsifiability 5, **Total 15**  
**0-CU Toy Falsification Test:** Fit a Sloth-style skill model on the existing Phase 4a/4b numbers and confirm it predicts which benchmarks scale with expert count.  
**Estimated CU if promoted:** 0 CU.

---

## Top 10 Shortlist (ordered by Total, then Falsifiability; 0-CU CPU/MLX suitability noted)

| Rank | ID | Title | Pillar | Total | Falsifiability | Grounding tag | Best for immediate 0-CU CPU/MLX toy sim? |
|:--:|:--|:----|:----|--:|--:|:--|:--|
| 1 | I-21 | Frozen-base anchor / trust region for the E49 embedding cluster | B | 17 | 5 | NOVEL_HYPOTHESIS (E49 verified) | **Yes** — freeze high-norm embedding rows, CPU only |
| 2 | I-16 | Rare-byte logit calibration for {, \t, \r (E49) | B | 17 | 5 | NOVEL_HYPOTHESIS (E49 verified) | **Yes** |
| 3 | I-03 | Entropy-gated adaptive expert capacity | A | 17 | 5 | `EntropyMoE` https://arxiv.org/abs/2608.06398 | **Yes** |
| 4 | I-07 | Proto-router claim-threshold annealing (sim_threshold schedule) | A | 17 | 5 | `Hyperbolic Prototype Routing` https://arxiv.org/abs/2609.39550 | **Yes** — replay the `CL_frozen` traces |
| 5 | I-18 | Short-prefix routing (route on first N bytes) | B | 17 | 5 | `When Tokenizers Fail` https://arxiv.org/abs/2608.27658 | **Yes** |
| 6 | I-47 | Sleep/wake consolidation with trust-region merging | D | 17 | 5 | `Task Arithmetic in Trust Region` https://arxiv.org/abs/2501.15065 | **Yes** |
| 7 | I-02 | Virtual/shared expert bank + residual | A | 16 | 4 | `Read-ME` https://arxiv.org/abs/2410.19123 | Yes |
| 8 | I-06 | Subspace-shared LoRA experts | A | 16 | 4 | `Shared LoRA Subspaces` https://arxiv.org/abs/2602.06043 | Yes |
| 9 | I-19 | Entropy-aware routing over byte patches (EntropyMoE port) | B | 15 | 4 | `EntropyMoE` https://arxiv.org/abs/2608.06398 | **Yes** |
| 10 | I-31 | Multi-adapter kernel fusion (fused LoRA A/B GEMM) | C | 15 | 4 | NOVEL_HYPOTHESIS | Yes (engineering, bit-identical output check) |

**Best suited for immediate 0-CU CPU/MLX toy simulation on Mac M4:** I-21, I-16, I-18, I-07, I-03, I-47 (all pure logic/freeze on CPU; no GPU, no CU). I-31 and I-32 are engineering wins that can be validated with bit-identical-output timing tests on CPU/MLX at 0 CU.

---

## Repo constraints / anomalies observed in `90d1e1b9` relevant to `#44–#47`, `E49`, `K=8`

1. **`docs/research/` does not exist at local HEAD** (`90d1e1b9`). The verified papers and paper scout summary are only reachable via `git show origin/wip/swarm-s4-papers:docs/research/...` (fetch that ref if working offline). No local `*.jsonl` was created or needed.

2. **`E49` (Byte-ID Embedding drift):** embedding is `[256, 640]` weight-tied to the head (`head.weight = embedding.weight`), anchored at immutable snapshot `phase3-window-final-step061035` (sha `3003b015…`). A collapsed high-norm cluster (core 57 bytes + bridge `0xd2`, L2 norm 4.08 vs 1.65 complement, cosine >0.97) contains active bytes `{` (0x7b, 125,175 hits), tab (0x09, 1,886), CR (0x0d, 34). `probes_128k` has **0%** of these bytes; `phase35_data` 0.2614% (union 68). E49 is real but small; it does **not** explain probes/shift drag, but matters for coding-heavy workloads. The cluster is a live grounding anchor for Pillar B.

3. **`T1`** is both a trust tier (`TRUST_TIERS = ("T0","T1","T2","T3")` in `src/tmt3/formats/lifelog.py`) and the first CL task (`T1 -> T2 -> T3`). Arm 4 = `CL_rsv_het_r32_s0` with heterogeneous ranks **32/16/16/16**, 5,222,400 params = **10.58%** of 49,362,560 (≤15% ADR-0027 cap); T1 improved +0.04477 bpb vs uniform reserve but stayed +0.03280 above joint. `P5-O1` Option B recommended; `P5-O2` blending is **NO-GO**.

4. **`K=8`:** `src/tmt3/moe/package.py` `k8_package_contract` bounds K at 8 (5–8 logical experts), requires a reserved replay slot, stable expert UIDs, dynamic slot growth, weights-only packages, **not resumable** (no AdamW state). Draft notes lock **K=4** = 1 shared + 3 domain experts for B0–B3; spawn may grow active count to **max_K=8**; live arms allocate `max_experts=4` (`src/tmt3/moe/arms.py`). Router top-1 softmax is **locked**; top-2 is a flag-gated ablation. K=8→K=16+ would require extending `k8_package_contract` and the resident-stack/slot-hotswap path.

5. **`#44–#47`** (all merged into `90d1e1b9`): #44 `opt-stage-io-and-sync`, #45 `opt-eval-pipeline-speed` ("Optimize repeated active eval work", "Avoid duplicate Phase 3.5 bundle hashing"), #46 `opt-mixed-rank-dispatch` ("packed rank groups"), #47 `opt-t0-eval-cache` (T0 snapshot cache in `src/tmt3/cl/t0_cache.py`; invalidate on SDPA backend selection change; fingerprint includes `code_hash`, `_sdpa_settings`, full input tensors). Residual runtime targets post-#44–#47: fused LoRA dispatch, packed mixed-rank groups, SDPA backend pinning, T0 snapshot reuse, package I/O, host-device sync.

6. **No `src/tmt3/model/` directory exists** — the substrate blocks live under `src/tmt3/core/` (`tmt0_block.py`, `window_attn.py`, `frontend.py`, `delta_block.py`, `frontend.py`). References to a `model/` module in the brief do not map to a real directory; use `src/tmt3/core/` and `src/tmt3/moe/` instead.

7. **CU budget:** settlement `207.05 → 206.09 CU` remaining; this draft is `0.00 CU`. Any promoted idea must fit inside ~206 CU; Pillar C items are mostly `0 CU` engineering.
