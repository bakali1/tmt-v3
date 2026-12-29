# Paper Scout Summary — 2026-12-28 (tmt-v3, six themes)

**Method.** `python3 tools/scout_papers.py` (Python 3 stdlib only) queried the
arXiv API across 2024/2025/2026 submission windows (21 queries; 6 themes with
year slicing plus a routing/OOD follow-up query) and OpenAlex (6 theme queries).
Every retained URL was verified **HTTP 200** with `HEAD` and `GET` fallback.
Full records (title, authors, year, source_id, api_source, url, http_status,
checked_at_utc, themes, abstract_snippet ≤400 chars) are in
[verified_papers.json](/home/baku/.t3/worktrees/tmt-v3/t3-566e7b94-1e231a76d1e08ddf/docs/research/verified_papers.json).

**Counts.** 42 unique verified papers (7 primary per theme; 2026: 21, 2025: 13,
2024: 8), 84 rejected (77 over theme cap, 6 OpenAlex HTTP 429 from the exhausted
shared unauthenticated IP budget, 1 duplicate), 21 arXiv / 6 OpenAlex API
attempts. No API key or secret was used; OpenAlex quota exhaustion is recorded
explicitly in the JSON `rejection_reasons`.

## cl_adapters (7 primary; +1 cross-listed)

- **CLoRA: Parameter-Efficient Continual Learning with Low-Rank Adaptation** (2025, Muralidhara et al.) — <https://arxiv.org/abs/2507.19887> — LoRA under both data and compute limits, close to ADR-0027's live-adapter budget.
- **RASP: Read-All, Sparse-Plasticity Continual Learning in a Stationary-Size LoRA** (2026, Liu et al.) — <https://arxiv.org/abs/2611.03513> — fixed-size LoRA instead of one branch per session; directly relevant to the ≤16-resident-expert cap.
- **Shared LoRA Subspaces for almost Strict Continual Learning** (2026, Kaushik et al.) — <https://arxiv.org/abs/2602.06043> — subspace sharing to integrate tasks without replay.
- **FM-LoRA: Factorized Low-Rank Meta-Prompting for Continual Learning** (2025, Yu et al.) — <https://arxiv.org/abs/2504.08823> — factorized low-rank adaptation with meta-prompts.
- **On Catastrophic Forgetting in Low-Rank Decomposition-Based Parameter-Efficient Fine-Tuning** (2026, Ahmad et al.) — <https://arxiv.org/abs/2603.09684> — quantifies forgetting in low-rank PEFT.
- **The impact of model size on catastrophic forgetting in Online Continual Learning** (2024, Lee) — <https://arxiv.org/abs/2407.00176> — scale as a forgetting variable.
- **Hyperbolic Prototype Routing for Rehearsal-Free Class-Incremental Learning** (2026, Zhao et al.) — <https://arxiv.org/abs/2609.39550> — prototype geometry for rehearsal-free retention.
- **Semi-parametric Memory Consolidation: Towards Brain-like Deep Continual Learning** (2025, Liu et al., cross-listed with `consolidation_memory`) — <https://arxiv.org/abs/2504.14727>.

**tmt-v3 takeaway.** Fixed-capacity, subspace-shared LoRA beats unbounded
per-task branch growth; this supports ADR-0027's rank-16, `down_proj` +
window-`o_proj`, ≤15% live-adapter cap and the ADR-0006 comparison against
replay-LoRA.

## routing_ood (7 primary; +1 cross-listed)

- **Upcycling Large Language Models into Mixture of Experts** (2024, He et al.) — <https://arxiv.org/abs/2410.07524> — dense-to-MoE upcycling recipes at scale ("virtual" experts).
- **Expert Upcycling: Shifting the Compute-Efficient Frontier of Mixture-of-Experts** (2026, Dwivedi et al., cross-listed with `small_scaling`) — <https://arxiv.org/abs/2604.19835> — fixed-active-compute scaling with expert count.
- **Router Upcycling: Leveraging Mixture-of-Routers in Mixture-of-Experts Upcycling** (2025, Ran et al.) — <https://arxiv.org/abs/2509.00679> — router diversity during upcycling.
- **Read-ME: Refactorizing LLMs as Router-Decoupled Mixture of Experts with System Co-Design** (2024, Cai et al.) — <https://arxiv.org/abs/2410.19123> — decouples routing from expert compute for serving.
- **RepetitionCurse: Measuring and Understanding Router Imbalance in Mixture-of-Experts LLMs under DoS Stress** (2025, Huang et al.) — <https://arxiv.org/abs/2512.23995> — OOD/stress-induced collapse of expert balance.
- **RouteScan: A Non-Intrusive Approach to Auditing MoE LLMs Safety via Expert Routing Telemetry** (2026, Lv et al.) — <https://arxiv.org/abs/2605.24817> — read-only routing telemetry as an audit surface.
- **ExpertRAG: Efficient RAG with Mixture of Experts — Optimizing Context Retrieval for Adaptive LLM Responses** (2025, Gumaan) — <https://arxiv.org/abs/2504.08744>.
- **EntropyMoE: Entropy-Aware Sparse Expert Routing for Tokenizer-Free LLMs** (2026, Liu et al., cross-listed with `byte_lm`) — <https://arxiv.org/abs/2608.06398>.

**tmt-v3 takeaway.** Upcycling a frozen dense core into sparse experts matches
Phase 3 → Phase 4b; router imbalance under distribution shift and read-only
routing telemetry are concrete failure modes to instrument (ADR-0010 trust
tiers, ADR-0007 wake/read-only).

## consolidation_memory (7 primary; +1 cross-listed)

- **Task-Core Memory Management and Consolidation for Long-term Continual Learning** (2025, Huai et al.) — <https://arxiv.org/abs/2505.09952> — separates long-term task core from transient state.
- **RecMem: Recurrence-based Memory Consolidation for Efficient and Effective Long-Running LLM Agents** (2026, Dai et al.) — <https://arxiv.org/abs/2605.16045> — recurrent compression of agent experience.
- **Semi-parametric Memory Consolidation: Towards Brain-like Deep Continual Learning** (2025, Liu et al.) — <https://arxiv.org/abs/2504.14727> — explicit store + parametric update coupling.
- **Patch-Based Contrastive Learning and Memory Consolidation for Online Unsupervised Continual Learning** (2024, Taylor et al.) — <https://arxiv.org/abs/2409.16391>.
- **HiMEM: Hippocampus-Inspired Memory Consolidation, Pruning, and Composition for Vision-Language-Action Models in 3D Scenes** (2026, Zhao et al.) — <https://arxiv.org/abs/2611.09355> — consolidation with pruning/composition.
- **Improvements of Dark Experience Replay and Reservoir Sampling towards Better Balance between Consolidation and Plasticity** (2025, Kobayashi) — <https://arxiv.org/abs/2504.20932> — strong replay baseline to beat.
- **Neuroscience-Inspired Memory Replay for Continual Learning: A Comparative Study of Predictive Coding and Backpropagation-Based Strategies** (2025, Nalagatla et al.) — <https://arxiv.org/abs/2512.00619>.

**tmt-v3 takeaway.** The literature confirms the central ADR-0006 hypothesis
shape: explicit/semi-parametric stores plus a consolidation phase can decouple
retention from parametric capacity, but replay-based baselines remain the bar;
the gap-to-joint verdict must be measured against them, not asserted.

## byte_lm (7 primary; +1 cross-listed)

- **Byte Patches versus BPE at Matched Data: A Matched-Twin Comparison at 350M Parameters** (2026, Maliyawala et al.) — <https://arxiv.org/abs/2611.31790> — controlled byte-patch vs 8k BPE at 350M / 10B bytes; BPE leads by −5.2% relative.
- **H-Net++: Hierarchical Dynamic Chunking for Tokenizer-Free Language Modelling in Morphologically-Rich Languages** (2025, Zakershahrak et al.) — <https://arxiv.org/abs/2508.05628> — learned dynamic byte chunking.
- **Decoupling the Benefits of Subword Tokenization for Language Model Training via Byte-level Simulation** (2026, Gigant et al.) — <https://arxiv.org/abs/2604.27263> — isolates why subwords help.
- **TOFU: Tokens or Fragments of UTF-8? Inspecting Tokenizer Vocabularies at the Byte Level** (2026, Liang et al.) — <https://arxiv.org/abs/2612.35311>.
- **HoloByte: Continuous Hyperspherical Distillation for Tokenizer-Free Modeling** (2026, Khasia) — <https://arxiv.org/abs/2603.16917>.
- **When Tokenizers Fail: Byte-Level Chunking for Zero-Shot Transfer to Low-Resource Languages** (2026, Kumar et al.) — <https://arxiv.org/abs/2608.27658>.
- **EntropyMoE: Entropy-Aware Sparse Expert Routing for Tokenizer-Free LLMs** (2026, Liu et al.) — <https://arxiv.org/abs/2608.06398> — sparse routing over byte patches.

**tmt-v3 takeaway.** A byte-patch front-end (ADR-0019) is viable at ~350M
scale but loses a few points to BPE on matched bytes; dynamic chunking and
entropy-gated compute are the mechanisms that close the gap — relevant if the
frozen-embedder/store design (ADR-0020) ever moves to byte patches.

## efficiency_fusion (7 primary)

- **Auto-FlexSwitch: Efficient Dynamic Model Merging via Learnable Task Vector Compression** (2026, Gao et al.) — <https://arxiv.org/abs/2604.28109> — compressed task vectors for dynamic merging.
- **Not All Task Vectors Need Equal Rank: Energy-Proportional Allocation for Model Merging** (2026, Cho et al.) — <https://arxiv.org/abs/2609.24517> — rank allocation by task energy; directly analogous to per-expert rank budgeting.
- **Gated Task Arithmetic: Controlling Task-Specific Input Information Flow in Model Merging** (2026, Lee et al.) — <https://arxiv.org/abs/2612.30663> — input-conditioned gating of task deltas.
- **DisTaC: Conditioning Task Vectors via Distillation for Robust Model Merging** (2025, Yoshida et al.) — <https://arxiv.org/abs/2508.01148>.
- **Task Arithmetic in Trust Region: A Training-Free Model Merging Approach to Navigate Knowledge Conflicts** (2025, Sun et al.) — <https://arxiv.org/abs/2501.15065> — conflict control without retraining.
- **Revisiting Weight Averaging for Model Merging** (2024, Choi et al.) — <https://arxiv.org/abs/2412.12153> — baseline averaging guarantees.
- **On Fairness of Task Arithmetic: The Role of Task Vectors** (2025, Naganuma et al.) — <https://arxiv.org/abs/2505.24262>.

**tmt-v3 takeaway.** Task-vector compression, energy-proportional rank
allocation, and trust-region merging are candidate sleep-time consolidation
operators for expert packages (ADR-0008 typed stores, ADR-0012 arithmetic
capacity budget), with gated/inference-time routing as the conflict escape hatch.

## small_scaling (7 primary; +1 cross-listed)

- **Time is Not Compute: Scaling Laws for Wall-Clock Constrained Training on Consumer GPUs** (2026, Liu) — <https://arxiv.org/abs/2603.28823> — optimal 50M–1B sizing under 5-min to 24-h budgets on consumer GPUs; U-shaped wall-clock optimum.
- **Scaling Down the Scaling Laws: Parameter Efficiency and Compute-Optimal Training in Resource-Constrained Large Language Models** (2026, Dwyer) — <https://arxiv.org/abs/2610.06387>.
- **ProbeScale: Probing Analysis to Optimize Neural Scaling Laws for Efficient Small Language Model Inference** (2026, Das) — <https://arxiv.org/abs/2606.01806>.
- **SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers** (2026, Wang et al.) — <https://arxiv.org/abs/2609.01343> — compute-matched MoE scaling.
- **Inference Scaling Laws: An Empirical Analysis of Compute-Optimal Inference for Problem-Solving with Language Models** (2024, Wu et al.) — <https://arxiv.org/abs/2408.00724>.
- **4+3 Phases of Compute-Optimal Neural Scaling Laws** (2024, Paquette et al.) — <https://arxiv.org/abs/2405.15074>.
- **Sloth: scaling laws for LLM skills to predict multi-benchmark performance across families** (2024, Maia Polo et al.) — <https://arxiv.org/abs/2412.06540>.
- **Expert Upcycling: Shifting the Compute-Efficient Frontier of Mixture-of-Experts** (2026, Dwivedi et al., cross-listed with `routing_ood`) — <https://arxiv.org/abs/2604.19835>.

**tmt-v3 takeaway.** Wall-clock (not FLOPs) is the binding constraint on
MX150/T4-class hardware (ADR-0005); the 50M–1B U-shaped optimum and
compute-matched MoE scaling justify the ≤60M stable-core + upcycled experts
design and argue for time-boxed gates over FLOP-budget comparisons.

## Top 8 for tmt-v3 reading order

1. [Upcycling Large Language Models into Mixture of Experts](https://arxiv.org/abs/2410.07524) (2024) — dense→MoE conversion baseline for Phase 4b.
2. [Expert Upcycling: Shifting the Compute-Efficient Frontier of Mixture-of-Experts](https://arxiv.org/abs/2604.19835) (2026) — fixed-active-compute scaling with expert count.
3. [RASP: Read-All, Sparse-Plasticity Continual Learning in a Stationary-Size LoRA](https://arxiv.org/abs/2611.03513) (2026) — stationary adapter budget.
4. [CLoRA: Parameter-Efficient Continual Learning with Low-Rank Adaptation](https://arxiv.org/abs/2507.19887) (2025) — compute-bounded CL LoRA.
5. [Semi-parametric Memory Consolidation: Towards Brain-like Deep Continual Learning](https://arxiv.org/abs/2504.14727) (2025) — explicit store ↔ parametric consolidation.
6. [Time is Not Compute: Scaling Laws for Wall-Clock Constrained Training on Consumer GPUs](https://arxiv.org/abs/2603.28823) (2026) — consumer-GPU wall-clock sizing.
7. [Not All Task Vectors Need Equal Rank: Energy-Proportional Allocation for Model Merging](https://arxiv.org/abs/2609.24517) (2026) — rank/energy allocation for sleep-time fusion.
8. [Byte Patches versus BPE at Matched Data: A Matched-Twin Comparison at 350M Parameters](https://arxiv.org/abs/2611.31790) (2026) — controlled byte-patch vs BPE evidence.
