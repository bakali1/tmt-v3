# Phase 4b adapter-MoE design draft (read-only)

> **[SUPERSEDED / AMENDED 2026-12-23]** "(read-only)" described the original
> draft. Phase 4b now has an implemented harness (`wip/phase4b-moe`,
> `wip/phase4b-v2` `dd11303`) and free-tier seed-0 runs recorded in
> `RESULTS.md`; the historical text below is kept with amendments.

Status: ACTIVE - Phase 4b is implemented and has completed free-tier seed-0 runs
(0.00 paid CU spent). [AMENDED 2026-12-23: the original 2026-12-20 header
described this note as design-only with no runs, code or commits; that is
superseded - see the changelog at the end for provenance.] The harness lives on
`wip/phase4b-moe` and the v2 fix pass on `wip/phase4b-v2` (`dd11303`); seed-0
arms are recorded in `RESULTS.md`. Phase 4a is complete and its audited numbers
(max-eval-bytes 120,000 B) are folded in below; unmeasured Phase 4b compute
figures remain estimates. Date 2026-12-20 (amended 2026-12-23).
Base: the Phase 4a LoRA hotswap contract (`src/tmt3/cl/lora.py`, worktree
`wip/phase4-cl` @ `141d671`) on the immutable Phase 3 substrate
`phase3-window-final-step061035` (sha `3003b015...`, 595,332,396 B).

## 0. Phase 4a facts this draft builds on

| Fact | Value | Source |
| --- | --- | --- |
| Substrate | window, d_model 640, 12L, d_ff 1280, 8 heads x 80, window 512, byte vocab, seq 1024, **49,362,560** params | phase4-cl-design-draft.md section 0 |
| LoRA geometry | r16, alpha 32 (scale 2.0), 7 targets/layer (q,k,v,o,gate,up,down), **174,080/layer = 2,088,960** total | lora.py docstring |
| Adapter checkpoint | **25,997,538 B** vs full **593,226,978 B** (~22.8x smaller) | T4 A3/A1 runs |
| Hotswap mechanics | `export_adapter_state()` clones keyed tensors; `hotswap_()` validates keys/shapes, then `param.data.copy_()` - identity, shape, storage, dtype never change | lora.py |
| Hotswap under compile (T4) | output changes, `data_ptr` unchanged, parameter set unchanged, **no recompile** (compile 60.7 s <= 240 s) | T4 verification |
| rima VRAM | MX150 **4096 MiB** (torch sees 4034); LoRA r16 B4 ~**1,813** MiB, B8 ~**3,156** MiB; replay+LoRA B4 ~**1,900** MiB; MiniLM **86.7** MiB | phase4-cl-design-draft.md section b |

## 1. Motivation

- Phase 4a trained one adapter (A3) on the frozen base. It forgot less than
  full-weight training at equal-or-better acquisition (numbers in section 2),
  so adapters are a credible CL unit on this substrate.
- One adapter must share its rank budget across every task. A mixture of K
  adapters gives each task (or document cluster) its own expert while the base
  stays shared and frozen; a router decides, per token or per document, which
  expert(s) apply.
- The hotswap contract is what makes this compile-friendly: expert parameters
  are fixed-shape, fixed-dtype buffers allocated once, and switching experts
  copies values in place. `torch.compile` sees one static graph and no
  recompiles on expert swap - the property a naive "swap the nn.Module" design
  would lose (new parameter objects force retracing).

## 2. Grounding: Phase 4a audited numbers (max-eval-bytes 120,000 B)

All bpb on the primary teacher-forced CE ruler. A0 is the frozen base on rima; trained arms are T4, seed 0 unless noted. Positive deltas = worse than T0 (forgetting); `-` = not in the audited set.

A0 floor (frozen base, rima):

| Probe | A0 bpb | SE |
| --- | --- | --- |
| T1_eval | 1.97939 | - |
| T2_eval | 1.62354 | - |
| T3_eval | 1.71447 | - |
| fw_retain_eval | 1.38686 | 0.0416 |
| eval/ | 1.29419 | 0.0075 |
| eval_shift/ | 1.31275 | 0.0139 |
| synth_fact_eval | 6.80486 | - |

Trained arms (T4, seed 0; seed 1 in parentheses where replicated):

| Arm | BWT s0 (s1) | fw_retain Δ | eval/ Δ | eval_shift/ Δ | T1 after T2 | T1 after T3 | T2 after T3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 full AdamW, no replay | +0.2418 | +0.2251 | +0.1913 | +0.1796 | +0.4114 | +0.4300 | +0.2953 |
| A2 full AdamW + 25% replay | +0.1013 (+0.0901) | +0.0229 | -0.0092 | -0.0042 | - | +0.2171 | +0.0867 |
| A3 LoRA r16 + 25% replay | +0.1270 (+0.1201) | +0.0113 | -0.0135 | -0.0095 | +0.3381 | +0.2679 | +0.1130 |

Acquisition (ACQUIRE = bpb after task i - bpb at T0; negative = learned):

| Arm | ACQUIRE T1 / T2 / T3 |
| --- | --- |
| A1 | -0.811 / -0.171 / -0.264 |
| A2 | -0.808 / -0.207 / -0.271 |
| A3 | -0.696 / -0.207 / -0.240 |

- **A3 footprint**: 2,088,960 adapter params; 25,997,538 B adapter checkpoint vs 593,226,978 B full.
- **A4 caveat**: A4 (retrieval-only) ran at 80,003 B - the CE ruler's minimum slice - not 120,000 B. That is a slice mismatch vs the arms above: its numbers are NOT directly comparable and carry that caveat wherever quoted.
- **A3 serving cost**: unmerged LoRA-hook serving on rima measured 67.5 tok/s, peak 272.7 MiB allocated / 284.0 MiB reserved. Merged serving is expected to recover ~135-146 tok/s (estimate; the merge removes the hook overhead).
- **A3 shape**: keeps the base best (fw_retain/eval/eval_shift deltas all better than A2) but retains T1 worse than A2 (T1 after T3 +0.268 s0 / +0.255 s1 vs +0.217 / +0.191), because T1/T2/T3 share one r16 adapter and prior-replay is 0.

**Why MoE**: the observed failure is a rank collision, not a raw capacity shortage - one r16 adapter must serve three tasks and the T1 expert state is overwritten by T2/T3. Separate routed experts give each task its own r16 (no collision), while replay routed to the owning expert keeps old tasks refreshed. The 4a numbers also set the bar: MoE must beat the single A3 adapter under the same ruler, and B1 (section C) tests whether it is anything more than 4x rank.

## 3. Architecture sketch

- **Base**: frozen Phase 3 window model (49.36M params, 188.3 MiB fp32,
  `requires_grad=False` via `attach_lora`). Only router + experts train.
- **Experts**: K x `LoRAAdapters` (r16, 7 targets), each 2,088,960 params.

| K | adapter params | fp32 params MiB | trainable state, grads+Adam (32 MiB/expert) |
| --- | --- | --- | --- |
| 2 | 4,177,920 | 15.9 | 64 MiB |
| 4 | 8,355,840 | 31.9 | 128 MiB |
| 8 | 16,711,680 | 63.7 | 256 MiB |

  Per-expert 32 MiB = 8 params + 8 grads + 16 Adam m/v, the same arithmetic as
  the Phase 4a budget (phase4-cl-design-draft.md section b).
- **Router**: linear map from the last hidden state `h_t` (d_model 640) to K
  logits, or from a pooled document vector. Cost 640xK + K params (K=4: 2,564;
  K=8: 5,128) - negligible. **Locked: top-1 softmax**; top-2 is a flag-gated
  ablation, never the default. Per-token routing in the resident path; pooled
  per-document routing where the decision must be made once per document
  (slot hotswap, replay).
- **K**: **locked K=4 = 1 shared expert + 3 domain experts** for B0-B3; spawn
  may grow the active count to max_K=8 (section A).
  **[SUPERSEDED / AMENDED 2026-12-23]** live arms allocate
  `max_experts = 4` (`src/tmt3/moe/arms.py`; section 8), not 8.
- **Compile-safe combine**: **locked resident stack** - all K experts in fixed
  `(K, ...)` tensors per target; compute the K deltas, gather with tensor
  indexing, weight by gate probs. No Python branch on routing values inside the
  compiled loop. **Slot hotswap (S < K)** remains the documented path when K
  exceeds resident memory (larger K, rima): S slots resident, per-document
  `hotswap_()` from host RAM; per-document routing bounds the swap count,
  per-token routing would thrash.
- **Allocation**: every expert A/B and the router are allocated once at attach
  time with the Phase 4a shapes/dtypes. `hotswap_` is all-or-nothing: it
  validates the full key set and every shape before mutating anything.

Locked defaults (2026-12-20): top-1 first (top-2 ablation only); resident stack
for training, slot hotswap for larger K / rima; K=4 = 1 shared + 3 domain;
aux alpha 0.01; capacity factor 1.25 (legacy `B2`/`B3` only - post-audit/v2 arms
default to dropless `capacity_factor=None`); replay routing label-routed for B0, free
for B2.

## 4. Training plan sketch

- **Streams**: same Phase 4a task order T1->T2->T3, same document-disjoint
  corpus, 25% `fw_replay` mix and the fixed 10% `synth_train` component
  (run_phase4_cl.py docstring), so A1-A3 comparisons stay like-for-like.
- **Router warmup**: first W steps route with the task-label prior (shared
  expert always on + the task's domain expert) while experts differentiate,
  then anneal linearly to learned top-1. The mechanism is locked; W is pinned
  in the pre-reg payload (proposal: W = 180 steps = 10% of the arm, anneal over
  the next 180).
- **Load balance**: Switch-style auxiliary loss `L_aux = alpha * K * sum_i
  f_i * P_i` (f_i = routed token fraction, P_i = mean gate prob), **alpha = 0.01
  locked**, **capacity factor 1.25** with token dropping; dropless with a capped
  max is the ablation. Log dropped-token rate and per-expert f_i/P_i always.
  **[SUPERSEDED / AMENDED 2026-12-23]** `capacity_factor=None` (dropless,
  `capacity = batch size`, `dropped_frac == 0.0`) is now the default for every
  post-audit/v2 arm - `B0_R64`, `B2_PROTO`, `B3_FIXED`, `B2_PROTO_V2`, `B3_V2`,
  `B0_ASYM` - while legacy `B2`/`B3` retain `1.25` so their pre-registrations
  reproduce byte-identically (`src/tmt3/moe/arms.py`).
- **Replay routing**: a pinned switch, never silently changed - **label-routed**
  sends replay to the expert that owns its source task (default for B0 oracle),
  **free** lets the router decide (default for B2). Both are logged per arm.

## A. Surprise-gated clone/spawn trigger

Spawn only at a block boundary (task boundary or fixed episode block), never
mid-block, and only during sleep (section B); wake never changes the active
expert set. All max_K slots are allocated at attach time and inactive experts
are masked, so spawning flips a mask/gate, never a tensor shape - no
`torch.compile` retrace.

**[SUPERSEDED / AMENDED 2026-12-23]** Spawning happens during **wake training**,
not sleep-only: `state.spawner.observe(...)` runs inside `_train_stage_moe`
(`tools/run_phase4b_moe.py`) and a spawn calls `stack.activate_expert(...)`
(`src/tmt3/moe/spawn.py`). Sleep then only gates, promotes, rolls back or
quarantines what wake spawned.

Birth rule, exact:
1. Score block b teacher-forced under each active expert e (shared expert on,
   b routed to e alone) on a bounded held-out slice (20,000 B, the CE ruler
   slice size).
2. `surprise_e = bpb_e(b) - ref_e`, where `ref_e` is expert e's running mean
   bpb on the verified tokens it owns (EWMA, default half-life one task).
3. Spawn iff `min_e surprise_e > delta_bpb` **and** active K < max_K. The min
   is exactly "exceeds ALL active experts by the margin": even the
   least-surprised expert is surprised by more than delta_bpb.

Margin calibration (Phase 4a, 120,000 B):
- 2 x the noisiest audited SE = 2 x 0.0416 = 0.083 (fw_retain; eval 0.0075,
  eval_shift 0.0139).
- Smallest observed real arm separation on T1 retain: A3 vs A2 = 0.051 (s0),
  0.064 (s1).
- Smallest A0 cross-task gap: T2 -> T3 = 0.091 (1.71447 - 1.62354); T1 -> T3
  0.265; T1 -> T2 0.356.
- **Locked default delta_bpb = 0.08**, calibration band 0.05-0.10. Below 0.05
  it spawns on noise (~1.2 x the largest SE); above 0.10 a new task at the
  T2->T3 A0 distance (0.091) would not trigger. The band is pre-registered;
  0.08 is the default.
  **[SUPERSEDED / AMENDED 2026-12-23]** live arms use `delta_bpb = 0.25`
  (`src/tmt3/moe/arms.py`; section 8), re-locked after the seed-0 pilot.

Parent choice:
- Primary: closest expert by block CE, `argmin_e bpb_e(b)`.
- Diagnostic / tie-break: cosine between the pooled mean hidden state on b and
  each expert's pooled centroid.
- If the best expert is within delta_bpb/2 of the shared expert, there is no
  clear parent -> use fresh init instead.

Clone vs fresh init:
- Default: clone the closest expert - copy its A/B into the new slot.
- Fresh init (no clear parent): copy the shared adapter if one exists, else
  A ~ U(-1/sqrt(fan_in), 1/sqrt(fan_in)) with B = 0 (zero delta at birth, the
  lora.py init).
- Either way, **symmetry breaking is mandatory**: perturb B with small seeded
  noise (new seed = f(step, expert id)), give the new router row a positive
  bias for warmup traffic, and start fresh Adam moments. Without it the clone
  and parent are identical functions, the router gets no gradient signal, and
  aux loss splits traffic arbitrarily.

max_K:
- max_K = 8 on this substrate (architecture table; memory in section 7). At
  K == max_K a spawn is suppressed and logged; only a merge/prune in the same
  sleep cycle can free a slot.
  **[SUPERSEDED / AMENDED 2026-12-23]** the implemented arms use
  `max_experts = 4` (`src/tmt3/moe/arms.py`; section 8); `max_K = 8` is
  historical.

Utility-based merge/prune (sleep only):
- Per expert track usage f_i, mean gate prob P_i, and utility = CE improvement
  on the verified blocks it owns + CE improvement on replay when removed.
- Prune if f_i ~ 0 over a full cycle, or utility <= 0 (removal costs less than
  the ruler SE).
- Merge two experts if their delta cosine is high AND the merged expert's CE
  <= both parents' CE + SE; keep the higher-utility parent (or average the
  deltas).
- Never prune the only expert owning a prior task's replay without the BWT
  check in the section B promotion gate.

## B. Offline sleep-consolidation & trust-tier verifier gate

Strict wake/sleep split:
- **Wake** = read-only serving + append-only episodic slot store. No optimizer
  step and no weight write; routing and slot hotswap are allowed, training is
  not. Each episode is appended as (tokens, task label, trust_tier, verifier
  record, expert routing, timestamp). Append-only means corrections are new
  records referencing the old id, never edits.
  **[SUPERSEDED / AMENDED 2026-12-23]** wake is not read-only in the
  implemented harness: `tools/run_phase4b_moe.py` trains during wake and the
  spawner runs there (`spawner.observe(...)` -> `activate_expert(...)`).
- **trust_tier** is assigned at write time by the verifier gate and frozen:
  - `verified`: a deterministic verifier accepted the episode - exact match on
    known gold, unit-test exit code, tool return code, schema check. No learned
    judge and no model self-grading.
  - `quarantined`: everything else, including unverified free-form generation
    and anything the verifier rejected. Kept for audit; never trained on.
  **[SUPERSEDED / AMENDED 2026-12-23]** the implemented tiers are
  `TRUST_TIERS = ("T0", "T1", "T2", "T3")` (`src/tmt3/formats/lifelog.py`,
  validated in `src/tmt3/moe/sleep.py`), and arms gate on `min_trust_tier`
  (default `"T2"`, `src/tmt3/moe/arms.py`); `verified` / `quarantined` above were
  the early naming.
- **Sleep** = candidate training at a boundary (after T1, T2, T3). Sleep
  trains candidate adapters ONLY on verified episodic replay + deterministic
  verifiable synthetic tasks (synth_train cards with gold answers). **No
  unverified free-form dreaming**: self-generated text is quarantined unless a
  deterministic verifier accepts it (then it is verified). Sleep is bounded
  (proposal: 300 steps per boundary, 900 total for B3) and runs on T4 or rima
  CPU. **[SUPERSEDED / AMENDED 2026-12-23]** `src/tmt3/moe/sleep.py` performs
  **0 gradient steps** - it only gates, promotes, defers, rolls back or
  quarantines. The 300/900-step proposal above is historical and never
  described the implemented sleep.

Promotion gates (candidate vs incumbent, 120,000 B ruler, seed 0):

| Gate | Threshold | Basis |
| --- | --- | --- |
| target ACQUIRE improvement | >= +0.02 bpb (min_gain_bpb) | 2.7 x eval SE 0.0075; 1.4 x eval_shift SE |
| fw_retain regression | <= +0.08 | ~2 x SE 0.0416 |
| eval/ regression | <= +0.015 | 2 x SE 0.0075 |
| eval_shift/ regression | <= +0.03 | ~2 x SE 0.0139 |
| prior-task BWT regression | <= +0.05 | above the A2/A3 seed spread (<=0.011), well below the A1-A2 BWT gap (0.14) |

- All gates must pass; any failure = reject (candidate discarded, incumbent
  keeps serving).
- Rollback: every promoted candidate is snapshotted; if a later check puts it
  outside a cap it is restored by parameter copy (the hotswap contract - no
  retraining).
- The same gate is what bounds "dreaming": unverified data can never enter the
  verified set, so it can never enter a promoted adapter.

## C. First arms B0-B3: pre-reg config, CU/time

Common config (every arm): fork from `phase3-window-final-step061035`, seed 0,
T1->T2->T3, 1,800 steps = 14,745,600 tokens, b8 x 1024 on T4 / b4 x accum 2 on
rima, `reset_optimizer=True`, 25% `fw_replay` + 10% `synth_train` (task 0.65),
max-eval-bytes 120,000, eval points T0/after_T1/after_T2/after_T3, same data
manifest and order as Phase 4a.

| Arm | Routing | Experts / trainable | Replay routing | Question it answers |
| --- | --- | --- | --- | --- |
| B0 oracle_k4 | oracle (task label) | K=4 (1 shared + 3 domain), 8,355,840 adapter params | label-routed | routing ceiling: how good is MoE with perfect routing? |
| B1 single_r64 | n/a | one r64 adapter = 8,355,840 params (4x A3) | n/a | capacity control: is MoE more than 4x rank? |
| B2 learned_top1_k4 | learned top-1 + warmup + aux 0.01 | K=4, 8,355,840 | free | does a learned router recover B0? |
| B3 spawn_sleep_moe | learned + surprise spawn | starts 1 shared expert, spawns across T1->T2->T3 | free | does spawn+sleep beat fixed K? |

B3 runs one sleep cycle per boundary with the section B gates; B0-B2 are fixed
K=4 with no spawn and no sleep (so no merge/prune either).

CU/time (estimates, not measurements - these pre-run figures were never remeasured):
- Phase 4a anchor: ~26 min and ~0.57 CU per arm at 1.32 CU/h.
- MoE gather + router overhead (the resident stack computes all K deltas), B1's
  r64 (4x A3 adapter FLOPs, no router), B3's sleep gates (0 gradient steps) -> ~30-40 min =
  ~0.7-0.9 CU per arm.

| Scope | Est. CU |
| --- | --- |
| seed 0, 4 arms | 2.8-3.6 |
| seed 0+1, 8 arm-runs | 5.6-7.2 |

Budget (balance 43.52 CU; abort at 41.0; hard floor 40.0):
- Headroom today: 2.52 CU to abort, 3.52 CU to floor.
- Full seed-0 pilot (2.8-3.6 CU) does NOT fit even at the low estimate:
  43.52 - 2.8 = 40.72 < 41.0 abort (high estimate 39.92 < 40.0 floor).
- 3 arms (2.1-2.7 CU): only the low estimate fits (ends 41.42 > 41.0); the high
  estimate ends at 40.82, below abort.
- 2 arms B0+B2 (1.4-1.8 CU): fits (ends 42.12-41.72 > 41.0).
- Dec 24's +50 CU deposit -> ~93.5 CU: the full seed-0+1 pilot ends at
  ~86.3-87.9 CU, comfortably above abort and floor.
- **Verdict from the numbers**: wait for the Dec 24 deposit unless a 2-arm
  B0+B2 pilot is worth 1.4-1.8 CU now. The 4-arm pilot is not affordable today
  under the 41.0 abort rule.

## 5. Proved vs open

Proved (Phase 4a, T4):
- Hotswap is compile-safe in the verified configuration: output changes,
  `data_ptr` unchanged, parameter set unchanged, no recompile (60.7 s <= 240 s).
- Adapter-only training with replay retains better than full-weight training
  without replay (section 2).
- Adapter checkpoints are ~23x smaller (25,997,538 B vs 593,226,978 B).
- The ACQUIRE/RETAIN/BWT ruler and artifact schema work on adapter arms.

Open (no evidence yet - do not assume):
- **Router quality**: whether a hidden-state router separates tasks at all on
  this substrate; routing is only as good as its signal.
- **Expert collapse**: with 3 tasks and K=4-8 some experts may see few tokens;
  needs f_i/P_i logging and a dead-expert metric (mechanism specified in
  section A, unmeasured).
- **Memory at K experts on rima**: the 32 MiB/expert figure is arithmetic,
  not a measurement, and materialising K deltas may cost more activations
  than one adapter. Slot hotswap is the documented fallback.
- **Whether MoE beats a single A3 adapter** under the same ruler
  (ACQUIRE/RETAIN/BWT), same data order, seeds 0/1. B1 is the capacity control.
- **Routing under torch.compile**: **[SUPERSEDED / AMENDED 2026-12-23]** the
  resident `(K, ...)` stack with tensor-indexed gather (section 3) is now
  implemented under `src/tmt3/moe/` and exercised by the seed-0 arms; this is
  no longer an open item.
- **Hotswap inside a compiled training loop**: not needed in the resident
  path; slot hotswap is per-document and only for K beyond resident memory
  (4a verified swap and compile separately on T4, not per-document swap during
  training).

## 6. Non-goals

- No change to the Phase 3 base, its tag or checkpoint; the base stays frozen.
- No new CUDA/Triton kernels - this is Python/torch-level routing.
- Not a sparse FFN: experts are LoRA deltas on the same 7 projections, not
  separate MLPs.
- No serving system, no MoE inference kernel, no claim beyond K <= 8 on this
  substrate.
- No reuse of Phase 4a upload tags: `upload.py` accepts only `phase4a-*` today
  and never touches `refs/latest.json`; a 4b namespace and guard decision
  must come first.
  **[SUPERSEDED / AMENDED 2026-12-23]** `src/tmt3/moe/upload.py` now implements
  the Phase 4b namespace (`PHASE4B_PREFIX = "phase4b-"`,
  `phase4b-{arm}-s{seed}` tags), refuses `phase4a-*` refs and never touches
  `refs/latest.json`.

## 7. Risks and open decisions

- **Memory**: K=8, all experts trainable, B8 is near the rima cap by
  arithmetic (~3,380 of 4,034 MiB); B4 is the safe default. Measure before
  trusting.
- **Router collapse / shortcut**: label-routed replay can teach the router
  task identity instead of content. The locked switch (label for B0, free for
  B2) is the controlled comparison.
- **Capacity factor**: **[SUPERSEDED / AMENDED 2026-12-23]** the `1.25` +
  token-dropping default in section 4 no longer applies to new arms. Post-audit
  and v2 arms (`B0_R64`, `B2_PROTO`, `B3_FIXED`, `B2_PROTO_V2`, `B3_V2`,
  `B0_ASYM`) run dropless with `capacity_factor=None`; only legacy `B2`/`B3`
  keep `1.25` for byte-identical pre-registration.
- **Spawn on noise**: delta_bpb is calibrated to 2 x the largest audited SE,
  but per-task probe SEs are not all audited yet - re-lock delta_bpb after B0.
- **Sleep leakage**: the verifier gate is only as good as the verifier; a
  verifier bug admits bad data. Tier corrections are append-only records and
  every promoted adapter is rollback-able.
- **Confounded BWT**: acquisition differs between arms, so always quote the
  ACQUIRE and BWT pair together.
- **Data**: reuse the Phase 4a contamination gate and corpus unless a new
  domain stream is chosen.
- **Still open (not locked)**: max_K (8 proposed), warmup W, sleep step budget,
  and the 4b upload namespace - all pre-reg fields, to be pinned before any run.
  **[SUPERSEDED / AMENDED 2026-12-23]** `max_experts = 4` is locked
  (`src/tmt3/moe/arms.py`) and the 4b upload namespace is implemented
  (`src/tmt3/moe/upload.py`, `phase4b-*`); warmup and sleep settings are pinned
  per arm in `ARM_HYPERPARAMS`.

## 8. Seed-0 audit reconciliation (2026-12-22, branch `wip/phase4b-moe`)

The four seed-0 pilots (`results/phase4b/B0..B3.json`, free-tier T4, 0 CU) are
audited. Findings that supersede the earlier proposals above:

- **B2 (`learned_top1_k4`) capacity was the bottleneck, not the router.**
  `capacity_factor=1.25` with `b8`, `K=4` gives `capacity=3` per expert, so the
  arm silently dropped **12.1% / 22.0% / 22.8%** of documents across T1/T2/T3.
  Its assignment histogram was nevertheless uniform (`H = ln 4`): the learned
  router balanced perfectly and the drops were pure capacity overflow.
- **B3 (`spawn_sleep_moe`) collapsed and never fed its clones.** The routing
  histogram was `[4800, 0, 0, 0]` in every stage (62.5% dropped), even though
  7 experts spawned (3/2/2 across T1/T2/T3). Because the collapsed linear
  router never selected a clone, every sleep verdict was
  `quarantined: unverified evidence (None)` - the candidates genuinely had
  **zero** episodic records. `SleepConsolidator.run` was honest; the wake phase
  starved it.

Locked by this audit (and by the frozen-base separability probe):

- `capacity_factor=None` is the default for new arms: `capacity = batch size`,
  `dropped_frac == 0.0`. `1.25` stays strictly opt-in so legacy B2/B3 preregs
  reproduce byte-identically.
- Spawn `delta_bpb = 0.25`, `max_experts = 4`, `min_consecutive = 4`,
  `cooldown_docs = 16`, `ema_beta = 0.9` (supersedes the earlier `0.08`
  proposal, which was calibrated before the seed-0 run).
- `sleep.py` performs **0 gradient steps**: it only gates, promotes, rolls
  back or quarantines. Promotion requires a clean verifier win; prior-task
  regression rolls back; T1-only or absent evidence quarantines.
- Frozen-base domain separability probe (no adapters, FP32, 64 windows/source):
  nearest-centroid accuracy over T1/T2/T3/fw_replay is **94.1-94.5%** at every
  captured layer (chance 25%). **Layer 8** is locked for the centroid bank: it
  has the only clean positive within/between gap (`max between 0.8054 < min
  within 0.8197`), the largest min-margin (`T2 vs fw_replay = 0.0414`) and the
  best online-bank accuracy under slow EMA (`85.5%` vs `60.9%` frozen).
  `sim_threshold = 0.8125` = midpoint of that gap; centroid update is slow
  **EMA (`beta=0.9`)**. (Layer 12 scored marginally higher offline - 94.5% -
  but its gap is negative, so it is unusable as an *unlabeled* bank.)
- New arms (never overwriting `B*.json`):
  - **`B2_proto`** (`learned_proto_k4`, K=4, r=16): resident `(K, ...)` stack,
    no Switch aux (`aux_loss_weight = 0.0`), top-1 over the L8 frozen-base
    centroid bank. A document claims a free slot when its max cosine is below
    `sim_threshold`, else routes to `argmax`. The bank is updated with in-place
    tensor writes (unchanged `data_ptr`) in a host-side per-document loop, so
    the compiled forward only reads a static index tensor.
  - **`B3_fixed`** (`spawn_sleep_moe_fixed`, `max_experts=4`, r=16): the seed-0
    B3 spawn/sleep policy with the cosine-centroid router. A spawn seeds the new
    slot's centroid from the triggering document's frozen-base key and opens a
    `probation_docs = 48` window (`probation_margin = 0.78`) so the clone gets
    gradients and true-tier episodic evidence (T2 task / T1 replay+synth).
  - **`B0_r64`** (`oracle_k4_r64`, K=4 x r=64): identical oracle task routing to
    B0 but r=64 per expert - 8,355,840 active params/task, 33,423,360 allocated.

## 9. Changelog / provenance

- **2026-12-20** - initial design draft. The design-only description applies
  to the draft *prior to* `916c150`; `916c150` on `wip/phase4b-moe` itself
  landed the initial Phase 4b harness plus this note's expansion to 333 lines
  (12 files / +5,382 lines) with no training runs yet, and every compute figure
  then was an estimate.
- **2026-12-22** - section 8 audit reconciliation after the free-tier seed-0
  pilot (B0-B3); dropless capacity, cosine-centroid proto router and the
  `B2_proto` / `B3_fixed` / `B0_r64` arms locked.
- **2026-12-23** - status header amended and `[SUPERSEDED / AMENDED]` notes
  added for the capacity-factor default, wake-time spawning and 0-gradient-step
  sleep, all matching the live code on `wip/phase4b-v2` (`dd11303`). Paid CU
  spent on Phase 4b remains 0.00.
