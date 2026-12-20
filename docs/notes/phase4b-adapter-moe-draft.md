# Phase 4b adapter-MoE design draft (read-only)

Status: DRAFT - no runs, no code, no commits. Date 2026-12-20.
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
  full-weight training at equal-or-better acquisition (numbers in section 3),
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

## 2. Architecture sketch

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
  K=8: 5,128) - negligible. Top-1 softmax is the first arm; top-2 an ablation.
- **Compile-safe combine**: the hook must not branch on routing in Python.
  Two formulations to test:
  - (a) *resident stack*: all K experts in fixed tensors shaped `(K, ...)` per
    target; compute the K deltas, gather top-k with tensor indexing, weight by
    gate probs. No hotswap inside the training loop.
  - (b) *slot hotswap*: S < K adapter slots resident; between documents
    hotswap_ the needed experts into slots from host RAM. Per-document routing
    bounds the swap count; per-token routing would thrash.
- **Allocation**: every expert A/B and the router are allocated once at attach
  time with the Phase 4a shapes/dtypes. `hotswap_` is all-or-nothing: it
  validates the full key set and every shape before mutating anything.

## 3. Training plan sketch

- **Streams**: same Phase 4a task order T1->T2->T3, same document-disjoint
  corpus, 25% `fw_replay` mix and the fixed 10% `synth_train` component
  (run_phase4_cl.py docstring), so A1-A3 comparisons stay like-for-like.
- **Router warmup**: first W steps route uniformly (or with a task-label
  prior) while experts differentiate, then anneal to learned routing. Avoids
  locking onto noise before there is any expert signal.
- **Load balance**: Switch-style auxiliary loss `L_aux = alpha * K * sum_i
  f_i * P_i` (f_i = routed token fraction, P_i = mean gate prob), alpha ~0.01.
  Capacity factor ~1.25 with token dropping, or dropless with a capped max;
  log dropped-token rate per expert either way.
- **Replay**: replay documents carry their source task label. Draft option:
  route replay to the expert that owns that task (supervised on replay only)
  so old knowledge is refreshed where it lives; the alternative is free
  routing, measured against it.
- **Evidence for adapter+replay** (T4, seed 0; seed 1 in parentheses):

| Arm | BWT (positive = forgetting) | ACQUIRE T1 / T2 / T3 |
| --- | --- | --- |
| A1 full AdamW, no replay | +0.242 | -0.811 / -0.171 / -0.264 |
| A2 full AdamW + 25% replay | +0.101 (+0.090 s1) | -0.808 / -0.207 / -0.271 |
| A3 LoRA r16 + 25% replay | +0.127 (+0.120 s1) | -0.696 / -0.207 / -0.240 |

  A3 forgets less than A1 (+0.127 vs +0.242) though it acquires T1 less
  (-0.696 vs -0.811), with T2/T3 at least as good. That is the case for
  adapters as experts; MoE has to beat the single A3 adapter to be worth it.

## 4. Proved vs open

Proved (Phase 4a, T4):
- Hotswap is compile-safe in the verified configuration: output changes,
  `data_ptr` unchanged, parameter set unchanged, no recompile (60.7 s <= 240 s).
- Adapter-only training with replay retains better than full-weight training
  without replay (table above).
- Adapter checkpoints are ~23x smaller (25,997,538 B vs 593,226,978 B).
- The ACQUIRE/RETAIN/BWT ruler and artifact schema work on adapter arms.

Open (no evidence yet - do not assume):
- **Router quality**: whether a hidden-state router separates tasks at all on
  this substrate; routing is only as good as its signal.
- **Expert collapse**: with 3 tasks and K=4-8 some experts may see few tokens;
  needs f_i/P_i logging and a dead-expert metric.
- **Memory at K experts on rima**: the 32 MiB/expert figure is arithmetic,
  not a measurement, and materialising K deltas may cost more activations
  than one adapter.
- **Whether MoE beats a single A3 adapter** under the same ruler
  (ACQUIRE/RETAIN/BWT), same data order, seeds 0/1.
- **Routing under torch.compile**: data-dependent gather is the graph-break
  risk; a static-shape formulation is required, not yet written.
- **Hotswap inside a compiled training loop**: 4a verified swap and compile
  separately on T4, not per-document swap during training.

## 5. Non-goals

- No change to the Phase 3 base, its tag or checkpoint; the base stays frozen.
- No new CUDA/Triton kernels - this is Python/torch-level routing.
- Not a sparse FFN: experts are LoRA deltas on the same 7 projections, not
  separate MLPs.
- No serving system, no MoE inference kernel, no claim beyond K <= 8 on this
  substrate.
- No reuse of Phase 4a upload tags: `upload.py` accepts only `phase4a-*` today
  and never touches `refs/latest.json`; a 4b namespace and guard decision
  must come first.

## 6. Risks / decisions needed

- **Memory**: K=8, all experts trainable, B8 is near the rima cap by
  arithmetic (~3,380 of 4,034 MiB); B4 is the safe default. Measure before
  trusting.
- **Router collapse / shortcut**: label-routed replay can teach the router
  task identity instead of content. Compare against free routing.
- **Confounded BWT**: acquisition differs between arms, so always quote the
  ACQUIRE and BWT pair together.
- **Data**: reuse the Phase 4a contamination gate and corpus unless a new
  domain stream is chosen.
- **Decisions needed**: top-1 or top-2 first; resident stack or slot
  hotswap; per-task experts (3 + shared) or free K; whether replay is routed
  by label.
