# Phase 4 CL design draft (read-only)

Status: DRAFT - no runs, no code, no commits. Date 2026-12-19.
Base: tag `phase3-window-final-step061035` (sha `3003b015...`, 595,332,396 B,
`bakali1/tmt3-check-points`). Every Phase 4 arm forks from it; the tag is never
retagged, resumed or modified.

## 0. Verified base facts used below

| Fact | Value | Source |
| --- | --- | --- |
| Substrate | window, d_model 640, 12L, d_ff 1280 (SwiGLU), 8 heads x 80, window 512, byte vocab, seq 1024 | phase3 prereg payload |
| Parameters | **49,362,560** (fp32 weights 188.3 MiB) | RESULTS.md init-scaling row; npz arithmetic: 12 B/param (w + Adam m + v) = 592.4 MB of the 595.3 MB npz |
| Phase 3 result | final bpb 1.38411 +/- 0.00367 (internal val); probes eval 1.32470, eval_shift 1.30798 | phase3-window.json |
| Probe bytes | eval 120,000 B / 6 slices (tinystories_valid, wiki_tinystories_005); eval_shift 60,000 B / 3 slices (tinystories_v2gpt4_valid) | phase3-window.json |
| Recipe | lr 3e-4 constant (never decayed), wd 0.1, clip 1.0, batch 8 x 1024, fp16-amp + torch.compile on T4 | phase3-window.json recipe |
| rima | MX150 4096 MiB (torch sees 4034), driver 580.178.04, sm_61, torch 2.7.1+cu126 (pinned; PyTorch `2.14` (`cu126`) is the final prebuilt Pascal/sm_61 wheel release - no upgrades), Triton 3.3.1, 8 cores, 11.8 GB RAM | measured via ssh |

Correction to the working brief: the "~39.5M params / 158 MB" figure is stale.
The repo's measured count is 49.36M (SwiGLU MLP = 3 matrices/layer), and the
checkpoint size only makes sense with 49.36M.

### Branch inventory (read-only, no objects fetched)

| Ref | Where | Sha | Content |
| --- | --- | --- | --- |
| `perf/rima-mx150` | local + origin | 9946656 | serving: ring KV workspace, mask-free step, fused RoPE, inference_mode, serving API |
| `window-mx150-opt` | rima, **tag only** | 418a3c1 (= origin/mx150-opt) | window FP32 attention Triton kernels + SM61 SDPA workaround; tag msg: 2,505.58 ms/step, 1,634.75 tok/s, **2,345.98 MiB peak** (workload not restated in the tag; the tmt0 tag uses B4/T1024 and the B4 arithmetic in section b reproduces 2,346) |
| `tmt0-mx150-opt` | rima, **tag only** | d62547a | tmt0 Triton FP32 path; tag msg: 1,108.9 ms/step, 3,693.9 tok/s, 1,925.85 MiB peak (25.2x) |
| `hybrid-op-mx150` | rima, **local branch** | e22922b (= tag hybrid-mx150-opt, = local branch mx150-opt) | chunk-parallel WY delta core, batched scan, hand-written backward, NN-GEMM; 3,870 -> 2,383-2,699 ms/step |
| `origin/tmt0` | rima + here | 2ab5e0a | tmt0 optimized path rebuilt on main (not a descendant of d62547a) |

Topology: the training-kernel line is 2ab5e0a -> 418a3c1 -> e22922b; the serving
line 9946656 forked at 5dda09f and is **not** an ancestor of e22922b, and is 8
commits behind main. Phase 4 needs both lines on one branch - a port decision,
not a merge we can do blind.

## a. Transfer table

Columns: (1) full-weight replay (AdamW on all weights), (2) LoRA/frozen-base
adapters, (3) online small-batch updates (1-8 seqs, sequential docs), (4)
serving/eval (generation-recall probes). `Y` = carries over, `-` = not
applicable, `flag` = only behind the backend capability flag.

| Optimization | Source | Full replay | LoRA | Online | Serving | Class |
| --- | --- | --- | --- | --- | --- | --- |
| Ring KV workspace, in-place append | 9946656 | - | - | Y (if generating inside a life) | Y | **general** (no flag) |
| Mask-free one-token step | 9946656 | - | - | Y | Y | **general** |
| Fused complex RoPE (`apply_rope_complex`) | 9946656 | - | - | Y | Y | **general** math; speed backend-dependent |
| `inference_mode` on decode entry points | 9946656 | - | - | Y | Y | **general** |
| `serving_prefill` / `serving_step`, greedy on serving path | 9946656 | - | - | Y | Y | **general**; required by the recall probe |
| Triton window fwd: QKV bias+RoPE+layout, `FusedLinearBias` | 418a3c1 | flag | flag (fwd) | flag | prefill only | **Pascal/FP32-specific** (gated on `triton_available()` + fp32 + cuda) |
| SM61 memory-efficient attention workaround (`_EfficientWindowAttention`, 64-token query blocks) | 418a3c1 | flag | flag | flag | prefill | **Pascal-specific** (SM50/SM61 grad_query bug) |
| Fused AdamW / grad-norm clip, NN-GEMM transpose | d62547a / 2ab5e0a | flag (optimizer) | flag (tiny) | flag | - | **Pascal-specific** |
| Chunk-parallel WY delta core + scan + backward | e22922b | - (window arm) | - | - | - | general algorithm, **out of scope** for window CL; revisit for hybrid |
| fp16-amp + torch.compile (Phase 3 T4 recipe) | phase 3 | T4 Y | T4 Y | T4 Y | T4 Y | **T4-specific**: no tensor cores on sm_61 (FP16 is 1/64-rate on GP108), compile unmeasured on Pascal |

Capability-flag shape (one startup decision, recorded in the run card, never
silently changed): `backend = {triton: bool, sm61_workarounds: bool,
precision: fp32|fp16-amp, compile: bool}` from
`torch.cuda.get_device_capability()`, `triton_available()`, dtype. General
algorithmic pieces (ring, mask-free, fused RoPE, serving API) do **not** go
behind a flag; Pascal kernels and AMP/compile do.

## b. 4 GB rima VRAM budget (4,034 MiB usable)

Arithmetic (MiB):

- weights 49,362,560 x 4 B = **188.3**; grads **188.3**; AdamW m+v **376.6** -> full-FT static **753.2**
- LoRA r16 on q,k,v,o,gate,up,down = 174,080/layer x 12 = 2,088,960 params = **8.0**; + grads + Adam = **32.0** adapter state total
- CUDA context: measured **46** MiB right after `torch.cuda.init()`; reserve **250** MiB with cuBLAS/cuDNN workspaces
- KV cache: 2 x 8 x 80 x 4 B x 12 layers = **61,440 B/token** -> 31.5 MB per 512-token sequence; ring workspace doubles it
- MiniLM retriever: `model.safetensors` 90,868,376 B = **86.7** MiB fp32 (the 932 MB directory is mostly onnx 476 MB + openvino 109 MB + tf/h5/rust duplicates the torch path never loads)
- replay buffer 50 MB: host RAM (uint8 ids), **0** VRAM

| Mode | Static | Activations (est.) | Ctx/ws | Total | Margin | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Full AdamW, B4 x 1024 | 753 | ~1,343 | 250 | **~2,346** (matches the 2,345.98 tag; the brief's 2,353 reference is within ~7 MiB - same measurement class, re-measure before relying on it) | 1,688 | **FITS safely** - this is the cap |
| Full AdamW, B8 x 1024 | 753 | ~2,686 | 250 | ~3,689 | ~345 | **Does NOT fit safely** - cap B4 (no grad-accum support in train_arm) |
| LoRA r16, B4 | 220 | ~1,343 | 250 | ~1,813 | 2,221 | **FITS comfortably** |
| LoRA r16, B8 | 220 | ~2,686 | 250 | ~3,156 | ~878 | Fits, but B8 is the cap |
| Replay + LoRA, B4 (MiniLM on GPU) | 220+87 | ~1,343 | 250 | ~1,900 | 2,134 | **FITS** (MiniLM on CPU drops 87) |
| Serving/eval generation, B8, ring | 188 | transient | 250 + 8x63 | **< 1,000** | > 3,000 | **FITS easily** |

Must be capped: train micro-batch <= 4 for full AdamW (<= 8 LoRA) at seq 1024;
eval batch <= 8 (Phase 3 used 16 on T4); generation batch <= 8-16; replay buffer
in host RAM; never load the onnx/openvino copies; no fp16 AMP on rima (Pascal
has no tensor cores and GP108 FP16 is 1/64-rate - fp16 would be slower and
riskier than FP32).

## c. Proposed Phase 4 CL harness and pre-registration draft

### Rulers - the existing `src/tmt3/eval/cl_ruler.py` API, unchanged

- `evaluate_cl(model, probes) -> CLResult(acquire, retain_core, retain_store,
  retain_experts, no_regression, controls)`; `model` is an arm with
  `encode(sequences) -> states at cue` and `recall(states) -> (n, 4)` (the
  model's own trained head - a refitted probe is diagnostic only).
- `CLProbes(stream, replay, pre_model, gap=32, seed, alphabet,
  ce_pre, ce_post, pilot_se, thresholds, store, surprise_buffer, heldout)`.
- Defaults: ACQUIRE exact-4 >= 0.50, RETAIN post/pre >= 0.90, NO-REGRESSION
  dCE <= max(0.02 nats/B, 2 x pilot SE). `HORIZON_B = 128` B, `FACT_LEN = 8`,
  so with gap 32 a cell holds at most **11 facts** (8F + 32 + 4 <= 128);
  longer streams are UNMEASURED by construction, not failed.
- Arm adapter for the window model: `encode` = `serving_prefill` on the
  perf/rima-mx150 path, return the hidden state at the cue; `recall` = the
  model's tied head, 4 greedy payload bytes via `serving_step`. Additionally
  register `make_fitted_cell` ridge readouts as diagnostics only.
- RETAIN `pre_model`: the pre-stream snapshot (same model before this life's
  update; for arm 1, the frozen 61,035 base).
- NO-REGRESSION CE cells: Phase 3 internal val (in-domain held-out FineWeb-Edu
  windows) as ce_pre/ce_post; eval/eval_shift reported separately as transfer
  (never compared to internal val). Pilot SE: Phase 3 val SE 0.00367 bpb
  (~0.0053 nats/B per eval) gives delta SE ~0.0075 -> 2 x SE 0.015 < 0.02, so
  the floor dominates until the pilot re-locks the thresholds.

### Data plan - document-disjoint, no eval contamination

- New-domain docs: FineWeb-Edu shards **not** among the three Phase-3 files.
- Replay: pre-stream docs from a different disjoint shard set.
- Facts for ACQUIRE: `tmt3.data.synthetic.generate_stream` (deterministic) and
  a repo-docs stream (zero contamination risk).
- Never: `data/wave2_sample` (public-domain books, HIGH contamination risk)
  or any eval/eval_shift byte.
- Gate per candidate doc, against both probe sets:
  `exact_hits == 0` AND 32-byte distinct n-gram overlap < 0.5%.
  `tmt3.data.contamination.check_overlap(corpus, probes)` already computes
  `exact_hits`, `exact_ratio`, `ngram_overlap` (NGRAM_SIZE 32), but its fixed
  thresholds are 0.6 / 0.10 - Phase 4 needs a tightened-threshold wrapper
  (new optional args), since the gate above is stricter than the default.
- Record manifest sha256 and both probe-set sha256s in the prereg payload.

### First controlled arms (all forked from 61,035, same seed 0, same data order)

| Arm | Update | Purpose |
| --- | --- | --- |
| A0 | none (frozen) | ruler floors on rima only, 0 CU |
| A1 | full AdamW, new docs only, no replay | forgetting baseline |
| A2 | full AdamW + 25% replay mix | isolates replay vs A1 |
| A3 | LoRA r16 (7 targets/layer) + same replay mix | isolates adapter vs full-weight |
| A4 | MiniLM retrieval store, no gradient update | isolates parametric vs non-parametric |

Primary comparison A2 vs A1 (RETAIN and NO-REGRESSION), secondary A3 vs A2,
A4 vs A0. Prereg payload: arm definitions, data manifests, LR/schedule, batch
(B4 on rima, B8 on T4), thresholds, decision rule, stop rules (e.g. stop if the
naive arm's RETAIN < 0.5 or its nuisance control is SIGNAL), and the exact
eval points - hashed with `tmt3.config.hash_payload` before any run.

## d. Compute split

- **rima (0 CU)**: all code/tests, contamination gate, MiniLM index, cl_ruler
  runs (CPU), generation-recall probes on the MX150 ring path, VRAM
  measurement, and short pilots (<= 10M tokens). At the measured 1,634.75
  tok/s (B4, optimized path) 10M tokens is ~1.7 h; a 50M-token arm would be
  ~8.5 h - pilots only.
- **Colab T4 (47.81 CU, floor 40.0 -> 7.81 usable)**: the four 50M-byte arms.
  50M tokens at the Phase-3 rate 26,243 tok/s = 1,905 s = 0.53 h x 1.32 CU/h =
  **0.70 CU** + eval ~0.15 -> ~0.85 CU/arm -> **~3.4 CU** for A1-A4; winner
  seed-2 +0.85; optional cooldown 0.7 -> **~4.9 CU**, leaving ~2.9 CU above the
  40.0 floor.
- **Kaggle T4 (optional)**: multi-seed replication of the winning arm only;
  never decision-bearing (different quota/availability path).

### LR-cooldown eval tag (~50M bytes, ~0.7 CU) - judgment

**Conditional yes.** 61,035 is a constant-LR endpoint (lr 3e-4, never decayed),
so every CL arm inherits an LR discontinuity. A 50M-byte cooldown fork buys two
things: an LR-sensitivity read at the exact fork point, and a real
two-eval pilot SE for the NO-REGRESSION inequality (currently the +0.02 floor
dominates, so the SE term is uncalibrated). Conditions: a new run/tag forked
from 61,035 with an otherwise identical recipe; it never touches or retags the
base; it is preregistered as diagnostic-only and can inform the arms' starting
LR but cannot change `phase3-window-final-step061035`. If the arms already
start at a low LR with warmup, skip it and spend the 0.7 CU on the seed-2
replication instead.

## Decisions needed from user before writing CL code

1. Which branch becomes the Phase 4 base: port the serving path (9946656) onto
   the optimized training line (e22922b), or cherry-pick only
   `serving_prefill/serving_step` into a new branch? (They are divergent lines.)
2. Arm budget: A1-A4 as proposed (~3.4 CU) or fewer arms plus a seed-2 rerun?
3. Run the LR-cooldown tag first, or defer it until after arm A1/A2?
4. Full-weight replay on T4 at B8 only, or add grad-accumulation support so
   rima can match the 8,192-token effective batch at B4?
5. Which new-domain corpus: fresh FineWeb-Edu shards, repo docs, or both as
   separate streams - and who provides the extra shards?
6. Confirm the contamination gate thresholds (0 exact hits / 0.5% 32-gram)
   and that `wave2_sample` stays permanently excluded.
