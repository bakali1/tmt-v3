# ADR-0019: D1 - Dream-core substrate defaults to hybrid delta+window (Arm B)

- **Date:** 2026-12-17
- **Status:** proposed - default pinned, locks at the gate
- **Plan items:** D1
- **Gate that locks it:** Phase 2 substrate bake-off + Phase 0 SM75 kernel gate

## Context

The verified structural flaw (§1.1): parallel blocks over the same raw embedding
build parallel EMA features of the input, not hierarchical depth, and only add -
nothing binds key to value. F4 adds that retention without readout is common.
The candidate replacement is a hybrid: delta-rule linear layers (content-
addressable state) plus sliding-window attention (exact local copy/recall).

## Decision

The canonical default is the hybrid delta+window core (Arm B): 12 layers at
`d_model=640`, pattern Δ Δ Δ W ×3, 9 delta-rule layers and 3 sliding-window
layers (window 512), RMSNorm and RoPE, SwiGLU.

The Phase 0 flip rule is part of this decision: if the chunkwise delta arm is
more than 2× slower than the window-transformer arm, or will not compile/run
FP16 on SM75, the default flips to a windowed transformer and delta becomes a
sequential-only arm - decided in Phase 0, not after GPU spend.

Kernel verdict on this machine: **PENDING** - no T4 is available here; the CPU
proxy and the exact T4 command are recorded by the kernel-bench worker.

## Alternatives considered (rejected)

- **Windowed transformer only (Arm A).** Reference arm; loses only if B beats it
  on bpb at acceptable speed and parity. Kept as the flip target.
- **Fixed-TMT0 (Arm C, previous-layer-feeds-state, wd-exempt log-spaced decays).**
  Kept as a bake-off arm; its trace-vs-BPTT exactness must be re-measured with
  cross-layer input (F7: exactness was a property of the shared-`enc` layout).
- **Byte-patch front-end.** Bounded arm only, if BPE finishes under budget.
- **JEPA-primary loss.** Rejected by F8 (plain CE was the optimum of the loss
  families tried).
- **Titans-in-weights as the primary store.** Rejected by F6 (address in state,
  table in weights, overwritten by new streams).

## Consequences

The default can flip on a Phase 0 measurement alone. Every arm is judged on the
same metrics (bpb primary; copy-at-lag/associative recall; train tok/s; MX150
inference tok/s + p99 + VRAM; parity errors), with a locked decision rule: best
bpb subject to the MX150 floor and parity gate; tie goes to the faster arm.

## Evidence

None yet - Phase 2 has not run; `results/kernel_bench.json` is pending.

### Addendum 2026-12-17 (W9 integration): Phase 0 kernel gate recorded

The CPU proxy has now run and `results/kernel_bench.json` is recorded (gitignored
artefact; this addendum is the committed summary). Final verdict: **PENDING(T4)** -
no sm75 GPU is available in this environment, so the flip rule has **NOT** been
executed. The CPU proxy ratio is informational only and does not flip the
dream-core default; D1 stays hybrid delta+window until the T4 measurement.

Shape: one block at reference scale (`d_model=640`, 8 heads x 80, seq 1024,
batch 2, delta chunk 64, window 512), FP32 on CPU. Parity is relative L2 error
against float64 references; the §4.4 tolerance is 1e-4.

| arm | tok/s | parity rel-err | parity |
|---|---|---|---|
| chunkwise delta, pure-PyTorch proxy (NOT the FLA kernel) | 102,710.4 | 2.92e-07 | within the 1e-4 tolerance |
| sequential-recurrent delta, pure PyTorch | 11,555.7 | 3.02e-07 | within the 1e-4 tolerance |
| SDPA sliding-window attention | 65,138.8 | 1.63e-07 | within the 1e-4 tolerance |

- FLA Triton arm: PENDING - `ModuleNotFoundError: No module named 'fla'`; neither
  `fla` nor `triton` exists anywhere offline on this machine (checked in the torch
  site-packages and on disk). Nothing is ever installed here.
- CPU proxy window/chunkwise slowdown factor: 0.634 - would not flip even if a T4
  matched the CPU ratio; informational only.
- Exact T4 command (run it on the T4 box; it records FP16 tok/s and parity):

```
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader && PYTHONPATH=<t4-env-site-packages-with-fla+triton> python tools/bench_kernel.py --device cuda --dtype float16 --out results/kernel_bench_t4.json
```

### Addendum 2026-12-17 (orchestrator, T4 run): flip rule executed on a real SM75

- **Status update:** the kernel gate has now run on real hardware and the §8 flip
  rule triggers. The dream-core default is now the **windowed transformer
  (Arm A)**; the delta block remains as a sequential-only arm.
- Hardware (Colab): Tesla T4, compute capability 7.5 (SM75), driver 580.82.07;
  torch 2.14.1+cu130, triton 3.8.0, `fla` installed on the VM only (nothing
  installed in this repo or its venv). The Colab session was stopped afterwards.
- Shape: one block at reference scale (`d_model=640`, 8 heads x 80, seq 1024,
  batch 2, delta chunk 64, window 512), FP16 on the T4. Artefact:
  `results/kernel_bench_t4.json` (gitignored; the table below is the committed
  summary).

| arm | tok/s | parity rel-err (FP16, vs fp64 reference) |
|---|---|---|
| FLA Triton chunkwise delta | 330,638.0 | 5.61e-04 |
| chunkwise delta, pure-PyTorch proxy | 96,251.8 | 6.41e-04 |
| sequential-recurrent delta | 7,306.9 | 2.14e-03 |
| SDPA sliding-window attention | 1,124,200.6 | 2.51e-04 |

- Flip-rule verdict recorded by the tool: **FLIP to windowed transformer** -
  the window arm is 3.4x faster than the FLA chunkwise delta kernel (trigger:
  >2x slowdown), so delta becomes a sequential-only arm.
- Parity honesty: in FP16 every arm sits above the 1e-4 tolerance against the
  float64 reference (dtype-level error, 2.5e-4 to 2.1e-3); the 1e-4 contract is
  an fp32-vs-fp32 claim. The FLA arm's first run showed rel-err 0.888,
  diagnosed as FLA's default 1/sqrt(d) score scaling against the bench's
  unscaled reference; the arm now passes `scale=1.0` (5.61e-04, same band as
  the other FP16 arms) and a gate pins that wiring.
- Consequence for Phase 2: Arm A is the substrate default; Arm B must now beat
  Arm A on quality to be reinstated, and delta layers are priced as a
  sequential-only option.

### Addendum 2 2026-12-17 (post-review): parity contract split, Arm B kernel

- **Parity is dtype-aware.** The 1e-4 tolerance is an fp32-vs-fp32 claim
  (algorithm exactness); FP16 storage/accumulation is judged at 1e-3
  (numerical stability). On the T4 run every arm exceeded 1e-4 in FP16
  (2.5e-4 window, 5.6e-4 FLA, 6.4e-4 proxy, 2.1e-3 sequential) - expected
  dtype error, now recorded instead of implied.
- **FP32 state is mandatory under AMP.** The sequential arm's 2.1e-3 in pure
  FP16 is state drift, empirical support for §5's rule that delta state, keys
  and inversions stay FP32.
- Phase-2 consequence: Arm B (if reinstated) must run the compiled FLA
  Triton chunkwise kernel (`scale=1.0`, FP32 state) - never the sequential
  PyTorch form, which is 7.3k tok/s on T4.
- Phase-2 Arm B is therefore: compiled FLA Triton chunkwise delta, `scale=1.0`,
  FP32 state, with a `head_dim=64` sweep - not pure sequential PyTorch.
- Phase-2 input (recorded, not decided): `head_dim=80` is not a power of two;
  `heads=10, head_dim=64` keeps `d_model=640`, fits Tensor-Core tiles and
  shrinks delta state by 20% - re-measure in Phase 2, do not change the
  Phase-0 reference shape retroactively.

### Addendum 2026-12-18 (W-C17): stateful KV-cached greedy decode for bake-off inference

- **Why.** `--measure-inference` measured the MX150 inference floor with a
  naive no-cache loop: every generated token re-ran `ArmModel.forward` over the
  whole growing sequence, so prompt processing and decoding were mixed into one
  number and the arms' serving cost was understated. The floor is a decision
  constraint (>= 15 tok/s, p99 <= 200 ms), so it must be measured on the decode
  path the blocks already support - without touching the training forward.
- **What.** A dedicated helper `src/tmt3/core/decode.py` walks the SAME
  `ArmModel` layers (front-end embed -> per-layer pre-norm block + MLP residual
  -> final norm -> tied logits) and carries per-layer activation state.
  `prefill(ids)` returns logits + state; `step(token, state)` processes one
  token and returns logits + updated state. `ArmModel.forward` is untouched
  (byte-identical) and the §4.4 parity contracts are unchanged.
- **Per-arm state mapping** (all state is activation, never weights/params;
  every call returns new state objects, an input state is never mutated):

| arm layer | prefill | one-token step | state |
|---|---|---|---|
| window (`WindowAttention`) | `forward(x)` | `forward(x, kv_cache)` | `WindowKVCache`: bounded to `window` already-RoPE-rotated keys/values + absolute `pos` |
| delta (`DeltaBlock`, hybrid) | `chunkwise(x, state)` | `recurrent(x, state)` | `DeltaState`: FP32 `[B,H,K,V]` key->value matrix + absolute `pos` |
| tmt0 (`TMT0Block`) | `forward(x, state)` | `forward(x, state)` | `TMT0State`: FP32 `[B,d_model]` recurrent trace |

- **Timing accounting.** With `decode_mode="stateful_cache"` each repeat
  prefills the prompt once (timed into `prefill_s`, mean `prefill_ms_mean`,
  `prefill_tok_s` = prompt tokens / prefill wall) and then runs `gen_tokens`
  one-token steps. `inference_tok_s` counts only generated decode tokens over
  the decode wall (`wall_s`); prefill is excluded and reported separately.
  `inference_p99_ms` is the nearest-rank p99 over decoder steps and `vram_mb`
  stays the CUDA peak (which includes prefill). `decode_mode="naive_no_cache"`
  keeps the previous behaviour (one full forward per token, `prefill_s=None`)
  and remains available; the mode is recorded in the artefact config and in
  every arm record.
- **Evidence (CPU gate).** `tests/test_decode.py` checks logits equivalence on
  all three arms - stateful prefill + token-by-token cached steps vs the full
  `ArmModel.forward` over the growing ids, max abs <= 1e-4 (fp32) - plus
  hybrid delta-state carry across chunks, the bounded window cache and TMT0
  state carry. MX150 numbers stay PENDING until re-measured on rima.

### Addendum 2026-12-18 (W-A3 audit): MX150 floor no longer pending; decode/MX150 contracts locked

- **The MX150 inference floor is no longer pending.** A fresh cached floor was
  measured on rima with the repo synced to `cc73b02` (`stateful_cache`, 96
  generated tokens/arm, 4 runs): window 34.85 tok/s / p99 74.5 ms, hybrid 37.66 /
  31.5 ms, tmt0 73.31 / 15.3 ms - all three arms pass the floor (>= 15 tok/s,
  p99 <= 200 ms). Artefacts: `results/bakeoff_mx150_post_wc15_cached*.json`
  (canonical + 3 reruns; summarise with the all-4 median). The hybrid floor run
  used an explicit reference fallback because rima lacks `fla` (Pascal `sm_61`
  is FP32-only, so the FLA Triton kernel cannot be validated there); the
  fallback is recorded `allow_fallback: true`, not silent.
- **Canonical MX150 decode mode = `stateful_cache`.** `naive_no_cache` stays
  available for comparison only, and `decode_mode` is recorded in every
  artefact config and arm record.
- **`--allow-fla-fallback` exception is rima-only.** rima/hybrid may run with
  the explicit reference fallback (recorded); T4 stays `allow_fallback=False`
  (strict FLA).
- **Arm B shape locked: `n_heads=10`, `head_dim=64`** (d_model 640) for the
  hybrid delta layers; `window` and `tmt0` stay at `n_heads=8`. This follows the
  Phase-0 note that head_dim=80 is not a power of two and the W-C18 T4 matrix
  probe that validated FP16 at hd64/10-head.
- **Speed tie-break metric = `train_tok_s`.** Inside the
  `|bpb diff| <= sqrt(se_a^2 + se_b^2)` band, the arm with the higher
  `train_tok_s` wins.
- **Single-reference tie comparison is intentional.** The tie band is evaluated
  against `best_arm` only (the incumbent best-bpb arm), not all pairs; this is
  the locked contract, not a bug.

### Addendum 2026-12-18 (Phase 2 closeout): substrate LOCKED - window (Arm A, 8/80)

- **Phase 2 bake-off verdict: LOCKED, winner `window` (Arm A, `n_heads=8`,
  `head_dim=80`).** `results/bakeoff.json` has `decision_status: LOCKED` with
  `decision.status: DECIDED` and `winner: window`; screening bpb 1.8167 +/-
  0.0075 over 2441 steps = 19,996,672 tokens, and the seed-2 rerun confirmed:
  bpb 1.8154, delta 0.00137 within the tolerance 0.02123 (2x combined SE),
  `seed2_rerun_injected: window`. This confirms the Phase-0 flip: the windowed
  transformer at 8 heads x 80 is the Phase 3 substrate. The status line at the
  top of this ADR is left as written (append-only); this addendum records the
  gate outcome.
- **Decision provenance.** The artefact's `provenance.git_sha` is null
  (`git_sha_available: false`) because it was produced from a plain staged
  checkout with no commit history; identity is bridged by the staged tree hash
  `0a623365a7764d3b45606f852c6bd0444131932a` equalling the local `332c70f` tree
  (HEAD `332c70f8a40b773451bc8c3787104534e996c6b6`). CU: 63.28 -> 58.36 =
  4.92 CU across C1+C2 (including 1.76 CU for an externally-lost VM run and
  0.08 CU warmup); Active assignments 0, VM stopped.
- **Runner-up hybrid (Arm B, 10/64) priced honestly.** bpb 1.8334 +/- 0.0077 vs
  window 1.8167: gap 0.0166 bpb = 1.55 sigma against the 1x combined SE 0.01076
  (`within_combined_se: false`). Hybrid ran the compiled FLA Triton chunkwise
  delta kernel on the T4 (`delta_kernel: requested=fla, used=fla, reason:
  null`; chunkwise-vs-sequential parity 6.84e-4 within the 1e-3 tolerance).
  FLA 0.6.2 / Triton 3.8.0 come from the C1 prose, not from the bake-off JSON.
- **MX150 floor injected, not pending.** `results/bakeoff_mx150_post_wc18_cached.json`
  (sha256 `c528b679...`) puts all three arms above the floor
  (`fallback_hybrid_accepted: true`: rima lacks `fla`, so hybrid used the
  explicit recorded reference fallback); window 78.49 tok/s / p99 33.37 ms.
- **tmt0 was capped by a probe-metric bug, not by `--cap-ratio`.** `probe_arm`
  (tools/run_bakeoff.py:1096) reads `raw.get("train_tok_s")` while `train_arm`
  emits `tok_per_s` (src/tmt3/train/pretrain.py:1063); the alias map at
  run_bakeoff.py:267 is only used by `normalize_metrics`, so the probe fell back
  to tokens/wall_s over the whole arm run (including eval/checkpoint/startup):
  probe 67.35 tok/s vs train 976.18 tok/s (14.5x). The guard truncated tmt0 at
  280/2441 steps (2,293,760/19,996,672 tokens = 0.49 epochs) with cap 34,076.9 s
  = 3x hybrid's 11,359.0 s probe projection. tmt0 is therefore wall-clock-cap
  truncated, not a full-token quality verdict. The fix belongs in `probe_arm`
  (not applied in this audit).
- **Phase 3 substrate + mandatory prerequisites.** Window (8/80) is the Phase 3
  substrate. Before any Phase 3 Colab spend: configure/verify checkpoint-hub
  sync to `bakali1/tmt3-check-points` with `--sync` (`TMT_HUB_REMOTE`
  checked/set) and stage the repo via `git bundle`. Phase 3 has NOT started;
  Track 4M remains PAUSED.
