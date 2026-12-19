# Window serving path: ring KV workspace + fused one-token RoPE

Date: 2026-12-19. Branch `perf/rima-mx150` (forked from `5dda09f`). Phase D1
(0 CU): optimize the `window` arm's FP32 `stateful_cache` serving/decode path.
No training/forward/training-numerics change: `ArmModel.forward`, the §4.4
parity contracts, locked shapes and recipes are untouched, and the
multi-token prefill path is bitwise unchanged.

## What changed

| File | Change |
| --- | --- |
| `src/tmt3/core/window_attn.py` | `WindowKVCache.ring` + `capacity`; `ring_cache_from` (copy a value cache into a preallocated `[B,H,window,D]` workspace at absolute slots); `forward_ring_` (in-place one-token append, mask-free attention); one-token steps skip the additive mask (slice to the last `window` keys - a view, exactly what the mask kept); `_rope_rot` caches `cos + i sin` and one-token steps rotate with one complex multiply |
| `src/tmt3/core/rope.py` | `apply_rope_complex(x, rot)` - same frozen interleaved convention and same tables as `apply_rope`, expressed as `(x1 + i x2) * (c + i s)` so the step pays one kernel instead of the mul/mul/sub/mul/mul/add/stack chain |
| `src/tmt3/core/decode.py` | `torch.inference_mode()` on `prefill`/`step`/`greedy_decode` and the new serving entry points; `serving_prefill`/`serving_step` (window layers use the ring workspace, other arms' states unchanged); `greedy_decode` runs on the serving path; `step`/`prefill` keep the never-mutated value contract |
| `tools/bench_window_serving.py` | Standalone benchmark at the locked window serving shape: baseline vs optimized tok/s, nearest-rank p99 ms, prefill mean ms, parity max abs logit diff; `--mode baseline\|optimized\|both`, interleaved `--rounds`, JSON output |
| `tests/test_decode_serving.py` | Serving parity across the wrap boundary, ring slot mapping after wrapping, preallocated/reused workspace (constant `data_ptr`, bounded capacity), no aliasing of the value cache, rotated truncated-prefix placement, `forward_ring_` validation, inference-mode entry points |

The ring cache is a *serving workspace*: `forward`/`step` still return new
value caches and never mutate their input; only the loop-private ring buffer is
appended in place. `WindowKVCache.length` stays the number of valid entries
(`min(pos, capacity)` for a ring).

## Parity

Max abs logit difference of the serving path against the reference
`prefill`+`step` loop on identical token streams, FP32, tolerance `1e-4`:

| Regime | prefill | step |
| --- | --- | --- |
| 32 generated tokens (cache below window) | 0.0 | 0.0 |
| 600 generated tokens (cache wrapped) | 0.0 | 6.56e-07 |
| tiny CPU shape, window 4, 19 tokens (several wraps) | 0.0 | 5.96e-08 |

Once the ring wraps, keys are attended in ring order (a permutation); the
difference is kernel summation order only.

## rima measurements (MX150 4096 MiB, torch 2.7.1+cu126, Python 3.12.16)

`Prompts 16, FP32, d_model 640, 12 layers, d_ff 1280, window 512, 8 heads,
head_dim 80`, per-step device synchronize (the bake-off protocol). Numbers move
with the shared machine's CPU/GPU clocks; the stable comparisons are the
long-run (`--rounds 20`) ones.

| Code | tok/s | p99 ms | mean ms | prefill ms |
| --- | --- | --- | --- | --- |
| HEAD `5dda09f` (before) | 76.84 | 13.76 | 13.01 | 10.71 |
| this branch, value-cache `step` | 147.57 | 7.21 | 6.78 | 10.58 |
| this branch, ring `serving_step` | 147.55 | 6.99 | 6.78 | 11.40 |

- Before -> after: **1.92x tok/s**, p99 13.76 -> 6.99 ms.
- Ring vs value cache at the canonical 32-token protocol: **1.00x** - the
  32-token cache never reaches the window, so there is almost nothing to copy.
- Wrapped regime (600 generated tokens, two runs): 111.54 -> 123.22 tok/s
  (**1.10x**) and 107.79 -> 121.87 tok/s (**1.13x**), p99 15.0 ms flat.
- Prefill is excluded from tok/s and p99; the ring conversion costs ~0.8 ms
  per repeat. Peak allocated VRAM 204 MB (value) vs 289 MB (ring workspaces).

Why the ring is neutral at short horizons: on the MX150 a one-token step is
weight-memory-bandwidth bound - the 39M FP32 parameters streamed per token are
~78% of CUDA time (profiled), so removing a 513-key `torch.cat` per layer buys
little until the cache is actually full. The large before/after win comes from
the mask-free one-token attention, `inference_mode`, and the fused RoPE; the
ring caps memory and removes per-step allocation.

## Gates

- Full suite on this branch: 728 tests, 718 passed, 4 skipped; the 6
  failures/errors are `tests/test_4m_life.py`, which fail identically at HEAD
  in a worktree without the `wave2_sample` corpus (no regression).
- Focused: `tests/test_decode_serving.py tests/test_window_attn.py
  tests/test_decode.py` -> 35 passed.

## Reproduction

```bash
# CPU (offline torch site)
TMT_TORCH_SITE=... PYTHONPATH=$TMT_TORCH_SITE:src python tools/bench_window_serving.py --mode both --device cpu

# rima (MX150)
PYTHONPATH=src ~/tmt3/.venv-gpu-torch/bin/python tools/bench_window_serving.py \
    --mode both --device cuda --rounds 20
# wrapped regime
PYTHONPATH=src ~/tmt3/.venv-gpu-torch/bin/python tools/bench_window_serving.py \
    --mode both --device cuda --rounds 3 --gen-tokens 600 --repeats 1
```
