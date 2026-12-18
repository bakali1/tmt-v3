# TMT Phase 2 Report (substrate + speed bake-off)

- **Date:** 2026-12-18
- **Plan:** `TMT-UNIFIED-PLAN.md` §8 Phase 2 (substrate + speed bake-off) + §7.1 ruler 3 + §4.4 parity contracts; D1 (`docs/adr/0019-d1-dream-core-substrate.md`)
- **Status:** **LOCKED** - winner **window** (Arm A, `n_heads=8` / `head_dim=80`). `results/bakeoff.json` records `decision_status: LOCKED`, `decision.status: DECIDED`, `winner: window`.
- **Green boundary:** `origin/main` `a9e3e0b` + tag `phase2-exit`. The post-closeout `probe_arm` fix `1a8957f` sits on `wip/wave1`, one commit past `origin/main`.
- **Balance:** 58.36 CU, Active assignments 0, usage 0.00/hr.
- **Scope:** Phase 2 only. Track 4M is **PAUSED**; **Phase 3 has NOT started** and no Phase 3 spend has occurred.

## 1. Executive summary

Phase 2 locked the Phase 3 substrate: the **windowed transformer, Arm A at 8 heads x 80**, wins the
bake-off. Screening bpb was **1.8167337898 +/- 0.0075336888** over 2,441 steps = 19,996,672 tokens;
the seed-2 rerun confirmed it at **1.8153613644 +/- 0.0074752256** (delta 0.0013724253 <= tolerance
0.0212259714 = 2x combined SE, `seed2_rerun_injected: window`).

- **Runner-up hybrid (Arm B, 10/64):** bpb **1.8333570497 +/- 0.0076780862**. The gap to window is
  **0.0166232600 bpb = 1.5454 sigma** against the 1x combined SE 0.0107568339
  (`within_combined_se: false`), so it is a decided bpb loss, not a tie.
- **tmt0 (Arm C, 8/80):** bpb **2.9336527837 +/- 0.0066016515**, but it ran only **280/2,441 steps**
  (2,293,760 tokens, 0.4905 epochs) because the throughput guard's probe read the wrong speed
  metric. Its bpb is a wall-clock-truncated read, **not a full-token quality verdict** (§6).
- **MX150 FP32 inference floor:** all three arms pass (>= 15 tok/s, p99 <= 200 ms) on the warm
  canonical `stateful_cache` run, sha256 `c528b679...` (§3).
- **Budget:** 4.92 CU for the bake-off task (63.28 -> 58.36 CU), Active assignments 0, VM stopped.

## 2. Arms, shapes and parameters

All arms share the bake-off shape: `d_model` 640, 12 layers, `d_ff` 1,280, window 512, delta chunk 64,
byte vocabulary, seq 1,024, batch 8, `fp16-amp` on the T4 (FP32 for the MX150 inference floor).

| Arm | Label | Sequence mixing | n_heads / head_dim | Params | Role in Phase 2 |
|---|---|---|---|---|---|
| window | A | sliding-window attention | 8 / 80 | 49,362,560 | **Winner; Phase 3 substrate** |
| hybrid | B | sliding window + FLA chunkwise delta | 10 / 64 | 49,454,900 | Runner-up (higher bpb) |
| tmt0 | C | parallel-block TMT0 tracer | 8 / 80 | 34,609,280 | Rejected (higher bpb; capped run) |

Arm B's 10/64 shape is the locked contract from the W-A3 audit (ADR-0019 addendum); window and tmt0
stay at 8/80. Parameter counts are unchanged by the residual and init fixes below.

## 3. MX150 FP32 inference floor

Measured on `rima` (NVIDIA GeForce MX150, 4,096 MiB, driver 580.178.04, Pascal sm_61),
torch 2.7.1+cu126, FP32, canonical `decode_mode: stateful_cache`, reference shape, prompt 16,
32 generated tokens x 3 repeats = 96 tokens/arm per run, repeated runs summarized by the all-5 median.

**Warm canonical** `results/bakeoff_mx150_post_wc18_cached.json`, sha256
`c528b67938c96e601a7c3ca0d14ef118a46a473eb59b0a1bfc4188c49928ca96`:

| Arm | tok/s | p99 (ms) | prefill (s / tok/s) | All-5 median tok/s | All-5 median p99 | All-5 median prefill | Verdict |
|---|---|---|---|---|---|---|---|
| window | 78.49 | 33.37 | 0.1753 / 273.9 | 77.93 | 33.66 | 0.179 | PASS |
| hybrid | 84.81 | 13.27 | 0.0835 / 574.6 | 84.34 | 13.27 | 0.088 | PASS |
| tmt0 | 167.75 | 6.05 | 0.0764 / 628.4 | 167.26 | 6.17 | 0.078 | PASS |

The all-5 median is the canonical run plus 4 reruns, as recorded in RESULTS row 63; every arm clears
both floor constraints (>= 15 tok/s, p99 <= 200 ms) in every run.

- **Cold canonical preserved:** `results/bakeoff_mx150_post_wc18_cached_cold_run.json`, sha256
  `0d07d1c4a56c06dae9da23ea9fc6abb3be738b23fcbb5f15faccdce7ea8b5875`. Its first-run outliers are
  kept, not averaged away: window p99 363.53 ms and prefill 2.01 s, cold hybrid 82.46 tok/s.
  Summaries standardize on the warm canonical + all-5 medians.
- **rima reference-fallback exception:** rima lacks `fla` and sm_61 is FP32-only, so the hybrid floor
  run used the explicit `--allow-fla-fallback` / `--mx150-allow-fallback-hybrid` path. The artefact
  records it (`allow_fallback: true`, hybrid `delta_kernel.used: "reference"`, reason
  `ModuleNotFoundError: No module named 'fla'`), and the bake-off injection records
  `fallback_hybrid_accepted: true`. This is a recorded exception, **not silent**; T4 stays
  `allow_fallback=False` (strict FLA).
- **Stale artefact not reused:** the pre-W-C15 `results/bakeoff_mx150.json` (git_sha null, different
  parameters) was deliberately left untouched and excluded from all Phase 2 summaries.
- **Floor validity after `332c70f`:** the tmt0 single-residual fix removes one `[B,D]` add per tmt0
  layer per token. Parameter shapes/counts are unchanged (34,609,280) and the decode path is
  structurally identical, so speed can only stay equal or improve; a rima rerun would only refresh
  exact tok/s, not validity.

## 4. Correctness and hardening fixes

| Fix | Commit | Evidence |
|---|---|---|
| Stateful KV-cached greedy decode (W-C17) | `cc73b02` | Per-layer state (`WindowKVCache`, `DeltaState`, `TMT0State`); prefill timed separately and excluded from `inference_tok_s`; equivalence gated at 1e-4 max abs logits on all three arms (17 tests) |
| FP16-safe FLA dispatch + FP32 upcast fix (W-C18, Wave A W1) | `ec76464`, `0fc840e` | Resolved dtype f16/bf16/f32, never upcasts FP16 activations to FP32 before `chunk_delta_rule`; stateless bench kwargs; FP32 carried-state contract kept; bounded T4 matrix probe all cases PASS (parity <= 1e-3) |
| Pre-norm wiring + non-finite hardening (W-C15) | `a8c641b` | Both residual branches read RMSNorm; `_rel_err` non-finite -> inf; bake-off records NONFINITE, rejects it in eligibility and `confirm_rerun`, keeps `decide()` crash-free |
| Arm init root cause + fix | `9f1fa63` | Tied embedding/head kept N(0,1) init; `EMBED_INIT_STD=0.01`. Step-0 CE window 447.36 -> 5.591, hybrid 82.58 -> 5.576, tmt0 611.44 -> 6.354; logit max 529.6/370.6/669.8 -> 0.89/1.31/6.33; params and ops identical |
| tmt0 double-residual fix | `332c70f` | Block returned `xt + readout` while the caller adds the residual again; now returns the readout delta only. Step-0 CE 6.3939 -> 5.5531, logit absmax 6.112 -> 0.701 (ln(256) = 5.5452); decode state tolerance 1e-6 -> 1e-5 with a ULP justification; 88 scoped tests |
| tmt0 AMP readout 9.375 GiB fix | `d606fba` | FP32 readout matmul was autocast-eligible: 12 layers x 1,024 timesteps x 800 KiB = 9.375 GiB saved casts, matching the OOM. `_autocast_off` wraps only the readout; FP32 path bitwise identical; 74 scoped tests |
| Checkpointer + `next_batch` hardening | `9f1fa63` | Optimizer step reports whether it executed; promotion refuses an empty optimizer state; `n_windows == 1` and short batches no longer IndexError; 154 scoped tests, full suite 633 passed / 2 skipped |
| MX150 / rerun contracts locked | `dfb0b18` | Canonical decode = `stateful_cache`; rima-only fallback exception; Arm B 10/64; `decode_mode` recorded everywhere; speed tie-break = `train_tok_s`; single-reference tie comparison is intentional |
| `probe_arm` speed-metric fix | `1a8957f` | Probe now reads `tok_per_s` (the `train_tok_s` alias was only used by `normalize_metrics`); regression tests added. Post-closeout, on `wip/wave1` |

## 5. Bake-off protocol and results

Command (on the T4, no `--sync` because `TMT_HUB_REMOTE` is unset and `checkpoint_hub.remote_kind()` is
local):

```
PYTHONPATH=src python tools/run_bakeoff.py \
  --mx150-results results/bakeoff_mx150_post_wc18_cached.json \
  --mx150-allow-fallback-hybrid --precision fp16-amp \
  --data data/wave2_sample --device t4 --tokens 20000000 \
  --arms window hybrid tmt0 --out results/bakeoff.json --cap-ratio 3.0
```

| Setting | Value |
|---|---|
| Hardware / stack | T4 sm75, torch 2.14.1+cu130, FLA 0.6.2 / Triton 3.8.0 (C1 prose only - not in `bakeoff.json`) |
| Precision | `fp16-amp` (FP32 state carried; FP16 parity tolerance 1e-3) |
| Budget | 20,000,000 requested -> 2,441 steps x 8,192 = **19,996,672 matched tokens** |
| Data | `data/wave2_sample`, 11 public-domain books, **4,676,485 bytes**, manifest sha256 `7c2a0e5e09d97514250696640685873b58cc43fa99bce6fc4d2ddbc4787e07e9` |
| Seeds | screening 0; winner rerun 2 |
| Eligibility | MX150 >= 15 tok/s, p99 <= 200 ms, parity pass |
| bpb rule | `abs(diff) <= sqrt(se_a^2 + se_b^2)` is not a bpb win -> speed tie-break on `train_tok_s`; single reference `best_arm` |

| Arm | bpb +/- SE | Steps / tokens | Train tok/s | MX150 tok/s / p99 | Parity | Verdict |
|---|---|---|---|---|---|---|
| window (A) | **1.8167337898 +/- 0.0075336888** | 2,441 / 19,996,672 | 17,565.08 | 78.49 / 33.37 ms | n/a (no recurrent contract) | **WINNER** |
| hybrid (B) | 1.8333570497 +/- 0.0076780862 | 2,441 / 19,996,672 | 12,930.53 | 84.81 / 13.27 ms | PASS 0.0006843450 <= 0.001 | Rejected: higher bpb |
| tmt0 (C) | 2.9336527837 +/- 0.0066016515 | **280 / 2,293,760** | 976.18 | 167.75 / 6.05 ms | PASS (within-layer 2.257e-07; end-to-end 1.0009 priced, not gated) | Rejected: higher bpb; capped run |

- **Seed-2 rerun (window):** bpb 1.8153613644 +/- 0.0074752256, delta 0.0013724253, tolerance
  0.0212259714 (2x combined SE) -> CONFIRMED.
- **Window vs hybrid:** gap 0.0166232600 bpb = **1.5454 sigma** vs combined SE 0.0107568339.
- **Epochs:** window/hybrid 4.2760 ~= **4.28** epochs on 4,676,485 bytes; tmt0 0.4905 ~= 0.49.
- **Train-eval bpb gap (seed-2 window):** +0.285 (+0.290 with the tail mean); hybrid +0.227
  (+0.233 tail).
- **Hybrid FLA**: `requested=fla, used=fla, reason=null` in `results/metrics_hybrid.json` (raw),
  parity PASS at the FP16 1e-3 gate; the T4 is the only place FLA is validated.
- **MX150 injection:** sha256 `c528b679...`, `fallback_hybrid_accepted: true`,
  `seed2_rerun_injected: window`.
- **Provenance:** `bakeoff.json` has `git_sha: null` / `git_sha_available: false` because it ran from
  a plain staged checkout without commit history; identity is bridged by tree hash
  `0a623365a7764d3b45606f852c6bd0444131932a` == `git rev-parse 332c70f^{tree}` (HEAD then
  `332c70f8a40b773451bc8c3787104534e996c6b6`).
- **Seed locations in the metrics files:** `metrics_window.json` holds **seed 2** (the runner
  overwrote the screening file on rerun); `bakeoff.json` holds both the seed-0 screening and the
  seed-2 rerun; `metrics_hybrid.json` and `metrics_tmt0.json` are **seed 0**.

## 6. tmt0 throughput-guard cap audit

The guard truncated Arm C on wall-clock time, not on tokens trained. `results/bakeoff.json`
`throughput_guard`: `cap_ratio 3.0`, `guard_arm tmt0`, `matched_tokens 19,996,672`,
`matched_steps 2441`, `triggered true`, `cap_s 34076.92390151223`, `slowest_other_arm hybrid`,
`slowest_other_projected_s 11358.97463383741`.

| Quantity | Value |
|---|---|
| Exact cap math | 34,076.9239 s (9.47 h) = 3 x hybrid's 8-step probe projection 11,358.9746 s |
| tmt0 probe speed | 67.3533 tok/s |
| tmt0 projected at probe speed | 296,892.1748 s (82.5 h) |
| Steps allowed | floor(34,076.9239 x 67.3533 / 8,192) = **280 steps** (2,293,760 tokens) |
| Measured speeds, same artefact | tmt0 976.18 tok/s (14.5x probe), hybrid 12,930.53 (7.3x), window 17,565.08 |
| Steady-state counterfactual | Full budget 20,484.6 s (5.69 h); 280 steps = 2,349.7 s (39.2 min) |
| Guard rule at steady state | Still caps (5.69 h > 3 x hybrid measured 1,546.5 s = 1.29 h) but at **~553 steps**, not 280 |
| 54.6 min wall | 39.2 min training loop + ~15.4 min eval/checkpoint/startup (~2.88x window's 19.0 min) |

- **Root cause:** `probe_arm` (`tools/run_bakeoff.py:1096`) read `raw.get("train_tok_s")`, but
  `train_arm` emits `tok_per_s` (`src/tmt3/train/pretrain.py:1063`). The alias map
  (`tools/run_bakeoff.py:267`) is only used by `normalize_metrics`, so the probe fell back to
  `tokens / wall_s` spanning the whole `train_arm` call including eval, checkpoint and startup:
  hybrid read **1,760 probe vs 12,930.5 measured**, tmt0 **67.35 vs 976.18**.
- **Verdict:** tmt0's bpb is a wall-clock-cap-truncated 0.49-epoch read, **not a per-token quality
  verdict**; it cannot be compared with the full-budget window/hybrid bpb at face value.
- **Fix:** `1a8957f` (post-closeout, `wip/wave1`) corrects the alias and adds regression tests. No
  rerun of Arm C has been made with the fix.

## 7. Budget and CU accounting

| Stage | CU | Note |
|---|---|---|
| Wave C diagnostic runs | 63.79 -> 63.28 | 0.51 CU (context; before the bake-off bridge) |
| C1 (repo-level FLA fp16-amp smoke) | 63.28 -> 61.44 | **1.84 CU**, includes 1.76 CU for an externally-lost VM run + 0.08 CU warmup |
| C2 (bake-off) | 61.44 -> 58.36 | **3.08 CU** at 1.32 CU/h |
| **Bake-off task total** | **63.28 -> 58.36** | **4.92 CU** |

Final state: balance **58.36 CU**, Active assignments **0**, usage rate **0.00/hr**, above the
**40 CU** floor. The VM was stopped after C2. (The per-arm time projections 0.59 + 0.87 + 1.30
~= 2.76 h vs the stated 4.07 h projected C2 total remain an unresolved audit flag, recorded
honestly in RESULTS row 74 - not a verdict issue.)

## 8. Artefacts and commits

`results/*.json` is gitignored by design (as in Phase 0); the committed summaries are the RESULTS
rows and the ADR-0019 addenda.

| Artefact | sha256 | Contents |
|---|---|---|
| `results/bakeoff.json` | `b95cea6deb3f4786f6af4f8e535b765fd08dd41910632c73452c38f6f5d911cf` | Decision LOCKED, screening (seed 0) + seed-2 rerun, throughput guard, MX150 injection, data manifest |
| `results/metrics_window.json` | `dfcf65c0d9933e6f2989f45ffeccb0ac62d6fbb658717e71eebd70378176d022` | Window metrics, **seed 2** |
| `results/metrics_hybrid.json` | `8a39f0461dee699df56dc242d3163117bcfade1e0233e6bfb9261b2b06300eb2` | Hybrid metrics, **seed 0** |
| `results/metrics_tmt0.json` | `843766709cd6d63d5840069920efb34069cd61820e723e53023ac1f95ea523df` | tmt0 metrics, **seed 0** |
| `results/bakeoff_mx150_post_wc18_cached.json` | `c528b67938c96e601a7c3ca0d14ef118a46a473eb59b0a1bfc4188c49928ca96` | Warm canonical MX150 floor (injected into the bake-off) |
| `results/bakeoff_mx150_post_wc18_cached_cold_run.json` | `0d07d1c4a56c06dae9da23ea9fc6abb3be738b23fcbb5f15faccdce7ea8b5875` | Cold canonical MX150 run, preserved |
| `data/wave2_sample/manifest.json` | `7c2a0e5e09d97514250696640685873b58cc43fa99bce6fc4d2ddbc4787e07e9` | 11 books, 4,676,485 bytes (data is not tracked) |

| Commit | Subject |
|---|---|
| `ec76464` | FP16-safe FLA dispatch, stateless mode, T4 matrix results (W-C18) |
| `0fc840e` | Fix FP16 activation dtype propagation into FLA (Wave A W1) |
| `dfb0b18` | Harden MX150/rerun contracts and lock per-arm heads (Wave A W2) |
| `9f1fa63` | Fix embedding init scale, checkpointer skips, and small-dataset batching |
| `d606fba` | Keep tmt0 readout FP32 under autocast (fix AMP OOM) |
| `42d0e4c` | Record Track 4M pause, Wave B floor, Wave C diagnostics, init/AMP fixes, CU |
| `332c70f` | Return tmt0 readout delta only (single residual); record fix |
| `a9e3e0b` | Record Phase 2 bake-off LOCKED (window 8/80), tmt0 cap audit correction, closeout ADR - **tag `phase2-exit`, `origin/main`** |
| `1a8957f` | Fix probe_arm speed metric alias (tok_per_s) and add regression tests - post-closeout, `wip/wave1` |

Gates at closeout: full suite with `TMT_TORCH_SITE` **633 passed, 2 skipped**;
`tools/check_secrets.sh` **OK** (no secrets, corpora or checkpoint blobs tracked).

## 9. Lessons and open items

1. **The win is a decision, not a blowout.** Window leads hybrid by 1.5454 sigma - outside the 1x
   combined-SE band under the locked rule, but a Phase 3 revisit of the delta arm is cheap if window
   underperforms.
2. **tmt0 was never compared at matched tokens.** Its bpb is a 0.49-epoch read; a full-budget Arm C
   rerun is needed (after `1a8957f`) before any quality claim about TMT0.
3. **Single-source the speed metric.** The probe/normalize alias split silently changed the guard's
   input; the regression tests from `1a8957f` should keep the two paths tied.
4. **Time projections did not reconcile.** C1 projected 0.59 + 0.87 + 1.30 ~= 2.76 h against a
   stated 4.07 h C2 projection - an unresolved audit flag.
5. **The MX150 hybrid floor is a recorded fallback.** rima cannot validate the FLA Triton kernel;
   FLA evidence is T4-only.
6. **Cold first runs mislead.** The cold canonical's window p99 (363.53 ms) and prefill (2.01 s) are
   outliers; use the warm canonical and medians.
7. **Track 4M is paused, not failed.** v3b kept 1/2 domains (synthetic KEEP, repo_docs DROP); revisit
   after Phase 2 with a clean larger domain or a lower-capacity/regularized config.

## 10. Phase 3 prerequisites and status

| Item | Status |
|---|---|
| Substrate decision | **LOCKED**: window (Arm A, 8/80) |
| Phase 3 start | **NOT started**; no Phase 3 spend |
| Corpus pin / fetch / decontamination | Pending (only the 4.7 MB `wave2_sample` is pinned for Phase 2) |
| Checkpoint-hub sync + staging | **MANDATORY before any Phase 3 Colab spend**: configure/verify `--sync` to `bakali1/tmt3-check-points` (`TMT_HUB_REMOTE` checked) and stage the repo via `git bundle` |
| Resume + sync scaffold, CLI, throughput probe | Pending approval, as applicable - not started |
| Track 4M | **PAUSED** after v3b |

Phase 3 is unlocked only as a substrate decision; its operational prerequisites above are not yet met.
