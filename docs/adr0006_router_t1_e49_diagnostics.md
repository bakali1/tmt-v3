# ADR-0006 Diagnostics: Causal Router Anatomy, `SYNTH` Shift, `T1` Trajectory & `E49` Isotropy

- **Branch:** `wip/phase5-prep-0cu` (base `origin/wip/adr0006-gap-to-joint @ 9effc9b`)
- **Cost:** **`0.00 CU`** (local `rima` MX150 + CPU only; zero Paid Colab, zero HF writes)
- **Diagnostic Script:** [diagnose_adr0006_router_e49.py](file:///home/baku/.t3/worktrees/tmt-v3/t3-41e92692-255cf9cb4af99507/tools/diagnose_adr0006_router_e49.py)
- **Compact JSON Artifacts:**
  - [adr0006_router_anatomy.json](file:///home/baku/.t3/worktrees/tmt-v3/t3-41e92692-255cf9cb4af99507/docs/diagnostics/adr0006_router_anatomy.json)
  - [adr0006_synth_shift.json](file:///home/baku/.t3/worktrees/tmt-v3/t3-41e92692-255cf9cb4af99507/docs/diagnostics/adr0006_synth_shift.json)
  - [adr0006_t1_trajectory.json](file:///home/baku/.t3/worktrees/tmt-v3/t3-41e92692-255cf9cb4af99507/docs/diagnostics/adr0006_t1_trajectory.json)
  - [adr0006_e49_isotropy.json](file:///home/baku/.t3/worktrees/tmt-v3/t3-41e92692-255cf9cb4af99507/docs/diagnostics/adr0006_e49_isotropy.json)
  - [adr0006_lora_cosine.json](file:///home/baku/.t3/worktrees/tmt-v3/t3-41e92692-255cf9cb4af99507/docs/diagnostics/adr0006_lora_cosine.json)

## 1. Artifact Verification (Task 1)
All 5 `adapter.npz` bundles downloaded from `bakali1/p4b-verify-scratch/adr0006_gap_to_joint/` to `/tmp/adr0006_adapters/` and SHA-256 verified:
- `CL_frozen_s0`: `93ac7c5b9b53d1296ee951cc00bf6bf6535970eaa70a2e5e68df3ab8e9b4a7e2` (OK)
- `CL_frozen_s1`: `c95b7f199897f58c499c45258145e09fa9b00e3a704cfc4f9068b37936bb95f1` (OK)
- `joint_4x_s0`: `91cd8830973364042a2825c9ae74d8eb5d0001c182880665f34d023190333888` (OK)
- `joint_4x_s1`: `c766dced1c749c23249513e27290f67f1cf577aafc3e0b8f1c30b4d11b4da81e` (OK)
- `joint_1x_s0`: `eb0d63f71624aab64dbd92b961b6fe789849a6e92ef2777562b00a400a3ba5e5` (OK)

Immutable anchor checkpoint verified at `/tmp/adr0006_data/phase3-window-final-step061035.npz`:
- `sha256: 3003b015c73cc62e341d6933c1570c504f31b6ffa05cf34b19a9f2675e09dd7f` (OK)

## 2. Leakage-Free Causal Router Anatomy (Task 2) — **Batch 3 `routerfix` Verdict: `NO-GO`**

No threshold, centroid, or rule was fit on `probes_eval` or `probes_eval_shift` (strictly read-only observation).

### (a) `prefix_len` Sweep (`CL_frozen_s0`, `many = 32×4KB` domain eval / `std` & `many` probes)

| `prefix_len` | `T1` acc | `T2` acc | `T3` acc | `FW` acc | `probes(std)` `s1/s3` | `shift(std)` `s1/s3` | `probes(many)` `s1/s3` | `shift(many)` `s1/s3` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.781 | 0.781 | 0.781 | 0.594 | 0.00 / 0.83 | 0.00 / 1.00 | 0.00 / 0.91 | 0.00 / 0.88 |
| 128 | 0.625 | 0.875 | 0.812 | 0.812 | 0.00 / 0.83 | 0.00 / 1.00 | 0.09 / 0.88 | 0.06 / 0.91 |
| 256 | 0.906 | 0.906 | 0.906 | 0.938 | 0.00 / 1.00 | 0.00 / 1.00 | 0.03 / 0.94 | 0.06 / 0.94 |
| 512 | **1.000** | **1.000** | **1.000** | 0.938 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| 1024 | **1.000** | **1.000** | **1.000** | 0.906 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |

### Why probes route to `s3` (`T3`) with HIGH confidence
At `prefix_len=1024` (`CL_frozen_s0`):
- `probes_eval` (`std`, `n=6`): mean cos `[s0=-0.326, s1=+0.003, s2=-0.023, s3=+0.507]`, `top1=0.507`, **`margin=0.482`** (`6/6 → s3`).
- `probes_eval_shift` (`std`, `n=3`): mean cos `[s0=-0.266, s1=-0.042, s2=-0.089, s3=+0.489]`, `top1=0.489`, **`margin=0.520`** (`3/3 → s3`).
- For reference, `T3_train` has **`margin=0.459`** and `fw_retain_eval` has **`margin=0.181`**.
- `synth_fact_eval` (`n=64` prompts, read-only): `64/64 → s1`, mean cos `[s0=-0.048, s1=+0.173, s2=+0.052, s3=-0.116]`.

### (b) Train-calibrated fallback to `s1` (`plen=1024`, `CL_frozen_s0` / `s1`)
- `margin_p01/p05/p10/p20`: moves **`0%–3%`** of `probes`/`shift` to `s1` (probes' margin `~0.50` is *higher* than in-domain `T3`/`FW`!).
- Even aggressive `cos_p20` (`thr=+0.513` on `s1`): only moves `50%/67%` (`std`) and `47%/72%` (`many`) of probes/shift to `s1`, while degrading `T1/T2/T3/FW` to `0.906/0.844/0.938/0.875`.

### (c) Train-only balanced re-centering (`plen=256`, `CL_frozen_s1`)
- `saved_proto_mean`: `T1=0.906 T2=0.906 T3=0.906 FW=0.938`, probes/shift `s1=0.00/0.00` (`std`), `0.03/0.06` (`many`).
- `train_p256_balanced_mean`: `T1=0.938 T2=0.844 T3=0.969 FW=0.844`, probes/shift `s1=0.00/0.00` (`std`), `0.03/0.00` (`many`).

**Verdict: `NO-GO` for Batch 3 `CL_frozen_routerfix_s0`.** Unsupervised L6 prototype routing cannot move `TinyStories` probes from `s3` to `s1` without either peeking at probe labels or hurting in-domain `T1/T2/T3/FW` accuracy. Do not spend Paid CU on a heuristic threshold/`prefix_len`/centering `routerfix`; address the probe gap in Phase 5 via soft/residual gating with the `fw` expert (`s1`) rather than hard argmax threshold tweaks.

## 3. `SYNTH` `s0→s1` Shift Diagnosis (Task 3)
- **Root cause:** **Training-seed coupling via shared `StageStream` (`synth_train` window sampling), NOT eval fact resampling.**
- **Evidence:**
  1. All 5 arms share bit-identical `synth_fact_eval.txt` (`sha256: 42bf8b2a...`, `64` cards, `256` queries, `2,073` B) and `synth_train.txt` (`sha256: 61549de1...`).
  2. At `T0` (before training), all 5 arms are **bit-identical**: `6.8049 ± 0.0641` bpb.
  3. Across `s0→s1`, `CL_frozen` (`5.8429 → 5.6486`, `Δ=-0.1942`, `69.5%` queries lower, `r=0.8894`) and `joint_4x` (`5.8393 → 5.6511`, `Δ=-0.1882`, `73.0%` queries lower, `r=0.9084`) shift together, while within-seed `CL_frozen - joint_4x` is near zero (`+0.0036` at `s0`, `-0.0025` at `s1`).
  4. `OrderFreeJointStream` builds the exact same 3 `StageStream(seed=...)` plans as sequential `CL_frozen`, so each seed draws a different multiset of `synth_train` windows (`T1` synth slots: `477` in `CL_frozen_s0` vs `514` in `CL_frozen_s1`; `after_T1` is already `5.8265` vs `5.6012`).

## 4. `T1` Trajectory, `E49` Isotropy & LoRA Cosine (Task 4)

### `T1` Trajectory (`bpb`, `ACQUIRE_T1`, `RETAIN_T1`)
| Arm | Steps seeing `T1` | Stage train loss (`T1/T2/T3`) | `T0` | `after_T1` | `after_T2` | `after_T3` | `RETAIN_T1` |
|---|---:|---|---:|---:|---:|---:|---:|
| `CL_frozen_s0` | 600 (frozen after `T1`) | 0.9679 / 0.9309 / 0.9443 | 1.9794 | 1.3143 | 1.3143 | 1.3143 | `0.0000` |
| `CL_frozen_s1` | 600 (frozen after `T1`) | 0.9570 / 0.9311 / 0.9478 | 1.9794 | 1.3142 | 1.3142 | 1.3142 | `0.0000` |
| `joint_4x_s0` | 1800 (interleaved) | 0.9682 / 0.8939 / 0.8670 | 1.9794 | 1.3347 | 1.2817 | 1.2404 | `-0.0943` |
| `joint_4x_s1` | 1800 (interleaved) | 0.9678 / 0.8934 / 0.8651 | 1.9794 | 1.3402 | 1.2776 | 1.2458 | `-0.0944` |
| `joint_1x_s0` | 1800 (interleaved) | 1.0155 / 0.9335 / 0.9099 | 1.9794 | 1.4040 | 1.3470 | 1.3053 | `-0.0987` |

`CL_frozen` actually finishes `after_T1` **better** than `joint_4x` (`1.3143` vs `1.3347`), confirming the `+0.0712` final `T1` gap is solely due to `CL_frozen` freezing slot `0` after 600 steps while `joint_4x` trains on `T1` for 1800 steps.

### `E49` Byte-Embedding Isotropy (`param/frontend.embedding.weight`, `256 × 640`)
- **Raw:** `cos_mean=0.2922`, `cos_median=0.2837`, `cos_p95=0.8978`, `cos_p99=0.99996`, **`pairs>0.9 = 1,614 / 32,640` (`4.94%`)**, `pairs>0.95 = 1,597`, `effective_rank_singular = 125.02`, **`effective_rank_energy = 6.40`**, `sv_top1_energy_frac = 0.6994`.
- **Mean-centered:** `cos_mean=0.0193`, `cos_median=0.1542`, `cos_p95=0.7469`, **`pairs>0.9 = 1,597 / 32,640` (`4.89%`)**, `effective_rank_singular = 137.88`, `effective_rank_energy = 11.55`.
- **Verdict:** **CONFIRMED anisotropy/collapse on unused byte tokens** (`1,597 ≈ C(57, 2) = 1,596` pairs collapsed at `cos > 0.9999`).

### LoRA `ΔW = B@A` & Centroid Cosine Similarity
- **Proto centroids (`s0` vs `s1`):** diagonal cosine `0.9986–0.9990`; `proto_mean` cosine `1.0000`.
- **Within-seed LoRA slots (`s0..s3`):** near-orthogonal off-diagonal cosines (`0.011–0.038` in `s0`, `0.011–0.037` in `s1`).
- **Cross-seed LoRA slots (`s0` vs `s1`):** strong diagonal alignment (`0.5151`, `0.3953`, `0.4082`, `0.3802`), near-zero off-diagonal (`0.011–0.040`).
- `joint_4x_s0` vs `joint_4x_s1`: `0.3362`; `joint_1x_s0` vs `joint_4x_s0`: `0.5435`; `CL_frozen_s0` slots vs `joint_4x_s0`: `[0.2242, 0.1681, 0.0692, 0.0748]`.
