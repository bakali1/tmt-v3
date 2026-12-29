# Wave-1 Execution Runbook (`2026-12-29`)

**Owner:** S4 (`paper-scout-and-ideation`) — Autonomous Zero-CU Swarm  
**Baseline for CLI verification:** `origin/main` = `3ff68a86ffc682acd41fef19f2c1dc71016c7e23`  
**Companion verifier:** `python3 tools/toy_sims/verify_prereg_wave1.py` (must print **`ALL PASS`**, exit `0`, before spending any CU)

Every command below uses only flags present in `origin/main` at `3ff68a86` (`0` invalid flags, AST-verified). Any experimental toggle is marked **[REQUIRES PR]** and must land with unit tests + a zero-CU dry-run before the paid run.

---

## Step 0 — Real-Checkpoint `I-18` Gate (**`0.00 CU`**)

**Purpose:** The `S4-11` `proto_assign()` sweep was run on a *random-init* frozen backbone (`L=256` acc `0.490`, `L=512` acc `0.628`, both below the `0.70` gate). Before any `8.00 CU` `I-18` spend, re-test real host-side **`proto_assign()`** (must be called explicitly before routing; `src/tmt3/moe/router.py:828` ignores labels and falls back to expert `0` when `proto_filled` is empty) on a **trained Phase 3.5 checkpoint** at **`L=256` and `L=512`**.

**Preflight commands (existing CLI; zero paid training):**
```bash
python3 tools/calibrate_phase4b_router.py --device cuda --seed 0 --windows-per-domain 64 --steps-per-stage 600 --batch-size 8
python3 tools/run_phase4b_moe.py --arm B2 --seed 0 --device cuda --top-k 1 --slot-count 8 --max-eval-bytes 131072 --dry-run --print-prereg-hash
```
- Run the checkpoint probe with the trained Phase 3.5 checkpoint passed explicitly (`--base-checkpoint <phase35-ckpt>` is valid on `run_phase4b_moe.py`); reserve the `--eval-only --print-prereg-hash` variant below for the gated Step 2 run.
- Any new prefix pooling / probe wiring in `src/` is **[REQUIRES PR]**; do not edit `src/` on the research branch.

**Pass / Kill Triggers:**
- **PASS (proceed to Step 2 only if this clears):** Trained-checkpoint `proto_assign()` fills `4/4` slots and reaches OOD accuracy **`≥ 0.70`** at `L=256` or `L=512` with collision **`≤ 0.25`**, load ratio **`≤ 1.60`**, and dead experts **`= 0`**.
- **KILL:** Both `L=256` and `L=512` remain **`< 0.70`**, or `L=512` collision **`> 0.25`** / load ratio **`> 1.60`**, or slots fail to fill (fallback to expert `0`). On KILL, skip Step 2 and keep its `8.00 CU` unspent (headroom rises to `195.61 CU`).

---

## Step 1 — `I-21 + I-16` (`6.00 CU`) + `I-21` Standalone Control (`4.00 CU`) = **`10.00 CU`**

**Preflight (zero-CU dry-run / hash):**
```bash
# I-21 + I-16 (6.00 CU; 3 seeds 0,1,2; null control = unconstrained A3)
python3 tools/run_phase4_cl.py --arm A3 --lora --lora-rank 16 --lora-alpha 32.0 --seed 0 --device cuda --dry-run --print-prereg-hash

# I-21 standalone anchor-only control (4.00 CU; 3 seeds 0,1,2)
python3 tools/run_phase4_cl.py --arm A3 --lora --lora-rank 16 --lora-alpha 32.0 --seed 0 --device cuda --steps-per-task 600 --dry-run --print-prereg-hash
```
- **[REQUIRES PR]:** Add explicit anchor-lambda and capped rare-byte calibration loss hooks (`max_weight <= 4.0`) in `src/tmt3/cl/train.py` plus `S3-03`'s **`E49` code-byte probe** (since `probes_128k` has `0%` `{`, `\t`, `\r` hits). Land the PR, run its unit tests + the dry-run above, and confirm the `--print-prereg-hash` output is recorded before spending `0.01 CU`.
- **Null control:** matched `A3` LoRA run (`--seed 0,1,2`) with unconstrained CE loss (shared by #1 and #5).

**Pass / Fail Gate (3 seeds):**
- Rare-byte (`E49`) CE Δ **`≤ +0.15`** at both baseline (`0.26%`) and spike (`10%`) eval probes.
- Common-byte CE penalty **`≤ +0.005`** vs unconstrained baseline.
- Cone cosine **`cos_min ≥ 0.9998`** and norm drift reported.
- `I-21` standalone is a diagnostic ablation: must confirm `I-21 + I-16` Pareto-dominates `I-21` alone on `(rare_ce_delta, common_ce_penalty, final_cone_cos_min)`.

**Kill Switch (abort remaining seeds immediately):**
- Abort if seed `0` common-byte CE regresses **`> +0.010`** or rare-byte CE regresses **`> +0.25`**.
- Stop `I-21` standalone after seed `0` if it causes **`> +0.020`** common-byte bpb regression.

---

## Step 2 — Conditional `I-18` (**`8.00 CU`**, **ONLY if Step 0 PASS**)

**Preflight / execution commands (existing CLI; zero-leakage router calibration):**
```bash
python3 tools/calibrate_phase4b_router.py --device cuda --seed 0 --windows-per-domain 64 --steps-per-stage 600 --batch-size 8
python3 tools/run_phase4b_moe.py --arm B2 --seed 0 --device cuda --top-k 1 --slot-count 8 --max-eval-bytes 131072 --eval-only --print-prereg-hash
```
- **[REQUIRES PR]:** Add prefix-length / `trimmed_mean` / `margin_gated` pooling selector to `src/tmt3/moe/router.py` for controlled ablation at `L ∈ {32, 64, 128, 256, 512, 1024}`. Verify the trained-checkpoint Step 0 result first; do not run paid `I-18` on `L=64` if Step 0 KILLed.
- **Null control:** single-window mean pooling (`L=128` baseline) at matched calibration data and `--max-eval-bytes`.

**Pass / Fail Gate (3 seeds):**
- At `L=64` (`margin_gated`) and `L=1024` (`trimmed_mean`): OOD routing accuracy **`≥ 0.85`**, collision rate **`≤ 0.15`**, load ratio **`≤ 1.25`**, dead experts **`= 0`**.
- Report OOD prefix lengths outside training `L` explicitly (no cherry-picking).

**Kill Switch:**
- Abort if `L=64` collision rate **`> 0.25`** or load ratio **`> 1.60`** on seed `0`.

---

## Replay-Slot Safety Note — Why `I-07` Stays Excluded (`0.00 CU`)

- **PR #57 / PR #63** expose/consume **`--replay-slot 1`** (mapping to `reserve_replay_slot=1` in `RouterConfig` / the K8 package contract). Slot `1` is explicitly reserved for replay (`task_mask[rslot] = False`), so replay documents are never claimed by other tasks and never capacity-dropped.
- On `reserve_replay_slot=1`, `S4-11` Part B measured **identical** behavior for `fixed_08125` and the upward `0.75 → 0.8125 → 0.88` annealing schedule: `filled_slots = 8.0`, `non_replay_collisions = 0.000`, `replay_recall = 1.000`, `load_ratio = 1.422`. The replay-slot collision hypothesis is already resolved by `reserve_replay_slot=1`; upward annealing adds no measurable benefit.
- `I-07-locked` (downward cosine + locked non-oracle routing) was falsified at `0 CU` in `S4-06`/`S4-07` (`0.4182` vs `0.5123` accuracy; `-0.0941` even with frozen encoder). **Both original `I-07` and `I-07-locked` remain excluded from paid Wave 1 at `0.00 CU`.**

---

## Budget Table

| Step | Item | Status | CU |
|:--:|:--|:--|--:|
| 0 | Real-checkpoint `I-18` gate (`proto_assign()` at `L=256/512`) | Preflight only | **0.00** |
| 1a | `I-21 + I-16` (`E49` anchor + capped inverse-freq calibration) | [REQUIRES PR] | **6.00** |
| 1b | `I-21` standalone control (anchor-only geometry) | [REQUIRES PR] | **4.00** |
| 2 | `I-18` (`L >= 64` / `L=256..512`) | Conditional on Step 0 PASS | **8.00** |
| | **Wave-1 Total** | | **18.00 CU** |
| | **Available Budget** | | **205.61 CU** |
| | **Headroom** | **`205.61 − 18.00`** | **187.61 CU** |
| | **Spent to Date** | | **0.00 CU** |

**Order of execution:** Step 0 (`0.00 CU`) → Step 1 (`10.00 CU`) → Step 2 (`8.00 CU`, gated) = **`18.00 CU ≤ 205.61 CU`**.  
**Artifact rule:** no `*.jsonl`, `*.npz`, or `*.pt` files committed under `docs/research/` or `tools/toy_sims/`; JSON metrics only.

---

## Verified Wave-1 Grounding References (`S4-13`, `168` HTTP-200 Papers)

- **`I-21 + I-16`:** *Understanding and Exploiting Anisotropy in Post-Training* (2026, https://arxiv.org/abs/2609.32792) · *Representation Collapse in Sequential Post-Training of Large Language Models* (2026, https://arxiv.org/abs/2605.30524) · *Variance-Restored Associative Right-Whitening for Continual Low-Rank Adaptation of Large Language Models* (2026, https://arxiv.org/abs/2612.12461)
- **`I-18`:** *Latent Prototype Routing: Achieving Near-Perfect Load Balancing in Mixture-of-Experts* (2025, https://arxiv.org/abs/2506.21328) · *PMR: MoE Routing with Shared Prototypes and Congestion Pricing* (2026, https://arxiv.org/abs/2611.19413)
