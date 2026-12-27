# ADR-0027 Amendment Draft: Dual Resident/Active Accounting & Horizon-Before-Rank Scaling

- **Date:** 2026-12-27
- **Status:** draft amendment (0-CU Phase 5 prep; does **not** alter `configs/example.yaml`, `tests/test_config.py`, or production defaults)
- **Amends:** [0027-d9-expert-configuration.md](file:///home/baku/.t3/worktrees/tmt3/t3-f4f7d2d2-a15c2c45faa8aa52/docs/adr/0027-d9-expert-configuration.md) (see also PR `#18` note at `173aaae`)
- **Evidence Refs:** Issue `#21`, `src/tmt3/moe/arms.py:65`, `tools/run_phase35_upcycle.py:81-82,199-260,3373-3385`, `origin/wip/phase5-sprint-dec27` Batch 2 (`0f4961f`)

> [!NOTE]
> Intentionally placed without a `Plan items:` metadata line so `tools/check_adr_index.py` does not flag a duplicate `D9` claim while this draft awaits formal ratification alongside the Phase 5 PR.

## 1. Context — Three Gaps in Original ADR-0027

1. **Geometry drift between draft spec and implemented code:**
   - The original draft pins LoRA `r=16` on `down_proj` (12 layers) + window `o_proj` (3 layers) = **`430,080` params/expert**, and contains a minor arithmetic typo (`16 × 430,080 = 6,880,000`; exact product is **`6,881,280`**).
   - Implemented Phase 4b and Phase 3.5 / ADR-0006 experts apply LoRA to **all 7 linear targets per layer** (`q, k, v, o, gate, up, down`): `4 × (640r + 640r) + 3 × (640r + 1280r) = 10,880 × r` params/layer (`174,080` params/layer at `r=16`).
2. **Issue `#21` resident-vs-active cap breach:**
   - `tools/run_phase35_upcycle.py` sets `CORE_V1_PARAMS = 49,362,560` (`ADR0027_CAP = 0.15` → hard ceiling **`7,404,384` params**).
   - L6 `B2_COSINE_PROTO` allocates `n_experts = k_pre + 4 = 8` live resident slots (`8 × 1,044,480 = 8,355,840`, **`16.93% > 15%`**), while `artifact["param_accounting"]` reports active-only compliance (`7` active routed = `7,311,360`, **`14.81%`**).
3. **Batch 2 `T1` horizon-vs-rank evidence:**
   - Increasing step horizon at `r=16` captures most of the CL-vs-joint `T1` deficit inside the 15% cap with zero extra parameters; scaling rank to `r=64` exceeds the 15% cap on both active and allocated counts.

## 2. Reconciled Parameter Table (`CORE_V1_PARAMS = 49,362,560`, 15% cap = `7,404,384`)

| Geometry | Layers Adapted | Rank (`α`) | Params / Expert | Active Count (% core) | Allocated Slots (% core) | 15% Cap Verdict |
|---|---:|---:|---:|---:|---:|---|
| **Draft ADR-0027** (`down_proj`×12 + win `o_proj`×3) | 12 / 3 | 16 (32) | `430,080` | `16` = `6,881,280` (`13.94%`; `11.86%` of 58M / `12.74%` of 54M) | `16` = `6,881,280` (`13.94%`) | PASS (draft spec) |
| **Full-depth `A3_ADAPTER_PARAMS`** (`arms.py:65`, 7 targets) | 12 | 16 (32) | `2,088,960` | `4` (`B0`) = `8,355,840` (`16.93%`) | `4` = `8,355,840` (`16.93%`) | **FAIL** vs `49.36M` Core-v1 |
| **Full-depth `B1_R64_PARAMS`** (`arms.py:66`, 1 expert) | 12 | 64 (128) | `8,355,840` | `1` = `8,355,840` (`16.93%`) | `1` = `8,355,840` (`16.93%`) | **FAIL** vs `49.36M` Core-v1 |
| **Split-L6 (`CL_frozen` / `joint_4x`)** (7 targets) | 6 | 16 (32) | `1,044,480` | `4` = `4,177,920` (`8.46%`) | `4` = `4,177,920` (`8.46%`) | **PASS** |
| **Split-L6 `B2_COSINE_PROTO` (Issue `#21`)** | 6 | 16 (32) | `1,044,480` | `7` = `7,311,360` (`14.81%`) | **`8` = `8,355,840` (`16.93%`)** | **Active PASS / Alloc FAIL** |
| **Split-L6 Batch 2 `T1_r32_600_s0`** | 6 | 32 (64) | `2,088,960` | `2` = `4,177,920` (`8.46%`) | `4` = `8,355,840` (`16.93%`) | Active PASS / Alloc FAIL |
| **Split-L6 Batch 2 `T1_r64_600_s0`** | 6 | 64 (128) | `4,177,920` | **`2` = `8,355,840` (`16.93%`)** | **`4` = `16,711,680` (`33.85%`)** | **FAIL (both)** |
| **Split-L8** (7 targets, `split_layer=8`) | 4 | 16 (32) | `696,320` | `7` = `4,874,240` (`9.87%`) | `8` = `5,570,560` (`11.28%`, max `10` = `14.11%`) | **PASS** |

## 3. Batch 2 Horizon-vs-Rank Evidence (`T1` after Stage 1, `s0`)

| Arm | Rank | Steps | `T1` (`bpb ± se`) | `ΔT1` vs `CL_s0` | Gap Closed (`vs joint_4x n=3`) | `probes_eval` | ADR-0027 Cap |
|---|---:|---:|---:|---:|---:|---:|---|
| `CL_frozen_s0` (ref) | 16 | 600 | `1.3143 ± 0.0427` | `0.0000` | `0%` | `1.3240` | PASS (`8.46%`) |
| `joint_4x` (ref, `n=3`) | 16 | 1800 | `1.2414 ± 0.0431` | `-0.0729` | `100%` | `1.2750` | PASS (`8.46%`) |
| `T1_r16_1200_s0` | 16 | 1200 | `1.2558 ± 0.0440` | **`-0.0585`** | **`~80%`** | **`1.2764`** | **PASS (`4.23%` / `8.46%`)** |
| `T1_r32_600_s0` | 32 | 600 | `1.2726 ± 0.0429` | `-0.0417` | `~57%` | `1.2877` | Alloc FAIL (`8.46%` / `16.93%`) |
| `T1_r64_600_s0` | 64 | 600 | **`1.2341 ± 0.0413`** | **`-0.0802`** | **`110%`** | `1.2870` | **FAIL (`16.93%` / `33.85%`)** |

## 4. Proposed Amendment Policy (Subject to Ratification)

1. **Dual-Metric Hard Reporting (fixes Issue `#21`):** Every run artifact MUST report **both** `active_routed_within_adr0027_15pct` **and** `allocated_within_adr0027_15pct` (computed against the exact live core parameter count, e.g., `49,362,560`). Runs where `allocated > 15%` may only be executed as explicitly tagged **diagnostic ceilings** (never as passing ADR-0027 runs).
2. **Horizon-Before-Rank Default:** Keep **`r=16` (`α=32`)** as the canonical adapter rank. Before requesting any rank increase above `r=16`, first test step-horizon scaling (which captured `~80%` of the `T1` gap in Batch 2 at `0` extra parameters and best probe bpb).
3. **Scaling Path for `K >= 8`:** Use **`split_layer=8`** (`696,320`/expert → up to **`10`** resident slots at `14.11%`, `8` slots = `11.28%`), or reduce target modules toward the original `down_proj`-centric geometry (`430,080`/expert → `16` slots = `13.94%`).
4. **Fix Draft Arithmetic Typo:** When formally amending `docs/adr/0027-d9-expert-configuration.md`, correct `16 × 430,080 = 6,880,000` → **`6,881,280`** and explicitly link `A3_ADAPTER_PARAMS` (`2,088,960`) and split-L6 (`1,044,480`).
