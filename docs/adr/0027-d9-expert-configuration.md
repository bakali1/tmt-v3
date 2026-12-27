# ADR-0027: D9 - Expert config: rank-16 LoRA on down_proj + window o_proj, ≤16 live

- **Date:** 2026-12-17
- **Status:** proposed - default pinned, locks at the gate
- **Plan items:** D9
- **Gate that locks it:** config checksum (`tests/test_config.py`) + Phase 2/4 decisions

## Context

Experts are the "memory terms" of the stable core, so their shape is a hard cap, not a tuning knob: too large and the 15% live-adapter gate forces few experts; too small and an expert cannot carry a domain. Residency on the MX150 also bounds the total.

## Decision

Canonical configuration (one choice, hard cap):

- LoRA **rank 16** on **`down_proj` (12 layers) + window `o_proj` (3 layers)**:
  (1280+640)×16×12 + (640+640)×16×3 = 368,640 + 61,440 = **430,080 params/expert**
  (~0.43M ≈ 1.7 MB FP32).
- **Maximum 16 live experts**: 16 × 430,080 = **6,880,000 = 6.88M**, which is
  11.9% of the 58M core and 12.7% of the 54M core - both clear the §6.4 hard gate
  `live_adapter_params ≤ 0.15 × core_params`. All 16 resident is ~27.5 MB FP32,
  so residency is not a constraint on the MX150.
- Routed **top-1 per turn/episode, locked**; per-chunk switching is a Phase-5
  ablation, measuring adapter/state mismatch and topic-shift lag.

## Alternatives considered (rejected)

- **Rank-16 on the full MLP plus all `o_proj` (1.35M/expert), capped at 6 live.**
  Recorded ablation only, priced, and admissible only under the same 15% gate -
  it buys bigger experts at the cost of routing diversity.
- **Per-chunk/per-token routing.** Rejected as default: all experts are resident,
  so the cost to measure is adapter/state mismatch, not swap time.
- **More than 16 live experts.** Rejected: breaks the 15% gate at the canonical
  expert size.

## Consequences

The expert count is budget-derived, not chosen. Any change to rank, target set or core size re-runs the checksum and the gate. Expert birth/merge/prune (Phase 5+) operates under the same cap.

## Evidence

`tests/test_config.py::test_expert_parameter_checksum_and_cap` (exact arithmetic);
no trained expert exists yet.

## Amendment Note (2026-12-27, ADR-0006 Gap-to-Joint)

The original draft geometry above (`down_proj` × 12 + window `o_proj` × 3, `r=16`) yields **430,080 params/expert**. Subsequent implemented geometries use all 7 linear targets (`q, k, v, o, gate, up, down`) at `r=16`, `174,080 params/layer`:

- **Full-depth (12 layers, `src/tmt3/moe/arms.py:65` `A3_ADAPTER_PARAMS`):** `12 × 174,080` = **2,088,960 params/expert** (used in Phase 4b `B0`/`B2`/`B3`; `B1_R64_PARAMS = 8,355,840`).
- **Split-L6 (upper 6 layers, `split_layer=6`, Phase 3.5 & ADR-0006):** `6 × 174,080` = **1,044,480 params/expert** (`CL_frozen`: `4 × 1,044,480 = 4,177,920`, `8.46%` of `49,362,560` core; `joint_4x`: `4,177,920`, `8.46%`; `joint_1x`: `1,044,480`, `2.12%` — all within the 15% cap).
