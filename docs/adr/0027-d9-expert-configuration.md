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
