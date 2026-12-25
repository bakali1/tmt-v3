"""Phase 4b arm definitions, parameter arithmetic and optimizer construction.

Arms (matched budget: 1,800 steps x 8,192 tokens = 14,745,600 tokens)
---------------------------------------------------------------------
B0  oracle_k4         K=4 (1 shared + 3 domain), r=16 each, task-label oracle
                      routing + label-routed replay (upper bound).
B1  single_r64        one r=64 LoRA (exactly 4 x A3's 2,088,960 = 8,355,840
                      adapter params), same replay.
B2  learned_top1_k4   K=4 r=16, learned top-1 router + warmup + Switch aux
                      balance loss; ``--replay-routing label|free`` (free is the
                      documented default).
B3  spawn_sleep_moe   starts with the shared r=16 expert, spawns by surprise
                      across T1->T2->T3 and runs one sleep-consolidation cycle
                      per task boundary (episodic store, trust tiers, strict
                      promotion/rollback gate).

All arms keep the Phase 4a substrate and stream (25% ``fw_replay`` + 10%
``synth_train``), start from a FRESH AdamW (``reset_optimizer=True``) and never
resume the Phase 3 optimizer.
"""

from __future__ import annotations

from typing import Any, Mapping

from tmt3.cl import lora as lora_mod
from tmt3.cl import train as cl_train
from tmt3.moe import experts as experts_mod
from tmt3.train import pretrain

#: The four pinned Phase 4b arms.  ``ARMS`` stays exactly this tuple because
#: the pre-registration payload hashes it: adding to it would change the
#: recorded B0-B3 prereg hashes.
ARMS = ("B0", "B1", "B2", "B3")
#: Follow-up arms fixed by the Phase 4b seed-0 audit (never overwrite B*).
EXTRA_ARMS = (
    "B0_R64", "B2_PROTO", "B3_FIXED",
    "B2_PROTO_V2", "B3_V2", "B0_ASYM",
)
ALL_ARMS = ARMS + EXTRA_ARMS

#: Human/artifact names for the extra arms (``results/phase4b/<name>.json``).
ARM_DISPLAY = {
    "B0_R64": "B0_r64",
    "B2_PROTO": "B2_proto",
    "B3_FIXED": "B3_fixed",
    "B2_PROTO_V2": "B2_proto_v2",
    "B3_V2": "B3_v2",
    "B0_ASYM": "B0_asym",
}


def display_name(arm: str) -> str:
    """Canonical mixed-case arm name (``B2_PROTO`` -> ``B2_proto``)."""
    arm = str(arm).upper()
    return ARM_DISPLAY.get(arm, arm)

#: Matched compute budget every arm runs (b8 on T4 or b4 x accum 2 on rima).
MATCHED_STEPS = 1_800
EFFECTIVE_BATCH_TOKENS = 8_192
MATCHED_TOKENS = MATCHED_STEPS * EFFECTIVE_BATCH_TOKENS  # 14,745,600
STEPS_PER_TASK = MATCHED_STEPS // 3                      # 600

#: Phase 4a A3 adapter size at the locked substrate (the B1 multiplier base).
A3_ADAPTER_PARAMS = 2_088_960
B1_R64_PARAMS = 4 * A3_ADAPTER_PARAMS  # 8,355,840

ARM_HYPERPARAMS: dict[str, dict[str, Any]] = {
    "B0": {
        "kind": "oracle_k4",
        "n_experts": 4,
        "max_experts": 4,
        "rank": 16,
        "alpha": 32.0,
        "lora_scale": 2.0,
        "routing": "oracle",
        "top_k": 1,
        "router_warmup": 0,
        "aux_alpha": 0.0,
        "capacity_factor": None,
        "replay_routing": "label",
        "replay_ratio": 0.25,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "betas": (0.9, 0.95),
        "reset_optimizer": True,
    },
    "B1": {
        "kind": "single_r64",
        "n_experts": 1,
        "max_experts": 1,
        "rank": 64,
        "alpha": 128.0,
        "lora_scale": 2.0,
        "routing": "learned",
        "top_k": 1,
        "router_warmup": 0,
        "aux_alpha": 0.0,
        "capacity_factor": None,
        "replay_routing": "label",
        "replay_ratio": 0.25,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "betas": (0.9, 0.95),
        "reset_optimizer": True,
    },
    "B2": {
        "kind": "learned_top1_k4",
        "n_experts": 4,
        "max_experts": 4,
        "rank": 16,
        "alpha": 32.0,
        "lora_scale": 2.0,
        "routing": "learned",
        "top_k": 1,
        "router_warmup": 100,
        "aux_alpha": 0.01,
        "capacity_factor": 1.25,
        "replay_routing": "free",
        "replay_ratio": 0.25,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "betas": (0.9, 0.95),
        "reset_optimizer": True,
    },
    "B3": {
        "kind": "spawn_sleep_moe",
        "n_experts": 1,
        "max_experts": 4,
        "rank": 16,
        "alpha": 32.0,
        "lora_scale": 2.0,
        "routing": "learned",
        "top_k": 1,
        "router_warmup": 50,
        "aux_alpha": 0.01,
        "capacity_factor": 1.25,
        "replay_routing": "free",
        "replay_ratio": 0.25,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "betas": (0.9, 0.95),
        "reset_optimizer": True,
        "spawn": {
            "delta_bpb": 0.25,
            "min_consecutive": 4,
            "max_experts": 4,
            "symmetry_noise": 0.02,
            "ema_beta": 0.9,
            "cooldown_docs": 16,
        },
        "sleep": {
            "min_trust_tier": "T2",
            "promote_delta_bpb": 0.01,
            "regression_tol_bpb": 0.0,
            "max_promotions": 1,
            "max_rollbacks": 1,
            "max_candidates": 4,
            "max_gate_bytes": 360_000,
        },
    },
    # -- post-audit arms (seed-0 B0-B3 findings) ---------------------------
    "B0_R64": {
        "kind": "oracle_k4_r64",
        "n_experts": 4,
        "max_experts": 4,
        "rank": 64,
        "alpha": 128.0,
        "lora_scale": 2.0,
        "routing": "oracle",
        "top_k": 1,
        "router_warmup": 0,
        "aux_alpha": 0.0,
        "capacity_factor": None,
        "replay_routing": "label",
        "replay_ratio": 0.25,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "betas": (0.9, 0.95),
        "reset_optimizer": True,
    },
    "B2_PROTO": {
        "kind": "learned_proto_k4",
        "n_experts": 4,
        "max_experts": 4,
        "rank": 16,
        "alpha": 32.0,
        "lora_scale": 2.0,
        "routing": "proto",
        "top_k": 1,
        "router_warmup": 0,
        "aux_alpha": 0.0,
        "capacity_factor": None,
        "replay_routing": "free",
        "replay_ratio": 0.25,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "betas": (0.9, 0.95),
        "reset_optimizer": True,
        "proto": {
            "layer": 8,
            "sim_threshold": 0.8125,
            "ema_beta": 0.9,
            "centroid_update": "ema",
            "probation_docs": 0,
            "probation_margin": 0.0,
        },
    },
    "B3_FIXED": {
        "kind": "spawn_sleep_moe_fixed",
        "n_experts": 1,
        "max_experts": 4,
        "rank": 16,
        "alpha": 32.0,
        "lora_scale": 2.0,
        "routing": "proto",
        "top_k": 1,
        "router_warmup": 0,
        "aux_alpha": 0.0,
        "capacity_factor": None,
        "replay_routing": "free",
        "replay_ratio": 0.25,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "betas": (0.9, 0.95),
        "reset_optimizer": True,
        "proto": {
            "layer": 8,
            "sim_threshold": 0.8125,
            "ema_beta": 0.9,
            "centroid_update": "ema",
            "probation_docs": 48,
            "probation_margin": 0.78,
        },
        "spawn": {
            "delta_bpb": 0.25,
            "min_consecutive": 4,
            "max_experts": 4,
            "symmetry_noise": 0.02,
            "ema_beta": 0.9,
            "cooldown_docs": 16,
        },
        "sleep": {
            "min_trust_tier": "T2",
            "promote_delta_bpb": 0.01,
            "regression_tol_bpb": 0.0,
            "max_promotions": 1,
            "max_rollbacks": 1,
            "max_candidates": 4,
            "max_gate_bytes": 360_000,
        },
    },
    # -- v2 fix pass: calibrated router policy + mixed-rank oracle ----------
    # Step 1 calibration winner (results/phase4b/router_calibration.json):
    # block_claim_lockstage_K4_consecutive_thr0.85 - cumulative running-mean
    # centroids, 4-consecutive-below-threshold block claim, lock at stage end.
    "B2_PROTO_V2": {
        "kind": "learned_proto_k4_v2",
        "n_experts": 4,
        "max_experts": 4,
        "rank": 16,
        "alpha": 32.0,
        "lora_scale": 2.0,
        "routing": "proto",
        "top_k": 1,
        "router_warmup": 0,
        "aux_alpha": 0.0,
        "capacity_factor": None,
        "replay_routing": "free",
        "replay_ratio": 0.25,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "betas": (0.9, 0.95),
        "reset_optimizer": True,
        "proto": {
            "layer": 8,
            "sim_threshold": 0.85,
            "ema_beta": 0.9,
            "centroid_update": "running_mean",
            "ema_mode": "standard",
            "probation_docs": 0,
            "probation_margin": 0.0,
            "claim_block": 4,
            "claim_block_mode": "consecutive",
            "lock_after_updates": 0,
            "lock_at_stage_end": True,
        },
    },
    "B3_V2": {
        "kind": "spawn_sleep_moe_v2",
        "n_experts": 1,
        "max_experts": 4,
        "rank": 16,
        "alpha": 32.0,
        "lora_scale": 2.0,
        "routing": "proto",
        "top_k": 1,
        "router_warmup": 0,
        "aux_alpha": 0.0,
        "capacity_factor": None,
        "replay_routing": "free",
        "replay_ratio": 0.25,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "betas": (0.9, 0.95),
        "reset_optimizer": True,
        "proto": {
            "layer": 8,
            "sim_threshold": 0.85,
            "ema_beta": 0.9,
            "centroid_update": "running_mean",
            "ema_mode": "standard",
            "probation_docs": 48,
            "probation_margin": 0.78,
            "claim_block": 4,
            "claim_block_mode": "consecutive",
            "lock_after_updates": 0,
            "lock_at_stage_end": True,
        },
        "spawn": {
            "delta_bpb": 0.25,
            "min_consecutive": 4,
            "max_experts": 4,
            "symmetry_noise": 0.02,
            "ema_beta": 0.9,
            "cooldown_docs": 16,
        },
        "sleep": {
            "min_trust_tier": "T2",
            "promote_delta_bpb": 0.01,
            "regression_tol_bpb": 0.0,
            "max_promotions": 1,
            "max_rollbacks": 1,
            "max_candidates": 4,
            "max_gate_bytes": 360_000,
        },
    },
    "B0_ASYM": {
        "kind": "oracle_k4_asym",
        "n_experts": 4,
        "max_experts": 4,
        "rank": 16,
        "alpha": 32.0,
        "expert_ranks": (16, 64, 64, 64),
        "expert_alphas": (32.0, 128.0, 128.0, 128.0),
        "lora_scale": 2.0,
        "routing": "oracle",
        "top_k": 1,
        "router_warmup": 0,
        "aux_alpha": 0.0,
        "capacity_factor": None,
        "replay_routing": "label",
        "replay_ratio": 0.25,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "betas": (0.9, 0.95),
        "reset_optimizer": True,
    },
}


def expert_param_count(
    *,
    d_model: int,
    d_ff: int,
    n_layers: int,
    rank: int,
    n_experts: int = 1,
) -> int:
    """LoRA parameters for ``n_experts`` rank-``rank`` experts on all targets."""
    shapes = lora_mod._shapes(int(d_model), int(d_ff), int(rank))
    per_expert = sum(
        shapes[f"{target}_A"][0] * shapes[f"{target}_A"][1]
        + shapes[f"{target}_B"][0] * shapes[f"{target}_B"][1]
        for target in lora_mod.LORA_TARGETS
    ) * int(n_layers)
    return int(per_expert) * int(n_experts)


def router_param_count(d_model: int, n_experts: int) -> int:
    """Linear router parameters ``d_model * K + K``."""
    return int(d_model) * int(n_experts) + int(n_experts)


def expected_param_counts(
    arm: str, substrate: Mapping[str, Any] = cl_train.BASE_SUBSTRATE
) -> dict[str, int | None]:
    """Pre-registered parameter arithmetic for one arm on a substrate."""
    arm = str(arm).upper()
    hp = ARM_HYPERPARAMS[arm]
    d_model = int(substrate["d_model"])
    d_ff = int(substrate["d_ff"])
    n_layers = int(substrate["n_layers"])
    allocated = int(hp["max_experts"])
    rank = int(hp["rank"])
    if hp.get("expert_ranks") is not None:
        ranks = tuple(int(v) for v in hp["expert_ranks"])
        if len(ranks) != allocated:
            raise ValueError(
                f"arm {arm}: expert_ranks length {len(ranks)} != allocated {allocated}"
            )
        expert_all = sum(
            expert_param_count(
                d_model=d_model, d_ff=d_ff, n_layers=n_layers, rank=value,
                n_experts=1,
            )
            for value in ranks
        )
        active_initial = sum(
            expert_param_count(
                d_model=d_model, d_ff=d_ff, n_layers=n_layers, rank=value,
                n_experts=1,
            )
            for value in ranks[: int(hp["n_experts"])]
        )
    else:
        expert_all = expert_param_count(
            d_model=d_model, d_ff=d_ff, n_layers=n_layers, rank=rank,
            n_experts=allocated,
        )
        active_initial = expert_param_count(
            d_model=d_model, d_ff=d_ff, n_layers=n_layers, rank=rank,
            n_experts=int(hp["n_experts"]),
        )
    # The proto router is an untrainable centroid bank (buffers), not a
    # linear projection, so it contributes zero optimizer parameters.
    router = (
        0
        if str(hp["routing"]) == "proto"
        else router_param_count(d_model, allocated)
    )
    trainable = active_initial + (router if allocated > 1 else 0)
    return {
        "expert_allocated": expert_all,
        "expert_active_initial": active_initial,
        "router": router if allocated > 1 else 0,
        "trainable_initial": trainable,
        "expert_per_unit": expert_param_count(
            d_model=d_model, d_ff=d_ff, n_layers=n_layers, rank=rank, n_experts=1
        ),
    }


#: ADR-0027 budget policy metadata.  This lives OUTSIDE every pre-registration
#: payload (``ARM_HYPERPARAMS`` / ``expected_param_counts``) so the locked
#: prereg hashes never change.
ADR0027_CORE_PARAMS = 49_362_560
ADR0027_DEPLOYABLE_CAP = 0.15
#: Upper-bound diagnostic arms: they intentionally exceed the deployable cap.
DIAGNOSTIC_UPPER_BOUND_ARMS = ("B0_R64", "B0_ASYM")


def arm_budget_policy(
    arm: str, substrate: Mapping[str, Any] = cl_train.BASE_SUBSTRATE
) -> dict[str, Any]:
    """ADR-0027 budget metadata for one arm (never hashed into prereg)."""
    arm = str(arm).upper()
    counts = expected_param_counts(arm, substrate)
    allocated = int(counts["expert_allocated"]) + int(counts["router"])
    initial = int(counts["trainable_initial"])
    pct = 100.0 * allocated / float(ADR0027_CORE_PARAMS)
    initial_pct = 100.0 * initial / float(ADR0027_CORE_PARAMS)
    diagnostic = arm in DIAGNOSTIC_UPPER_BOUND_ARMS
    return {
        "arm": arm,
        "allocated_adapter_params": allocated,
        "initial_adapter_params": initial,
        "core_params": int(ADR0027_CORE_PARAMS),
        "pct_of_core": round(pct, 2),
        "allocated_pct_of_core": round(pct, 2),
        "initial_pct_of_core": round(initial_pct, 2),
        "within_adr0027_15pct": bool(pct <= 100.0 * ADR0027_DEPLOYABLE_CAP),
        "diagnostic_over_budget": bool(diagnostic),
        "cap_exempt": bool(diagnostic),
        "basis": (
            "upper-bound resident adapter + router (all allocated experts); "
            "diagnostic arms are exempt from the deployable ADR-0027 cap"
        ),
    }


ARM_BUDGET_POLICY: dict[str, dict[str, Any]] = {
    arm: arm_budget_policy(arm) for arm in ALL_ARMS
}


def is_diagnostic_over_budget(arm: str) -> bool:
    """True for the upper-bound diagnostic arms (B0_R64 / B0_ASYM)."""
    return bool(
        ARM_BUDGET_POLICY[str(arm).upper()]["diagnostic_over_budget"]
    )


def assert_param_contract() -> dict[str, dict[str, Any]]:
    """Assert the B0/B1/B2/B3 arithmetic, including B1 = 4 x A3 and K x r16.

    Raises AssertionError on any drift.  Returns the table for the artefact,
    enriched with ADR-0027 budget metadata (``pct_of_core`` /
    ``within_adr0027_15pct`` / ``diagnostic_over_budget``) that is deliberately
    kept OUT of the pre-registration payload.
    """
    table = {arm: expected_param_counts(arm) for arm in ARMS}
    r16 = table["B0"]["expert_per_unit"]
    assert r16 == A3_ADAPTER_PARAMS, (r16, A3_ADAPTER_PARAMS)
    assert table["B0"]["expert_allocated"] == 4 * r16
    assert table["B2"]["expert_allocated"] == 4 * r16
    assert table["B1"]["expert_allocated"] == B1_R64_PARAMS == 4 * r16
    assert table["B1"]["trainable_initial"] == B1_R64_PARAMS
    assert table["B0"]["trainable_initial"] == 4 * r16 + 2_564
    assert table["B2"]["trainable_initial"] == 4 * r16 + 2_564
    assert table["B3"]["expert_active_initial"] == r16
    assert table["B3"]["expert_allocated"] == 4 * r16
    # -- post-audit arms --------------------------------------------------
    extra = {arm: expected_param_counts(arm) for arm in EXTRA_ARMS}
    r64 = extra["B0_R64"]["expert_per_unit"]
    assert r64 == B1_R64_PARAMS == 4 * r16
    # B0_r64: 4 x r64 allocated (33,423,360) but one expert active per doc.
    assert extra["B0_R64"]["expert_allocated"] == 4 * r64 == 33_423_360
    assert extra["B0_R64"]["expert_active_initial"] == 4 * r64
    assert extra["B0_R64"]["router"] == 2_564
    # Proto arms: no linear router, so the adapter count is the whole
    # trainable set (8,355,840 for B2_proto, 2,088,960 initial for B3_fixed).
    assert extra["B2_PROTO"]["expert_allocated"] == 4 * r16 == 8_355_840
    assert extra["B2_PROTO"]["router"] == 0
    assert extra["B2_PROTO"]["trainable_initial"] == 8_355_840
    assert extra["B3_FIXED"]["expert_active_initial"] == r16
    assert extra["B3_FIXED"]["expert_allocated"] == 4 * r16
    assert extra["B3_FIXED"]["router"] == 0
    # -- v2 arms -----------------------------------------------------------
    assert extra["B2_PROTO_V2"]["expert_allocated"] == 4 * r16 == 8_355_840
    assert extra["B2_PROTO_V2"]["router"] == 0
    assert extra["B2_PROTO_V2"]["trainable_initial"] == 8_355_840
    assert extra["B3_V2"]["expert_active_initial"] == r16
    assert extra["B3_V2"]["expert_allocated"] == 4 * r16
    assert extra["B3_V2"]["router"] == 0
    # B0_asym: shared r16 (2,088,960) + 3 domain r64 (25,067,520) = 27,156,480
    assert extra["B0_ASYM"]["expert_active_initial"] == 27_156_480
    assert extra["B0_ASYM"]["expert_allocated"] == 27_156_480
    assert extra["B0_ASYM"]["router"] == 2_564
    assert extra["B0_ASYM"]["trainable_initial"] == 27_159_044
    combined: dict[str, dict[str, Any]] = {**table, **extra}
    for arm, row in combined.items():
        policy = ARM_BUDGET_POLICY[arm]
        row["pct_of_core"] = policy["pct_of_core"]
        row["allocated_pct_of_core"] = policy["allocated_pct_of_core"]
        row["initial_pct_of_core"] = policy["initial_pct_of_core"]
        row["within_adr0027_15pct"] = policy["within_adr0027_15pct"]
        row["diagnostic_over_budget"] = policy["diagnostic_over_budget"]
    assert combined["B0_R64"]["diagnostic_over_budget"] is True
    assert combined["B0_ASYM"]["diagnostic_over_budget"] is True
    return combined


def build_arm_stack(
    model,
    arm: str,
    *,
    seed: int = 0,
    top_k: int | None = None,
    slot_count: int | None = None,
    max_experts: int | None = None,
) -> experts_mod.ExpertStack:
    """Attach the arm's Adapter-MoE stack (base frozen, experts + router trainable)."""
    arm = str(arm).upper()
    if arm not in ALL_ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ALL_ARMS}")
    hp = ARM_HYPERPARAMS[arm]
    allocated = int(max_experts or hp["max_experts"])
    if allocated < int(hp["n_experts"]):
        raise ValueError(
            f"max_experts {allocated} < arm's initial experts {hp['n_experts']}"
        )
    proto = dict(hp.get("proto") or {})
    config = experts_mod.ExpertConfig(
        n_experts=int(hp["n_experts"]),
        max_experts=allocated,
        rank=int(hp["rank"]),
        alpha=float(hp["alpha"]),
        top_k=int(top_k if top_k is not None else hp["top_k"]),
        routing=str(hp["routing"]),
        warmup_steps=int(hp["router_warmup"]),
        aux_alpha=float(hp["aux_alpha"]),
        capacity_factor=hp["capacity_factor"],
        slot_count=slot_count,
        seed=int(seed),
        proto_layer=int(proto.get("layer", 8)),
        sim_threshold=float(proto.get("sim_threshold", 0.8125)),
        ema_beta=float(proto.get("ema_beta", 0.9)),
        centroid_update=str(proto.get("centroid_update", "ema")),
        ema_mode=str(proto.get("ema_mode", "new_weight")),
        probation_docs=int(proto.get("probation_docs", 0)),
        probation_margin=float(proto.get("probation_margin", 0.0)),
        claim_block=int(proto.get("claim_block", 1)),
        claim_block_mode=str(proto.get("claim_block_mode", "consecutive")),
        lock_after_updates=int(proto.get("lock_after_updates", 0)),
        lock_at_stage_end=bool(proto.get("lock_at_stage_end", False)),
        expert_ranks=(
            tuple(int(v) for v in hp["expert_ranks"])
            if hp.get("expert_ranks") is not None else None
        ),
        expert_alphas=(
            tuple(float(v) for v in hp["expert_alphas"])
            if hp.get("expert_alphas") is not None else None
        ),
    )
    stack = experts_mod.attach_adapter_moe(model, config)
    if slot_count is not None and int(slot_count) < stack.n_experts:
        stack.enable_slot_mode(int(slot_count))
    return stack


def build_moe_optimizer(
    stack: experts_mod.ExpertStack,
    arm: str,
    *,
    lr: float | None = None,
    weight_decay: float | None = None,
    betas: tuple[float, float] | None = None,
    clip: float | None = None,
):
    """Fresh AdamW over experts + router (``reset_optimizer=True``)."""
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("needs torch; set TMT_TORCH_SITE")
    arm = str(arm).upper()
    hp = ARM_HYPERPARAMS[arm]
    params = [p for p in stack.expert_parameters() if p.requires_grad]
    if stack.n_experts > 1:
        params += [p for p in stack.router_parameters() if p.requires_grad]
    if not params:
        raise ValueError(f"no trainable parameters for arm {arm}")
    lr_value = float(hp["lr"] if lr is None else lr)
    wd_value = float(hp["weight_decay"] if weight_decay is None else weight_decay)
    betas_value = tuple(hp["betas"] if betas is None else betas)
    clip_value = float(hp["grad_clip"] if clip is None else clip)
    # Single-kernel fused AdamW on CUDA; clean CPU/unsupported fallback.
    fused = all(p.is_cuda for p in params)
    if fused:
        try:
            optimizer = torch.optim.AdamW(
                params,
                lr=lr_value,
                weight_decay=wd_value,
                betas=betas_value,
                fused=True,
            )
        except (RuntimeError, TypeError, ValueError):
            fused = False
            optimizer = torch.optim.AdamW(
                params, lr=lr_value, weight_decay=wd_value, betas=betas_value
            )
    else:
        optimizer = torch.optim.AdamW(
            params, lr=lr_value, weight_decay=wd_value, betas=betas_value
        )
    if optimizer.state:
        raise RuntimeError("fresh optimizer unexpectedly carries state")
    report = {
        "trainable": True,
        "optimizer": f"moe_adamw_{arm.lower()}",
        "fused": bool(fused),
        "reset_optimizer": True,
        "fresh_optimizer": True,
        "phase3_optimizer_loaded": False,
        "state_entries_before_step": 0,
        "moments_zero": True,
        "param_count": len(params),
        "param_elements": int(sum(p.numel() for p in params)),
        "lr": lr_value,
        "weight_decay": wd_value,
        "grad_clip": clip_value,
        "betas": [float(betas_value[0]), float(betas_value[1])],
    }
    return optimizer, report


__all__ = [
    "A3_ADAPTER_PARAMS",
    "ADR0027_CORE_PARAMS",
    "ADR0027_DEPLOYABLE_CAP",
    "ALL_ARMS",
    "ARMS",
    "ARM_BUDGET_POLICY",
    "ARM_DISPLAY",
    "ARM_HYPERPARAMS",
    "DIAGNOSTIC_UPPER_BOUND_ARMS",
    "EXTRA_ARMS",
    "display_name",
    "B1_R64_PARAMS",
    "EFFECTIVE_BATCH_TOKENS",
    "MATCHED_STEPS",
    "MATCHED_TOKENS",
    "STEPS_PER_TASK",
    "arm_budget_policy",
    "assert_param_contract",
    "build_arm_stack",
    "build_moe_optimizer",
    "expected_param_counts",
    "expert_param_count",
    "is_diagnostic_over_budget",
    "router_param_count",
]
