"""Surprise-gated expert spawning for the Phase 4b B3 arm.

Rule
----
Per packed window/document the surprise is ``loss_bpb - ema_bpb`` (the EMA
updated after the comparison, so a sustained shift - not one noisy window -
triggers).  When ``min_consecutive`` documents in a row exceed ``delta_bpb``
and the stack has a free slot below ``max_experts``, one new expert is spawned:

* parent = the most recently routed active expert (ties: lowest index),
* weights = a clone of the parent plus seeded symmetry-breaking noise
  (scaled by each tensor's own std, so ``B`` leaves zero too),
* lineage metadata: ``parent_expert``, ``spawn_trigger``, ``trust_tier``
  (``T1`` - unverified until the sleep gate promotes it), ``task_history``.

A cooldown after each spawn keeps one surprise burst from filling every slot.
The rule is deterministic for a fixed seed and loss sequence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from tmt3.moe.experts import ExpertStack
from tmt3.train import pretrain

LN2 = math.log(2.0)


def _torch():
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("the spawn rule needs torch; set TMT_TORCH_SITE")
    return torch


@dataclass(frozen=True)
class SpawnConfig:
    """Surprise threshold and lineage policy of the spawn rule."""

    delta_bpb: float = 0.25
    min_consecutive: int = 4
    max_experts: int = 4
    symmetry_noise: float = 0.02
    ema_beta: float = 0.9
    cooldown_docs: int = 16

    def __post_init__(self) -> None:
        if not (float(self.delta_bpb) > 0):
            raise ValueError(f"delta_bpb must be > 0, got {self.delta_bpb!r}")
        if int(self.min_consecutive) < 1:
            raise ValueError("min_consecutive must be >= 1")
        if int(self.max_experts) < 1:
            raise ValueError("max_experts must be >= 1")
        if not (0.0 < float(self.ema_beta) < 1.0):
            raise ValueError("ema_beta must be in (0, 1)")
        if not (float(self.symmetry_noise) > 0):
            raise ValueError("symmetry_noise must be > 0")
        if int(self.cooldown_docs) < 0:
            raise ValueError("cooldown_docs must be >= 0")


@dataclass
class SpawnEvent:
    """One spawned expert and why."""

    expert_id: int
    parent_expert: int
    trigger: str
    stage: str
    step: int
    surprise_bpb: float
    loss_bpb: float
    ema_bpb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "expert_id": int(self.expert_id),
            "parent_expert": int(self.parent_expert),
            "trigger": self.trigger,
            "stage": self.stage,
            "step": int(self.step),
            "surprise_bpb": float(self.surprise_bpb),
            "loss_bpb": float(self.loss_bpb),
            "ema_bpb": float(self.ema_bpb),
        }


class SurpriseSpawner:
    """Deterministic surprise-gated clone/spawn over an :class:`ExpertStack`."""

    def __init__(
        self,
        config: SpawnConfig,
        stack: ExpertStack,
        *,
        seed: int = 0,
    ) -> None:
        self.config = config
        self.stack = stack
        self.seed = int(seed)
        self.ema: float | None = None
        self.streak = 0
        self.cooldown = 0
        self.spawns = 0
        self.refusals = 0
        self.events: list[SpawnEvent] = []
        self.last_surprises: list[float] = []

    def _parent(self) -> int:
        selected = [e for e in self.stack.selected_experts() if e < self.stack.n_experts]
        if not selected:
            return 0
        return min(selected)

    def _perturb(self, state: dict[str, Any], count: int) -> dict[str, Any]:
        torch = _torch()
        seed = self.seed + 7919 * count
        # One generator per device, seeded once and consumed in state order: the
        # noise stream is identical to a single CPU generator (so CPU values are
        # unchanged) but a CUDA tensor gets its noise generated on CUDA instead
        # of adding CPU noise to a CUDA tensor.
        generators: dict[Any, Any] = {}
        out = {}
        for name, tensor in state.items():
            value = tensor.detach().float()
            device = value.device
            generator = generators.get(device)
            if generator is None:
                generator = torch.Generator(device=device).manual_seed(seed)
                generators[device] = generator
            std = float(value.std()) if value.numel() > 1 else 0.0
            scale = max(std, 1e-3) * float(self.config.symmetry_noise)
            noise = torch.randn(value.shape, generator=generator, device=device) * scale
            out[name] = (value + noise).to(dtype=tensor.dtype)
        return out

    def _spawn(
        self,
        *,
        stage: str,
        step: int,
        surprise: float,
        loss_bpb: float,
        key=None,
    ) -> SpawnEvent | None:
        stack = self.stack
        if stack.active_expert_count() >= min(int(self.config.max_experts), stack.n_experts):
            self.refusals += 1
            return None
        free = [
            e for e in range(stack.n_experts)
            if float(stack.active_mask[e].item()) == 0.0
        ]
        if not free:
            self.refusals += 1
            return None
        expert_id = free[0]
        parent = self._parent()
        parent_state = stack.export_expert_state(parent)
        new_state = self._perturb(parent_state, self.spawns)
        if all(
            bool((new_state[name] == parent_state[name]).all())
            for name in parent_state
        ):  # pragma: no cover - noise > 0 makes this impossible
            raise RuntimeError("spawn produced an exact copy of the parent")
        stack.hotswap_expert_(expert_id, new_state)
        stack.activate_expert(expert_id, task=stage)
        trigger = (
            f"surprise>{float(self.config.delta_bpb):g}bpb x"
            f"{int(self.config.min_consecutive)}"
        )
        stack.set_expert_metadata(
            expert_id,
            parent_expert=int(parent),
            spawn_trigger=trigger,
            trust_tier="T1",
            created_stage=stage,
            created_step=int(step),
            status="spawned",
        )
        stack.record_parent_state(expert_id, parent_state)
        if key is not None and getattr(stack.router, "is_proto", False):
            # Seed the new slot's centroid from the triggering document's
            # frozen-base key and open its probation window so the clone
            # actually receives gradients and stores episodic evidence.
            stack.seed_proto_centroid(
                expert_id, key, stage=stage, step=int(step), source="spawn"
            )
        self.spawns += 1
        self.cooldown = int(self.config.cooldown_docs)
        event = SpawnEvent(
            expert_id=expert_id,
            parent_expert=parent,
            trigger=trigger,
            stage=stage,
            step=int(step),
            surprise_bpb=float(surprise),
            loss_bpb=float(loss_bpb),
            ema_bpb=float(self.ema if self.ema is not None else loss_bpb),
        )
        self.events.append(event)
        return event

    def observe(
        self, losses: Sequence[float], *, stage: str, step: int, keys=None
    ) -> list[SpawnEvent]:
        """Feed per-document losses (nats/token) and return any spawn events.

        ``keys`` (optional ``(N, d)`` frozen-base pooled keys aligned with
        ``losses``) seeds the centroid of a freshly spawned proto slot.
        """
        events: list[SpawnEvent] = []
        beta = float(self.config.ema_beta)
        self.last_surprises = []
        for doc_index, loss in enumerate(losses):
            loss_bpb = float(loss) / LN2
            if self.ema is None:
                self.ema = loss_bpb
                self.last_surprises.append(0.0)
                continue
            surprise = loss_bpb - self.ema
            self.last_surprises.append(float(surprise))
            self.ema = beta * self.ema + (1.0 - beta) * loss_bpb
            if self.cooldown > 0:
                self.cooldown -= 1
                continue
            if surprise > float(self.config.delta_bpb):
                self.streak += 1
            else:
                self.streak = 0
            if self.streak >= int(self.config.min_consecutive):
                key = None
                if keys is not None and doc_index < int(keys.shape[0]):
                    key = keys[doc_index]
                event = self._spawn(
                    stage=stage,
                    step=step,
                    surprise=surprise,
                    loss_bpb=loss_bpb,
                    key=key,
                )
                if event is not None:
                    events.append(event)
                self.streak = 0
        return events

    def report(self) -> dict[str, Any]:
        return {
            "delta_bpb": float(self.config.delta_bpb),
            "min_consecutive": int(self.config.min_consecutive),
            "max_experts": int(self.config.max_experts),
            "symmetry_noise": float(self.config.symmetry_noise),
            "spawns": int(self.spawns),
            "refusals": int(self.refusals),
            "events": [event.to_dict() for event in self.events],
        }


__all__ = ["SpawnConfig", "SpawnEvent", "SurpriseSpawner"]
