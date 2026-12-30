"""Sleep consolidation over an append-only episodic slot store (Phase 4b B3).

The wake phase appends one :class:`EpisodeRecord` per processed document; the
sleep phase runs ONCE per task boundary and decides the fate of the experts
spawned during that task:

* **trust-tier filter** - evidence whose best tier is below
  ``min_trust_tier`` (default ``T2``) cannot promote anything: the expert is
  quarantined and its evidence slots are excluded from retrieval.
* **strict promotion gate** - ``gate_fn`` must return evidence.  A clean win
  (task bpb improvement at least ``promote_delta_bpb``) with no prior-task
  regression (every prior delta <= ``regression_tol_bpb``) promotes.
* **rollback** - any prior-task regression rolls the expert back to its
  recorded parent snapshot and deactivates it.
* **deferred** - a cap (promotion/rollback), the gate byte budget, or a stage
  mismatch leaves the expert's weights and activation untouched and records
  ``status="deferred"``; deferred candidates stay eligible for re-evaluation at
  a later boundary (never a silent promote or quarantine).
* **quarantine** - no evidence or an inconclusive delta keeps the expert out
  of the active set and never silently promotes it.

The store is append-only: records are never rewritten, and the only status
change is ``quarantine`` (which can only remove retrievability).  Caps
(``max_promotions``, ``max_rollbacks``, ``max_candidates``, ``max_gate_bytes``)
bound one cycle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

from tmt3.formats.lifelog import TRUST_TIERS
from tmt3.moe.experts import ExpertStack

TRUST_RANK = {tier: rank for rank, tier in enumerate(TRUST_TIERS)}


def _trust_tier_counts(records: Sequence["EpisodeRecord"]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        counts[record.trust_tier] = counts.get(record.trust_tier, 0) + 1
    return counts


@dataclass(frozen=True)
class EpisodeRecord:
    """One wake-phase document event stored in the episodic slot store."""

    slot_id: int
    stage: str
    step: int
    expert_id: int
    source: str
    loss_bpb: float
    surprise_bpb: float
    trust_tier: str
    payload_sha256: str
    status: str = "active"

    def validate(self) -> None:
        if isinstance(self.slot_id, bool) or not isinstance(self.slot_id, int) or self.slot_id < 0:
            raise ValueError(f"slot_id must be an int >= 0, got {self.slot_id!r}")
        if not self.stage:
            raise ValueError("stage must be non-empty")
        if self.trust_tier not in TRUST_TIERS:
            raise ValueError(f"trust_tier {self.trust_tier!r} not in {TRUST_TIERS}")
        if self.status not in ("active", "quarantined"):
            raise ValueError(f"unsupported record status {self.status!r}")
        if not isinstance(self.payload_sha256, str) or len(self.payload_sha256) != 64 or not all(
            ch in "0123456789abcdefABCDEF" for ch in self.payload_sha256
        ):
            raise ValueError("payload_sha256 must be a 64-hex digest")
        for metric_name in ("loss_bpb", "surprise_bpb"):
            metric_val = getattr(self, metric_name)
            if (
                isinstance(metric_val, bool)
                or not isinstance(metric_val, (int, float))
                or not math.isfinite(float(metric_val))
            ):
                raise ValueError(
                    f"{metric_name} must be a finite real number, got {metric_val!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "slot_id": int(self.slot_id),
            "stage": self.stage,
            "step": int(self.step),
            "expert_id": int(self.expert_id),
            "source": self.source,
            "loss_bpb": float(self.loss_bpb),
            "surprise_bpb": float(self.surprise_bpb),
            "trust_tier": self.trust_tier,
            "payload_sha256": self.payload_sha256,
            "status": self.status,
        }


class EpisodicSlotStore:
    """Append-only episode log; quarantine is the only status transition."""

    def __init__(self, max_slots: int = 200_000) -> None:
        if isinstance(max_slots, bool) or not isinstance(max_slots, int) or max_slots < 0:
            raise ValueError(f"max_slots must be an int >= 0, got {max_slots!r}")
        self.max_slots = int(max_slots)
        self._records: list[EpisodeRecord] = []
        self._by_id: dict[int, int] = {}
        self._hwm = -1

    def append(self, record: EpisodeRecord) -> int:
        if not isinstance(record, EpisodeRecord):
            raise TypeError(f"append expects EpisodeRecord, got {type(record).__name__}")
        record.validate()
        if record.slot_id in self._by_id:
            raise ValueError(
                f"slot_id {record.slot_id} was already appended; the store is append-only"
            )
        if record.slot_id <= self._hwm:
            raise ValueError(
                f"slot_id {record.slot_id} is behind the high-water mark {self._hwm}"
            )
        if len(self._records) >= self.max_slots:
            raise ValueError(f"episodic store is full (max_slots={self.max_slots})")
        self._records.append(record)
        self._by_id[record.slot_id] = len(self._records) - 1
        self._hwm = record.slot_id
        return record.slot_id

    def add(
        self,
        *,
        stage: str,
        step: int,
        expert_id: int,
        source: str,
        loss_bpb: float,
        surprise_bpb: float,
        trust_tier: str,
        payload_sha256: str,
    ) -> int:
        """Append one event with the next slot id."""
        record = EpisodeRecord(
            slot_id=self._hwm + 1,
            stage=stage,
            step=int(step),
            expert_id=int(expert_id),
            source=source,
            loss_bpb=float(loss_bpb),
            surprise_bpb=float(surprise_bpb),
            trust_tier=trust_tier,
            payload_sha256=payload_sha256,
        )
        return self.append(record)

    def records(
        self,
        *,
        stage: str | None = None,
        expert_id: int | None = None,
        status: str | None = None,
    ) -> list[EpisodeRecord]:
        out = []
        for record in self._records:
            if stage is not None and record.stage != stage:
                continue
            if expert_id is not None and record.expert_id != int(expert_id):
                continue
            if status is not None and record.status != status:
                continue
            out.append(record)
        return out

    def quarantine(self, slot_ids: Iterable[int]) -> int:
        ids = [int(v) for v in slot_ids]
        for slot_id in ids:
            if slot_id not in self._by_id:
                raise ValueError(f"cannot quarantine unknown slot_id {slot_id!r}")
        newly = 0
        for slot_id in ids:
            pos = self._by_id[slot_id]
            record = self._records[pos]
            if record.status == "quarantined":
                continue
            self._records[pos] = EpisodeRecord(**{**record.__dict__, "status": "quarantined"})
            newly += 1
        return newly

    def best_trust_tier(self, records: Sequence[EpisodeRecord]) -> str | None:
        if not records:
            return None
        return max((r.trust_tier for r in records), key=lambda tier: TRUST_RANK[tier])

    @property
    def high_water_mark(self) -> int:
        return self._hwm

    def __len__(self) -> int:
        return len(self._records)


@dataclass(frozen=True)
class SleepConfig:
    """Caps and thresholds of one sleep-consolidation cycle."""

    min_trust_tier: str = "T2"
    promote_delta_bpb: float = 0.01
    regression_tol_bpb: float = 0.0
    max_promotions: int = 1
    max_rollbacks: int = 1
    max_candidates: int = 4
    max_gate_bytes: int = 360_000

    def __post_init__(self) -> None:
        if self.min_trust_tier not in TRUST_TIERS:
            raise ValueError(
                f"min_trust_tier {self.min_trust_tier!r} not in {TRUST_TIERS}"
            )
        if (
            isinstance(self.promote_delta_bpb, bool)
            or not isinstance(self.promote_delta_bpb, (int, float))
            or not math.isfinite(float(self.promote_delta_bpb))
            or not (float(self.promote_delta_bpb) > 0)
        ):
            raise ValueError(
                f"promote_delta_bpb must be a finite number > 0, got {self.promote_delta_bpb!r}"
            )
        if (
            isinstance(self.regression_tol_bpb, bool)
            or not isinstance(self.regression_tol_bpb, (int, float))
            or not math.isfinite(float(self.regression_tol_bpb))
            or not (float(self.regression_tol_bpb) >= 0)
        ):
            raise ValueError(
                f"regression_tol_bpb must be a finite number >= 0, got {self.regression_tol_bpb!r}"
            )
        for name in ("max_promotions", "max_rollbacks", "max_candidates", "max_gate_bytes"):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be >= 0")


#: ``gate_fn(expert_id, stage) -> evidence``.  Evidence keys:
#: ``delta_bpb`` (negative = improvement on the stage's own task),
#: ``prior_delta_bpb`` ({task: delta}), ``gate_bytes`` (optional cost).
GateFn = Callable[[int, str], Mapping[str, Any] | None]


@dataclass
class SleepReport:
    stage: str
    verdicts: list[dict[str, Any]] = field(default_factory=list)
    candidate_statuses: dict[str, dict[str, Any]] = field(default_factory=dict)
    active_count: int = 0

    def counts(self) -> dict[str, int]:
        out = {"promoted": 0, "rolled_back": 0, "quarantined": 0, "deferred": 0}
        for verdict in self.verdicts:
            decision = verdict["decision"]
            if decision in out:
                out[decision] += 1
        return out

    def status_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for entry in self.candidate_statuses.values():
            status = str(entry.get("status"))
            out[status] = out.get(status, 0) + 1
        return out

    def to_dict(self) -> dict[str, Any]:
        counts = self.counts()
        statuses = self.status_counts()
        return {
            "stage": self.stage,
            "counts": counts,
            "active_count": int(self.active_count),
            "promoted_count": int(statuses.get("promoted", 0)),
            "deferred_count": int(statuses.get("deferred", 0)),
            "quarantined_count": int(statuses.get("quarantined", 0)),
            "rolled_back_count": int(statuses.get("rolled_back", 0)),
            "candidate_statuses": {
                str(k): dict(v) for k, v in sorted(
                    self.candidate_statuses.items(), key=lambda item: int(item[0])
                )
            },
            "status_counts": statuses,
            "verdicts": list(self.verdicts),
        }


class SleepConsolidator:
    """One offline consolidation cycle over the episodic store."""

    def __init__(self, stack: ExpertStack, store: EpisodicSlotStore, config: SleepConfig | None = None) -> None:
        self.stack = stack
        self.store = store
        self.config = config or SleepConfig()

    def _candidates(self, stage: str) -> list[int]:
        # Deferred spawned candidates from an earlier stage are re-evaluated
        # at every later boundary: status alone decides candidacy.
        out = []
        for expert in range(self.stack.n_experts):
            meta = self.stack.expert_metadata(expert)
            if meta.get("status") in ("spawned", "deferred"):
                out.append(expert)
        return sorted(out)

    def _quarantine(self, expert: int, reason: str, evidence: Sequence[EpisodeRecord]) -> dict[str, Any]:
        slot_ids = [r.slot_id for r in evidence]
        if slot_ids:
            self.store.quarantine(slot_ids)
        self.stack.deactivate_expert(expert)
        self.stack.set_expert_metadata(expert, status="quarantined", sleep_reason=reason)
        return {
            "expert_id": int(expert),
            "decision": "quarantined",
            "reason": reason,
            "evidence_slots": slot_ids,
            "evidence_trust_tier": self.store.best_trust_tier(evidence),
            "episode_count": len(evidence),
            "trust_tier_counts": _trust_tier_counts(evidence),
            "target_acquire": None,
        }

    def run(self, stage: str, gate_fn: GateFn) -> SleepReport:
        report = SleepReport(stage=stage)
        candidates = self._candidates(stage)[: int(self.config.max_candidates)]
        promotions = 0
        rollbacks = 0
        gate_bytes = 0
        for expert in candidates:
            evidence = self.store.records(expert_id=expert)
            best_tier = self.store.best_trust_tier(evidence)
            if best_tier is None or TRUST_RANK[best_tier] < TRUST_RANK[self.config.min_trust_tier]:
                report.verdicts.append(
                    self._quarantine(expert, f"unverified evidence ({best_tier})", evidence)
                )
                continue
            metrics = gate_fn(expert, stage)
            if metrics is None:
                report.verdicts.append(
                    self._quarantine(expert, "no verifier evidence", evidence)
                )
                continue
            if metrics.get("stage_mismatch"):
                reason = (
                    "stage mismatch: candidate created at "
                    f"{metrics.get('candidate_stage')!r}, gated at {stage!r}"
                )
                self.stack.set_expert_metadata(
                    expert, status="deferred", sleep_reason=reason
                )
                report.verdicts.append(
                    {
                        "expert_id": int(expert),
                        "decision": "deferred",
                        "reason": reason,
                        "candidate_stage": metrics.get("candidate_stage"),
                        "gate_stage": stage,
                        "evidence_slots": [r.slot_id for r in evidence],
                    }
                )
                continue
            cost = int(metrics.get("gate_bytes", 0))
            if gate_bytes + cost > int(self.config.max_gate_bytes):
                reason = f"gate byte cap ({self.config.max_gate_bytes}) exhausted"
                self.stack.set_expert_metadata(
                    expert, status="deferred", sleep_reason=reason
                )
                report.verdicts.append(
                    {
                        "expert_id": int(expert),
                        "decision": "deferred",
                        "reason": reason,
                        "evidence_slots": [r.slot_id for r in evidence],
                    }
                )
                continue
            gate_bytes += cost
            delta = float(metrics["delta_bpb"])
            prior = {str(k): float(v) for k, v in (metrics.get("prior_delta_bpb") or {}).items()}
            regressed = {k: v for k, v in prior.items() if v > float(self.config.regression_tol_bpb)}
            base = {
                "expert_id": int(expert),
                "delta_bpb": delta,
                # Target ACQUIRE: bpb change on the stage's own task.
                "target_acquire": delta,
                "prior_delta_bpb": prior,
                "evidence_slots": [r.slot_id for r in evidence],
                "evidence_trust_tier": best_tier,
                "episode_count": len(evidence),
                "trust_tier_counts": _trust_tier_counts(evidence),
                "gate_bytes": cost,
            }
            if regressed:
                if rollbacks >= int(self.config.max_rollbacks):
                    self.stack.set_expert_metadata(
                        expert, status="deferred", sleep_reason="rollback cap reached"
                    )
                    report.verdicts.append(
                        {**base, "decision": "deferred", "reason": "rollback cap reached"}
                    )
                    continue
                parent_state = self.stack.parent_state(expert)
                if parent_state is not None:
                    self.stack.hotswap_expert_(expert, parent_state)
                self.stack.deactivate_expert(expert)
                self.stack.set_expert_metadata(
                    expert, status="rolled_back", sleep_reason="prior-task regression"
                )
                self.store.quarantine([r.slot_id for r in evidence])
                rollbacks += 1
                report.verdicts.append(
                    {**base, "decision": "rolled_back", "reason": f"regression {regressed}"}
                )
                continue
            if delta <= -float(self.config.promote_delta_bpb):
                if promotions >= int(self.config.max_promotions):
                    self.stack.set_expert_metadata(
                        expert, status="deferred", sleep_reason="promotion cap reached"
                    )
                    report.verdicts.append(
                        {**base, "decision": "deferred", "reason": "promotion cap reached"}
                    )
                    continue
                self.stack.set_expert_metadata(
                    expert, status="promoted", trust_tier="T2", sleep_reason="clean win"
                )
                promotions += 1
                report.verdicts.append(
                    {**base, "decision": "promoted", "reason": "clean win, no regression"}
                )
                continue
            report.verdicts.append(
                self._quarantine(expert, f"inconclusive delta {delta:+.4f} bpb", evidence)
            )
        for verdict in report.verdicts:
            expert_id = verdict.get("expert_id")
            if expert_id is not None:
                verdict["status"] = str(
                    self.stack.expert_metadata(int(expert_id)).get("status")
                )
        tracked = ("spawned", "deferred", "promoted", "rolled_back", "quarantined")
        for expert in range(self.stack.n_experts):
            meta = self.stack.expert_metadata(expert)
            status = str(meta.get("status"))
            if status in tracked:
                report.candidate_statuses[str(expert)] = {
                    "status": status,
                    "created_stage": meta.get("created_stage"),
                    "trust_tier": meta.get("trust_tier"),
                }
        report.active_count = int(self.stack.active_expert_count())
        return report


__all__ = [
    "EpisodeRecord",
    "EpisodicSlotStore",
    "GateFn",
    "SleepConfig",
    "SleepConsolidator",
    "SleepReport",
    "TRUST_RANK",
]
