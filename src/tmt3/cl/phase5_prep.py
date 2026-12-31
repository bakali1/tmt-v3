"""Unlaunched Phase 5 design. No runner, data access, or training side effects."""

from dataclasses import dataclass, field

from tmt3.eval.ce_ruler import validate_ruler_config

EXCLUDED = frozenset({"I-07", "I-08", "I-08v2"})
CANDIDATES = frozenset({"I-21+I-16", "I-18"})


@dataclass(frozen=True)
class Phase5Prereg:
    n_tasks: int
    n_slices: int
    candidate: str | None = None

    n_experts: int = field(init=False, default=8)
    rank: int = field(init=False, default=12)
    alpha: float = field(init=False, default=24.0)
    replay_slot: int = field(init=False, default=1)
    ruler_version: int = field(init=False, default=3)
    slice_mode: str = field(init=False, default="disjoint")
    task_slots = (0, 2, 3, 4, 5, 6, 7)

    def __post_init__(self) -> None:
        if type(self.n_tasks) is not int or not 5 <= self.n_tasks <= len(self.task_slots):
            raise ValueError("Phase 5 requires 5–7 tasks with slot 1 reserved")
        validate_ruler_config(self.n_slices, self.ruler_version)
        if self.candidate is not None and self.candidate not in CANDIDATES:
            raise ValueError(f"unapproved candidate: {self.candidate}")

    def slot_for_task(self, task: int) -> int:
        """Check the one-based stage before any mutable router operation."""
        if type(task) is not int or not 1 <= task <= self.n_tasks:
            raise ValueError(f"T{task} outside preregistered task capacity")
        return self.task_slots[task - 1]
