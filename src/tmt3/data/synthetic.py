"""Synthetic A/B/C fact streams + distractors for the Phase 1a tracer.

Frozen interface. W-A3 fills it in.
"""

from __future__ import annotations

from dataclasses import dataclass

DOMAINS = ("A", "B", "C")


@dataclass
class Fact:
    domain: str
    fact_id: str
    text: str


@dataclass
class StreamItem:
    step: int
    text: str
    kind: str  # "fact" | "distractor" | "query"
    fact_id: str | None = None
    domain: str | None = None
    is_probe: bool = False  # probe facts are quarantined from store + surprise


@dataclass
class RecallQuery:
    step: int
    fact_id: str
    gold_text: str
    lag: int  # steps since the fact was shown


def generate_stream(
    seed: int = 0,
    n_steps: int = 2000,
    probe_rate: float = 0.05,
    distractor_rate: float = 0.3,
) -> list[StreamItem]:
    raise NotImplementedError


def recall_queries(stream: list[StreamItem]) -> list[RecallQuery]:
    raise NotImplementedError
