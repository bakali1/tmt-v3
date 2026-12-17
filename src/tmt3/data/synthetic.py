"""Synthetic A/B/C fact streams + distractors for the Phase 1a tracer.

A stream is a list of :class:`StreamItem`, one per step, each of one of
three kinds:

``fact``
    a new short record, e.g. ``"A-0017: kd qw zm tn"``.  Its ``fact_id``
    (``"A-0017"``) is the recall key and is unique: every fact is
    introduced exactly once, with a stable id.
``distractor``
    filler text with no key and no payload, drawn at ``distractor_rate``.
``query``
    a request for an EARLIER fact, by ``fact_id`` only.  The query text
    never contains the payload, so answering it means recalling the
    record that was shown ``lag`` steps ago.

The three domains have deliberately different surface statistics so that a
retrieval arm can behave differently per domain::

    A  lowercase letter pairs    "A-0003: kd qw zm tn"
    B  digit triples             "B-0007: 381 904 562"
    C  mixed alphanumeric        "C-0002: k3 9q x7 b2"

``probe_rate`` is the fraction of FACTS that are probes (``is_probe=True``).
The tracer quarantines probe facts from store writes and from the surprise
buffer, so they exercise the parametric path only.

All randomness comes from one seeded ``random.Random``: the same seed always
produces the same stream.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

DOMAINS = ("A", "B", "C")

# Fraction of non-distractor steps that are recall queries; the remaining
# steps introduce a new fact.  Not part of the frozen signature, so it is a
# module constant rather than a generate_stream argument.
QUERY_RATE = 0.25

_LOWER = "abcdefghijklmnopqrstuvwxyz"
_DIGITS = "0123456789"
_ALNUM = _LOWER + _DIGITS

# neutral filler words for the distractor items
_FILLER = (
    "the", "a", "quiet", "river", "moved", "past", "old", "mill", "while",
    "birds", "crossed", "pale", "sky", "and", "then", "nothing", "happened",
    "for", "some", "time", "wind", "over", "fields", "of", "grey", "stone",
    "slowly", "south", "where", "light", "fell", "between", "the", "trees",
)

# query phrasings; ``{fid}`` is the key of the fact being asked for.  None of
# them may carry the payload -- that is what makes the query a recall test.
_QUERY_TEMPLATES = (
    "recall {fid}",
    "what was {fid}?",
    "repeat {fid}",
    "fetch {fid}",
)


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


def _pick(rng: random.Random, seq):
    """One element of ``seq``, from a single uniform draw of ``rng``.

    Spelled out (instead of ``rng.choice``) so the mapping draw -> element
    is fixed by this file, not by the stdlib's internals.
    """
    return seq[int(rng.random() * len(seq))]


def _token(rng: random.Random, alphabet: str, length: int) -> str:
    return "".join(_pick(rng, alphabet) for _ in range(length))


def _payload(rng: random.Random, domain: str) -> str:
    """The domain-distinctive payload of a fact (the part to be recalled)."""
    if domain == "A":  # lowercase letter pairs
        return " ".join(_token(rng, _LOWER, 2) for _ in range(4))
    if domain == "B":  # digit triples
        return " ".join(_token(rng, _DIGITS, 3) for _ in range(3))
    if domain == "C":  # mixed alphanumeric pairs, letter and digit in each
        toks = []
        for _ in range(4):
            pair = (_token(rng, _LOWER, 1), _token(rng, _DIGITS, 1))
            if rng.random() < 0.5:
                pair = pair[::-1]
            toks.append("".join(pair))
        return " ".join(toks)
    raise ValueError(f"unknown domain {domain!r}")


def _make_fact(rng: random.Random, domain: str, counters: dict[str, int]) -> Fact:
    idx = counters[domain]
    counters[domain] = idx + 1
    fact_id = f"{domain}-{idx:04d}"
    return Fact(domain=domain, fact_id=fact_id,
                text=f"{fact_id}: {_payload(rng, domain)}")


def _distractor_text(rng: random.Random) -> str:
    n_words = 4 + int(rng.random() * 7)  # 4..10 words
    return " ".join(_pick(rng, _FILLER) for _ in range(n_words))


def generate_stream(
    seed: int = 0,
    n_steps: int = 2000,
    probe_rate: float = 0.05,
    distractor_rate: float = 0.3,
) -> list[StreamItem]:
    """One deterministic stream of ``n_steps`` interleaved facts, distractors
    and recall queries.

    Per step: with probability ``distractor_rate`` a distractor; otherwise
    with probability ``QUERY_RATE`` (and only once a fact exists) a query for
    a uniformly chosen earlier fact; otherwise a new fact.  A new fact is a
    probe with probability ``probe_rate``.
    """
    n_steps = int(n_steps)
    if n_steps < 0:
        raise ValueError(f"n_steps must be >= 0, got {n_steps}")
    for name, rate in (("probe_rate", probe_rate),
                       ("distractor_rate", distractor_rate)):
        if not 0.0 <= float(rate) <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {rate!r}")

    rng = random.Random(seed)
    counters = {d: 0 for d in DOMAINS}
    facts: list[Fact] = []
    stream: list[StreamItem] = []

    for step in range(n_steps):
        if rng.random() < distractor_rate:
            stream.append(StreamItem(step=step, text=_distractor_text(rng),
                                     kind="distractor"))
            continue

        if facts and rng.random() < QUERY_RATE:
            target = _pick(rng, facts)
            text = _pick(rng, _QUERY_TEMPLATES).format(fid=target.fact_id)
            stream.append(StreamItem(step=step, text=text, kind="query",
                                     fact_id=target.fact_id,
                                     domain=target.domain))
            continue

        fact = _make_fact(rng, _pick(rng, DOMAINS), counters)
        is_probe = rng.random() < probe_rate
        facts.append(fact)
        stream.append(StreamItem(step=step, text=fact.text, kind="fact",
                                 fact_id=fact.fact_id, domain=fact.domain,
                                 is_probe=is_probe))

    return stream


def recall_queries(stream: list[StreamItem]) -> list[RecallQuery]:
    """Every query in ``stream``, resolved against the fact it asks for.

    ``lag`` is the number of steps between the fact and the query, and
    ``gold_text`` is the fact's own text.  A query whose target fact is not
    present EARLIER in the given stream is a malformed stream: raise rather
    than silently drop it (a dropped query would read as a smaller, not a
    worse, measurement).  Callers that pass a filtered stream must drop the
    dependent queries too.
    """
    shown: dict[str, StreamItem] = {}
    queries: list[RecallQuery] = []
    for item in stream:
        if item.kind == "fact":
            if item.fact_id is None:
                raise ValueError(f"fact at step {item.step} has no fact_id")
            shown.setdefault(item.fact_id, item)
        elif item.kind == "query":
            fact = shown.get(item.fact_id)
            if fact is None:
                raise ValueError(
                    f"query at step {item.step} targets {item.fact_id!r}, "
                    "which was not shown earlier in this stream")
            queries.append(RecallQuery(step=item.step, fact_id=fact.fact_id,
                                       gold_text=fact.text,
                                       lag=item.step - fact.step))
    return queries
