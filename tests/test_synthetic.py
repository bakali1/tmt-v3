"""Gate tests for the synthetic A/B/C fact stream (src/tmt3/data/synthetic.py).

The stream is the ruler input of the Phase 1a tracer, so the gate checks the
properties every downstream number depends on: determinism, that every recall
query really refers to an earlier fact at the recorded lag, the requested
rates, and the domain-distinct surface statistics.
"""

import string

import pytest

from tmt3.data.synthetic import (
    DOMAINS,
    QUERY_RATE,
    RecallQuery,
    StreamItem,
    generate_stream,
    recall_queries,
)

# Stated tolerance on the observed fractions, in absolute probability.
# At n_steps=4000 the sampling sd is ~0.007 for the distractor fraction and
# ~0.005 for the probe fraction among ~2100 facts, so 0.02 is >3 sd while
# still catching a rate applied at the wrong scale or to the wrong
# denominator (e.g. probes over all steps, or distractor_rate vs QUERY_RATE).
RATE_TOL = 0.02


def _facts(stream):
    return [it for it in stream if it.kind == "fact"]


def _by_id(stream):
    return {it.fact_id: it for it in _facts(stream)}


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------
def test_same_seed_identical_stream_and_queries():
    a = generate_stream(seed=7, n_steps=400)
    b = generate_stream(seed=7, n_steps=400)
    assert a == b
    assert recall_queries(a) == recall_queries(b)


def test_different_seed_different_stream():
    a = generate_stream(seed=7, n_steps=400)
    c = generate_stream(seed=8, n_steps=400)
    assert a != c


# ---------------------------------------------------------------------------
# stream shape
# ---------------------------------------------------------------------------
def test_steps_consecutive_and_kinds_valid():
    stream = generate_stream(seed=0, n_steps=500)
    assert [it.step for it in stream] == list(range(500))
    assert {it.kind for it in stream} <= {"fact", "distractor", "query"}
    # only facts carry a probe mark, a fact id and a domain
    for it in stream:
        if it.kind != "fact":
            assert it.is_probe is False
        if it.kind == "distractor":
            assert it.fact_id is None and it.domain is None
        if it.kind == "query":
            assert it.fact_id is not None and it.domain is not None
    assert len(generate_stream()) == 2000  # the documented default


# ---------------------------------------------------------------------------
# recall queries: earlier fact, exact lag, gold text, no payload leak
# ---------------------------------------------------------------------------
def test_queries_reference_earlier_facts_with_exact_lag():
    stream = generate_stream(seed=3, n_steps=1500)
    facts = _by_id(stream)
    query_items = [it for it in stream if it.kind == "query"]
    queries = recall_queries(stream)
    assert len(queries) == len(query_items) > 0

    for q, item in zip(queries, query_items):
        assert q.step == item.step
        assert q.fact_id == item.fact_id
        fact = facts[q.fact_id]
        assert fact.step < q.step                      # shown earlier
        assert q.lag == q.step - fact.step             # exact recorded distance
        assert q.gold_text == fact.text                # gold is the fact text
        assert item.domain == fact.domain
        # the query text must not contain the payload it asks for
        payload = fact.text.split(": ", 1)[1]
        assert payload not in item.text


def test_recall_queries_raises_on_query_without_earlier_fact():
    bad = [StreamItem(step=0, text="recall A-0000", kind="query",
                      fact_id="A-0000", domain="A")]
    with pytest.raises(ValueError, match="not shown earlier"):
        recall_queries(bad)


def test_recall_queries_empty():
    assert recall_queries([]) == []
    all_distractors = generate_stream(seed=1, n_steps=50, distractor_rate=1.0)
    assert recall_queries(all_distractors) == []


# ---------------------------------------------------------------------------
# rates and domains
# ---------------------------------------------------------------------------
def test_rates_domains_and_probe_marking():
    probe_rate, distractor_rate = 0.05, 0.3
    for seed in (0, 1, 2):
        stream = generate_stream(seed=seed, n_steps=4000,
                                 probe_rate=probe_rate,
                                 distractor_rate=distractor_rate)
        facts = _facts(stream)
        probes = [it for it in facts if it.is_probe]
        distractors = [it for it in stream if it.kind == "distractor"]
        assert abs(len(distractors) / len(stream) - distractor_rate) <= RATE_TOL
        assert abs(len(probes) / len(facts) - probe_rate) <= RATE_TOL
        # all three domains appear, with every domain actually populated
        counts = {d: sum(1 for it in facts if it.domain == d) for d in DOMAINS}
        assert all(c > 0 for c in counts.values()), counts
        # queries exist and are a real share of the non-distractor steps
        n_query = sum(1 for it in stream if it.kind == "query")
        assert n_query > 0
        assert abs(n_query / (len(stream) - len(distractors)) - QUERY_RATE) <= RATE_TOL


# ---------------------------------------------------------------------------
# facts: unique stable ids, non-empty texts, domain-distinct surfaces
# ---------------------------------------------------------------------------
def test_fact_ids_unique_and_texts_nonempty():
    stream = generate_stream(seed=11, n_steps=2000)
    facts = _facts(stream)
    ids = [it.fact_id for it in facts]
    assert len(ids) == len(set(ids))          # one introduction per fact
    for it in facts:
        assert it.fact_id and it.text
        assert it.fact_id.startswith(it.domain + "-")
        assert it.text.startswith(it.fact_id + ": ")  # the id is the record key


def test_domain_surface_statistics_are_distinct():
    stream = generate_stream(seed=0, n_steps=2000)
    chars = {d: set() for d in DOMAINS}
    for it in _facts(stream):
        chars[it.domain].update(it.text.split(": ", 1)[1].replace(" ", ""))
    lower, digits = set(string.ascii_lowercase), set(string.digits)
    assert chars["A"] <= lower                      # A: lowercase letter pairs
    assert chars["B"] <= digits                     # B: digit triples
    assert chars["C"] & lower and chars["C"] & digits  # C: mixed alnum
    assert not (chars["A"] & digits) and not (chars["B"] & lower)


# ---------------------------------------------------------------------------
# edge cases
# ---------------------------------------------------------------------------
def test_edge_cases():
    assert generate_stream(n_steps=0) == []

    no_probes = generate_stream(seed=0, n_steps=300, probe_rate=0.0)
    assert _facts(no_probes) and not any(it.is_probe for it in _facts(no_probes))

    all_probes = generate_stream(seed=0, n_steps=300, probe_rate=1.0)
    assert _facts(all_probes) and all(it.is_probe for it in _facts(all_probes))

    no_distractors = generate_stream(seed=0, n_steps=300, distractor_rate=0.0)
    assert not any(it.kind == "distractor" for it in no_distractors)

    only_distractors = generate_stream(seed=0, n_steps=300, distractor_rate=1.0)
    assert all(it.kind == "distractor" for it in only_distractors)

    for kwargs in ({"probe_rate": -0.1}, {"probe_rate": 1.5},
                   {"distractor_rate": -0.1}, {"distractor_rate": 1.5},
                   {"n_steps": -1}):
        with pytest.raises(ValueError):
            generate_stream(**kwargs)
