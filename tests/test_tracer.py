"""Gate for the Phase 1a tiny-core tracer (W-A4).

CPU-only. The tracer's dependencies (store, read path, synthetic streams) are
owned by other workers in parallel, so this gate runs the tracer against
fakes that implement their frozen documented interfaces, and monkeypatches
them in for the full run_trace pipeline. The torch-dependent tests skip with
a reason when torch is absent (offline CPU build via TMT_TORCH_SITE).
"""

from __future__ import annotations

import random
import zlib
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tmt3.data.synthetic import RecallQuery, StreamItem, generate_stream
from tmt3.formats.lifelog import SlotRecord, count_core_tokens
from tmt3.store.read_path import PackedContext
from tmt3.store.slot_store import RetrievedSlot
from tmt3.train import tracer

torch = tracer.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; set TMT_TORCH_SITE to the offline CPU build",
)


# ---------------------------------------------------------------------------
# fakes for the frozen interfaces owned by the parallel workers
# ---------------------------------------------------------------------------
class FakeEmbedder:
    """Char-trigram hashing embedder: deterministic, 384-d, NOT MiniLM."""

    encoder_version_hash = "stand-in:test-fake:v1"

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def encode(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float64)
        padded = "^" + str(text).lower() + "$"
        for i in range(max(1, len(padded) - 2)):
            h = zlib.crc32(padded[i:i + 3].encode("utf-8"))
            vec[h % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        return (vec / norm if norm else vec).tolist()


class FakeSlotStore:
    """The documented SlotStore contract: role-split writes, exact search."""

    def __init__(self, max_slots: int = 200_000, key_dim: int = 384) -> None:
        self.max_slots = max_slots
        self.key_dim = key_dim
        self.records = []
        self.quarantined = set()

    def append(self, record):
        record.validate()
        stored = replace(record, slot_id=len(self.records))
        self.records.append(stored)
        return stored.slot_id

    def get_record(self, slot_id):
        return self.records[int(slot_id)]

    def _retrievable(self, record) -> bool:
        return (
            record.trust_tier != "T0"
            and record.status == "active"
            and record.slot_id not in self.quarantined
        )

    def query(self, key_vector, k=4, include_non_retrievable=False):
        query = np.asarray(key_vector, dtype=np.float64)
        query = query / (np.linalg.norm(query) or 1.0)
        hits = []
        for record in self.records:
            if not include_non_retrievable and not self._retrievable(record):
                continue
            key = np.asarray(record.key_vector, dtype=np.float64)
            key = key / (np.linalg.norm(key) or 1.0)
            hits.append(RetrievedSlot(
                slot_id=record.slot_id,
                payload_raw_text=record.payload_raw_text,
                score=float(key @ query),
                trust_tier=record.trust_tier,
                role=record.role,
                provenance=dict(record.provenance),
            ))
        hits.sort(key=lambda hit: (-hit.score, hit.slot_id))
        return hits[:k]

    def quarantine(self, slot_ids):
        ids = list(slot_ids)
        self.quarantined.update(ids)
        return len(ids)

    def is_quarantined(self, slot_id) -> bool:
        return slot_id in self.quarantined

    def __len__(self) -> int:
        return len(self.records)


class FakeSurpriseBuffer:
    def __init__(self, capacity: int = 10_000) -> None:
        self.capacity = capacity
        self.entries = []

    def add(self, slot_id, score) -> None:
        self.entries.append((int(slot_id), float(score)))

    def items(self):
        return sorted(self.entries, key=lambda entry: (-entry[1], entry[0]))[: self.capacity]


class FakeCore:
    """Numpy-only stand-in for the tiny core (no torch needed)."""

    n_params = 1_500_000

    def __init__(self) -> None:
        self.trained = []
        self.generated = []

    def loss(self, text: str) -> float:
        return 1.0 + (len(text) % 7) / 10.0

    def generate(self, prompt: str, max_new_bytes=None) -> str:
        max_new_bytes = 8 if max_new_bytes is None else int(max_new_bytes)
        output = ("model-said:" + prompt)[:max_new_bytes]
        self.generated.append(output)
        return output

    def train(self, texts, epochs=None, seed=0) -> dict:
        epochs = tracer.SLEEP_EPOCHS if epochs is None else int(epochs)
        self.trained.append({"texts": list(texts), "epochs": epochs, "seed": seed})
        return {
            "epochs": epochs,
            "n_texts": len(texts),
            "steps": len(texts) * epochs,
            "final_loss": 1.0,
            "mean_loss": 1.5,
        }

    def train_copy(self, pool, epochs=None, seed=0, **kwargs) -> dict:
        epochs = tracer.COPY_EPOCHS if epochs is None else int(epochs)
        self.trained.append({"copy_pool": list(pool), "epochs": epochs, "seed": seed})
        return {
            "epochs": epochs,
            "examples": len(pool) * epochs,
            "steps": len(pool) * epochs,
            "final_loss": 1.0,
            "mean_loss": 1.5,
        }

    def answers(self, context: str, continuation: str) -> bool:
        return continuation in context


def fake_pack_context(store, query_text, query_vector, arm="dense", k=4,
                      slot_tokens=64, window=512):
    hits = store.query(query_vector, k=k)
    text = "\n".join(hit.payload_raw_text for hit in hits)
    return PackedContext(text=text, slots=[hit.slot_id for hit in hits],
                         n_tokens=len(text.split()), arm=arm)


# ---------------------------------------------------------------------------
# a small synthetic stream (the real generator is W-A3's)
# ---------------------------------------------------------------------------
COLORS = ("red", "blue", "green")


def make_stream(n_facts=10, n_distractors=3, n_probes=3, n_queries=1):
    items = []
    step = 0
    for i in range(n_facts):
        items.append(StreamItem(
            step=step, text=f"A-{i}: color {i} is {COLORS[i % 3]}", kind="fact",
            fact_id=f"A-{i}", domain="A"))
        step += 1
    for i in range(n_distractors):
        items.append(StreamItem(
            step=step, text=f"noise {i}: unrelated chatter about weather",
            kind="distractor"))
        step += 1
    for i in range(n_probes):
        items.append(StreamItem(
            step=step, text=f"PROBE-{i}: secret probe payload {i}",
            kind="fact", fact_id=f"P-{i}", domain="B", is_probe=True))
        step += 1
    for i in range(n_queries):
        items.append(StreamItem(step=step, text=f"what is A-{i}?", kind="query"))
        step += 1
    return items


def make_recall_queries(stream):
    return [
        RecallQuery(step=item.step + 5, fact_id=item.fact_id,
                    gold_text=item.text.split(": ", 1)[1], lag=5)
        for item in stream
        if item.kind == "fact" and item.fact_id and not item.is_probe
    ]


@pytest.fixture()
def wake():
    store = FakeSlotStore()
    surprise = FakeSurpriseBuffer()
    core = FakeCore()
    embedder = FakeEmbedder()
    stream = make_stream()
    state = tracer.run_wake(
        stream, store=store, surprise=surprise, core=core,
        embedder=embedder, slot_tokens=16, stream_hash="teststream")
    return SimpleNamespace(stream=stream, store=store, surprise=surprise,
                           core=core, embedder=embedder, state=state)


# ---------------------------------------------------------------------------
# numpy-only bookkeeping gates
# ---------------------------------------------------------------------------
def test_probe_facts_never_enter_store_or_surprise(wake):
    probe_texts = [item.text for item in wake.stream if item.is_probe]
    assert probe_texts
    payloads = [record.payload_raw_text for record in wake.store.records]
    for probe in probe_texts:
        assert all(probe not in payload for payload in payloads)
    t1_by_id = {r.slot_id: r for r in wake.store.records if r.trust_tier == "T1"}
    for slot_id, _score in wake.surprise.entries:
        assert slot_id in t1_by_id
        assert all(probe not in t1_by_id[slot_id].payload_raw_text
                   for probe in probe_texts)
    assert wake.state.probe_skipped == len(probe_texts)


def test_wake_writes_observations_as_t1_external(wake):
    t1 = [r for r in wake.store.records if r.trust_tier == "T1"]
    assert len(t1) == wake.state.n_facts + wake.state.n_distractors
    assert all(r.role == "external" and r.status == "active" and r.is_retrievable
               for r in t1)
    assert {sid for sid, _ in wake.surprise.entries} == {r.slot_id for r in t1}


def test_t0_model_outputs_are_logged_but_never_retrievable(wake):
    t0 = [r for r in wake.store.records if r.trust_tier == "T0"]
    assert t0
    assert len(t0) == wake.state.n_queries
    assert all(r.role == "assistant_unverified" for r in t0)
    assert all(r.status == "quarantined" and not r.is_retrievable for r in t0)
    t0_ids = {r.slot_id for r in t0}
    for record in t0:
        retrieved = wake.store.query(record.key_vector, k=max(1, len(wake.store)))
        assert t0_ids.isdisjoint({hit.slot_id for hit in retrieved})
        logged = wake.store.query(record.key_vector, k=max(1, len(wake.store)),
                                  include_non_retrievable=True)
        assert t0_ids <= {hit.slot_id for hit in logged}
    assert t0_ids.isdisjoint({sid for sid, _ in wake.surprise.entries})


def test_sleep_backlog_excludes_t0_and_probes(wake):
    backlog = tracer.sleep_backlog(wake.state.written)
    assert backlog
    for record in wake.state.written:
        if record.trust_tier == "T0" or record.role == "assistant_unverified":
            assert record.payload_raw_text not in backlog
    probe_texts = [item.text for item in wake.stream if item.is_probe]
    probe_ids = {item.fact_id for item in wake.stream if item.is_probe}
    assert all(probe not in text for text in backlog for probe in probe_texts)
    tracer.sleep_cycle(wake.core, wake.state.written, epochs=2, seed=0)
    pool = wake.core.trained[-1]["copy_pool"]
    assert pool, "the copy curriculum saw the T1 backlog"
    assert all(fid not in probe_ids for fid, _ in pool)
    assert all(f"{fid}: {payload}" in backlog for fid, payload in pool)


def test_split_slots_respects_payload_cap():
    text = " ".join(f"word{i}" for i in range(200))
    chunks = tracer.split_slots(text, 16)
    assert len(chunks) > 1
    assert all(count_core_tokens(chunk) <= 16 for chunk in chunks)
    assert " ".join(chunks).split() == text.split()


def test_retrieval_recall_comes_from_the_ruler(wake):
    queries = make_recall_queries(wake.stream)
    dense = tracer.retrieval_recall(
        wake.state.written, queries, wake.embedder, arm="dense",
        fact_slots=wake.state.fact_slots)
    assert set(dense) == {1, 4, 8}
    assert any(value > 0.0 for value in dense.values())
    bm25 = tracer.retrieval_recall(
        wake.state.written, queries, wake.embedder, arm="bm25",
        fact_slots=wake.state.fact_slots)
    assert any(value > 0.0 for value in bm25.values())
    no_store = tracer.retrieval_recall(
        wake.state.written, queries, wake.embedder, arm="no_store",
        fact_slots=wake.state.fact_slots)
    assert no_store == {1: 0.0, 4: 0.0, 8: 0.0}


def test_raw_lexical_control_is_computed(wake):
    queries = make_recall_queries(wake.stream)
    value = tracer.raw_lexical_recall(
        wake.state.written, queries, fact_slots=wake.state.fact_slots, k=4)
    assert value == pytest.approx(1.0)
    assert tracer.raw_lexical_recall(
        wake.state.written, [], fact_slots=wake.state.fact_slots) == 0.0


# ---------------------------------------------------------------------------
# multi-slot window budgeting: keep whole high-ranked slots, drop whole
# low-ranked ones - never cut a slot mid-way
# ---------------------------------------------------------------------------
def _store_with_payloads(embedder, payloads):
    store = FakeSlotStore()
    for i, text in enumerate(payloads):
        store.append(SlotRecord(
            slot_id=0,
            episode_id=f"ep-{i}",
            chunk_idx=0,
            key_vector=embedder.encode(text),
            payload_raw_text=text,
            provenance={"source": "stream:fact", "stream_hash": "h", "step": i},
            trust_tier="T1",
            role="external",
            created_at_step=i,
            encoder_version_hash=embedder.encoder_version_hash,
        ))
    return store


def _long_packed_case():
    embedder = FakeEmbedder()
    gold = "G-0000: " + "gold " * 24      # 128 B, the highest-ranked slot
    fillers = [f"F-{i}: " + "filler " * 24 for i in range(2)]
    payloads = [gold, *fillers]
    store = _store_with_payloads(embedder, payloads)
    packed = PackedContext(
        text="\n".join(payloads) + "\nG-0000", slots=[0, 1, 2], n_tokens=0, arm="dense")
    tail = "G-0000" + tracer.QUERY_PROMPT.format(fact_id="G-0000")
    return store, packed, tail, gold, fillers


def test_window_budget_keeps_highest_ranked_slots_whole():
    store, packed, tail, gold, fillers = _long_packed_case()
    context, kept, dropped = tracer.fit_context_to_window(
        store, packed, tail=tail, max_len=320, reserve=len(gold.encode("utf-8")))
    assert kept == [0], "the rank-1 slot fits, the lower-ranked ones must not be forced in"
    assert dropped == [1, 2]
    for slot_id in kept:
        assert store.get_record(slot_id).payload_raw_text in context
    for slot_id in dropped:
        assert store.get_record(slot_id).payload_raw_text not in context
    for filler in fillers:
        assert filler not in context, "no partial slot: a dropped slot leaves no fragment"
    assert len(context.encode("utf-8")) + len(gold.encode("utf-8")) <= 320


def test_gold_first_slot_would_be_truncated_by_last_n_but_survives():
    # The pre-fix behaviour: answers() kept only the LAST room bytes of
    # (prefix + query), so the first prepended (highest-ranked) slot fell out.
    store, packed, tail, gold, _ = _long_packed_case()
    old_room = 320 - len(gold.encode("utf-8"))
    old_window = (packed.text + tail).encode("utf-8")[-old_room:]
    assert gold.encode("utf-8") not in old_window, "the old last-N clip drops the gold slot"

    context, kept, _dropped = tracer.fit_context_to_window(
        store, packed, tail=tail, max_len=320, reserve=len(gold.encode("utf-8")))
    assert kept and kept[0] == 0
    assert gold in context, "the budgeted context keeps the gold slot"


def test_window_budget_raises_when_prompt_and_answer_cannot_fit():
    store, packed, _tail, _gold, _fillers = _long_packed_case()
    with pytest.raises(ValueError, match="does not fit"):
        tracer.fit_context_to_window(store, packed, tail="x" * 400, max_len=320)


def test_copy_example_budget_never_exceeds_the_core_window():
    pool = [(f"A-{i}", "w " * 60) for i in range(4)]  # ~120 B payloads
    pool_by_id = dict(pool)
    rng = random.Random(0)
    for _ in range(50):
        context, target = tracer.copy_example(pool, rng, max_slots=4, max_len=320)
        assert target, "the target line always survives the budget"
        assert len((context + target).encode("utf-8")) <= 320
        for line in context.split("\n")[:-2]:  # drop the bare query id + prompt
            cid, _, payload = line.partition(": ")
            assert pool_by_id[cid] == payload, "a kept slot is whole, never a fragment"


# ---------------------------------------------------------------------------
# torch gates: the full run_trace pipeline with faked dependencies
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def traced():
    if torch is None:
        pytest.skip("torch not installed; set TMT_TORCH_SITE to the offline CPU build")
    stream = make_stream()
    queries = make_recall_queries(stream)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tracer, "SlotStore", FakeSlotStore)
        mp.setattr(tracer, "SurpriseBuffer", FakeSurpriseBuffer)
        mp.setattr(tracer, "HashingEmbedder", FakeEmbedder)
        mp.setattr(tracer, "pack_context", fake_pack_context)
        mp.setattr(tracer, "recall_queries", lambda _stream: list(queries))
        mp.setattr(tracer, "COPY_EPOCHS", 2)
        mp.setattr(tracer, "GENERATE_BYTES", 6)
        dense = tracer.run_trace(stream, arm="dense", k=4, slot_tokens=16, seed=7)
        dense_again = tracer.run_trace(stream, arm="dense", k=4, slot_tokens=16, seed=7)
        no_store = tracer.run_trace(stream, arm="no_store", k=4, slot_tokens=16, seed=7)
        # long payloads: the 320-byte window cannot hold k=4 whole slots
        long_stream = [
            replace(item, text=item.text + " " + "pad " * 60)
            for item in make_stream(n_facts=6, n_distractors=0, n_probes=0, n_queries=0)
        ]
        long = tracer.run_trace(long_stream, arm="dense", k=4, slot_tokens=64, seed=7)
    return {"dense": dense, "dense_again": dense_again, "no_store": no_store,
            "long": long}


@requires_torch
def test_n_params_within_phase1a_budget(traced):
    lo, hi = tracer.TRACER_PARAM_BUDGET
    assert lo <= traced["dense"].n_params <= hi
    assert traced["dense"].n_params == tracer.TinyByteCore(seed=0).n_params


@requires_torch
def test_same_seed_identical_numbers(traced):
    a, b = traced["dense"], traced["dense_again"]
    assert a.n_params == b.n_params
    assert a.retrieval_recall == b.retrieval_recall
    assert a.end_to_end_recall == b.end_to_end_recall
    assert a.no_store_recall == b.no_store_recall
    assert a.raw_lexical_recall == b.raw_lexical_recall


@requires_torch
def test_different_arm_changes_retrieval_recall(traced):
    assert traced["dense"].retrieval_recall != traced["no_store"].retrieval_recall
    assert traced["no_store"].retrieval_recall == {1: 0.0, 4: 0.0, 8: 0.0}
    assert any(value > 0.0 for value in traced["dense"].retrieval_recall.values())


@requires_torch
def test_retrieval_recall_reported_separately_from_end_to_end(traced):
    for result in traced.values():
        assert set(result.retrieval_recall) == {1, 4, 8}
        assert all(0.0 <= value <= 1.0 for value in result.retrieval_recall.values())
        assert 0.0 <= result.end_to_end_recall <= 1.0
        assert 0.0 <= result.no_store_recall <= 1.0
        assert 0.0 <= result.raw_lexical_recall <= 1.0
    # the no-store arm has no prepended context: its two answer recalls coincide
    assert traced["no_store"].end_to_end_recall == traced["no_store"].no_store_recall


@requires_torch
def test_no_store_arm_prepends_no_slots(traced):
    assert traced["no_store"].notes["prepended_slots_total"] == 0
    assert traced["dense"].notes["prepended_slots_total"] > 0


@requires_torch
def test_notes_record_window_budget_and_dropped_slots(traced):
    dense = traced["dense"]
    assert dense.notes["window_bytes"] == tracer.TRACER_CORE_CONFIG["max_len"]
    # short synthetic facts fit the window: nothing is dropped
    assert dense.notes["dropped_slots_total"] == 0
    # long payloads cannot fit k=4 whole slots: whole low-ranked slots are
    # dropped (never cut mid-way), and the count reaches the notes
    long = traced["long"]
    assert long.notes["dropped_slots_total"] > 0
    assert long.notes["prepended_slots_total"] < 4 * long.notes["n_queries"]


@requires_torch
def test_raw_lexical_control_computed_in_full_run(traced):
    dense, no_store = traced["dense"], traced["no_store"]
    assert dense.notes["raw_lexical_k"] == 4
    assert dense.raw_lexical_recall == no_store.raw_lexical_recall  # arm-independent
    assert dense.raw_lexical_recall == pytest.approx(1.0)


@requires_torch
def test_notes_record_embedder_and_pending_verdict(traced):
    dense = traced["dense"]
    assert dense.notes["embedder"] == FakeEmbedder.encoder_version_hash
    assert dense.notes["retrieval_verdict"] == "PENDING-D2"
    assert dense.notes["n_probes_skipped"] == 3
    assert dense.notes["n_t0_outputs"] == 1


@requires_torch
def test_sleep_cycle_learns_the_backlog():
    core = tracer.TinyByteCore(seed=3)
    stream = make_stream(n_facts=4, n_distractors=0, n_probes=0, n_queries=0)
    store, surprise = FakeSlotStore(), FakeSurpriseBuffer()
    state = tracer.run_wake(
        stream, store=store, surprise=surprise, core=core,
        embedder=FakeEmbedder(), slot_tokens=64, stream_hash="sleep")
    pool = tracer.copy_pool(state.written)
    assert pool
    rng = random.Random(0)
    held_out = [tracer.copy_example(pool, rng, max_slots=1) for _ in range(4)]
    before = sum(core.continuation_ce(c, t) for c, t in held_out) / len(held_out)
    info = tracer.sleep_cycle(core, state.written, epochs=32, seed=0)
    after = sum(core.continuation_ce(c, t) for c, t in held_out) / len(held_out)
    assert info["n_copy_facts"] == len(pool)
    assert info["examples"] == 32 * tracer.COPY_EXAMPLES_PER_EPOCH
    assert after < before


# ---------------------------------------------------------------------------
# the copy mechanism: gold slot prepended must beat a wrong slot
# ---------------------------------------------------------------------------
#: Sleep epochs for the copy gate (3072 supervised examples; ~20 s on CPU).
COPY_TEST_EPOCHS = 48


@pytest.fixture(scope="module")
def copy_trained():
    if torch is None:
        pytest.skip("torch not installed; set TMT_TORCH_SITE to the offline CPU build")
    stream = generate_stream(seed=5, n_steps=48, probe_rate=0.05, distractor_rate=0.2)
    core = tracer.TinyByteCore(seed=0)
    store, surprise = FakeSlotStore(), FakeSurpriseBuffer()
    state = tracer.run_wake(
        stream, store=store, surprise=surprise, core=core,
        embedder=FakeEmbedder(), slot_tokens=64, stream_hash="copy")
    info = tracer.sleep_cycle(core, state.written, epochs=COPY_TEST_EPOCHS, seed=0)
    return SimpleNamespace(core=core, pool=tracer.copy_pool(state.written), info=info)


def _wrong_slot_context(pool, target, rng):
    """The same query, but the queried id is prepended with someone else's payload."""
    fid = target.split(": ", 1)[0]
    other_id = rng.choice([fact_id for fact_id, _ in pool if fact_id != fid])
    other_payload = dict(pool)[other_id]
    return f"{fid}: {other_payload}\n{fid}" + tracer.QUERY_PROMPT.format(fact_id=fid)


@requires_torch
def test_prepended_gold_slot_lowers_ce_vs_wrong_slot(copy_trained):
    core, pool = copy_trained.core, copy_trained.pool
    rng = random.Random(11)
    gold_ces, wrong_ces = [], []
    for _ in range(12):
        context, target = tracer.copy_example(pool, rng, max_slots=1)
        gold_ces.append(core.continuation_ce(context, target))
        wrong_ces.append(core.continuation_ce(_wrong_slot_context(pool, target, rng), target))
    gold = sum(gold_ces) / len(gold_ces)
    wrong = sum(wrong_ces) / len(wrong_ces)
    # fixed seed + fixed stream: the margin is stable; keep slack against tiny
    # platform-dependent float differences.
    assert gold < 1.0, (gold, wrong)
    assert gold < wrong - 0.5, (gold, wrong)


@requires_torch
def test_copy_answers_at_least_one_fact(copy_trained):
    core, pool = copy_trained.core, copy_trained.pool
    rng = random.Random(3)
    examples = [tracer.copy_example(pool, rng, max_slots=1) for _ in range(12)]
    hits = [target for context, target in examples if core.answers(context, target)]
    assert hits, "after copy training at least one fact must be answered exactly"


# ---------------------------------------------------------------------------
# torch absence is a skip, never a failure
# ---------------------------------------------------------------------------
def test_run_trace_without_torch_is_a_clean_error(monkeypatch):
    monkeypatch.setattr(tracer, "torch", None)
    with pytest.raises(RuntimeError, match="torch"):
        tracer.run_trace([], arm="dense")
