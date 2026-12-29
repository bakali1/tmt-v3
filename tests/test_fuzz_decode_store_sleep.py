"""Hypothesis fuzz tests for decode, slot store, lifelog formats and sleep.

CPU-only, tiny shapes, deterministic sweeps
(``@settings(max_examples=25, deadline=None)``). torch is optional: the decode
tests call ``pytest.importorskip("torch")`` at test time so the pure-Python
store/format/sleep tests still run on boxes without torch.
"""

from __future__ import annotations

import dataclasses
import math
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (REPO_ROOT / "src",):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st  # noqa: E402

from tmt3.core import decode as decode_mod  # noqa: E402
from tmt3.core.decode import DecodeState  # noqa: E402
from tmt3.core.delta_block import DeltaState  # noqa: E402
from tmt3.core.tmt0_block import TMT0State  # noqa: E402
from tmt3.core.window_attn import WindowKVCache  # noqa: E402
from tmt3.formats import lifelog  # noqa: E402
from tmt3.moe import sleep as moe_sleep  # noqa: E402
from tmt3.store.slot_store import (  # noqa: E402
    RetrievabilityViolation,
    SlotStore,
    StoreCapacityError,
    StoreError,
    SurpriseBuffer,
)


# ---------------------------------------------------------------------------
# shared strategies and helpers
# ---------------------------------------------------------------------------
DIM = 384
UNICODE_ALPHABET = st.characters(
    min_codepoint=0, max_codepoint=0x2FFF, blacklist_categories=("Cs",)
)
UNICODE_TEXT = st.text(alphabet=UNICODE_ALPHABET, max_size=8)
UNICODE_NONEMPTY = st.text(alphabet=UNICODE_ALPHABET, min_size=1, max_size=8)
SHA256_HEX = st.text(alphabet="0123456789abcdef", min_size=64, max_size=64)

FS_SETTINGS = settings(max_examples=25, deadline=None)


def _axis_key(axis: int = 0, scale: float = 1.0) -> list[float]:
    vector = [0.0] * DIM
    vector[int(axis) % DIM] = float(scale)
    return vector


def _unit(vector) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float64)
    return arr / np.linalg.norm(arr)


def _slot_record(**overrides) -> lifelog.SlotRecord:
    values = dict(
        slot_id=7,
        episode_id="ep-0001",
        chunk_idx=0,
        key_vector=_axis_key(7),
        payload_raw_text="the quick brown fox",
        provenance={"source": "chat", "stream_hash": "stream-abc", "step": 12},
        trust_tier="T1",
        role="user",
        created_at_step=12,
        hit_count=0,
        last_used_step=None,
        validated_utility=0.0,
        encoder_version_hash="enc-sha256-abc",
        status="active",
    )
    values.update(overrides)
    return lifelog.SlotRecord(**values)


def _log_event(**overrides) -> lifelog.LifeLogRecord:
    values = dict(step=3, kind="wake", payload={"n_slots": 2})
    values.update(overrides)
    return lifelog.LifeLogRecord(**values)


def _assert_pairs(actual, expected):
    assert [sid for sid, _ in actual] == [sid for sid, _ in expected]
    assert [float(score) for _, score in actual] == pytest.approx(
        [float(score) for _, score in expected], abs=1e-12
    )


def _episode_record(**overrides) -> moe_sleep.EpisodeRecord:
    values = dict(
        slot_id=1,
        stage="T1",
        step=0,
        expert_id=1,
        source="task",
        loss_bpb=1.0,
        surprise_bpb=0.5,
        trust_tier="T2",
        payload_sha256="a" * 64,
    )
    values.update(overrides)
    return moe_sleep.EpisodeRecord(**values)


def _sleep_spec(
    *,
    evidence_tier="T2",
    gate_none=False,
    stage_mismatch=False,
    delta=-0.05,
    prior=None,
    gate_bytes=0,
):
    return {
        "evidence_tier": evidence_tier,
        "gate_none": gate_none,
        "stage_mismatch": stage_mismatch,
        "delta": delta,
        "prior": prior,
        "gate_bytes": gate_bytes,
    }


class _FakeStack:
    """Duck-typed ExpertStack exposing exactly the methods sleep.py calls."""

    def __init__(self, n_experts: int = 1, *, parent_states=None):
        self.n_experts = int(n_experts)
        self._meta = {}
        self._active = {}
        self._weights = {}
        self._parent = dict(parent_states or {})
        self.hotswaps: list[tuple[int, dict]] = []
        for index in range(self.n_experts):
            self._meta[index] = {
                "expert_id": index,
                "status": "active" if index == 0 else "inactive",
                "trust_tier": "T2" if index == 0 else "T0",
                "created_stage": None,
            }
            self._active[index] = index == 0
            self._weights[index] = {"w": float(index + 1)}

    def expert_metadata(self, expert_id: int) -> dict:
        return dict(self._meta[int(expert_id)])

    def set_expert_metadata(self, expert_id: int, **fields) -> None:
        self._meta[int(expert_id)].update(fields)

    def activate_expert(self, expert_id: int, *, task=None) -> None:
        index = int(expert_id)
        if not 0 <= index < self.n_experts:
            raise IndexError(f"expert {expert_id} outside [0, {self.n_experts})")
        self._active[index] = True
        self._meta[index]["status"] = "active"
        if task is not None:
            history = self._meta[index].setdefault("task_history", [])
            if task not in history:
                history.append(task)

    def deactivate_expert(self, expert_id: int) -> None:
        index = int(expert_id)
        if index == 0:
            raise ValueError("the shared expert 0 cannot be deactivated")
        self._active[index] = False
        self._meta[index]["status"] = "inactive"

    def parent_state(self, expert_id: int):
        state = self._parent.get(int(expert_id))
        return None if state is None else dict(state)

    def hotswap_expert_(self, expert_id: int, state):
        index = int(expert_id)
        self.hotswaps.append((index, dict(state)))
        self._weights[index] = dict(state)
        return self

    def active_expert_count(self) -> int:
        return sum(1 for value in self._active.values() if value)

    def is_active(self, expert_id: int) -> bool:
        return bool(self._active[int(expert_id)])

    def weights(self, expert_id: int) -> dict:
        return dict(self._weights[int(expert_id)])


# ---------------------------------------------------------------------------
# decode
# ---------------------------------------------------------------------------
DECODE_ARMS = ("window", "hybrid", "tmt0")
DECODE_D_MODEL = 16
DECODE_N_HEADS = 2
DECODE_N_LAYERS = 4
DECODE_D_FF = 32
DECODE_WINDOW = 3
DECODE_CHUNK = 2
DECODE_SEQ_LEN = 16


def _decode_torch():
    torch = pytest.importorskip("torch")
    if decode_mod.torch is None:
        pytest.skip("tmt3.core.decode was imported without torch")
    return torch


@lru_cache(maxsize=None)
def _decode_model(arm: str, seed: int = 0):
    torch = _decode_torch()
    from tmt3.train import pretrain

    torch.manual_seed(seed)
    cfg = pretrain.PretrainConfig(
        arm=arm,
        d_model=DECODE_D_MODEL,
        n_layers=DECODE_N_LAYERS,
        d_ff=DECODE_D_FF,
        window=DECODE_WINDOW,
        chunk=DECODE_CHUNK,
        seq_len=DECODE_SEQ_LEN,
        batch_size=1,
        extras={"n_heads": DECODE_N_HEADS},
    )
    return pretrain.ArmModel(cfg).eval()


def _decode_ids(torch, batch: int, length: int, seed: int):
    generator = torch.Generator().manual_seed(int(seed))
    return torch.randint(0, 256, (batch, length), generator=generator, dtype=torch.long)


@FS_SETTINGS
@given(
    arm=st.sampled_from(DECODE_ARMS),
    batch=st.integers(min_value=1, max_value=2),
    prompt_len=st.integers(min_value=1, max_value=7),
    steps=st.integers(min_value=1, max_value=3),
    seed=st.integers(min_value=0, max_value=100_000),
)
def test_fuzz_decode_prefill_step_contract_and_immutability(
    arm, batch, prompt_len, steps, seed
):
    torch = _decode_torch()
    model = _decode_model(arm)
    prompt = _decode_ids(torch, batch, prompt_len, seed)
    tail = _decode_ids(torch, batch, steps, seed + 1)
    full = torch.cat((prompt, tail), dim=1)

    with torch.no_grad():
        logits, state = decode_mod.prefill(model, prompt)
        full_logits = model(full)
        logits_again, state_again = decode_mod.prefill(model, prompt)

    assert logits.shape == (batch, prompt_len, 256)
    assert torch.isfinite(logits).all()
    assert torch.allclose(logits, full_logits[:, :prompt_len], atol=1e-4, rtol=0)
    assert torch.equal(logits, logits_again)
    assert state.pos == prompt_len == state_again.pos
    assert len(state) == len(model.blocks) == len(state_again)

    before = [
        tensor.clone()
        for layer in state.layers
        for tensor in vars(layer).values()
        if isinstance(tensor, torch.Tensor)
    ]
    current = state
    for offset in range(steps):
        token = full[:, prompt_len + offset : prompt_len + offset + 1]
        with torch.no_grad():
            step_logits, next_state = decode_mod.step(model, token, current)
        assert step_logits.shape == (batch, 1, 256)
        assert torch.isfinite(step_logits).all()
        assert next_state.pos == prompt_len + offset + 1
        assert torch.allclose(
            step_logits[:, -1], full_logits[:, prompt_len + offset], atol=1e-4, rtol=0
        )
        after = [
            tensor
            for layer in state.layers
            for tensor in vars(layer).values()
            if isinstance(tensor, torch.Tensor)
        ]
        assert len(after) == len(before)
        assert all(torch.equal(old, new) for old, new in zip(before, after))
        current = next_state

    total = prompt_len + steps
    for holder, layer in zip(model.blocks, current.layers):
        if holder.kind == "window":
            assert isinstance(layer, WindowKVCache)
            assert layer.pos == total
            assert layer.length == min(total, DECODE_WINDOW)
            assert layer.length <= DECODE_WINDOW
        elif holder.kind == "delta":
            assert isinstance(layer, DeltaState)
            assert layer.pos == total
        elif holder.kind == "tmt0":
            assert isinstance(layer, TMT0State)
        else:  # pragma: no cover - ArmModel has only the three kinds
            pytest.fail(f"unexpected block kind {holder.kind!r}")


@FS_SETTINGS
@given(
    arm=st.sampled_from(DECODE_ARMS),
    batch=st.integers(min_value=1, max_value=2),
    prompt_len=st.integers(min_value=1, max_value=5),
    max_new=st.integers(min_value=0, max_value=4),
    seed=st.integers(min_value=0, max_value=100_000),
)
def test_fuzz_decode_greedy_decode_matches_step_loop(
    arm, batch, prompt_len, max_new, seed
):
    torch = _decode_torch()
    model = _decode_model(arm)
    prompt = _decode_ids(torch, batch, prompt_len, seed)

    with torch.no_grad():
        first = decode_mod.greedy_decode(model, prompt, max_new)
        second = decode_mod.greedy_decode(model, prompt, max_new)

    assert torch.equal(first, second)
    assert first.shape == (batch, prompt_len + max_new)
    assert torch.equal(first[:, :prompt_len], prompt)

    if max_new == 0:
        assert torch.equal(first, prompt)
    else:
        with torch.no_grad():
            logits, state = decode_mod.prefill(model, prompt)
            next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            pieces = [prompt, next_id]
            for _ in range(max_new - 1):
                logits, state = decode_mod.step(model, next_id, state)
                next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                pieces.append(next_id)
            expected = torch.cat(pieces, dim=1)
        assert torch.equal(first, expected)
        assert state.pos == prompt_len + max_new - 1

    with pytest.raises(ValueError):
        decode_mod.greedy_decode(model, prompt, -1)


@FS_SETTINGS
@given(
    arm=st.sampled_from(("window", "hybrid")),
    batch=st.integers(min_value=1, max_value=2),
    prompt_len=st.integers(min_value=1, max_value=7),
    steps=st.integers(min_value=1, max_value=3),
    seed=st.integers(min_value=0, max_value=100_000),
)
def test_fuzz_decode_serving_matches_value_path_and_ring_is_in_place(
    arm, batch, prompt_len, steps, seed
):
    torch = _decode_torch()
    model = _decode_model(arm)
    prompt = _decode_ids(torch, batch, prompt_len, seed)
    tail = _decode_ids(torch, batch, steps, seed + 17)

    with torch.no_grad():
        ref_logits, ref_state = decode_mod.prefill(model, prompt)
        srv_logits, srv_state = decode_mod.serving_prefill(model, prompt)

    assert torch.equal(ref_logits, srv_logits)
    assert ref_state.pos == srv_state.pos == prompt_len
    window_indices = [
        index for index, holder in enumerate(model.blocks) if holder.kind == "window"
    ]
    assert window_indices
    ring_objects = {}
    for index in window_indices:
        ref_layer = ref_state.layers[index]
        srv_layer = srv_state.layers[index]
        assert isinstance(ref_layer, WindowKVCache) and ref_layer.ring is False
        assert isinstance(srv_layer, WindowKVCache) and srv_layer.ring is True
        assert srv_layer.capacity == DECODE_WINDOW
        assert srv_layer is not ref_layer
        assert srv_layer.k.data_ptr() != ref_layer.k.data_ptr()
        ring_objects[index] = srv_layer

    for offset in range(steps):
        token = tail[:, offset : offset + 1]
        with torch.no_grad():
            ref_logits, ref_state = decode_mod.step(model, token, ref_state)
            srv_logits, srv_state = decode_mod.serving_step(model, token, srv_state)
        assert torch.allclose(ref_logits, srv_logits, atol=1e-4, rtol=0)
        assert ref_state.pos == srv_state.pos == prompt_len + offset + 1
        for index in window_indices:
            ring = srv_state.layers[index]
            assert ring is ring_objects[index]
            assert ring.ring is True and ring.capacity == DECODE_WINDOW
            assert ring.length <= DECODE_WINDOW
            assert ring.length == min(prompt_len + offset + 1, DECODE_WINDOW)
            assert ring.pos == prompt_len + offset + 1


@pytest.mark.parametrize("arm", DECODE_ARMS)
def test_fuzz_decode_boundary_single_token_and_validation(arm):
    torch = _decode_torch()
    model = _decode_model(arm)
    ids = _decode_ids(torch, 1, 1, 11)

    with torch.no_grad():
        logits, state = decode_mod.prefill(model, ids)
        step_logits, next_state = decode_mod.step(model, ids[:, :1], state)
        greedy = decode_mod.greedy_decode(model, ids, 1)
        zero = decode_mod.greedy_decode(model, ids, 0)

    assert logits.shape == (1, 1, 256) and torch.isfinite(logits).all()
    assert state.pos == 1 and len(state) == len(model.blocks)
    assert step_logits.shape == (1, 1, 256) and torch.isfinite(step_logits).all()
    assert next_state.pos == 2
    assert greedy.shape == (1, 2) and torch.equal(greedy[:, :1], ids)
    assert torch.equal(zero, ids)

    assert len(DecodeState()) == 0 and DecodeState().pos == 0
    custom = DecodeState(layers=[1, 2], pos=5)
    assert len(custom) == 2 and custom.pos == 5

    with pytest.raises(ValueError):
        decode_mod.greedy_decode(model, ids, -1)
    with pytest.raises(TypeError):
        decode_mod.prefill(model, "not a tensor")
    with pytest.raises(ValueError):
        decode_mod.prefill(model, torch.zeros(1, dtype=torch.long))
    with pytest.raises(ValueError):
        decode_mod.prefill(model, torch.zeros(1, 1, 1, dtype=torch.long))
    with pytest.raises(ValueError):
        decode_mod.prefill(model, torch.zeros(1, 0, dtype=torch.long))
    with pytest.raises(TypeError):
        decode_mod.prefill(object(), ids)
    with pytest.raises(ValueError):
        decode_mod.step(model, ids.repeat(1, 2), state)
    with pytest.raises(TypeError):
        decode_mod.step(model, ids[:, :1], {"layers": [], "pos": 0})
    with pytest.raises(ValueError):
        decode_mod.step(model, ids[:, :1], DecodeState(layers=[], pos=state.pos))
    with pytest.raises(TypeError):
        decode_mod.step(model, [[1]], state)


# ---------------------------------------------------------------------------
# slot store + surprise buffer
# ---------------------------------------------------------------------------
_slot_spec_st = st.tuples(
    st.sampled_from(lifelog.TRUST_TIERS),
    st.sampled_from(lifelog.ROLES),
    st.sampled_from(lifelog.STATUSES),
    st.integers(min_value=0, max_value=11),
    st.sampled_from([-2.5, -0.5, 0.25, 1.0, 3.0]),
)


def _normalise_slot_spec(tier, role, status, axis, scale):
    if tier == "T0" and status in lifelog.RETRIEVABLE_STATUSES:
        status = "quarantined"
    if role == "assistant_unverified" and tier == "T1":
        tier = "T2"
    return tier, role, status, axis, scale


def _expected_retrievable(record: lifelog.SlotRecord) -> bool:
    return (
        record.status in lifelog.RETRIEVABLE_STATUSES
        and record.trust_tier != "T0"
        and not (
            record.role == "assistant_unverified"
            and record.trust_tier not in ("T2", "T3")
        )
    )


@FS_SETTINGS
@given(
    specs=st.lists(_slot_spec_st, min_size=1, max_size=5),
    query_axis=st.integers(min_value=0, max_value=11),
    query_scale=st.sampled_from([0.5, 2.0]),
    k=st.integers(min_value=1, max_value=6),
)
def test_fuzz_slot_store_append_query_and_iteration_consistency(
    specs, query_axis, query_scale, k
):
    store = SlotStore()
    records = []
    for slot_id, raw in enumerate(specs):
        tier, role, status, axis, scale = _normalise_slot_spec(*raw)
        record = _slot_record(
            slot_id=slot_id,
            episode_id=f"ep-{slot_id}",
            chunk_idx=slot_id % 3,
            key_vector=_axis_key(axis, scale),
            payload_raw_text=f"payload {slot_id}",
            provenance={
                "source": "unit-test",
                "stream_hash": f"sha256:stream-{slot_id}",
                "step": slot_id,
            },
            trust_tier=tier,
            role=role,
            created_at_step=slot_id,
            encoder_version_hash="stand-in:fuzz",
            status=status,
        )
        assert store.append(record) == slot_id
        records.append(record)
        assert len(store) == slot_id + 1
        assert store.high_water_mark == slot_id

    assert len(store) == len(records)
    assert store.get_record(0) == records[0]
    retrievable = [r for r in records if _expected_retrievable(r)]
    assert [sid for sid, _ in store.iter_payloads()] == [r.slot_id for r in retrievable]
    assert [sid for sid, _ in store.iter_payloads(retrievable_only=False)] == [
        r.slot_id for r in records
    ]
    assert [(sid, text) for sid, text in store.iter_payloads()] == [
        (r.slot_id, r.payload_raw_text) for r in retrievable
    ]

    query = _axis_key(query_axis, query_scale)
    query_unit = _unit(query)
    scored = sorted(
        (
            (float(_unit(r.key_vector) @ query_unit), r)
            for r in retrievable
        ),
        key=lambda pair: (-pair[0], pair[1].slot_id),
    )
    expected = scored[:k]
    hits = store.query(query, k=k)
    assert [hit.slot_id for hit in hits] == [r.slot_id for _, r in expected]
    assert [hit.score for hit in hits] == pytest.approx(
        [score for score, _ in expected], abs=1e-9
    )
    for hit, (_, record) in zip(hits, expected):
        assert hit.payload_raw_text == record.payload_raw_text
        assert hit.trust_tier == record.trust_tier
        assert hit.role == record.role
        assert hit.provenance == record.provenance
        assert hit.status == record.status
    assert [hit.slot_id for hit in store.query(query, k=k)] == [
        hit.slot_id for hit in hits
    ]

    audit_scored = sorted(
        ((float(_unit(r.key_vector) @ query_unit), r) for r in records),
        key=lambda pair: (-pair[0], pair[1].slot_id),
    )
    audit_expected = audit_scored[:k]
    audit_hits = store.query(query, k=k, include_non_retrievable=True)
    assert [hit.slot_id for hit in audit_hits] == [
        r.slot_id for _, r in audit_expected
    ]
    assert [hit.score for hit in audit_hits] == pytest.approx(
        [score for score, _ in audit_expected], abs=1e-9
    )

    # append-only: duplicate ids are rejected and nothing changes
    before_len = len(store)
    before_hwm = store.high_water_mark
    with pytest.raises(StoreError):
        store.append(records[0])
    assert len(store) == before_len and store.high_water_mark == before_hwm


@FS_SETTINGS
@given(
    capacity=st.integers(min_value=0, max_value=4),
    insertions=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=5),
            st.floats(
                min_value=-10.0,
                max_value=10.0,
                allow_nan=False,
                allow_infinity=False,
            ),
        ),
        max_size=8,
    ),
    quarantine_ids=st.lists(st.integers(min_value=0, max_value=5), max_size=3),
)
def test_fuzz_surprise_buffer_top_capacity_and_quarantine(
    capacity, insertions, quarantine_ids
):
    buffer = SurpriseBuffer(capacity=capacity)
    scores: dict[int, float] = {}
    for slot_id, raw_score in insertions:
        score = float(raw_score)
        buffer.add(slot_id, score)
        old = scores.get(slot_id)
        if old is None or score > old:
            scores[slot_id] = score
    expected = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:capacity]
    items = buffer.items()
    _assert_pairs(items, expected)
    assert len(buffer) == len(expected)
    assert buffer.items() == items
    with pytest.raises(ValueError):
        buffer.add(0, float("nan"))
    with pytest.raises(ValueError):
        buffer.add(0, float("inf"))

    store = SlotStore()
    for slot_id in range(6):
        store.append(
            _slot_record(
                slot_id=slot_id,
                key_vector=_axis_key(slot_id),
                payload_raw_text=f"payload {slot_id}",
            )
        )
    attached = SurpriseBuffer(capacity=6, store=store)
    attached_scores: dict[int, float] = {}
    for slot_id, raw_score in insertions:
        score = float(raw_score)
        attached.add(slot_id, score)
        old = attached_scores.get(slot_id)
        if old is None or score > old:
            attached_scores[slot_id] = score
    quarantined = set(quarantine_ids)
    store.quarantine(sorted(quarantined))
    filtered = sorted(
        ((sid, score) for sid, score in attached_scores.items() if sid not in quarantined),
        key=lambda pair: (-pair[1], pair[0]),
    )
    attached_items = attached.items()
    _assert_pairs(attached_items, filtered[:6])
    for slot_id in quarantined:
        attached.add(slot_id, 1e6)
    assert attached.items() == attached_items
    assert attached.items() == attached.items()


def test_slot_store_validation_role_split_and_audit():
    empty = SlotStore()
    assert len(empty) == 0 and empty.high_water_mark == -1
    assert empty.query(_axis_key(0)) == []
    assert list(empty.iter_payloads()) == []
    with pytest.raises(StoreError):
        empty.get_record(0)

    for bad in (-1, True, 1.5, "1"):
        with pytest.raises(StoreError):
            SlotStore(max_slots=bad)
    for bad in (0, True, 1.5, "8"):
        with pytest.raises(StoreError):
            SlotStore(key_dim=bad)

    store = SlotStore()
    with pytest.raises(StoreError):
        store.append("not a record")
    with pytest.raises(StoreError):
        store.append(_slot_record(key_vector=[1.0] * (DIM - 1)))
    with pytest.raises(StoreError):
        store.append(_slot_record(key_vector="not a vector"))
    with pytest.raises(StoreError):
        store.append(_slot_record(key_vector=[0.0] * DIM))
    with pytest.raises(ValueError):
        store.append(_slot_record(key_vector=[float("nan")] * DIM))
    with pytest.raises(lifelog.SlotValidationError):
        store.append(_slot_record(trust_tier="T9"))
    assert len(store) == 0 and store.high_water_mark == -1

    with pytest.raises(RetrievabilityViolation):
        store.append(_slot_record(slot_id=10, trust_tier="T0", role="user", status="active"))
    with pytest.raises(RetrievabilityViolation):
        store.append(
            _slot_record(
                slot_id=11,
                trust_tier="T0",
                role="assistant_unverified",
                status="active",
            )
        )
    with pytest.raises(RetrievabilityViolation):
        store.append(
            _slot_record(
                slot_id=12,
                trust_tier="T1",
                role="assistant_unverified",
                status="active",
            )
        )
    assert len(store) == 0

    t0 = _slot_record(
        slot_id=20,
        trust_tier="T0",
        role="assistant_unverified",
        status="quarantined",
        key_vector=_axis_key(20),
    )
    assert store.append(t0) == 20
    assert len(store) == 1 and store.high_water_mark == 20
    assert store.is_quarantined(20) is True
    assert store.quarantine([20]) == 0
    assert store.query(_axis_key(20)) == []
    assert list(store.iter_payloads()) == []
    audit = store.query(_axis_key(20), include_non_retrievable=True)
    assert [hit.slot_id for hit in audit] == [20]
    assert audit[0].status == "quarantined"
    assert list(store.iter_payloads(retrievable_only=False)) == [
        (20, t0.payload_raw_text)
    ]
    assert store.get_record(20) == t0

    r1 = _slot_record(slot_id=5, key_vector=_axis_key(5))
    assert store.append(r1) == 5
    assert store.high_water_mark == 20
    with pytest.raises(StoreError):
        store.append(_slot_record(slot_id=5, key_vector=_axis_key(6)))
    r2 = _slot_record(slot_id=2, key_vector=_axis_key(6))
    assert store.append(r2) == 2
    assert store.high_water_mark == 20
    assert [hit.slot_id for hit in store.query(_axis_key(5), k=2)] == [5, 2]

    with pytest.raises(StoreError):
        store.quarantine([5, 999])
    assert store.is_quarantined(5) is False
    assert [hit.slot_id for hit in store.query(_axis_key(5), k=2)] == [5, 2]
    assert store.quarantine([5, 5]) == 1
    assert store.is_quarantined(5) is True
    assert store.quarantine([5]) == 0
    assert [sid for sid, _ in store.iter_payloads()] == [2]
    assert [sid for sid, _ in store.iter_payloads(retrievable_only=False)] == [20, 5, 2]
    assert [hit.slot_id for hit in store.query(_axis_key(6), k=5)] == [2]
    audit_hits = store.query(_axis_key(5), k=5, include_non_retrievable=True)
    assert [hit.slot_id for hit in audit_hits] == [5, 2, 20]
    assert audit_hits[-1].status == "quarantined"

    for bad_k in (0, -1, True, "2", 1.0):
        with pytest.raises(StoreError):
            store.query(_axis_key(0), k=bad_k)
    for bad_vec in (
        [0.0] * DIM,
        [1.0] * (DIM - 1),
        [float("nan")] + [0.0] * (DIM - 1),
        [float("inf")] + [0.0] * (DIM - 1),
    ):
        with pytest.raises(StoreError):
            store.query(bad_vec)


def test_slot_store_capacity_no_eviction_and_persistence_roundtrip():
    zero = SlotStore(max_slots=0)
    with pytest.raises(StoreCapacityError) as excinfo:
        zero.append(_slot_record(slot_id=0))
    assert isinstance(excinfo.value, StoreError)
    assert "max_slots=0" in str(excinfo.value)
    assert len(zero) == 0 and zero.high_water_mark == -1

    store = SlotStore(max_slots=2)
    records = [
        _slot_record(
            slot_id=0,
            key_vector=_axis_key(0),
            payload_raw_text="alpha",
            trust_tier="T1",
            role="user",
            status="active",
        ),
        _slot_record(
            slot_id=1,
            key_vector=_axis_key(1),
            payload_raw_text="beta",
            trust_tier="T2",
            role="external",
            status="active",
        ),
    ]
    for record in records:
        assert store.append(record) == record.slot_id
    with pytest.raises(StoreCapacityError):
        store.append(_slot_record(slot_id=2, key_vector=_axis_key(2)))
    assert len(store) == 2 and store.high_water_mark == 1
    assert [hit.slot_id for hit in store.query(_axis_key(0), k=5)] == [0, 1]

    lines = [record.to_json() for record in records]
    assert all("\n" not in line and "\r" not in line for line in lines)
    restored = SlotStore(max_slots=3)
    for line in "\n".join(lines).splitlines():
        restored.append(lifelog.SlotRecord.from_json(line))
    assert len(restored) == len(store)
    assert restored.high_water_mark == store.high_water_mark
    assert list(restored.iter_payloads()) == list(store.iter_payloads())
    assert list(restored.iter_payloads(retrievable_only=False)) == list(
        store.iter_payloads(retrievable_only=False)
    )
    for axis in range(2):
        query = _axis_key(axis)
        left = store.query(query, k=2)
        right = restored.query(query, k=2)
        assert [hit.slot_id for hit in left] == [hit.slot_id for hit in right]
        assert [hit.score for hit in left] == pytest.approx(
            [hit.score for hit in right], abs=1e-12
        )
        assert [hit.payload_raw_text for hit in left] == [
            hit.payload_raw_text for hit in right
        ]
    with pytest.raises(StoreError):
        restored.append(records[0])
    assert restored.get_record(0) == records[0]


def test_surprise_buffer_validation_and_edge_cases():
    with pytest.raises(ValueError):
        SurpriseBuffer(capacity=-1)
    with pytest.raises(ValueError):
        SurpriseBuffer(capacity=True)
    with pytest.raises(ValueError):
        SurpriseBuffer(capacity=1.5)
    with pytest.raises(ValueError):
        SurpriseBuffer(capacity="3")
    with pytest.raises(TypeError):
        SurpriseBuffer(capacity=3, store=object())

    buffer = SurpriseBuffer(capacity=2)
    with pytest.raises(TypeError):
        buffer.attach_store(object())
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            buffer.add(1, bad)
    assert buffer.items() == []
    buffer.add(1, 1.0)
    buffer.add(2, 2.0)
    buffer.add(3, 0.5)
    assert buffer.items() == [(2, 2.0), (1, 1.0)]
    buffer.add(1, 0.5)
    assert buffer.items() == [(2, 2.0), (1, 1.0)]
    buffer.add(1, 3.0)
    assert buffer.items() == [(1, 3.0), (2, 2.0)]
    buffer.mark_quarantined(1)
    assert buffer.items() == [(2, 2.0)]
    buffer.add(1, 10.0)
    assert buffer.items() == [(2, 2.0)]
    assert len(buffer) == 1

    zero = SurpriseBuffer(capacity=0)
    zero.add(1, 1.0)
    assert zero.items() == [] and len(zero) == 0
    explicit = SurpriseBuffer(capacity=4)
    explicit.add(5, 1.0)
    explicit.mark_quarantined(5)
    explicit.add(5, 2.0)
    assert explicit.items() == []


# ---------------------------------------------------------------------------
# lifelog formats
# ---------------------------------------------------------------------------
_EXTRA_PROVENANCE = st.one_of(
    st.none(), st.integers(min_value=-5, max_value=5), UNICODE_TEXT
)


@FS_SETTINGS
@given(
    slot_id=st.integers(min_value=0, max_value=1_000_000),
    chunk_idx=st.integers(min_value=0, max_value=10),
    episode_id=UNICODE_NONEMPTY,
    payload=st.text(alphabet=UNICODE_ALPHABET, max_size=10),
    source=UNICODE_NONEMPTY,
    stream_hash=UNICODE_NONEMPTY,
    step=st.integers(min_value=0, max_value=1000),
    extra=_EXTRA_PROVENANCE,
    key_scalar=st.floats(
        min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False
    ),
    trust_tier=st.sampled_from(lifelog.TRUST_TIERS),
    role=st.sampled_from(lifelog.ROLES),
    status=st.sampled_from(lifelog.STATUSES),
    created_at_step=st.integers(min_value=0, max_value=1000),
    hit_count=st.integers(min_value=0, max_value=1000),
    last_used_step=st.one_of(st.none(), st.integers(min_value=0, max_value=1000)),
    validated_utility=st.floats(
        min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
)
def test_fuzz_lifelog_slot_record_roundtrip_unicode_control(
    slot_id,
    chunk_idx,
    episode_id,
    payload,
    source,
    stream_hash,
    step,
    extra,
    key_scalar,
    trust_tier,
    role,
    status,
    created_at_step,
    hit_count,
    last_used_step,
    validated_utility,
):
    if trust_tier == "T0" and status == "active":
        status = "quarantined"
    if role == "assistant_unverified" and trust_tier == "T1":
        trust_tier = "T2"
    record = _slot_record(
        slot_id=slot_id,
        chunk_idx=chunk_idx,
        episode_id=episode_id,
        key_vector=[key_scalar] * DIM,
        payload_raw_text=payload,
        provenance={
            "source": source,
            "stream_hash": stream_hash,
            "step": step,
            "extra": extra,
        },
        trust_tier=trust_tier,
        role=role,
        status=status,
        created_at_step=created_at_step,
        hit_count=hit_count,
        last_used_step=last_used_step,
        validated_utility=validated_utility,
        encoder_version_hash="stand-in:fuzz",
    )
    record.validate()
    text = record.to_json()
    assert text == record.to_json()
    assert "\n" not in text and "\r" not in text
    restored = lifelog.SlotRecord.from_json(text)
    assert restored == record
    assert restored.to_dict() == record.to_dict()
    assert lifelog.SlotRecord.from_dict(record.to_dict()) == record
    expected_retrievable = trust_tier != "T0" and status == "active"
    assert restored.is_retrievable is expected_retrievable


@FS_SETTINGS
@given(
    step=st.integers(min_value=0, max_value=1000),
    kind=UNICODE_NONEMPTY,
    payload=st.dictionaries(
        keys=st.text(min_size=1, max_size=5, alphabet="abcXYZ_ -é漢"),
        values=st.one_of(
            st.none(),
            st.booleans(),
            st.integers(min_value=-1000, max_value=1000),
            st.sampled_from([0.5, -1.25, 2.0]),
            UNICODE_TEXT,
            st.lists(st.integers(min_value=-10, max_value=10), max_size=3),
        ),
        max_size=4,
    ),
)
def test_fuzz_lifelog_record_roundtrip_unicode_control(step, kind, payload):
    record = lifelog.LifeLogRecord(step=step, kind=kind, payload=payload)
    record.validate()
    text = record.to_json()
    assert text == record.to_json()
    assert "\n" not in text and "\r" not in text
    restored = lifelog.LifeLogRecord.from_json(text)
    assert restored == record
    assert restored.payload == payload
    assert lifelog.LifeLogRecord.from_dict(record.to_dict()) == record


def _reference_core_tokens(text: str) -> int:
    total = 0
    for piece in re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE):
        if piece[0].isalnum() or piece[0] == "_":
            total += max(1, (len(piece.encode("utf-8")) + 3) // 4)
        else:
            total += 1
    return total


@FS_SETTINGS
@given(text=st.text(alphabet=UNICODE_ALPHABET, max_size=20), k=st.integers(0, 10))
def test_fuzz_lifelog_count_core_tokens(text, k):
    assert lifelog.count_core_tokens("") == 0
    assert lifelog.count_core_tokens(text) == _reference_core_tokens(text)
    assert lifelog.count_core_tokens(text) == lifelog.count_core_tokens(text)
    assert lifelog.count_core_tokens(text, tokenizer=lambda value: [1] * k) == k

    class Encoder:
        def encode(self, value):
            return [0] * k

    assert lifelog.count_core_tokens("x", tokenizer=Encoder()) == k


def test_fuzz_lifelog_schema_rejections():
    good = _slot_record()
    good_event = _log_event()
    good_text = good.to_json()
    event_text = good_event.to_json()

    for bad in ("{not json", "", "   ", good_text[:-1], good_text[:-5]):
        with pytest.raises(lifelog.LifeLogFormatError):
            lifelog.SlotRecord.from_json(bad)
    for bad in ("{not json", "", "   ", event_text[:-1], event_text[:-5]):
        with pytest.raises(lifelog.LifeLogFormatError):
            lifelog.LifeLogRecord.from_json(bad)
    with pytest.raises(lifelog.LifeLogFormatError):
        lifelog.SlotRecord.from_json(123)
    with pytest.raises(lifelog.LifeLogFormatError):
        lifelog.LifeLogRecord.from_json(42)
    for raw in ("[]", '"text"', "null", "123"):
        with pytest.raises(lifelog.LifeLogFormatError):
            lifelog.SlotRecord.from_json(raw)
        with pytest.raises(lifelog.LifeLogFormatError):
            lifelog.LifeLogRecord.from_json(raw)

    for name in [field.name for field in dataclasses.fields(lifelog.SlotRecord)]:
        data = good.to_dict()
        del data[name]
        with pytest.raises(lifelog.MissingFieldError):
            lifelog.SlotRecord.from_dict(data)
    for name in [field.name for field in dataclasses.fields(lifelog.LifeLogRecord)]:
        data = good_event.to_dict()
        del data[name]
        with pytest.raises(lifelog.MissingFieldError):
            lifelog.LifeLogRecord.from_dict(data)

    data = good.to_dict()
    data["trustTier"] = "T1"
    with pytest.raises(lifelog.UnknownFieldError):
        lifelog.SlotRecord.from_dict(data)
    data = good_event.to_dict()
    data["extra"] = 1
    with pytest.raises(lifelog.UnknownFieldError):
        lifelog.LifeLogRecord.from_dict(data)

    for version in (True, False, 0, 2, 999, "1"):
        data = good.to_dict()
        data["format_version"] = version
        with pytest.raises(lifelog.FormatVersionError):
            lifelog.SlotRecord.from_dict(data)
        data = good_event.to_dict()
        data["format_version"] = version
        with pytest.raises(lifelog.FormatVersionError):
            lifelog.LifeLogRecord.from_dict(data)
    with pytest.raises(lifelog.FormatVersionError):
        _slot_record(format_version=999).to_json()
    with pytest.raises(lifelog.FormatVersionError):
        _log_event(format_version=999).to_json()

    long_payload = " ".join(["aa"] * (lifelog.MAX_PAYLOAD_TOKENS + 1))
    bad_slots = [
        ({"slot_id": -1}, lifelog.SlotValidationError),
        ({"slot_id": True}, lifelog.SlotValidationError),
        ({"slot_id": "1"}, lifelog.SlotValidationError),
        ({"episode_id": ""}, lifelog.SlotValidationError),
        ({"episode_id": 12}, lifelog.SlotValidationError),
        ({"chunk_idx": -1}, lifelog.SlotValidationError),
        ({"chunk_idx": True}, lifelog.SlotValidationError),
        ({"key_vector": [0.0] * (DIM - 1)}, lifelog.SlotValidationError),
        ({"key_vector": [0.0] * (DIM + 1)}, lifelog.SlotValidationError),
        ({"key_vector": "not a vector"}, lifelog.SlotValidationError),
        ({"key_vector": [True] + [0.0] * (DIM - 1)}, lifelog.SlotValidationError),
        ({"key_vector": [float("nan")] + [0.0] * (DIM - 1)}, lifelog.SlotValidationError),
        ({"key_vector": [float("inf")] + [0.0] * (DIM - 1)}, lifelog.SlotValidationError),
        ({"payload_raw_text": 123}, lifelog.SlotValidationError),
        ({"payload_raw_text": long_payload}, lifelog.SlotValidationError),
        ({"provenance": None}, lifelog.SlotValidationError),
        ({"provenance": {"source": "chat", "step": 1}}, lifelog.SlotValidationError),
        (
            {"provenance": {"source": "", "stream_hash": "h", "step": 0}},
            lifelog.SlotValidationError,
        ),
        (
            {"provenance": {"source": "s", "stream_hash": "h", "step": -1}},
            lifelog.SlotValidationError,
        ),
        (
            {"provenance": {"source": "s", "stream_hash": "h", "step": True}},
            lifelog.SlotValidationError,
        ),
        ({"trust_tier": "T9"}, lifelog.SlotValidationError),
        ({"role": "system"}, lifelog.SlotValidationError),
        ({"created_at_step": -1}, lifelog.SlotValidationError),
        ({"created_at_step": True}, lifelog.SlotValidationError),
        ({"hit_count": -1}, lifelog.SlotValidationError),
        ({"hit_count": True}, lifelog.SlotValidationError),
        ({"last_used_step": -1}, lifelog.SlotValidationError),
        ({"last_used_step": True}, lifelog.SlotValidationError),
        ({"validated_utility": float("nan")}, lifelog.SlotValidationError),
        ({"validated_utility": float("inf")}, lifelog.SlotValidationError),
        ({"validated_utility": True}, lifelog.SlotValidationError),
        ({"validated_utility": "x"}, lifelog.SlotValidationError),
        ({"encoder_version_hash": ""}, lifelog.SlotValidationError),
        ({"status": "bogus"}, lifelog.SlotValidationError),
        ({"trust_tier": "T0", "status": "active"}, lifelog.RetrievabilityViolation),
        (
            {"role": "assistant_unverified", "trust_tier": "T1", "status": "active"},
            lifelog.RetrievabilityViolation,
        ),
    ]
    for overrides, error in bad_slots:
        with pytest.raises(error):
            _slot_record(**overrides).to_json()

    assert lifelog.SlotRecord.from_json(
        _slot_record(payload_raw_text="").to_json()
    ).payload_raw_text == ""

    bad_events = [
        ({"step": -1}, lifelog.SlotValidationError),
        ({"step": True}, lifelog.SlotValidationError),
        ({"kind": ""}, lifelog.SlotValidationError),
        ({"kind": 123}, lifelog.SlotValidationError),
        ({"payload": []}, lifelog.SlotValidationError),
        ({"payload": "text"}, lifelog.SlotValidationError),
    ]
    for overrides, error in bad_events:
        with pytest.raises(error):
            _log_event(**overrides).to_json()

    data = _slot_record(
        trust_tier="T0", role="assistant_unverified", status="quarantined"
    ).to_dict()
    data["status"] = "active"
    with pytest.raises(lifelog.RetrievabilityViolation):
        lifelog.SlotRecord.from_dict(data)


# ---------------------------------------------------------------------------
# sleep consolidation
# ---------------------------------------------------------------------------
_SLEEP_SPEC_ST = st.fixed_dictionaries(
    {
        "evidence_tier": st.one_of(
            st.none(), st.sampled_from(list(lifelog.TRUST_TIERS))
        ),
        "gate_none": st.booleans(),
        "stage_mismatch": st.booleans(),
        "delta": st.sampled_from([-0.05, -0.02, -0.01, 0.0, 0.02]),
        "prior": st.one_of(
            st.none(),
            st.dictionaries(
                keys=st.sampled_from(["T0", "T1"]),
                values=st.sampled_from([-0.02, 0.0, 0.05]),
                max_size=2,
            ),
        ),
        "gate_bytes": st.sampled_from([0, 5, 100]),
    }
)


@FS_SETTINGS
@given(
    slot_id=st.integers(min_value=0, max_value=1000),
    stage=UNICODE_NONEMPTY,
    source=UNICODE_NONEMPTY,
    step=st.integers(min_value=0, max_value=1000),
    expert_id=st.integers(min_value=0, max_value=20),
    loss_bpb=st.floats(
        min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
    surprise_bpb=st.floats(
        min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
    trust_tier=st.sampled_from(lifelog.TRUST_TIERS),
    payload_sha256=SHA256_HEX,
    status=st.sampled_from(["active", "quarantined"]),
)
def test_fuzz_sleep_episode_record_roundtrip(
    slot_id,
    stage,
    source,
    step,
    expert_id,
    loss_bpb,
    surprise_bpb,
    trust_tier,
    payload_sha256,
    status,
):
    record = moe_sleep.EpisodeRecord(
        slot_id=slot_id,
        stage=stage,
        step=step,
        expert_id=expert_id,
        source=source,
        loss_bpb=loss_bpb,
        surprise_bpb=surprise_bpb,
        trust_tier=trust_tier,
        payload_sha256=payload_sha256,
        status=status,
    )
    record.validate()
    first = record.to_dict()
    second = record.to_dict()
    assert first == second
    assert first["slot_id"] == slot_id and type(first["slot_id"]) is int
    assert first["step"] == step and first["expert_id"] == expert_id
    assert first["loss_bpb"] == float(loss_bpb)
    assert first["surprise_bpb"] == float(surprise_bpb)
    assert first["stage"] == stage and first["source"] == source
    restored = moe_sleep.EpisodeRecord(**first)
    assert restored == record
    assert restored.validate() is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.slot_id = slot_id + 1  # frozen dataclass


_EPISODE_SPEC_ST = st.fixed_dictionaries(
    {
        "stage": st.sampled_from(["T1", "T2", "T3"]),
        "step": st.integers(min_value=0, max_value=100),
        "expert_id": st.integers(min_value=0, max_value=4),
        "source": UNICODE_NONEMPTY,
        "loss_bpb": st.sampled_from([0.5, 1.0, 2.0]),
        "surprise_bpb": st.sampled_from([0.0, 0.25, 1.5]),
        "tier": st.sampled_from(lifelog.TRUST_TIERS),
        "sha": SHA256_HEX,
    }
)


@FS_SETTINGS
@given(
    specs=st.lists(_EPISODE_SPEC_ST, min_size=1, max_size=5),
    quarantine_count=st.integers(min_value=0, max_value=5),
    stage_filter=st.sampled_from(["T1", "T2", "T3"]),
    expert_filter=st.integers(min_value=0, max_value=4),
)
def test_fuzz_sleep_episodic_store_append_filter_quarantine(
    specs, quarantine_count, stage_filter, expert_filter
):
    store = moe_sleep.EpisodicSlotStore(max_slots=10)
    assert store.high_water_mark == -1 and len(store) == 0
    assert store.best_trust_tier([]) is None

    ids = []
    for index, spec in enumerate(specs):
        slot_id = store.add(
            stage=spec["stage"],
            step=spec["step"],
            expert_id=spec["expert_id"],
            source=spec["source"],
            loss_bpb=spec["loss_bpb"],
            surprise_bpb=spec["surprise_bpb"],
            trust_tier=spec["tier"],
            payload_sha256=spec["sha"],
        )
        ids.append(slot_id)
        assert slot_id == index
        assert store.high_water_mark == index
        assert len(store) == index + 1

    all_records = store.records()
    assert [record.slot_id for record in all_records] == ids
    assert [
        record.slot_id for record in store.records(stage=stage_filter)
    ] == [r.slot_id for r in all_records if r.stage == stage_filter]
    assert [
        record.slot_id for record in store.records(expert_id=expert_filter)
    ] == [r.slot_id for r in all_records if r.expert_id == expert_filter]
    assert store.records(status="active") == all_records
    assert store.records(status="quarantined") == []
    assert store.best_trust_tier(all_records) == max(
        (r.trust_tier for r in all_records),
        key=lambda tier: moe_sleep.TRUST_RANK[tier],
    )

    chosen = ids[: min(quarantine_count, len(ids))]
    assert store.quarantine(chosen) == len(set(chosen))
    assert store.quarantine(chosen) == 0
    chosen_set = set(chosen)
    for record in store.records():
        expected = "quarantined" if record.slot_id in chosen_set else "active"
        assert record.status == expected
    assert [
        record.slot_id for record in store.records(status="quarantined")
    ] == [sid for sid in ids if sid in chosen_set]
    assert [
        record.slot_id for record in store.records(status="active")
    ] == [sid for sid in ids if sid not in chosen_set]


@FS_SETTINGS
@given(
    min_tier=st.sampled_from(lifelog.TRUST_TIERS),
    promote_delta=st.sampled_from([0.001, 0.01, 0.1, 0.5]),
    regression_tol=st.sampled_from([0.0, 0.01, 0.1]),
    max_promotions=st.integers(min_value=0, max_value=3),
    max_rollbacks=st.integers(min_value=0, max_value=3),
    max_candidates=st.integers(min_value=0, max_value=4),
    max_gate_bytes=st.integers(min_value=0, max_value=10),
)
def test_fuzz_sleep_config_contract(
    min_tier,
    promote_delta,
    regression_tol,
    max_promotions,
    max_rollbacks,
    max_candidates,
    max_gate_bytes,
):
    config = moe_sleep.SleepConfig(
        min_trust_tier=min_tier,
        promote_delta_bpb=promote_delta,
        regression_tol_bpb=regression_tol,
        max_promotions=max_promotions,
        max_rollbacks=max_rollbacks,
        max_candidates=max_candidates,
        max_gate_bytes=max_gate_bytes,
    )
    assert config.min_trust_tier == min_tier
    assert config.promote_delta_bpb == promote_delta
    assert config.regression_tol_bpb == regression_tol
    assert config.max_promotions == max_promotions
    assert config.max_rollbacks == max_rollbacks
    assert config.max_candidates == max_candidates
    assert config.max_gate_bytes == max_gate_bytes
    assert config == moe_sleep.SleepConfig(
        min_trust_tier=min_tier,
        promote_delta_bpb=promote_delta,
        regression_tol_bpb=regression_tol,
        max_promotions=max_promotions,
        max_rollbacks=max_rollbacks,
        max_candidates=max_candidates,
        max_gate_bytes=max_gate_bytes,
    )


@FS_SETTINGS
@given(
    decisions=st.lists(
        st.sampled_from(
            ["promoted", "rolled_back", "quarantined", "deferred", "unknown"]
        ),
        max_size=6,
    ),
    statuses=st.dictionaries(
        keys=st.sampled_from(["0", "1", "2", "10", "11"]),
        values=st.sampled_from(
            ["spawned", "deferred", "promoted", "rolled_back", "quarantined", "inactive"]
        ),
        max_size=4,
    ),
    active_count=st.integers(min_value=0, max_value=10),
)
def test_fuzz_sleep_report_counts_and_to_dict(decisions, statuses, active_count):
    verdicts = [
        {"expert_id": index, "decision": decision}
        for index, decision in enumerate(decisions)
    ]
    candidate_statuses = {
        key: {"status": value} for key, value in statuses.items()
    }
    report = moe_sleep.SleepReport(
        stage="T2",
        verdicts=verdicts,
        candidate_statuses=candidate_statuses,
        active_count=active_count,
    )
    counts = report.counts()
    assert set(counts) == {"promoted", "rolled_back", "quarantined", "deferred"}
    for decision in counts:
        assert counts[decision] == sum(1 for d in decisions if d == decision)
    expected_statuses: dict[str, int] = {}
    for value in statuses.values():
        expected_statuses[value] = expected_statuses.get(value, 0) + 1
    assert report.status_counts() == expected_statuses
    as_dict = report.to_dict()
    assert as_dict["stage"] == "T2"
    assert as_dict["counts"] == counts
    assert as_dict["status_counts"] == expected_statuses
    assert as_dict["active_count"] == active_count
    assert as_dict["promoted_count"] == expected_statuses.get("promoted", 0)
    assert as_dict["deferred_count"] == expected_statuses.get("deferred", 0)
    assert as_dict["quarantined_count"] == expected_statuses.get("quarantined", 0)
    assert as_dict["rolled_back_count"] == expected_statuses.get("rolled_back", 0)
    assert list(as_dict["candidate_statuses"]) == [
        str(key) for key in sorted(int(key) for key in statuses)
    ]
    assert as_dict["verdicts"] == verdicts
    assert report.to_dict() == as_dict

    empty = moe_sleep.SleepReport(stage="T1")
    assert empty.counts() == {
        "promoted": 0,
        "rolled_back": 0,
        "quarantined": 0,
        "deferred": 0,
    }
    assert empty.status_counts() == {}
    assert empty.to_dict()["active_count"] == 0
    assert empty.to_dict()["verdicts"] == []


def _build_sleep_scenario(specs):
    n_experts = len(specs) + 1
    parent_states = {e: {"w": float(10000 + e)} for e in range(1, n_experts)}
    stack = _FakeStack(n_experts, parent_states=parent_states)
    store = moe_sleep.EpisodicSlotStore(max_slots=1000)
    for expert, spec in enumerate(specs, start=1):
        stack.activate_expert(expert)
        stack.set_expert_metadata(
            expert, status="spawned", trust_tier="T1", created_stage="T1"
        )
        stack._weights[expert] = {"w": float(20000 + expert)}
        tier = spec["evidence_tier"]
        if tier is not None:
            store.add(
                stage="T1",
                step=expert,
                expert_id=expert,
                source="task",
                loss_bpb=1.0,
                surprise_bpb=0.5,
                trust_tier=tier,
                payload_sha256=f"{expert:064x}",
            )
    return stack, store


def _run_sleep_scenario(specs, config):
    stack, store = _build_sleep_scenario(specs)
    initial_slots = {
        expert: [r.slot_id for r in store.records(expert_id=expert)]
        for expert in range(1, len(specs) + 1)
    }
    initial_weights = {
        expert: stack.weights(expert) for expert in range(1, len(specs) + 1)
    }
    initial_active = {
        expert: stack.is_active(expert) for expert in range(0, len(specs) + 1)
    }
    calls: list[tuple[int, str]] = []

    def gate(expert: int, stage: str):
        calls.append((expert, stage))
        spec = specs[expert - 1]
        if spec["gate_none"]:
            return None
        if spec["stage_mismatch"]:
            return {
                "stage_mismatch": True,
                "candidate_stage": "T0",
                "delta_bpb": -1.0,
                "prior_delta_bpb": {},
                "gate_bytes": 0,
            }
        prior = spec["prior"]
        return {
            "delta_bpb": spec["delta"],
            "prior_delta_bpb": {} if prior is None else dict(prior),
            "gate_bytes": spec["gate_bytes"],
        }

    consolidator = moe_sleep.SleepConsolidator(stack, store, config)
    report = consolidator.run("T1", gate)
    return (
        stack,
        store,
        report,
        calls,
        initial_slots,
        initial_weights,
        initial_active,
    )


@FS_SETTINGS
@given(
    specs=st.lists(_SLEEP_SPEC_ST, min_size=0, max_size=3),
    max_promotions=st.integers(min_value=0, max_value=2),
    max_rollbacks=st.integers(min_value=0, max_value=2),
    max_candidates=st.integers(min_value=0, max_value=4),
    max_gate_bytes=st.integers(min_value=0, max_value=400),
)
def test_fuzz_sleep_consolidator_outcomes_and_determinism(
    specs, max_promotions, max_rollbacks, max_candidates, max_gate_bytes
):
    config = moe_sleep.SleepConfig(
        min_trust_tier="T2",
        promote_delta_bpb=0.01,
        regression_tol_bpb=0.0,
        max_promotions=max_promotions,
        max_rollbacks=max_rollbacks,
        max_candidates=max_candidates,
        max_gate_bytes=max_gate_bytes,
    )
    (
        stack,
        store,
        report,
        calls,
        initial_slots,
        initial_weights,
        initial_active,
    ) = _run_sleep_scenario(specs, config)
    n_experts = len(specs)
    candidate_ids = list(range(1, n_experts + 1))
    expected_candidates = candidate_ids[:max_candidates]

    assert report.stage == "T1"
    call_experts = [expert for expert, _ in calls]
    assert all(stage == "T1" for _, stage in calls)
    assert call_experts == sorted(call_experts)
    assert len(call_experts) == len(set(call_experts))
    assert set(call_experts) <= set(expected_candidates)
    for expert in call_experts:
        assert specs[expert - 1]["evidence_tier"] in ("T2", "T3")
    assert [v["expert_id"] for v in report.verdicts] == expected_candidates

    for verdict in report.verdicts:
        expert = verdict["expert_id"]
        decision = verdict["decision"]
        assert decision in ("promoted", "rolled_back", "quarantined", "deferred")
        meta = stack.expert_metadata(expert)
        assert meta["status"] == decision
        assert verdict["status"] == decision
        evidence_slots = initial_slots[expert]
        current_records = {
            record.slot_id: record for record in store.records(expert_id=expert)
        }
        assert set(verdict["evidence_slots"]) == set(evidence_slots)
        if decision in ("quarantined", "rolled_back"):
            assert stack.is_active(expert) is False
            for slot_id in evidence_slots:
                assert current_records[slot_id].status == "quarantined"
            assert meta.get("sleep_reason") is not None
        else:
            assert stack.is_active(expert) is initial_active[expert] is True
            for slot_id in evidence_slots:
                assert current_records[slot_id].status == "active"
            assert stack.weights(expert) == initial_weights[expert]
            assert meta.get("sleep_reason") is not None
        if decision == "promoted":
            assert meta.get("trust_tier") == "T2"
            assert stack.weights(expert) == initial_weights[expert]
        elif decision == "rolled_back":
            assert stack.weights(expert) == {"w": float(10000 + expert)}
            assert any(swapped == expert for swapped, _ in stack.hotswaps)
        elif decision == "quarantined":
            assert stack.weights(expert) == initial_weights[expert]

    for expert in candidate_ids:
        if expert not in expected_candidates:
            assert stack.expert_metadata(expert)["status"] == "spawned"
            assert stack.is_active(expert) is True
            assert stack.weights(expert) == initial_weights[expert]

    counts = report.counts()
    expected_counts = {
        decision: sum(1 for v in report.verdicts if v["decision"] == decision)
        for decision in ("promoted", "rolled_back", "quarantined", "deferred")
    }
    assert counts == expected_counts
    assert sum(counts.values()) == len(expected_candidates)
    assert report.active_count == stack.active_expert_count()
    assert sum(report.status_counts().values()) == len(report.candidate_statuses)
    as_dict = report.to_dict()
    assert as_dict["counts"] == counts
    assert as_dict["verdicts"] == report.verdicts
    assert as_dict["active_count"] == report.active_count

    (
        stack2,
        store2,
        report2,
        calls2,
        *_,
    ) = _run_sleep_scenario(specs, config)
    assert calls2 == calls
    assert report2.to_dict() == as_dict
    assert store2.records() == store.records()
    for expert in range(0, n_experts + 1):
        assert stack2.expert_metadata(expert) == stack.expert_metadata(expert)
        assert stack2.weights(expert) == stack.weights(expert)
        assert stack2.is_active(expert) == stack.is_active(expert)


def test_sleep_validation_rejections():
    bad_record_overrides = [
        {"slot_id": -1},
        {"slot_id": True},
        {"slot_id": 1.0},
        {"stage": ""},
        {"trust_tier": "T9"},
        {"status": "bogus"},
        {"payload_sha256": "a" * 63},
        {"payload_sha256": "a" * 65},
    ]
    for overrides in bad_record_overrides:
        record = _episode_record(**overrides)
        with pytest.raises(ValueError):
            record.validate()
        with pytest.raises(ValueError):
            record.to_dict()

    assert _episode_record().to_dict()["slot_id"] == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        _episode_record().slot_id = 99

    for bad in (-1, True, 1.5, "2"):
        with pytest.raises(ValueError):
            moe_sleep.EpisodicSlotStore(max_slots=bad)
    store = moe_sleep.EpisodicSlotStore(max_slots=2)
    assert store.high_water_mark == -1 and len(store) == 0
    assert store.records() == []
    with pytest.raises(TypeError):
        store.append(object())
    with pytest.raises(ValueError):
        store.append(_episode_record(trust_tier="T9"))
    assert store.append(_episode_record(slot_id=5)) == 5
    assert store.high_water_mark == 5
    with pytest.raises(ValueError):
        store.append(_episode_record(slot_id=5))
    with pytest.raises(ValueError):
        store.append(_episode_record(slot_id=4))
    assert store.append(_episode_record(slot_id=6)) == 6
    with pytest.raises(ValueError):
        store.append(_episode_record(slot_id=7))
    with pytest.raises(ValueError):
        store.quarantine([5, 999])
    assert store.records(status="quarantined") == []
    assert store.records()[0].status == "active"
    assert store.quarantine([5, 5]) == 1
    assert store.quarantine([5]) == 0
    assert store.records(status="quarantined")[0].slot_id == 5
    assert store.records(status="active")[0].slot_id == 6

    store2 = moe_sleep.EpisodicSlotStore(max_slots=3)
    first_id = store2.add(
        stage="T2",
        step=1,
        expert_id=2,
        source="doc",
        loss_bpb=0.9,
        surprise_bpb=0.1,
        trust_tier="T3",
        payload_sha256="f" * 64,
    )
    assert first_id == 0 and store2.high_water_mark == 0 and len(store2) == 1
    assert store2.best_trust_tier([]) is None
    assert store2.best_trust_tier(store2.records()) == "T3"

    with pytest.raises(ValueError):
        moe_sleep.SleepConfig(min_trust_tier="T9")
    with pytest.raises(ValueError):
        moe_sleep.SleepConfig(promote_delta_bpb=0.0)
    with pytest.raises(ValueError):
        moe_sleep.SleepConfig(promote_delta_bpb=-0.1)
    with pytest.raises(ValueError):
        moe_sleep.SleepConfig(regression_tol_bpb=-0.1)
    for field_name in (
        "max_promotions",
        "max_rollbacks",
        "max_candidates",
        "max_gate_bytes",
    ):
        with pytest.raises(ValueError):
            moe_sleep.SleepConfig(**{field_name: -1})
    assert (
        moe_sleep.SleepConfig(
            max_promotions=0,
            max_rollbacks=0,
            max_candidates=0,
            max_gate_bytes=0,
        ).max_gate_bytes
        == 0
    )
    assert moe_sleep.TRUST_RANK == {"T0": 0, "T1": 1, "T2": 2, "T3": 3}


def test_sleep_consolidator_edge_cases_and_reevaluation():
    config = moe_sleep.SleepConfig(
        min_trust_tier="T2",
        promote_delta_bpb=0.01,
        regression_tol_bpb=0.0,
        max_promotions=2,
        max_rollbacks=2,
        max_candidates=4,
        max_gate_bytes=1000,
    )

    # Empty store / no spawned candidates.
    stack, store = _build_sleep_scenario([])
    calls = []

    def never_called(expert, stage):
        calls.append((expert, stage))
        raise AssertionError("gate must not be called with no candidates")

    report = moe_sleep.SleepConsolidator(stack, store, config).run(
        "T1", never_called
    )
    assert report.verdicts == []
    assert report.candidate_statuses == {}
    assert report.counts() == {
        "promoted": 0,
        "rolled_back": 0,
        "quarantined": 0,
        "deferred": 0,
    }
    assert report.status_counts() == {}
    assert report.active_count == 1
    assert calls == []

    # Trust filter and missing evidence run before the gate.
    specs = [
        _sleep_spec(evidence_tier="T1", gate_none=False),
        _sleep_spec(evidence_tier=None, gate_none=False),
    ]
    stack, store = _build_sleep_scenario(specs)
    seen = []

    def tracking_gate(expert, stage):
        seen.append((expert, stage))
        return None

    report = moe_sleep.SleepConsolidator(stack, store, config).run(
        "T1", tracking_gate
    )
    assert seen == []
    verdicts = {v["expert_id"]: v for v in report.verdicts}
    assert verdicts[1]["decision"] == "quarantined"
    assert "unverified evidence" in verdicts[1]["reason"]
    assert verdicts[2]["decision"] == "quarantined"
    assert "no verifier evidence" in verdicts[2]["reason"]
    assert stack.expert_metadata(1)["status"] == "quarantined"
    assert stack.is_active(1) is False
    assert stack.is_active(2) is False
    assert store.records(expert_id=1)[0].status == "quarantined"
    assert store.records(expert_id=2) == []

    # Stage mismatch defers and a later boundary can re-evaluate/promote.
    specs = [_sleep_spec(evidence_tier="T2", stage_mismatch=True)]
    stack, store = _build_sleep_scenario(specs)
    report = moe_sleep.SleepConsolidator(stack, store, config).run(
        "T1",
        lambda expert, stage: {
            "stage_mismatch": True,
            "candidate_stage": "T0",
            "delta_bpb": -0.05,
            "prior_delta_bpb": {},
            "gate_bytes": 0,
        },
    )
    assert report.verdicts[0]["decision"] == "deferred"
    assert "stage mismatch" in report.verdicts[0]["reason"]
    assert stack.expert_metadata(1)["status"] == "deferred"
    assert stack.is_active(1) is True
    assert store.records(expert_id=1)[0].status == "active"
    report = moe_sleep.SleepConsolidator(stack, store, config).run(
        "T2",
        lambda expert, stage: {
            "delta_bpb": -0.05,
            "prior_delta_bpb": {},
            "gate_bytes": 0,
        },
    )
    assert report.verdicts[0]["decision"] == "promoted"
    assert stack.expert_metadata(1)["status"] == "promoted"
    assert stack.expert_metadata(1)["trust_tier"] == "T2"

    # Gate byte cap defers without deactivating, then a later boundary promotes.
    specs = [_sleep_spec(evidence_tier="T2", gate_bytes=10)]
    stack, store = _build_sleep_scenario(specs)
    tight = moe_sleep.SleepConfig(
        min_trust_tier="T2",
        promote_delta_bpb=0.01,
        max_gate_bytes=0,
    )
    report = moe_sleep.SleepConsolidator(stack, store, tight).run(
        "T1",
        lambda expert, stage: {
            "delta_bpb": -0.05,
            "prior_delta_bpb": {},
            "gate_bytes": 10,
        },
    )
    assert report.verdicts[0]["decision"] == "deferred"
    assert "gate byte cap" in report.verdicts[0]["reason"]
    assert stack.expert_metadata(1)["status"] == "deferred"
    assert stack.is_active(1) is True
    assert store.records(expert_id=1)[0].status == "active"
    report = moe_sleep.SleepConsolidator(stack, store, config).run(
        "T1",
        lambda expert, stage: {
            "delta_bpb": -0.05,
            "prior_delta_bpb": {},
            "gate_bytes": 10,
        },
    )
    assert report.verdicts[0]["decision"] == "promoted"

    # Caps defer; missing parent state rolls back without hotswap.
    specs = [
        _sleep_spec(evidence_tier="T2", delta=-0.05),
        _sleep_spec(evidence_tier="T2", prior={"T0": 0.2}),
    ]
    stack, store = _build_sleep_scenario(specs)
    capped = moe_sleep.SleepConfig(
        min_trust_tier="T2",
        promote_delta_bpb=0.01,
        regression_tol_bpb=0.0,
        max_promotions=0,
        max_rollbacks=0,
        max_gate_bytes=1000,
    )
    report = moe_sleep.SleepConsolidator(stack, store, capped).run(
        "T1",
        lambda expert, stage: (
            {"delta_bpb": -0.05, "prior_delta_bpb": {}, "gate_bytes": 1}
            if expert == 1
            else {"delta_bpb": -0.05, "prior_delta_bpb": {"T0": 0.2}, "gate_bytes": 1}
        ),
    )
    verdicts = {v["expert_id"]: v for v in report.verdicts}
    assert verdicts[1]["decision"] == "deferred"
    assert "promotion cap" in verdicts[1]["reason"]
    assert verdicts[2]["decision"] == "deferred"
    assert "rollback cap" in verdicts[2]["reason"]
    assert stack.is_active(1) is True and stack.is_active(2) is True

    specs = [_sleep_spec(evidence_tier="T2", prior={"T0": 0.2})]
    stack, store = _build_sleep_scenario(specs)
    stack._parent.pop(1)
    report = moe_sleep.SleepConsolidator(stack, store, config).run(
        "T1",
        lambda expert, stage: {
            "delta_bpb": -0.05,
            "prior_delta_bpb": {"T0": 0.2},
            "gate_bytes": 0,
        },
    )
    assert report.verdicts[0]["decision"] == "rolled_back"
    assert stack.hotswaps == []
    assert stack.weights(1) == {"w": 20001.0}
    assert stack.expert_metadata(1)["status"] == "rolled_back"
    assert store.records(expert_id=1)[0].status == "quarantined"

    # max_candidates truncates the sorted candidate list.
    specs = [
        _sleep_spec(evidence_tier="T2", delta=-0.05),
        _sleep_spec(evidence_tier="T2", delta=-0.05),
        _sleep_spec(evidence_tier="T2", delta=-0.05),
    ]
    stack, store = _build_sleep_scenario(specs)
    one = moe_sleep.SleepConfig(max_candidates=1, max_gate_bytes=1000)
    gate_calls = []

    def clean_gate(expert, stage):
        gate_calls.append(expert)
        return {"delta_bpb": -0.05, "prior_delta_bpb": {}, "gate_bytes": 0}

    report = moe_sleep.SleepConsolidator(stack, store, one).run("T1", clean_gate)
    assert gate_calls == [1]
    assert [v["expert_id"] for v in report.verdicts] == [1]
    assert stack.expert_metadata(1)["status"] == "promoted"
    assert stack.expert_metadata(2)["status"] == "spawned"
    assert stack.expert_metadata(3)["status"] == "spawned"
    assert stack.is_active(2) is True and stack.is_active(3) is True

    # Malformed verifier metrics fail loudly.
    specs = [_sleep_spec(evidence_tier="T2")]
    stack, store = _build_sleep_scenario(specs)
    with pytest.raises(KeyError):
        moe_sleep.SleepConsolidator(stack, store, config).run(
            "T1", lambda expert, stage: {"gate_bytes": 0}
        )
