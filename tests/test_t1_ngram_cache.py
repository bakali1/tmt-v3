"""Lane T1-A tests: order8_nll single-pass frozen cache + T0 n-gram persistence."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np
import pytest

from tmt3.cl import t0_cache
from tmt3.eval import ce_ruler, ngram
from tmt3.eval.ce_ruler import CESlice, evaluate_ce, export_ngram_cache, import_ngram_cache
from tmt3.eval.ngram import (
    MAX_ORDER,
    R,
    VOCAB,
    _MASK64,
    _TRAIN_TABLE_CACHE,
    _TRAIN_TABLE_CACHE_MAX,
    _clear_train_table_cache,
    order8_nll,
)


def _ref_order8_nll(
    data: bytes,
    train: bytes | None = None,
    adapt: bool | None = None,
) -> float:
    """Exact reference copy of ``3ff68a86`` ``tmt3.eval.ngram.order8_nll``."""
    buf = bytes(data)
    if len(buf) < 2:
        return float("nan")
    if adapt is None:
        adapt = train is None
    if train is None and not adapt:
        raise ValueError("nothing to train on: train=None requires adapt=True")
    state: dict[str, Any] = {
        "uni": np.zeros(VOCAB, dtype=np.float64),
        "ctx": [None] + [{} for _ in range(MAX_ORDER)],
        "pair": [None] + [{} for _ in range(MAX_ORDER)],
        "n": 0,
    }

    def prob(sym: int, win: int) -> float:
        n = state["n"]
        p = (state["uni"][sym] + 1.0) / (n + VOCAB)
        for j in range(2, MAX_ORDER + 1):
            if n < j - 1:
                break
            c = (win << (64 - 8 * (j - 1))) & _MASK64
            n_ctx = state["ctx"][j].get(c, 0)
            if n_ctx:
                lam = 1.0 - R ** (j - 1)
                pair = state["pair"][j].get(c | (sym << (64 - 8 * j)), 0)
                p = (1.0 - lam) * p + lam * (pair / n_ctx)
        return p

    def update(sym: int, win: int) -> None:
        n = state["n"]
        for j in range(2, MAX_ORDER + 1):
            if n < j - 1:
                break
            c = (win << (64 - 8 * (j - 1))) & _MASK64
            ctx = state["ctx"][j]
            ctx[c] = ctx.get(c, 0) + 1
            pk = c | (sym << (64 - 8 * j))
            pair = state["pair"][j]
            pair[pk] = pair.get(pk, 0) + 1
        state["uni"][sym] += 1.0
        state["n"] = n + 1

    def run(chunk: bytes, *, score: bool, do_adapt: bool) -> tuple[float, int]:
        win = 0
        total = 0.0
        m = 0
        for i, sym in enumerate(chunk):
            sym = int(sym)
            if score and i > 0:
                p = prob(sym, win)
                total += -math.log(max(p, 1e-300))
                m += 1
            if (not score) or do_adapt:
                update(sym, win)
            win = ((win << 8) | sym) & _MASK64
        return total, m

    if train is not None:
        run(bytes(train), score=False, do_adapt=True)
    total, m = run(buf, score=True, do_adapt=adapt)
    return total / m


class _FixedModel:
    def __init__(self) -> None:
        self.logp = np.full(256, -math.log(256.0), dtype=np.float64)

    def logprobs(self, data: bytes) -> np.ndarray:
        return np.tile(self.logp, (len(data), 1))


def test_order8_nll_exact_float64_parity_all_modes():
    _clear_train_table_cache()
    rng = np.random.default_rng(1234)
    cases = [
        (b"", b"ab"),
        (b"a", b"ab"),
        (b"ab", b"abc"),
        (b"abc", b"abcdefg"),
        (b"abcdefg", b"abcdefghij"),
        (b"aaaa" * 40, b"aaab" * 20),
        (b"\x00\x01\x02" * 50, b"\x00\x00\x01\x02\x03" * 30),
        (bytes(range(256)) * 3, bytes(range(256))),
        (
            rng.integers(0, 4, size=1024, dtype=np.uint8).tobytes(),
            rng.integers(0, 4, size=512, dtype=np.uint8).tobytes(),
        ),
        (
            rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes(),
            rng.integers(0, 256, size=2048, dtype=np.uint8).tobytes(),
        ),
    ]

    for train, data in cases:
        # 1. prequential (train=None)
        ref_preq = _ref_order8_nll(data)
        got_preq = order8_nll(data)
        assert abs(got_preq - ref_preq) == 0.0

        # 2. frozen (train=bytes, adapt=False)
        ref_frz = _ref_order8_nll(data, train=train, adapt=False)
        got_frz = order8_nll(data, train=train, adapt=False)
        assert abs(got_frz - ref_frz) == 0.0

        # 3. adaptive (train=bytes, adapt=True)
        ref_adp = _ref_order8_nll(data, train=train, adapt=True)
        got_adp = order8_nll(data, train=train, adapt=True)
        assert abs(got_adp - ref_adp) == 0.0

    # Fewer than 2 bytes stays NaN
    assert math.isnan(order8_nll(b""))
    assert math.isnan(order8_nll(b"x"))
    assert math.isnan(order8_nll(b"x", train=b"abc"))
    with pytest.raises(ValueError, match="adapt=True"):
        order8_nll(b"ab", train=None, adapt=False)


def test_frozen_table_cache_bounded_and_never_mutated_by_adapt():
    _clear_train_table_cache()
    rng = np.random.default_rng(7)
    t1 = rng.integers(0, 256, size=512, dtype=np.uint8).tobytes()
    t2 = rng.integers(0, 256, size=512, dtype=np.uint8).tobytes()
    t3 = rng.integers(0, 256, size=512, dtype=np.uint8).tobytes()
    data = rng.integers(0, 256, size=1024, dtype=np.uint8).tobytes()

    frz_before = order8_nll(data, train=t1, adapt=False)
    k1 = (hashlib.sha256(t1).hexdigest(), len(t1))
    assert k1 in _TRAIN_TABLE_CACHE
    snap_uni = _TRAIN_TABLE_CACHE[k1].uni.copy()
    snap_p2 = _TRAIN_TABLE_CACHE[k1].p2_table.copy()
    snap_tables = [
        None if entry is None else (entry[0].copy(), entry[1].copy())
        for entry in _TRAIN_TABLE_CACHE[k1].tables
    ]

    # adapt=True must NOT mutate the cached frozen table (and must match ref).
    adp1 = order8_nll(data, train=t1, adapt=True)
    adp2 = order8_nll(t1 + data, train=t1, adapt=True)
    assert abs(adp1 - _ref_order8_nll(data, train=t1, adapt=True)) == 0.0
    assert abs(adp2 - _ref_order8_nll(t1 + data, train=t1, adapt=True)) == 0.0

    entry = _TRAIN_TABLE_CACHE[k1]
    assert np.array_equal(entry.uni, snap_uni)
    assert np.array_equal(entry.p2_table, snap_p2)
    for got_t, exp_t in zip(entry.tables, snap_tables):
        if exp_t is None:
            assert got_t is None
        else:
            assert got_t is not None
            assert np.array_equal(got_t[0], exp_t[0])
            assert np.array_equal(got_t[1], exp_t[1])

    # Frozen result after adapt=True calls is bit-for-bit identical.
    assert abs(order8_nll(data, train=t1, adapt=False) - frz_before) == 0.0

    # Bounded LRU maxsize=2
    order8_nll(data, train=t2, adapt=False)
    assert len(_TRAIN_TABLE_CACHE) == _TRAIN_TABLE_CACHE_MAX
    # Touch t1 so t2 is evicted when t3 is inserted
    order8_nll(data, train=t1, adapt=False)
    order8_nll(data, train=t3, adapt=False)
    assert len(_TRAIN_TABLE_CACHE) == _TRAIN_TABLE_CACHE_MAX
    k2 = (hashlib.sha256(t2).hexdigest(), len(t2))
    k3 = (hashlib.sha256(t3).hexdigest(), len(t3))
    assert k1 in _TRAIN_TABLE_CACHE
    assert k3 in _TRAIN_TABLE_CACHE
    assert k2 not in _TRAIN_TABLE_CACHE

    _clear_train_table_cache()
    assert len(_TRAIN_TABLE_CACHE) == 0


def test_export_import_ngram_cache_roundtrip_and_strict_validation(monkeypatch):
    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()
    train = b"train corpus sample " * 20
    other_train = b"other corpus sample " * 20
    slice_a = b"held out slice A " * 15
    slice_b = b"held out slice B " * 15

    expected_a = order8_nll(slice_a, train=train)
    expected_b = order8_nll(slice_b, train=train)
    assert ce_ruler._cached_ngram_nll(slice_a, train) == expected_a
    assert ce_ruler._cached_ngram_nll(slice_b, train) == expected_b
    # Also ensure entries for a different train are NOT exported for `train`.
    ce_ruler._cached_ngram_nll(slice_a, other_train)

    exported = export_ngram_cache(train)
    assert len(exported) == 2
    blob = json.dumps(exported, allow_nan=False)
    assert train.decode() not in blob
    assert slice_a.decode() not in blob
    assert slice_b.decode() not in blob
    for entry in exported:
        assert set(entry.keys()) == {
            "slice_sha256",
            "slice_len",
            "train_sha256",
            "train_len",
            "order",
            "r",
            "nll",
        }
        assert entry["train_sha256"] == hashlib.sha256(train).hexdigest()
        assert entry["train_len"] == len(train)
        assert entry["order"] == MAX_ORDER
        assert entry["r"] == float(R)
        assert math.isfinite(entry["nll"])

    # Clear all in-memory caches and import back.
    ce_ruler._clear_ngram_cache()
    assert import_ngram_cache(exported, train_bytes=train, max_order=MAX_ORDER, r=R) == 2

    # Prove 0 underlying order8_nll calls and promotion into _NGRAM_CACHE.
    calls: list[tuple[bytes, bytes | None]] = []

    def fail_order8(data, *, train=None):
        calls.append((data, train))
        raise AssertionError("order8_nll must not be called on hash cache hit")

    monkeypatch.setattr(ce_ruler, "order8_nll", fail_order8)
    assert ce_ruler._cached_ngram_nll(slice_a, train) == expected_a
    assert ce_ruler._cached_ngram_nll(slice_b, train) == expected_b
    assert calls == []
    assert (slice_a, train) in ce_ruler._NGRAM_CACHE
    assert (slice_b, train) in ce_ruler._NGRAM_CACHE

    # Strict rejection on contract mismatches.
    ce_ruler._clear_ngram_cache()
    assert import_ngram_cache(exported, train_bytes=other_train, max_order=MAX_ORDER, r=R) == 0
    assert import_ngram_cache(exported, train_bytes=train[:-1], max_order=MAX_ORDER, r=R) == 0
    assert import_ngram_cache(exported, train_bytes=train, max_order=MAX_ORDER - 1, r=R) == 0
    assert import_ngram_cache(exported, train_bytes=train, max_order=True, r=R) == 0
    assert import_ngram_cache(exported, train_bytes=train, max_order=MAX_ORDER, r=0.5) == 0
    assert import_ngram_cache(exported, train_bytes=train, max_order=MAX_ORDER, r=float("nan")) == 0
    assert import_ngram_cache(exported, train_bytes=train, max_order=MAX_ORDER, r=True) == 0

    # Strict rejection on corrupt/tampered entries (never raises).
    good = exported[0]
    bad_entries = [
        "not-a-dict",
        {**good, "raw": "forbidden"},
        {**good, "nll": float("nan")},
        {**good, "nll": float("inf")},
        {**good, "nll": -0.1},
        {**good, "nll": 1000.0},
        {**good, "nll": True},
        {**good, "slice_sha256": "deadbeef"},
        {**good, "slice_len": 1},
        {**good, "slice_len": True},
        {**good, "train_sha256": hashlib.sha256(other_train).hexdigest()},
        {**good, "train_len": len(train) + 1},
        {**good, "order": MAX_ORDER + 1},
        {**good, "r": 0.6},
    ]
    assert import_ngram_cache(bad_entries, train_bytes=train, max_order=MAX_ORDER, r=R) == 0
    assert len(ce_ruler._NGRAM_HASH_CACHE) == 0

    # Mixed list imports only the valid entry.
    assert import_ngram_cache(bad_entries + [good], train_bytes=train, max_order=MAX_ORDER, r=R) == 1
    assert len(ce_ruler._NGRAM_HASH_CACHE) == 1
    ce_ruler._clear_ngram_cache()


def test_t0_cache_warm_restore_gives_zero_order8_calls_in_after_t1(tmp_path, monkeypatch):
    from test_phase35_upcycle import _make_fake_cl_dirs, _make_fake_upcycle_dir, p35, torch

    if torch is None:
        pytest.skip("requires torch")

    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()

    rng = np.random.default_rng(2026)
    ngram_train = rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes()
    slices = [
        CESlice("d", rng.integers(0, 256, size=20_001, dtype=np.uint8).tobytes())
        for _ in range(3)
    ]
    model = _FixedModel()

    # Reference baseline values (cold).
    cold_res = evaluate_ce(model, slices, ngram_train=ngram_train)
    exported_before = export_ngram_cache(ngram_train)
    assert len(exported_before) == 3

    # Build minimal dummy stack compatible with t0_cache._snapshot / _restore.
    class _DummyRouter:
        is_proto = False

    class _DummyStack:
        d_model = 8
        router = _DummyRouter()
        _key_cache: dict = {}
        _key_cache_stats: dict = {"hits": 0, "misses": 0}
        _key_cache_model_id: int | None = None

        def key_cache_stats(self):
            return dict(self._key_cache_stats)

        def set_label_policy(self, policy):
            pass

    def _complete_point():
        names = (
            "T1_eval",
            "T2_eval",
            "T3_eval",
            "fw_retain_eval",
            "probes_eval",
            "probes_eval_shift",
            "synth_fact_eval",
        )
        return {k: {"status": "MEASURED", "val": 1.0} for k in names}

    stack = _DummyStack()
    code_h = "deadbeef" * 8
    snap = t0_cache._snapshot(
        _complete_point(),
        stack,
        ngram=ngram_train,
        code_hash_value=code_h,
    )
    assert "ngram_cache" in snap
    nc = snap["ngram_cache"]
    assert nc["ngram_sha256"] == hashlib.sha256(ngram_train).hexdigest()
    assert nc["ngram_len"] == len(ngram_train)
    assert nc["order"] == MAX_ORDER
    assert nc["r"] == float(R)
    assert nc["code_hash"] == code_h
    assert len(nc["entries"]) == 3

    # Clear all caches to simulate a fresh warm-T0 process.
    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()

    # Restore T0 snapshot, then evaluate after_T1 with order8_nll forbidden.
    t0_cache._restore(
        snap,
        stack,
        model,
        torch,
        torch.device("cpu"),
        ngram=ngram_train,
        code_hash_value=code_h,
    )
    calls = 0
    orig_order8 = ce_ruler.order8_nll

    def counted_order8(data, *, train=None):
        nonlocal calls
        calls += 1
        return orig_order8(data, train=train)

    monkeypatch.setattr(ce_ruler, "order8_nll", counted_order8)
    after_t1_res = evaluate_ce(model, slices, ngram_train=ngram_train)
    assert calls == 0
    assert abs(after_t1_res.ngram_baseline["d"] - cold_res.ngram_baseline["d"]) == 0.0

    # Verify mismatch invalidation in _restore (ngram_sha256, order, r, code_hash, ngram_len).
    for field, bad_val in [
        ("ngram_sha256", "0" * 64),
        ("ngram_len", len(ngram_train) + 1),
        ("order", MAX_ORDER - 1),
        ("r", 0.5),
        ("code_hash", "1" * 64),
    ]:
        ce_ruler._clear_ngram_cache()
        tampered = {**snap, "ngram_cache": {**nc, field: bad_val}}
        t0_cache._restore(
            tampered,
            stack,
            model,
            torch,
            torch.device("cpu"),
            ngram=ngram_train,
            code_hash_value=code_h,
        )
        assert len(ce_ruler._NGRAM_HASH_CACHE) == 0

    # Ensure existing fake cl dirs helper stays importable cleanly (no regression).
    assert callable(_make_fake_cl_dirs) and callable(_make_fake_upcycle_dir) and p35 is not None
    ce_ruler._clear_ngram_cache()
