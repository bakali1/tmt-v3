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
        pt = {k: {"status": "MEASURED", "val": 1.0} for k in names}
        pt["fw_retain_eval"] = {
            "status": "MEASURED",
            "ngram_baseline_bpb": {"d": cold_res.ngram_baseline["d"] / math.log(2.0)},
        }
        return pt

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


def test_ce_v3_large_eval_survives_raw_byte_lru_eviction(monkeypatch):
    """Blocker 1: CE v3 (32x1 and 16x6=96 slices, 1 MiB train) gives 0 warm calls."""
    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()

    rng = np.random.default_rng(77)
    train_1m = rng.integers(0, 256, size=1_048_576, dtype=np.uint8).tobytes()
    model = _FixedModel()

    # Case A: CE v3 32 slices x 1 domain (exceeds 31-slice raw-byte cache budget).
    slices_32 = [
        CESlice("d0", rng.integers(0, 256, size=20_001, dtype=np.uint8).tobytes())
        for _ in range(32)
    ]
    res_32_cold = evaluate_ce(
        model, slices_32, ngram_train=train_1m, n_slices=32, ruler_version=3
    )
    assert len(ce_ruler._NGRAM_CACHE) < 32  # raw-byte cache genuinely evicted >= 1 slice
    exported_32 = export_ngram_cache(train_1m)
    assert len(exported_32) == 32

    ce_ruler._clear_ngram_cache()
    assert import_ngram_cache(exported_32, train_bytes=train_1m, max_order=MAX_ORDER, r=R) == 32

    calls = 0

    def fail_order8(data, *, train=None):
        nonlocal calls
        calls += 1
        raise AssertionError("order8_nll must not be called on warm CE v3 restore")

    monkeypatch.setattr(ce_ruler, "order8_nll", fail_order8)
    res_32_warm = evaluate_ce(
        model, slices_32, ngram_train=train_1m, n_slices=32, ruler_version=3
    )
    assert calls == 0
    assert abs(res_32_warm.ngram_baseline["d0"] - res_32_cold.ngram_baseline["d0"]) == 0.0

    # Case B: CE v3 16 slices x 6 domains = 96 slices with 1 MiB train.
    monkeypatch.undo()
    ce_ruler._clear_ngram_cache()
    slices_96 = [
        CESlice(
            f"d{dom}",
            rng.integers(0, 256, size=20_001, dtype=np.uint8).tobytes(),
        )
        for dom in range(6)
        for _ in range(16)
    ]
    res_96_cold = evaluate_ce(
        model, slices_96, ngram_train=train_1m, n_slices=16, ruler_version=3
    )
    assert len(ce_ruler._NGRAM_CACHE) < 96
    exported_96 = export_ngram_cache(train_1m)
    assert len(exported_96) == 96

    ce_ruler._clear_ngram_cache()
    assert import_ngram_cache(exported_96, train_bytes=train_1m, max_order=MAX_ORDER, r=R) == 96

    monkeypatch.setattr(ce_ruler, "order8_nll", fail_order8)
    res_96_warm = evaluate_ce(
        model, slices_96, ngram_train=train_1m, n_slices=16, ruler_version=3
    )
    assert calls == 0
    for dom in range(6):
        key = f"d{dom}"
        assert abs(res_96_warm.ngram_baseline[key] - res_96_cold.ngram_baseline[key]) == 0.0

    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()


def test_huge_json_overflow_and_tampered_score_rejected(tmp_path):
    """Blocker 2: 10**350 raises no OverflowError; tampered nll vs point rejected."""
    from test_phase35_upcycle import torch

    if torch is None:
        pytest.skip("requires torch")

    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()

    rng = np.random.default_rng(88)
    ngram_train = rng.integers(0, 256, size=2048, dtype=np.uint8).tobytes()
    slices = [
        CESlice("d", rng.integers(0, 256, size=20_001, dtype=np.uint8).tobytes())
        for _ in range(3)
    ]
    model = _FixedModel()
    res = evaluate_ce(model, slices, ngram_train=ngram_train)
    exported = export_ngram_cache(ngram_train)
    good = exported[0]
    huge = 10**350

    # import_ngram_cache must handle 10**350 without OverflowError and reject out-of-range r/nll.
    assert import_ngram_cache(exported, train_bytes=ngram_train, max_order=MAX_ORDER, r=huge) == 0
    assert import_ngram_cache(
        [{**good, "nll": huge}], train_bytes=ngram_train, max_order=MAX_ORDER, r=R
    ) == 0
    assert import_ngram_cache(
        [{**good, "r": huge}], train_bytes=ngram_train, max_order=MAX_ORDER, r=R
    ) == 0
    assert import_ngram_cache(
        [{**good, "nll": 701.0}], train_bytes=ngram_train, max_order=MAX_ORDER, r=R
    ) == 0
    assert import_ngram_cache(
        [{**good, "r": 1.0}], train_bytes=ngram_train, max_order=MAX_ORDER, r=R
    ) == 0
    assert import_ngram_cache(
        [{**good, "r": 0.0}], train_bytes=ngram_train, max_order=MAX_ORDER, r=R
    ) == 0
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0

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

    names = (
        "T1_eval",
        "T2_eval",
        "T3_eval",
        "fw_retain_eval",
        "probes_eval",
        "probes_eval_shift",
        "synth_fact_eval",
    )
    point = {k: {"status": "MEASURED", "val": 1.0} for k in names}
    point["fw_retain_eval"] = {
        "status": "MEASURED",
        "ngram_baseline_bpb": {"d": res.ngram_baseline["d"] / math.log(2.0)},
    }
    stack = _DummyStack()
    code_h = "abcdef01" * 8
    snap = t0_cache._snapshot(
        point, stack, ngram=ngram_train, code_hash_value=code_h
    )

    # Round-trip JSON with huge ints (10**350) in r and nll must not raise OverflowError.
    ce_ruler._clear_ngram_cache()
    huge_payload = json.loads(json.dumps({
        **snap,
        "ngram_cache": {**snap["ngram_cache"], "r": huge},
    }))
    t0_cache._restore(
        huge_payload, stack, model, torch, torch.device("cpu"),
        ngram=ngram_train, code_hash_value=code_h,
    )
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0

    huge_entry_payload = json.loads(json.dumps({
        **snap,
        "ngram_cache": {
            **snap["ngram_cache"],
            "entries": [{**good, "nll": huge}, *exported[1:]],
        },
    }))
    t0_cache._restore(
        huge_entry_payload, stack, model, torch, torch.device("cpu"),
        ngram=ngram_train, code_hash_value=code_h,
    )
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0

    # Tampered score (nll = 0.25) that disagrees with point's ngram_baseline_bpb is rejected.
    tampered_entries = [{**good, "nll": 0.25}, *exported[1:]]
    tampered = {
        **snap,
        "ngram_cache": {**snap["ngram_cache"], "entries": tampered_entries},
    }
    t0_cache._restore(
        tampered, stack, model, torch, torch.device("cpu"),
        ngram=ngram_train, code_hash_value=code_h,
    )
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0

    # Deleting domain_slices while point carries ngram_baseline_bpb is also rejected.
    stripped = {
        **snap,
        "ngram_cache": {
            k: v for k, v in snap["ngram_cache"].items() if k != "domain_slices"
        },
    }
    t0_cache._restore(
        stripped, stack, model, torch, torch.device("cpu"),
        ngram=ngram_train, code_hash_value=code_h,
    )
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0

    # Untampered snapshot matches point's ngram_baseline_bpb and imports cleanly.
    t0_cache._restore(
        snap, stack, model, torch, torch.device("cpu"),
        ngram=ngram_train, code_hash_value=code_h,
    )
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 3

    # Also verify read() handles malformed JSON with 10**350 cleanly.
    bad_path = tmp_path / "huge.json"
    bad_key = t0_cache.Key("a", 10, "disjoint", 8, "c")
    bad_body = json.dumps({"key": list(bad_key), "guard": "g", "snapshot": huge_payload}).encode()
    bad_path.write_bytes(t0_cache._sha(bad_body).encode() + b"\n" + bad_body)
    assert isinstance(t0_cache.read(bad_path, bad_key, "g"), dict)
    ce_ruler._clear_ngram_cache()


def test_same_process_contract_mismatch_clears_imported_scalars(tmp_path, monkeypatch):
    """Blocker 3: mismatch in anchor/eval_max_bytes/slice_mode/code_hash/guard clears imported state."""
    from types import SimpleNamespace
    from test_phase35_upcycle import torch

    if torch is None:
        pytest.skip("requires torch")

    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()

    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("TMT_T0_CACHE_DIR", str(cache_dir))

    root = tmp_path / "repo"
    (root / "src/tmt3").mkdir(parents=True)
    (root / "tools").mkdir(parents=True)
    (root / "src/tmt3/a.py").write_text("v1")

    rng = np.random.default_rng(99)
    ngram_train = rng.integers(0, 256, size=2048, dtype=np.uint8).tobytes()
    slices = [
        CESlice("d", rng.integers(0, 256, size=20_001, dtype=np.uint8).tobytes())
        for _ in range(3)
    ]
    model = _FixedModel()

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

    names = (
        "T1_eval",
        "T2_eval",
        "T3_eval",
        "fw_retain_eval",
        "probes_eval",
        "probes_eval_shift",
        "synth_fact_eval",
    )
    stack = _DummyStack()
    guard_state = {"val": "g1"}
    monkeypatch.setattr(t0_cache, "fingerprint", lambda **kw: guard_state["val"])

    order8_calls = 0
    orig_order8 = ce_ruler.order8_nll

    def counted_order8(data, *, train=None):
        nonlocal order8_calls
        order8_calls += 1
        return orig_order8(data, train=train)

    monkeypatch.setattr(ce_ruler, "order8_nll", counted_order8)

    def _compute():
        res = evaluate_ce(model, slices, ngram_train=ngram_train)
        pt = {k: {"status": "MEASURED", "val": 1.0} for k in names}
        pt["fw_retain_eval"] = {
            "status": "MEASURED",
            "ngram_baseline_bpb": {"d": res.ngram_baseline["d"] / math.log(2.0)},
        }
        return pt

    def _eval(anchor="anchor1", max_bytes=128000, slice_mode="disjoint", prefix_len=32):
        return t0_cache.evaluate(
            _compute,
            root=root,
            anchor_hash=anchor,
            slice_mode=slice_mode,
            prefix_len=prefix_len,
            torch=torch,
            model=model,
            stack=stack,
            device=torch.device("cpu"),
            cfg=SimpleNamespace(max_eval_bytes=max_bytes),
            ngram=ngram_train,
        )

    # 1. Cold publish (computes 3 slices).
    _eval()
    assert order8_calls == 3

    # 2. Warm hit restores snapshot AND promotes entries into _NGRAM_CACHE via evaluate_ce.
    order8_calls = 0
    _eval()
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 3
    evaluate_ce(model, slices, ngram_train=ngram_train)
    assert order8_calls == 0
    assert len(ce_ruler._NGRAM_CACHE) == 3

    # 3. Every contract mismatch in the SAME process must clear imported + promoted
    # scalars and recompute all 3 slices via order8_nll (never reusing stale cache).
    mismatch_cases = [
        ("anchor_hash", lambda: _eval(anchor="anchor2")),
        ("eval_max_bytes", lambda: _eval(max_bytes=64000)),
        ("slice_mode", lambda: _eval(slice_mode="legacy_overlap")),
        ("code_hash", lambda: ((root / "src/tmt3/a.py").write_text("v2"), _eval())[1]),
        ("guard", lambda: (guard_state.__setitem__("val", "g2"), _eval())[1]),
    ]
    for label, call in mismatch_cases:
        # First re-warm the original contract (restores imported cache + promotes).
        guard_state["val"] = "g1"
        (root / "src/tmt3/a.py").write_text("v1")
        _eval()
        assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 3
        evaluate_ce(model, slices, ngram_train=ngram_train)
        assert len(ce_ruler._NGRAM_CACHE) == 3

        order8_calls = 0
        call()
        assert order8_calls == 3, f"{label} mismatch reused stale imported scalars!"

    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()


def test_t0_cache_rejects_duplicate_extra_field_tamper_and_missing_baseline(tmp_path):
    """Astra P1 regression: duplicate + extra-field entry cannot bypass validation,
    and missing recorded baselines in point cannot bypass validation.
    """
    import copy
    from types import SimpleNamespace
    from tmt3.cl import t0_cache

    torch = pytest.importorskip("torch")
    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()

    rng = np.random.default_rng(7711)
    ngram_train = rng.integers(0, 256, size=8192, dtype=np.uint8).tobytes()
    slices = [
        CESlice(domain="d", data=rng.integers(0, 256, size=20_001, dtype=np.uint8).tobytes())
        for _ in range(3)
    ]
    model = _FixedModel()
    res = evaluate_ce(model, slices, ngram_train=ngram_train)
    expected_nll = ce_ruler._cached_ngram_nll(slices[0].data, ngram_train)

    names = [
        "T1_eval", "T2_eval", "T3_eval", "fw_retain_eval",
        "probes_eval", "probes_eval_shift", "synth_fact_eval",
    ]
    point = {k: {"status": "MEASURED", "val": 1.0} for k in names}
    point["fw_retain_eval"] = {
        "status": "MEASURED",
        "ngram_baseline_bpb": {"d": res.ngram_baseline["d"] / math.log(2.0)},
    }
    stack = SimpleNamespace(
        d_model=4,
        _key_cache={},
        key_cache_stats=lambda: {"rows": 0, "hits": 0, "misses": 0, "unique_computed": 0},
        router=SimpleNamespace(is_proto=False),
        set_label_policy=lambda _: None,
    )
    snap = t0_cache._snapshot(point, stack, ngram=ngram_train, code_hash_value="code-dup")

    # 1. Duplicate + extra-field bypass attempt: tamper entry 0 to 0.25 and append
    # original entry 0 with extra=True. Must be rejected and import 0 entries!
    dup_snap = copy.deepcopy(snap)
    orig0 = copy.deepcopy(dup_snap["ngram_cache"]["entries"][0])
    dup_snap["ngram_cache"]["entries"][0]["nll"] = 0.25
    dup_snap["ngram_cache"]["entries"].append({**orig0, "extra": True})
    ce_ruler._clear_ngram_cache()
    t0_cache._restore(
        dup_snap, stack, object(), torch, torch.device("cpu"),
        ngram=ngram_train, code_hash_value="code-dup",
    )
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0
    assert ce_ruler._cached_ngram_nll(slices[0].data, ngram_train) == expected_nll

    # 2. Missing recorded baselines in point must NOT bypass validation.
    no_base_snap = copy.deepcopy(snap)
    no_base_snap["point"]["fw_retain_eval"] = {"status": "MEASURED", "val": 1.0}
    no_base_snap["ngram_cache"]["entries"][0]["nll"] = 0.25
    ce_ruler._clear_ngram_cache()
    t0_cache._restore(
        no_base_snap, stack, object(), torch, torch.device("cpu"),
        ngram=ngram_train, code_hash_value="code-dup",
    )
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0

    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()


def test_t0_cache_preserves_distinct_probes_with_identical_filename(monkeypatch):
    """Astra P1 regression: distinct eval/probe.txt and eval_shift/probe.txt sharing
    the same domain filename must both survive export and restore with 0 warm calls.
    """
    from types import SimpleNamespace
    from tmt3.cl import t0_cache

    torch = pytest.importorskip("torch")
    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()

    rng = np.random.default_rng(7712)
    ngram_train = rng.integers(0, 256, size=8192, dtype=np.uint8).tobytes()
    eval_probe_slices = [
        CESlice(domain="probe.txt", data=rng.integers(0, 256, size=20_001, dtype=np.uint8).tobytes())
        for _ in range(3)
    ]
    shift_probe_slices = [
        CESlice(domain="probe.txt", data=rng.integers(0, 256, size=20_001, dtype=np.uint8).tobytes())
        for _ in range(3)
    ]
    model = _FixedModel()
    res_eval = evaluate_ce(model, eval_probe_slices, ngram_train=ngram_train)
    res_shift = evaluate_ce(model, shift_probe_slices, ngram_train=ngram_train)

    names = [
        "T1_eval", "T2_eval", "T3_eval", "fw_retain_eval",
        "probes_eval", "probes_eval_shift", "synth_fact_eval",
    ]
    point = {k: {"status": "MEASURED", "val": 1.0} for k in names}
    point["probes_eval"] = {
        "status": "MEASURED",
        "ngram_baseline_bpb": {"probe.txt": res_eval.ngram_baseline["probe.txt"] / math.log(2.0)},
    }
    point["probes_eval_shift"] = {
        "status": "MEASURED",
        "ngram_baseline_bpb": {"probe.txt": res_shift.ngram_baseline["probe.txt"] / math.log(2.0)},
    }
    stack = SimpleNamespace(
        d_model=4,
        _key_cache={},
        key_cache_stats=lambda: {"rows": 0, "hits": 0, "misses": 0, "unique_computed": 0},
        router=SimpleNamespace(is_proto=False),
        set_label_policy=lambda _: None,
    )
    snap = t0_cache._snapshot(point, stack, ngram=ngram_train, code_hash_value="code-probe")
    assert len(snap["ngram_cache"]["entries"]) == 6
    assert len(snap["ngram_cache"]["domain_slices"]["probe.txt"]) == 2

    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()
    t0_cache._restore(
        snap, stack, object(), torch, torch.device("cpu"),
        ngram=ngram_train, code_hash_value="code-probe",
    )
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 6

    calls = 0
    orig = ce_ruler.order8_nll

    def counted(data, *, train=None):
        nonlocal calls
        calls += 1
        return orig(data, train=train)

    monkeypatch.setattr(ce_ruler, "order8_nll", counted)
    warm_eval = evaluate_ce(model, eval_probe_slices, ngram_train=ngram_train)
    warm_shift = evaluate_ce(model, shift_probe_slices, ngram_train=ngram_train)
    assert calls == 0
    assert warm_eval.ngram_baseline["probe.txt"] == res_eval.ngram_baseline["probe.txt"]
    assert warm_shift.ngram_baseline["probe.txt"] == res_shift.ngram_baseline["probe.txt"]

    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()


def test_import_and_restore_reject_slice_len_over_maxsize():
    """Astra P2 regression: slice_len = 10**350 must be rejected before mutation."""
    import copy
    from types import SimpleNamespace
    from tmt3.cl import t0_cache

    torch = pytest.importorskip("torch")
    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()

    rng = np.random.default_rng(7713)
    ngram_train = rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes()
    slices = [
        CESlice(domain="d", data=rng.integers(0, 256, size=20_001, dtype=np.uint8).tobytes())
        for _ in range(3)
    ]
    model = _FixedModel()
    res = evaluate_ce(model, slices, ngram_train=ngram_train)

    exported = ce_ruler.export_ngram_cache(ngram_train)
    huge_len = 10**350
    bad_entries = copy.deepcopy(exported)
    bad_entries[0]["slice_len"] = huge_len
    ce_ruler._clear_ngram_cache()
    assert ce_ruler.import_ngram_cache(
        bad_entries,
        train_bytes=ngram_train,
        max_order=ce_ruler.MAX_ORDER,
        r=ce_ruler.R,
        strict=True,
    ) == 0
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0

    names = [
        "T1_eval", "T2_eval", "T3_eval", "fw_retain_eval",
        "probes_eval", "probes_eval_shift", "synth_fact_eval",
    ]
    point = {k: {"status": "MEASURED", "val": 1.0} for k in names}
    point["fw_retain_eval"] = {
        "status": "MEASURED",
        "ngram_baseline_bpb": {"d": res.ngram_baseline["d"] / math.log(2.0)},
    }
    stack = SimpleNamespace(
        d_model=4,
        _key_cache={},
        key_cache_stats=lambda: {"rows": 0, "hits": 0, "misses": 0, "unique_computed": 0},
        router=SimpleNamespace(is_proto=False),
        set_label_policy=lambda _: None,
    )
    # Re-populate exported domain_slices before snapshotting.
    evaluate_ce(model, slices, ngram_train=ngram_train)
    snap = t0_cache._snapshot(point, stack, ngram=ngram_train, code_hash_value="code-len")
    bad_snap = copy.deepcopy(snap)
    bad_snap["ngram_cache"]["entries"][0]["slice_len"] = huge_len
    bad_snap["ngram_cache"]["domain_slices"]["d"][0][0][1] = huge_len

    ce_ruler._clear_ngram_cache()
    t0_cache._restore(
        bad_snap, stack, object(), torch, torch.device("cpu"),
        ngram=ngram_train, code_hash_value="code-len",
    )
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0
    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()


def test_t0_cache_evaluate_rejects_colliding_probe_nll_swap(tmp_path, monkeypatch):
    """Astra P1 regression: swapping NLLs between eval/probe.txt and
    eval_shift/probe.txt with a forged outer checksum must be rejected by
    t0_cache.evaluate via live expected_set_slices, while untampered warm
    restore imports all entries with 0 warm order8_nll calls.
    """
    import json
    from types import SimpleNamespace
    from tmt3.cl import eval as cl_eval
    from tmt3.cl import t0_cache

    torch = pytest.importorskip("torch")
    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()

    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("TMT_T0_CACHE_DIR", str(cache_dir))

    root = tmp_path / "repo"
    (root / "src/tmt3").mkdir(parents=True)
    (root / "tools").mkdir(parents=True)
    (root / "src/tmt3/a.py").write_text("v1")

    eval_dir = tmp_path / "eval"
    shift_dir = tmp_path / "eval_shift"
    eval_dir.mkdir()
    shift_dir.mkdir()

    rng = np.random.default_rng(7714)
    blob_len = 80_003
    ngram_train = rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes()
    eval_probe = rng.integers(0, 256, size=blob_len, dtype=np.uint8).tobytes()
    shift_probe = rng.integers(0, 256, size=blob_len, dtype=np.uint8).tobytes()
    task_blobs = {
        t: rng.integers(0, 256, size=blob_len, dtype=np.uint8).tobytes()
        for t in ("T1", "T2", "T3")
    }
    fw_retain = rng.integers(0, 256, size=blob_len, dtype=np.uint8).tobytes()
    (eval_dir / "probe.txt").write_bytes(eval_probe)
    (shift_dir / "probe.txt").write_bytes(shift_probe)

    corpus = SimpleNamespace(
        task_eval_bytes=lambda t: task_blobs[t],
        fw_retain_bytes=fw_retain,
    )
    cfg = SimpleNamespace(
        eval_dir_path=eval_dir,
        eval_shift_dir_path=shift_dir,
        max_eval_bytes=128_000,
    )
    load_probes = lambda path, limit: {
        p.name: p.read_bytes()[:limit] for p in sorted(path.glob("*.txt"))
    }
    model = _FixedModel()
    stack = SimpleNamespace(
        d_model=4,
        _key_cache={},
        _key_cache_stats={"hits": 0, "misses": 0},
        _key_cache_model_id=None,
        key_cache_stats=lambda: {"hits": 0, "misses": 0},
        router=SimpleNamespace(is_proto=False),
        set_label_policy=lambda _: None,
    )
    monkeypatch.setattr(t0_cache, "fingerprint", lambda **kw: "guard-collide")

    calls = 0
    orig_order8 = ce_ruler.order8_nll

    def counted_order8(data, *, train=None):
        nonlocal calls
        calls += 1
        return orig_order8(data, train=train)

    monkeypatch.setattr(ce_ruler, "order8_nll", counted_order8)

    def _compute():
        pt = {"synth_fact_eval": {"status": "MEASURED", "val": 1.0}}
        for set_name, blobs in (
            ("probes_eval", load_probes(eval_dir, cfg.max_eval_bytes)),
            ("probes_eval_shift", load_probes(shift_dir, cfg.max_eval_bytes)),
        ):
            res = cl_eval.evaluate_ce_sets(
                model, blobs, ngram_train=ngram_train, max_eval_bytes=cfg.max_eval_bytes, n_slices=3
            )
            pt[set_name] = res
        for t in ("T1", "T2", "T3"):
            res = cl_eval.evaluate_ce_sets(
                model, {t: task_blobs[t]}, ngram_train=ngram_train, max_eval_bytes=cfg.max_eval_bytes, n_slices=3
            )
            pt[f"{t}_eval"] = {
                "status": "MEASURED",
                "ngram_baseline_bpb": res["ngram_baseline_bpb"][t],
            }
        pt["fw_retain_eval"] = cl_eval.evaluate_ce_sets(
            model, {"fw_retain_eval": fw_retain}, ngram_train=ngram_train, max_eval_bytes=cfg.max_eval_bytes, n_slices=3
        )
        return pt

    def _run_eval():
        return t0_cache.evaluate(
            _compute,
            root=root,
            anchor_hash="anchor-collide",
            slice_mode="disjoint",
            prefix_len=32,
            torch=torch,
            model=model,
            stack=stack,
            device=torch.device("cpu"),
            cfg=cfg,
            corpus=corpus,
            train=b"",
            ngram=ngram_train,
            load_probes=load_probes,
            ruler_version=2,
            n_slices=3,
        )

    # 1. Cold publish (6 sets x 3 slices = 18 entries).
    cold = _run_eval()
    assert calls == 18
    assert cold["probes_eval"]["ngram_baseline_bpb"]["probe.txt"] != cold["probes_eval_shift"]["ngram_baseline_bpb"]["probe.txt"]

    # 2. Untampered warm restore imports all 18 entries with 0 warm calls.
    calls = 0
    _run_eval()
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 18
    warm_eval = cl_eval.evaluate_ce_sets(
        model, load_probes(eval_dir, cfg.max_eval_bytes), ngram_train=ngram_train, max_eval_bytes=cfg.max_eval_bytes, n_slices=3
    )
    warm_shift = cl_eval.evaluate_ce_sets(
        model, load_probes(shift_dir, cfg.max_eval_bytes), ngram_train=ngram_train, max_eval_bytes=cfg.max_eval_bytes, n_slices=3
    )
    assert calls == 0
    assert warm_eval["ngram_baseline_bpb"]["probe.txt"] == cold["probes_eval"]["ngram_baseline_bpb"]["probe.txt"]
    assert warm_shift["ngram_baseline_bpb"]["probe.txt"] == cold["probes_eval_shift"]["ngram_baseline_bpb"]["probe.txt"]

    # 3. Swap NLLs between eval/probe.txt and eval_shift/probe.txt and re-sign outer checksum.
    cache_files = list(cache_dir.glob("*.json"))
    assert len(cache_files) == 1
    cache_path = cache_files[0]
    _digest, raw_payload = cache_path.read_bytes().split(b"\n", 1)
    envelope = json.loads(raw_payload)
    snap = envelope["snapshot"]
    eval_shas = [
        (ce_ruler._sha256_hex(bytes(s.data)), len(s.data))
        for s in ce_ruler._expand_slices(
            {"probe.txt": eval_probe}, n_slices=3, slice_bytes=ce_ruler.DEFAULT_SLICE_BYTES, slice_mode="disjoint"
        )
    ]
    shift_shas = [
        (ce_ruler._sha256_hex(bytes(s.data)), len(s.data))
        for s in ce_ruler._expand_slices(
            {"probe.txt": shift_probe}, n_slices=3, slice_bytes=ce_ruler.DEFAULT_SLICE_BYTES, slice_mode="disjoint"
        )
    ]
    by_id = {(e["slice_sha256"], e["slice_len"]): e for e in snap["ngram_cache"]["entries"]}
    for a, b in zip(eval_shas, shift_shas):
        by_id[a]["nll"], by_id[b]["nll"] = by_id[b]["nll"], by_id[a]["nll"]
    forged_payload = t0_cache._encode(envelope)
    cache_path.write_bytes(t0_cache._sha(forged_payload).encode() + b"\n" + forged_payload)

    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()
    calls = 0
    _run_eval()
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0
    re_eval = cl_eval.evaluate_ce_sets(
        model, load_probes(eval_dir, cfg.max_eval_bytes), ngram_train=ngram_train, max_eval_bytes=cfg.max_eval_bytes, n_slices=3
    )
    re_shift = cl_eval.evaluate_ce_sets(
        model, load_probes(shift_dir, cfg.max_eval_bytes), ngram_train=ngram_train, max_eval_bytes=cfg.max_eval_bytes, n_slices=3
    )
    assert calls == 6
    assert re_eval["ngram_baseline_bpb"]["probe.txt"] == cold["probes_eval"]["ngram_baseline_bpb"]["probe.txt"]
    assert re_shift["ngram_baseline_bpb"]["probe.txt"] == cold["probes_eval_shift"]["ngram_baseline_bpb"]["probe.txt"]

    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()


def test_t0_cache_rejects_swapped_per_slice_nlls_within_same_domain(tmp_path, monkeypatch):
    import torch
    from types import SimpleNamespace
    from tmt3.cl import eval as cl_eval

    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()

    root = tmp_path / "repo"
    (root / "src" / "tmt3" / "cl").mkdir(parents=True)
    (root / "src" / "tmt3" / "cl" / "dummy.py").write_text("X = 1\n")
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("TMT_T0_CACHE_DIR", str(cache_dir))

    eval_dir = tmp_path / "eval"
    shift_dir = tmp_path / "eval_shift"
    eval_dir.mkdir()
    shift_dir.mkdir()

    rng = np.random.default_rng(9911)
    blob_len = 80_003
    ngram_train = rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes()
    eval_probe = rng.integers(0, 256, size=blob_len, dtype=np.uint8).tobytes()
    shift_probe = rng.integers(0, 256, size=blob_len, dtype=np.uint8).tobytes()
    task_blobs = {
        t: rng.integers(0, 256, size=blob_len, dtype=np.uint8).tobytes()
        for t in ("T1", "T2", "T3")
    }
    fw_retain = rng.integers(0, 256, size=blob_len, dtype=np.uint8).tobytes()
    (eval_dir / "probe.txt").write_bytes(eval_probe)
    (shift_dir / "probe.txt").write_bytes(shift_probe)

    corpus = SimpleNamespace(
        task_eval_bytes=lambda t: task_blobs[t],
        fw_retain_bytes=fw_retain,
    )
    cfg = SimpleNamespace(
        eval_dir_path=eval_dir,
        eval_shift_dir_path=shift_dir,
        max_eval_bytes=128_000,
    )
    load_probes = lambda path, limit: {
        p.name: p.read_bytes()[:limit] for p in sorted(path.glob("*.txt"))
    }
    model = _FixedModel()
    stack = SimpleNamespace(
        d_model=4,
        _key_cache={},
        _key_cache_stats={"hits": 0, "misses": 0},
        _key_cache_model_id=None,
        key_cache_stats=lambda: {"hits": 0, "misses": 0},
        router=SimpleNamespace(is_proto=False),
        set_label_policy=lambda _: None,
    )
    monkeypatch.setattr(t0_cache, "fingerprint", lambda **kw: "guard-within-domain")

    calls = 0
    orig_order8 = ce_ruler.order8_nll

    def counted_order8(data, *, train=None):
        nonlocal calls
        calls += 1
        return orig_order8(data, train=train)

    monkeypatch.setattr(ce_ruler, "order8_nll", counted_order8)

    def _compute():
        pt = {"synth_fact_eval": {"status": "MEASURED", "val": 1.0}}
        for set_name, blobs in (
            ("probes_eval", load_probes(eval_dir, cfg.max_eval_bytes)),
            ("probes_eval_shift", load_probes(shift_dir, cfg.max_eval_bytes)),
        ):
            pt[set_name] = cl_eval.evaluate_ce_sets(
                model, blobs, ngram_train=ngram_train, max_eval_bytes=cfg.max_eval_bytes, n_slices=3
            )
        for t in ("T1", "T2", "T3"):
            res = cl_eval.evaluate_ce_sets(
                model, {t: task_blobs[t]}, ngram_train=ngram_train, max_eval_bytes=cfg.max_eval_bytes, n_slices=3
            )
            pt[f"{t}_eval"] = {
                "status": "MEASURED",
                "ngram_baseline_bpb": res["ngram_baseline_bpb"][t],
            }
        pt["fw_retain_eval"] = cl_eval.evaluate_ce_sets(
            model, {"fw_retain_eval": fw_retain}, ngram_train=ngram_train, max_eval_bytes=cfg.max_eval_bytes, n_slices=3
        )
        return pt

    def _run_eval():
        return t0_cache.evaluate(
            _compute,
            root=root,
            anchor_hash="anchor-within-domain",
            slice_mode="disjoint",
            prefix_len=32,
            torch=torch,
            model=model,
            stack=stack,
            device=torch.device("cpu"),
            cfg=cfg,
            corpus=corpus,
            train=b"",
            ngram=ngram_train,
            load_probes=load_probes,
            ruler_version=2,
            n_slices=3,
        )

    cold = _run_eval()
    assert calls == 18

    # Swap two per-slice NLLs within the SAME domain (eval/probe.txt),
    # preserving the domain mean, and re-sign the outer checksum.
    cache_files = list(cache_dir.glob("*.json"))
    assert len(cache_files) == 1
    cache_path = cache_files[0]
    _digest, raw_payload = cache_path.read_bytes().split(b"\n", 1)
    envelope = json.loads(raw_payload)
    snap = envelope["snapshot"]
    eval_shas = [
        (ce_ruler._sha256_hex(bytes(s.data)), len(s.data))
        for s in ce_ruler._expand_slices(
            {"probe.txt": eval_probe}, n_slices=3, slice_bytes=ce_ruler.DEFAULT_SLICE_BYTES, slice_mode="disjoint"
        )
    ]
    by_id = {(e["slice_sha256"], e["slice_len"]): e for e in snap["ngram_cache"]["entries"]}
    s0, s1 = eval_shas[0], eval_shas[1]
    assert by_id[s0]["nll"] != by_id[s1]["nll"]
    by_id[s0]["nll"], by_id[s1]["nll"] = by_id[s1]["nll"], by_id[s0]["nll"]
    forged_payload = t0_cache._encode(envelope)
    cache_path.write_bytes(t0_cache._sha(forged_payload).encode() + b"\n" + forged_payload)

    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()
    calls = 0
    _run_eval()
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0

    re_eval = cl_eval.evaluate_ce_sets(
        model, load_probes(eval_dir, cfg.max_eval_bytes), ngram_train=ngram_train, max_eval_bytes=cfg.max_eval_bytes, n_slices=3
    )
    assert calls == 3
    assert re_eval["ngram_baseline_bpb"]["probe.txt"] == cold["probes_eval"]["ngram_baseline_bpb"]["probe.txt"]

    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()


def _make_per_slice_digest_fixture():
    from types import SimpleNamespace

    rng = np.random.default_rng(9921)
    ngram_train = rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes()
    slices = [
        CESlice(domain="d", data=rng.integers(0, 256, size=20_001, dtype=np.uint8).tobytes())
        for _ in range(3)
    ]
    model = _FixedModel()
    res = evaluate_ce(model, slices, ngram_train=ngram_train)
    names = (
        "T1_eval",
        "T2_eval",
        "T3_eval",
        "fw_retain_eval",
        "probes_eval",
        "probes_eval_shift",
        "synth_fact_eval",
    )
    point = {k: {"status": "MEASURED", "val": 1.0} for k in names}
    point["fw_retain_eval"] = {
        "status": "MEASURED",
        "ngram_baseline_bpb": {"d": res.ngram_baseline["d"] / math.log(2.0)},
    }
    stack = SimpleNamespace(
        d_model=4,
        _key_cache={},
        key_cache_stats=lambda: {"hits": 0, "misses": 0},
        router=SimpleNamespace(is_proto=False),
        set_label_policy=lambda _: None,
    )
    snap = t0_cache._snapshot(point, stack, ngram=ngram_train, code_hash_value="code-sha")
    return ngram_train, stack, snap


def test_per_slice_nll_sha256_missing_key_fails_closed():
    import copy

    torch = pytest.importorskip("torch")
    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()
    ngram_train, stack, snap = _make_per_slice_digest_fixture()
    missing = copy.deepcopy(snap)
    missing["ngram_cache"].pop("per_slice_nll_sha256")
    ce_ruler._clear_ngram_cache()
    t0_cache._restore(
        missing, stack, object(), torch, torch.device("cpu"),
        ngram=ngram_train, code_hash_value="code-sha",
    )
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0


def test_per_slice_nll_sha256_null_value_fails_closed():
    import copy

    torch = pytest.importorskip("torch")
    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()
    ngram_train, stack, snap = _make_per_slice_digest_fixture()
    null_snap = copy.deepcopy(snap)
    null_snap["ngram_cache"]["per_slice_nll_sha256"] = None
    ce_ruler._clear_ngram_cache()
    t0_cache._restore(
        null_snap, stack, object(), torch, torch.device("cpu"),
        ngram=ngram_train, code_hash_value="code-sha",
    )
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0


@pytest.mark.parametrize("bad_digest", ["", "abc", "0" * 63, "0" * 65, "z" * 64, "A" * 64, 123, ["a"] * 64])
def test_per_slice_nll_sha256_malformed_fails_closed(bad_digest):
    import copy

    torch = pytest.importorskip("torch")
    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()
    ngram_train, stack, snap = _make_per_slice_digest_fixture()
    bad_snap = copy.deepcopy(snap)
    bad_snap["ngram_cache"]["per_slice_nll_sha256"] = bad_digest
    ce_ruler._clear_ngram_cache()
    t0_cache._restore(
        bad_snap, stack, object(), torch, torch.device("cpu"),
        ngram=ngram_train, code_hash_value="code-sha",
    )
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0


def test_per_slice_nll_sha256_wrong_digest_fails_closed():
    import copy

    torch = pytest.importorskip("torch")
    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()
    ngram_train, stack, snap = _make_per_slice_digest_fixture()
    wrong_snap = copy.deepcopy(snap)
    orig = wrong_snap["ngram_cache"]["per_slice_nll_sha256"]
    wrong_snap["ngram_cache"]["per_slice_nll_sha256"] = ("0" if orig[0] != "0" else "1") + orig[1:]
    ce_ruler._clear_ngram_cache()
    t0_cache._restore(
        wrong_snap, stack, object(), torch, torch.device("cpu"),
        ngram=ngram_train, code_hash_value="code-sha",
    )
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0


def test_per_slice_nll_sha256_swapped_slices_same_domain_fails_closed():
    import copy

    torch = pytest.importorskip("torch")
    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()
    ngram_train, stack, snap = _make_per_slice_digest_fixture()
    swapped = copy.deepcopy(snap)
    entries = swapped["ngram_cache"]["entries"]
    assert entries[0]["nll"] != entries[1]["nll"]
    entries[0]["nll"], entries[1]["nll"] = entries[1]["nll"], entries[0]["nll"]
    ce_ruler._clear_ngram_cache()
    t0_cache._restore(
        swapped, stack, object(), torch, torch.device("cpu"),
        ngram=ngram_train, code_hash_value="code-sha",
    )
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0
