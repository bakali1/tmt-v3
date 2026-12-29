"""Gate for the CE ruler (unified plan §7.1 ruler 1).

Required by the Phase-0 exit gate:
  * on synthetic data with a known distribution, CE is exact and its SE
    shrinks with slice count (a CE without its SE is not a result);
  * a deliberately corrupted checkpoint fixture is rejected;
  * the n-gram baseline is always reported beside the per-domain CE.
"""

import math

import numpy as np
import pytest

from tmt3.eval.ce_ruler import (
    CEResult,
    CESlice,
    CheckpointError,
    OverlapError,
    TableByteModel,
    checkpoint_digest,
    evaluate_ce,
    load_checkpoint,
    write_checkpoint,
)
from tmt3.eval.ngram import order8_nll

SLICE = 20_000


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
class FixedModel:
    """Context-free byte distribution with a known CE (a good test oracle)."""

    def __init__(self, probs):
        self.probs = np.asarray(probs, dtype=np.float64)
        with np.errstate(divide="ignore"):
            self.logp = np.log(self.probs)

    def logprobs(self, data: bytes) -> np.ndarray:
        return np.tile(self.logp, (len(data), 1))


def draw(rng, p, n_bytes):
    return rng.choice(len(p), size=n_bytes, p=p).astype(np.uint8).tobytes()


def blob(rng, p, n_slices=3):
    """A domain blob large enough for n_slices strictly disjoint windows."""
    return draw(rng, p, n_slices * (SLICE + 1) + SLICE)


def four_symbol_probs(p):
    q = np.zeros(256)
    q[:4] = p
    return q


# ---------------------------------------------------------------------------
# known distribution -> exact CE, and SE shrinks with slice count
# ---------------------------------------------------------------------------
def test_known_distribution_exact_ce():
    rng = np.random.default_rng(0)
    model = FixedModel(four_symbol_probs([0.25, 0.25, 0.25, 0.25]))
    data = blob(rng, [0.4, 0.3, 0.2, 0.1])
    r = evaluate_ce(model, {"synthetic": data})
    # every scored byte comes from the model's support with p = 1/4
    assert r.nats_per_byte == pytest.approx(math.log(4), abs=1e-12)
    assert r.se == pytest.approx(0.0, abs=1e-12)
    assert r.n_slices == 3
    assert r.n_bytes == 3 * SLICE


def test_frozen_ngram_score_memo_is_exact_and_bounded(monkeypatch):
    import tmt3.eval.ce_ruler as ruler

    ruler._clear_ngram_cache()
    calls = []
    original = ruler.order8_nll

    def counted(data, *, train=None):
        calls.append((data, train))
        return original(data, train=train)

    monkeypatch.setattr(ruler, "order8_nll", counted)
    train = b"training bytes" * 9
    heldout = b"heldout slice" * 13
    expected = original(heldout, train=train)
    first = ruler._cached_ngram_nll(heldout, train)
    second = ruler._cached_ngram_nll(bytes(heldout), bytes(train))

    assert first == expected == second
    assert calls == [(heldout, train)]
    assert ruler._NGRAM_CACHE_BYTES == len(heldout) + len(train)
    ruler._clear_ngram_cache()
    assert ruler._NGRAM_CACHE_BYTES == 0
    assert not ruler._NGRAM_CACHE

    monkeypatch.setattr(ruler, "_NGRAM_CACHE_LIMIT_BYTES", 16)
    ruler._cached_ngram_nll(b"data1", b"train")
    ruler._cached_ngram_nll(b"data2", b"train")
    assert ruler._NGRAM_CACHE_BYTES <= ruler._NGRAM_CACHE_LIMIT_BYTES
    assert len(ruler._NGRAM_CACHE) == 1
    ruler._cached_ngram_nll(b"data1", b"train")
    assert len(calls) == 4  # evicted inputs are recomputed exactly
    ruler._clear_ngram_cache()


def test_v3_ruler_is_opt_in_and_enforces_disjoint_minimum():
    from tmt3.eval.ce_ruler import (
        PHASE5_RULER_VERSION,
        min_disjoint_bytes,
        validate_ruler_config,
    )

    assert validate_ruler_config(3) == (2, 3)
    assert validate_ruler_config(16, PHASE5_RULER_VERSION) == (3, 16)
    assert min_disjoint_bytes(16, SLICE) == 340_016
    with pytest.raises(ValueError, match="16–32"):
        validate_ruler_config(15, PHASE5_RULER_VERSION)
    with pytest.raises(ValueError, match="16–32"):
        validate_ruler_config(33, PHASE5_RULER_VERSION)
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_ce(
            FixedModel(four_symbol_probs([0.25] * 4)),
            {"d": b"x" * min_disjoint_bytes(16, SLICE)},
            n_slices=16,
            ruler_version=PHASE5_RULER_VERSION,
            slice_mode="legacy_overlap",
        )


def test_v3_requires_configured_count_for_explicit_slices_and_integer_config():
    from tmt3.eval.ce_ruler import CESlice, PHASE5_RULER_VERSION, validate_ruler_config

    model = FixedModel(four_symbol_probs([0.25] * 4))
    data = b"x" * (SLICE + 1)
    with pytest.raises(ValueError, match="exactly 16"):
        evaluate_ce(
            model,
            [CESlice("d", data) for _ in range(15)],
            n_slices=16,
            ruler_version=PHASE5_RULER_VERSION,
        )
    with pytest.raises(ValueError, match="20001"):
        evaluate_ce(
            model,
            [CESlice("d", b"x" * 100) for _ in range(16)],
            n_slices=16,
            ruler_version=PHASE5_RULER_VERSION,
        )
    for bad in (3.0, 3.5, True):
        with pytest.raises(ValueError, match="integer"):
            validate_ruler_config(bad)
    for bad in (2.0, 2.5, False):
        with pytest.raises(ValueError, match="integer"):
            validate_ruler_config(16, bad)


def test_ce_se_shrinks_with_slice_count():
    p = np.array([0.5, 0.3, 0.15, 0.05])      # data
    q = np.array([0.6, 0.25, 0.1, 0.05])      # model: same support, wrong shape
    model = FixedModel(four_symbol_probs(q))
    # analytic per-byte variance of -log q(X) under p: the ruler's SE is
    # sqrt(var / (slice_bytes * n_slices)), so it must shrink as 1/sqrt(S)
    neg_log_q = -np.log(q)
    var = float((p * (neg_log_q - (p * neg_log_q).sum()) ** 2).sum())

    def run(seed, n_slices):
        rng = np.random.default_rng(seed)
        data = draw(rng, p, n_slices * (SLICE + 1) + SLICE)
        return evaluate_ce(model, {"d": data}, n_slices=n_slices)

    ratios = []
    for seed in range(4):
        r3, r12 = run(seed, 3), run(seed, 12)
        # the 12-slice SE is a low-noise estimate: match the analytic value
        expected = math.sqrt(var / (SLICE * 12))
        assert 0.6 * expected < r12.se < 1.5 * expected
        ratios.append(r12.se / r3.se)
    # same slice size, 4x the slices -> SE shrinks (median kills the 2-dof
    # noise of the 3-slice SE)
    assert float(np.median(ratios)) < 0.7
    # all runs estimate the same CE
    assert abs(r12.nats_per_byte - r3.nats_per_byte) < 3 * r3.se


# ---------------------------------------------------------------------------
# corrupted checkpoint fixtures are rejected
# ---------------------------------------------------------------------------
def _valid_table():
    ctx = np.array(
        [0,
         int.from_bytes(b"a".ljust(8, b"\0"), "big"),
         int.from_bytes(b"ab".ljust(8, b"\0"), "big")],
        dtype=np.uint64)
    table = np.full((3, 256), -math.log(256.0))
    table[1] = -np.inf
    table[1, ord("b")] = math.log(0.5)   # after "a": b with p=.5
    table[1, ord("a")] = math.log(0.5)
    table[2] = -np.inf
    table[2, ord("c")] = math.log(1.0)   # after "ab": c certain
    return ctx, table


def test_valid_checkpoint_loads_and_scores(tmp_path):
    ctx, table = _valid_table()
    path = tmp_path / "ckpt.npz"
    digest = write_checkpoint(path, ctx, table)
    assert load_checkpoint(path) is not None
    m = load_checkpoint(path)
    lp = m.logprobs(b"abc")
    assert lp.shape == (3, 256)
    assert np.exp(lp).sum(axis=1) == pytest.approx(np.ones(3))
    assert lp[2, ord("c")] == pytest.approx(0.0)
    # the ruler accepts the checkpoint path end to end
    rng = np.random.default_rng(2)
    data = blob(rng, [0.4, 0.3, 0.2, 0.1])
    r = evaluate_ce(path, {"d": data})
    assert np.isfinite(r.nats_per_byte) and np.isfinite(r.se)
    assert digest == checkpoint_digest(ctx, table)


def test_corrupted_checkpoint_rejected(tmp_path):
    ctx, table = _valid_table()
    good = tmp_path / "good.npz"
    write_checkpoint(good, ctx, table)
    with np.load(good) as d:
        base = {key: np.array(d[key]) for key in d.files}

    def save(name, **over):
        data = {**base, **over}
        path = tmp_path / name
        np.savez(path, **data)
        return path

    def with_digest(**over):
        data = {**base, **over}
        c = data["contexts"].astype(np.uint64)
        lp = data["logprobs"].astype(np.float64)
        data["sha256"] = np.array(checkpoint_digest(c, lp))
        return data

    cases = {}

    # 1. a tampered table (stale hash)
    bad = base["logprobs"].copy()
    bad[0, 0] += 0.25
    cases["hash_mismatch"] = save("hash_mismatch.npz", logprobs=bad)

    # 2. NaN injected AND the hash recomputed: the value check must catch it
    nan = base["logprobs"].copy()
    nan[1, 3] = np.nan
    cases["nan"] = tmp_path / "nan.npz"
    np.savez(cases["nan"], **with_digest(logprobs=nan))

    # 3. a missing required array
    cases["missing"] = tmp_path / "missing.npz"
    np.savez(cases["missing"], format=base["format"],
             contexts=base["contexts"], sha256=base["sha256"])

    # 4. wrong format magic
    cases["format"] = save("format.npz", format=np.array("tmt3.ce_checkpoint.v0"))

    # 5. unsorted contexts (hash recomputed)
    unsorted_ctx = base["contexts"][[0, 2, 1]].copy()
    cases["unsorted"] = tmp_path / "unsorted.npz"
    np.savez(cases["unsorted"],
             **with_digest(contexts=unsorted_ctx))

    # 6. an unnormalized row (hash recomputed)
    unnorm = base["logprobs"].copy()
    unnorm[0, :] = -math.log(128.0)
    cases["unnormalized"] = tmp_path / "unnormalized.npz"
    np.savez(cases["unnormalized"], **with_digest(logprobs=unnorm))

    # 7. a wrong table shape (hash recomputed)
    flat = base["logprobs"][:, :255].copy()
    cases["shape"] = tmp_path / "shape.npz"
    np.savez(cases["shape"], **with_digest(logprobs=flat))

    # 8. a truncated / unreadable file
    trunc = tmp_path / "trunc.npz"
    trunc.write_bytes(b"PK\x03\x04 definitely not a complete npz")
    cases["truncated"] = trunc

    for name, path in cases.items():
        with pytest.raises(CheckpointError):
            load_checkpoint(path)
    # ... and the ruler rejects a corrupted checkpoint too, end to end
    rng = np.random.default_rng(3)
    data = blob(rng, [0.4, 0.3, 0.2, 0.1])
    with pytest.raises(CheckpointError):
        evaluate_ce(cases["hash_mismatch"], {"d": data})


# ---------------------------------------------------------------------------
# ruler protocol: floors, guards, aggregation
# ---------------------------------------------------------------------------
def test_minimum_slices_and_bytes_enforced():
    model = FixedModel(four_symbol_probs([0.25, 0.25, 0.25, 0.25]))
    rng = np.random.default_rng(4)
    data = draw(rng, [0.25] * 4, SLICE + 1)
    # one domain with only 2 slices: no SE -> no result
    with pytest.raises(ValueError, match="slices"):
        evaluate_ce(model, [CESlice("d", data), CESlice("d", data[::-1])])
    # a slice shorter than 20k scored bytes is rejected
    with pytest.raises(ValueError, match="bytes"):
        evaluate_ce(model, [CESlice("d", data[:SLICE]), CESlice("d", data),
                            CESlice("d", data[::-1])])
    # a blob too small to cut into 3 disjoint windows is rejected
    with pytest.raises(ValueError, match="small"):
        evaluate_ce(model, {"d": data})


def test_overlap_guard():
    model = FixedModel(four_symbol_probs([0.25, 0.25, 0.25, 0.25]))
    rng = np.random.default_rng(5)
    a = draw(rng, [0.25] * 4, SLICE + 1)
    b = draw(rng, [0.25] * 4, SLICE + 1)
    c = draw(rng, [0.25] * 4, SLICE + 1)
    slices = [CESlice("d", a), CESlice("d", b), CESlice("d", c)]
    # held-out bytes reachable from the training bytes -> refuse to measure
    with pytest.raises(OverlapError):
        evaluate_ce(model, slices, train_data=b"prefix" + a + b" suffix")
    with pytest.raises(OverlapError):
        evaluate_ce(model, slices, train_data={"d": c})
    # ... also when the training bytes ride on the slice itself
    with pytest.raises(OverlapError):
        evaluate_ce(model, [CESlice("d", a, train=a + b"x"), slices[1],
                            slices[2]])
    # identical held-out slices are an overlap too (3 per domain so the
    # slice-count floor does not fire first)
    with pytest.raises(OverlapError):
        evaluate_ce(model, [CESlice("d", a), CESlice("d", b), CESlice("d", c),
                            CESlice("e", a), CESlice("e", b), CESlice("e", c)])
    # disjoint bytes are clean
    r = evaluate_ce(model, slices, train_data=b"other bytes entirely")
    assert np.isfinite(r.nats_per_byte)


def test_ngram_baseline_and_previous_reported():
    rng = np.random.default_rng(6)
    p = np.array([0.5, 0.3, 0.15, 0.05])
    model = FixedModel(four_symbol_probs([0.6, 0.25, 0.1, 0.05]))
    slices = {"in_domain": blob(rng, p), "shift": blob(rng, p),
              "cross_domain": blob(rng, p)}
    r = evaluate_ce(model, slices, previous={"in_domain": 1.5,
                                            "shift": 2.0,
                                            "cross_domain": 3.0})
    assert set(r.ngram_baseline) == set(slices)
    assert all(np.isfinite(v) and v > 0 for v in r.ngram_baseline.values())
    assert r.previous == {"in_domain": 1.5, "shift": 2.0, "cross_domain": 3.0}
    # a previous checkpoint can also be a model: re-scored on the same slices
    r2 = evaluate_ce(model, slices, previous=FixedModel(
        four_symbol_probs([0.25, 0.25, 0.25, 0.25])))
    assert set(r2.previous) == set(slices)
    assert all(0 < v < 100 for v in r2.previous.values())


def test_aggregate_is_mean_of_domain_means():
    rng = np.random.default_rng(7)
    # a non-uniform model over 8 symbols; domains drawn from different supports
    q = np.zeros(256)
    q[:8] = np.array([0.4, 0.2, 0.1, 0.1, 0.07, 0.06, 0.05, 0.02])
    model = FixedModel(q)
    # domain A uses the likely bytes, domain B the unlikely ones -> B has higher CE
    pA = np.array([0.7, 0.2, 0.06, 0.04])
    pB = np.array([0.02, 0.03, 0.05, 0.9])
    slices = {}
    for dom, p in (("in_domain", pA), ("cross_domain", pB)):
        for s in range(4):
            data = draw(rng, p, SLICE + 1)
            slices.setdefault(dom, b"")
            slices[dom] += data  # one blob per domain, cut into 3 disjoint slices
    r = evaluate_ce(model, {d: v[:3 * (SLICE + 1) + SLICE] for d, v in slices.items()},
                    n_slices=3)
    assert r.per_domain["cross_domain"] > r.per_domain["in_domain"]
    assert r.nats_per_byte == pytest.approx(
        float(np.mean(list(r.per_domain.values()))))
    se_d = np.array([r.per_domain_se[d] for d in r.per_domain])
    assert r.se == pytest.approx(float(np.sqrt((se_d ** 2).sum()) / len(se_d)))
    row = r.as_row()
    assert row["ce_nats_per_byte"] == r.nats_per_byte
    assert row["ce_se"] == r.se
    assert all(f"ngram8[{d}]" in row for d in r.per_domain)


def test_broken_model_output_rejected():
    rng = np.random.default_rng(8)
    data = blob(rng, [0.25] * 4)

    class NanModel:
        def logprobs(self, d):
            out = np.full((len(d), 256), -math.log(256.0))
            out[1, 0] = np.nan
            return out

    class ZeroProbModel:
        """Assigns probability 0 to every byte after position 0."""

        def logprobs(self, d):
            out = np.full((len(d), 256), -np.inf)
            out[:, 0] = 0.0
            return out

    with pytest.raises(ValueError):
        evaluate_ce(NanModel(), {"d": data})
    with pytest.raises(ValueError):
        evaluate_ce(ZeroProbModel(), {"d": data})


def test_single_query_protocol_and_callable_model():
    """A model may be a plain callable prefix -> log-probs (no .logprobs)."""
    rng = np.random.default_rng(9)
    data = blob(rng, [0.25] * 4)
    probs = four_symbol_probs([0.25, 0.25, 0.25, 0.25])
    with np.errstate(divide="ignore"):
        logp = np.log(probs)

    def model(prefix: bytes) -> np.ndarray:
        return logp

    r = evaluate_ce(model, {"d": data})
    assert r.nats_per_byte == pytest.approx(math.log(4), abs=1e-12)
    assert r.se == pytest.approx(0.0, abs=1e-12)


def test_ngram_baseline_is_the_fork_protocol_with_training_bytes():
    """With training bytes, the baseline is frozen on held-out (no adaptation)."""
    rng = np.random.default_rng(10)
    train = draw(rng, [0.5, 0.3, 0.15, 0.05], 50_000)
    held = draw(rng, [0.5, 0.3, 0.15, 0.05], SLICE + 1)
    frozen = order8_nll(held, train=train)
    adaptive = order8_nll(held, train=train, adapt=True)
    prequential = order8_nll(held)
    assert np.isfinite(frozen) and np.isfinite(adaptive)
    assert frozen != adaptive
    assert prequential != frozen
    model = FixedModel(four_symbol_probs([0.25, 0.25, 0.25, 0.25]))
    others = [
        draw(rng, [0.5, 0.3, 0.15, 0.05], SLICE + 1),
        draw(rng, [0.5, 0.3, 0.15, 0.05], SLICE + 1),
    ]
    r = evaluate_ce(model, [CESlice("d", held, train=train),
                           CESlice("d", others[0]),
                           CESlice("d", others[1])],
                    train_data={"d": train})
    assert r.ngram_baseline["d"] == pytest.approx(
        (frozen + sum(order8_nll(o, train=train) for o in others)) / 3)


def test_ngram_train_is_the_baseline_table_only(monkeypatch):
    """ngram_train replaces train_data for order8_nll; the guard keeps train_data."""
    rng = np.random.default_rng(13)
    model = FixedModel(four_symbol_probs([0.25, 0.25, 0.25, 0.25]))
    full = draw(rng, [0.25] * 4, 80_000)
    sample = draw(rng, [0.25] * 4, 1_000)
    slices = [CESlice("d", draw(rng, [0.25] * 4, SLICE + 1)) for _ in range(3)]
    seen: list[bytes | None] = []

    def fake_order8(data, train=None, adapt=None):
        seen.append(train)
        return 1.0

    monkeypatch.setattr("tmt3.eval.ce_ruler.order8_nll", fake_order8)
    r = evaluate_ce(model, slices, train_data=full, ngram_train=sample)
    assert seen == [sample] * len(slices)
    assert r.ngram_baseline == {"d": 1.0}
    # without ngram_train the baseline still trains on train_data (unchanged)
    seen.clear()
    evaluate_ce(model, slices, train_data=full)
    assert seen == [full] * len(slices)


def test_overlap_guard_uses_the_full_train_data_not_the_ngram_sample():
    """A bounded ngram_train never hides an overlap with the full corpus."""
    model = FixedModel(four_symbol_probs([0.25, 0.25, 0.25, 0.25]))
    rng = np.random.default_rng(14)
    a, b, c = (draw(rng, [0.25] * 4, SLICE + 1) for _ in range(3))
    slices = [CESlice("d", a), CESlice("d", b), CESlice("d", c)]
    ngram_sample = b"s" * 4_096
    assert a not in ngram_sample
    with pytest.raises(OverlapError):
        evaluate_ce(model, slices, train_data=b"prefix" + a + b"suffix",
                    ngram_train=ngram_sample)
    # ... and the same run is clean once the full training bytes are disjoint
    r = evaluate_ce(model, slices, train_data=b"other bytes entirely",
                    ngram_train=ngram_sample)
    assert np.isfinite(r.nats_per_byte)


def test_result_always_carries_an_se():
    rng = np.random.default_rng(11)
    model = FixedModel(four_symbol_probs([0.25, 0.25, 0.25, 0.25]))
    r = evaluate_ce(model, {"d": blob(rng, [0.25] * 4)})
    assert isinstance(r, CEResult)
    assert np.isfinite(r.se) and r.se >= 0.0
    assert r.slice_mode == "disjoint"
    assert r.as_row()["ce_slice_mode"] == "disjoint"


def test_disjoint_rejects_60003_blob_and_reports_80003_minimum():
    """Issue #20: 3 x 20,000 B strictly disjoint needs 80,003 B, not 60,003 B."""
    from tmt3.eval.ce_ruler import min_disjoint_bytes

    assert min_disjoint_bytes(3, SLICE) == 80_003
    rng = np.random.default_rng(20)
    model = FixedModel(four_symbol_probs([0.25, 0.25, 0.25, 0.25]))
    short = draw(rng, [0.25] * 4, 60_003)
    with pytest.raises(ValueError, match="80003"):
        evaluate_ce(model, {"d": short})
    # One byte short of 80,003 also fails.
    with pytest.raises(ValueError, match="80003"):
        evaluate_ce(model, {"d": draw(rng, [0.25] * 4, 80_002)})
    # Exactly 80,003 succeeds with strictly non-overlapping slices.
    ok = evaluate_ce(model, {"d": draw(rng, [0.25] * 4, 80_003)})
    assert ok.slice_mode == "disjoint"
    assert ok.n_slices == 3
    assert ok.n_bytes == 3 * SLICE


def test_legacy_overlap_mode_accepts_60003_blob_and_matches_legacy_stride():
    """Legacy overlapping mode stays selectable for historical RESULTS.md rows."""
    from tmt3.eval.ce_ruler import _split_slices

    rng = np.random.default_rng(21)
    model = FixedModel(four_symbol_probs([0.25, 0.25, 0.25, 0.25]))
    short = draw(rng, [0.25] * 4, 60_003)
    legacy_windows = _split_slices(short, 3, SLICE, slice_mode="legacy_overlap")
    assert len(legacy_windows) == 3
    assert legacy_windows[0] == short[0 : SLICE + 1]
    assert legacy_windows[1] == short[13_334 : 13_334 + SLICE + 1]
    assert legacy_windows[2] == short[26_668 : 26_668 + SLICE + 1]

    r = evaluate_ce(model, {"d": short}, slice_mode="legacy_overlap")
    assert r.slice_mode == "legacy_overlap"
    assert r.as_row()["ce_slice_mode"] == "legacy_overlap"
    assert r.n_slices == 3
    assert r.n_bytes == 3 * SLICE

    with pytest.raises(ValueError, match="unknown slice_mode"):
        evaluate_ce(model, {"d": short}, slice_mode="bogus_mode")


def test_overlap_guard_catches_interval_and_partial_byte_overlap():
    """Issue #20: disjoint guard catches both span overlap and raw partial overlap."""
    rng = np.random.default_rng(22)
    model = FixedModel(four_symbol_probs([0.25, 0.25, 0.25, 0.25]))
    raw = draw(rng, [0.25] * 4, 80_003)
    # 1) Explicit half-open interval overlap (even 1 byte shared context!)
    s0 = CESlice("d", raw[0 : SLICE + 1], start=0, end=SLICE + 1, source_id="d")
    s1 = CESlice("d", raw[SLICE : 2 * SLICE + 1], start=SLICE, end=2 * SLICE + 1, source_id="d")
    s2 = CESlice("d", raw[2 * (SLICE + 1) : 2 * (SLICE + 1) + SLICE + 1],
                 start=2 * (SLICE + 1), end=2 * (SLICE + 1) + SLICE + 1, source_id="d")
    with pytest.raises(OverlapError, match="overlap by 1 bytes"):
        evaluate_ce(model, [s0, s1, s2])

    # 2) Offset-less partial byte overlap (e.g. shifted sliding window)
    a = raw[0 : SLICE + 1]
    b = raw[13_334 : 13_334 + SLICE + 1]
    c = raw[2 * (SLICE + 1) : 2 * (SLICE + 1) + SLICE + 1]
    with pytest.raises(OverlapError, match="partial byte overlap"):
        evaluate_ce(model, [CESlice("d", a), CESlice("d", b), CESlice("d", c)])

    # 3) Negative start offset rejected; shared 128B header across distinct domains allowed
    with pytest.raises(OverlapError, match="negative start"):
        evaluate_ce(model, [
            CESlice("d", raw[0 : SLICE + 1], start=-1, end=SLICE, source_id="d"),
            CESlice("d", raw[SLICE + 1 : 2 * (SLICE + 1)], start=SLICE + 1, end=2 * (SLICE + 1), source_id="d"),
            CESlice("d", raw[2 * (SLICE + 1) : 3 * (SLICE + 1)], start=2 * (SLICE + 1), end=3 * (SLICE + 1), source_id="d"),
        ])
    header = draw(rng, [0.25] * 4, 160)
    body_a = draw(rng, [0.25] * 4, SLICE + 1 - len(header))
    body_b = draw(rng, [0.25] * 4, SLICE + 1 - len(header))
    r_cross = evaluate_ce(model, [
        CESlice("dom_a", header + body_a),
        CESlice("dom_a", draw(rng, [0.25] * 4, SLICE + 1)),
        CESlice("dom_a", draw(rng, [0.25] * 4, SLICE + 1)),
        CESlice("dom_b", header + body_b),
        CESlice("dom_b", draw(rng, [0.25] * 4, SLICE + 1)),
        CESlice("dom_b", draw(rng, [0.25] * 4, SLICE + 1)),
    ])
    assert r_cross.slice_mode == "disjoint"

    # 4) Legacy mode allows those overlapping slices (for historical repro)
    r_leg = evaluate_ce(
        model, [CESlice("d", a), CESlice("d", b), CESlice("d", c)],
        slice_mode="legacy_overlap",
    )
    assert r_leg.slice_mode == "legacy_overlap"


def test_cl_data_scored_eval_slices_reuses_disjoint_helper():
    """cl/data.py:_scored_eval_slices enforces the exact ce_ruler disjoint rule."""
    from tmt3.cl import data as cl_data

    rng = np.random.default_rng(23)
    short = draw(rng, [0.25] * 4, 60_003)
    with pytest.raises(ValueError, match="80003"):
        cl_data._scored_eval_slices(short)
    leg = cl_data._scored_eval_slices(short, slice_mode="legacy_overlap")
    assert len(leg) == 3
    good = draw(rng, [0.25] * 4, 80_003)
    disj = cl_data._scored_eval_slices(good)
    assert len(disj) == 3
    assert disj[0] == good[0 : SLICE + 1]
    assert disj[1] == good[SLICE + 1 : 2 * (SLICE + 1)]
    assert disj[2] == good[2 * (SLICE + 1) : 3 * (SLICE + 1)]


# ---------------------------------------------------------------------------
# n-gram: hand-computed values and the ported fork keying selftest
# ---------------------------------------------------------------------------
def test_ngram_hand_computed_tiny_string():
    # b"aa": one scored byte, no context yet -> add-one unigram only
    assert order8_nll(b"aa") == pytest.approx(-math.log(2 / 257), abs=1e-15)
    # b"aaa": second scored byte sees the context "a" once with pair "aa" once
    p2 = 0.7 * (3 / 258) + 0.3 * 1.0
    expected = (-math.log(2 / 257) - math.log(p2)) / 2
    assert order8_nll(b"aaa") == pytest.approx(expected, abs=1e-15)
    assert math.isnan(order8_nll(b"a"))


def test_ngram_matches_naive_reference():
    """An independent re-derivation of the documented prequential protocol."""
    def naive(data, r=0.7):
        uni = [0] * 256
        ctx = [None] + [{} for _ in range(8)]
        pair = [None] + [{} for _ in range(8)]
        total, m = 0.0, 0
        for t, sym in enumerate(data):
            if t > 0:
                p = (uni[sym] + 1) / (t + 256)
                for j in range(2, 9):
                    h = data[max(0, t - (j - 1)):t]
                    if len(h) < j - 1:
                        break
                    n_ctx = ctx[j].get(h, 0)
                    if n_ctx:
                        lam = 1 - r ** (j - 1)
                        p = (1 - lam) * p + lam * pair[j].get((h, sym), 0) / n_ctx
                total += -math.log(p)
                m += 1
            uni[sym] += 1
            for j in range(2, 9):
                h = data[max(0, t - (j - 1)):t]
                if len(h) < j - 1:
                    break
                ctx[j][h] = ctx[j].get(h, 0) + 1
                pair[j][(h, sym)] = pair[j].get((h, sym), 0) + 1
        return total / m

    rng = np.random.default_rng(12)
    cases = [b"abracadabra", b"aaaaaaa", bytes(12), b"the quick brown fox",
             rng.integers(0, 5, size=500, dtype=np.uint8).tobytes()]
    for data in cases:
        assert order8_nll(data) == pytest.approx(naive(data), abs=1e-12)


def test_gram_key_matches_python_count():
    """Ported fork selftest: the uint64 packing is exact, not a rolling hash."""
    from tmt3.eval.ngram import MAX_ORDER, gram_key

    rng = np.random.default_rng(0)
    buf = rng.integers(0, 256, size=20_000, dtype=np.uint8)
    raw = buf.tobytes()
    for order in range(1, MAX_ORDER + 1):
        uniq, counts = np.unique(gram_key(raw, order)[order - 1:],
                                return_counts=True)
        py = {}
        for p in range(order - 1, len(buf)):
            gram = tuple(buf[p - order + 1: p + 1].tolist())
            py[gram] = py.get(gram, 0) + 1
        assert len(py) == len(uniq)
        for key, count in zip(uniq, counts):
            gram = tuple(int(key).to_bytes(8, "big")[:order])
            assert py[gram] == count



@pytest.mark.parametrize("count", [16, 32])
def test_v3_disjoint_known_ce_at_minimum(count):
    from tmt3.eval.ce_ruler import min_disjoint_bytes

    model = FixedModel(four_symbol_probs([0.25] * 4))
    raw = blob(np.random.default_rng(84), [0.25] * 4, count)
    assert len(raw) == min_disjoint_bytes(count, SLICE)
    result = evaluate_ce(model, {"domain": raw}, n_slices=count, ruler_version=3)
    assert result.n_slices == count
    assert result.n_bytes == count * SLICE
    assert result.nats_per_byte == pytest.approx(math.log(4))
    assert result.as_row()["ce_ruler_version"] == 3
    with pytest.raises(ValueError):
        evaluate_ce(model, {"domain": raw[:-1]}, n_slices=count, ruler_version=3)
