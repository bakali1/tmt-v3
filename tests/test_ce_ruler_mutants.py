"""Test-hardening for surviving AST mutants in src/tmt3/eval/ce_ruler.py."""

import hashlib
import math

import numpy as np
import pytest

from tmt3.eval.ce_ruler import (
    CheckpointError,
    TableByteModel,
    _has_interior_byte_overlap,
    _has_partial_byte_overlap,
    _is_sha256_hex,
    _is_valid_nll,
    _is_valid_r,
    _slice_ce,
    MAX_ORDER,
    R,
    checkpoint_digest,
    import_ngram_cache,
    load_checkpoint,
    write_checkpoint,
)


def test_is_sha256_hex_mutant():
    valid = "a" * 64
    # 64-char valid lowercase hex
    assert _is_sha256_hex(valid) is True
    # 63-char
    assert _is_sha256_hex("a" * 63) is False
    # 65-char
    assert _is_sha256_hex("a" * 65) is False
    # uppercase hex
    assert _is_sha256_hex("A" * 64) is False
    # non-hex char
    assert _is_sha256_hex("g" + "a" * 63) is False
    # non-str
    assert _is_sha256_hex(123) is False


def test_load_ngram_cache_mutant_strict(tmp_path):
    import tmt3.eval.ce_ruler as cr

    train = b"train bytes" * 100
    other = b"other train" * 100
    sha = hashlib.sha256(train).hexdigest()
    # build a minimal valid exported cache entry
    from tmt3.eval.ce_ruler import _sha256_hex

    slice_bytes = b"slice data" * 200
    s_sha = _sha256_hex(slice_bytes)
    # use import_ngram_cache with constructed entries
    entry = {
        "slice_sha256": s_sha,
        "slice_len": len(slice_bytes),
        "train_sha256": sha,
        "train_len": len(train),
        "order": MAX_ORDER,
        "r": R,
        "nll": 1.0,
    }
    # matching strict True
    cr._clear_ngram_cache()
    assert import_ngram_cache([entry], train_bytes=train, max_order=MAX_ORDER, r=R, strict=True) == 1
    cr._clear_ngram_cache()
    # mismatched train_sha256 strict True
    bad = dict(entry, train_sha256=hashlib.sha256(other).hexdigest())
    assert import_ngram_cache([bad], train_bytes=train, max_order=MAX_ORDER, r=R, strict=True) == 0
    # invalid 63-char
    bad63 = dict(entry, train_sha256=sha[:-1])
    assert import_ngram_cache([bad63], train_bytes=train, max_order=MAX_ORDER, r=R, strict=True) == 0
    # invalid 65-char
    bad65 = dict(entry, train_sha256=sha + "a")
    assert import_ngram_cache([bad65], train_bytes=train, max_order=MAX_ORDER, r=R, strict=True) == 0
    # strict False variants
    cr._clear_ngram_cache()
    assert import_ngram_cache([bad], train_bytes=train, max_order=MAX_ORDER, r=R, strict=False) == 0
    assert import_ngram_cache([bad63], train_bytes=train, max_order=MAX_ORDER, r=R, strict=False) == 0
    assert import_ngram_cache([bad65], train_bytes=train, max_order=MAX_ORDER, r=R, strict=False) == 0


def test_load_checkpoint_mutant(tmp_path):
    rng = np.random.default_rng(1)
    data = rng.integers(0, 256, size=1000, dtype=np.uint8).tobytes()
    # Build a model via TableByteModel? Use write_checkpoint path from existing test style.
    # We'll construct a simple checkpoint using write_checkpoint if available.
    from tmt3.eval.ce_ruler import TableByteModel, write_checkpoint
    # Need a model. Use ngram? Instead use a FixedModel-like? Check write_checkpoint signature.
    # Simpler: use existing helper in tests? Let's just round-trip via a minimal model.
    # TableByteModel requires contexts/table. Use write_checkpoint with a model that has contexts/logprobs.
    # Try using the ngram module's TableByteModel? Same class.
    lp = np.full((1,256), -np.log(256.0))
    model = TableByteModel(contexts=np.array([0], dtype=np.uint64), table=lp)
    ckpt = tmp_path / "m.npz"
    write_checkpoint(ckpt, model.contexts, model.table)
    # valid round-trip
    m2 = load_checkpoint(ckpt)
    assert m2.contexts.shape == model.contexts.shape
    # corrupted digest
    with np.load(ckpt, allow_pickle=False) as d:
        contexts = np.asarray(d["contexts"])
        logprobs = np.asarray(d["logprobs"])
        sha = np.asarray(d["sha256"]).item()
    # alter logprob byte -> digest mismatch
    lp2 = logprobs.copy()
    lp2.flat[0] += 1.0
    bad_ckpt = tmp_path / "bad.npz"
    np.savez(bad_ckpt, format=np.array("tmt3.ce_checkpoint.v1"), contexts=contexts, logprobs=lp2, sha256=sha)
    with pytest.raises(CheckpointError):
        load_checkpoint(bad_ckpt)
    # corrupted digest (sha mismatch)
    bad_ckpt2 = tmp_path / "bad2.npz"
    np.savez(bad_ckpt2, format=np.array("tmt3.ce_checkpoint.v1"), contexts=contexts, logprobs=logprobs, sha256="0"*64)
    with pytest.raises(CheckpointError):
        load_checkpoint(bad_ckpt2)


def test_is_valid_nll_mutant():
    from tmt3.eval.ce_ruler import _NGRAM_MAX_NLL
    assert _is_valid_nll(0.0) == 0.0
    assert _is_valid_nll(_NGRAM_MAX_NLL) == _NGRAM_MAX_NLL
    assert _is_valid_nll(-1e-12) is None
    assert _is_valid_nll(math.nextafter(_NGRAM_MAX_NLL, math.inf)) is None
    import math as _m
    assert _is_valid_nll(_NGRAM_MAX_NLL + 1e-9) is None
    assert _is_valid_nll(float("nan")) is None
    assert _is_valid_nll(float("inf")) is None
    assert _is_valid_nll(float("-inf")) is None
    assert _is_valid_nll(True) is None


def test_is_valid_r_mutant():
    assert _is_valid_r(0.0) is None
    assert _is_valid_r(1.0) is None
    assert _is_valid_r(1e-12) == 1e-12
    assert _is_valid_r(math.nextafter(1.0, 0.0)) == math.nextafter(1.0, 0.0)
    assert _is_valid_r(-0.1) is None
    assert _is_valid_r(1.1) is None
    assert _is_valid_r(float("nan")) is None
    assert _is_valid_r(float("inf")) is None
    assert _is_valid_r(True) is None


def test_byte_overlap_mutant():
    a = b"hello world bytes"
    b = b"hello world bytes"
    # interior: k=0 and k=-1 -> False
    assert _has_interior_byte_overlap(a, b, 0) is False
    assert _has_interior_byte_overlap(a, b, -1) is False
    # partial: anchor=0 and anchor=-1 -> False
    assert _has_partial_byte_overlap(a, b, anchor=0, interior=0) is False
    assert _has_partial_byte_overlap(a, b, anchor=-1, interior=0) is False
    # empty inputs
    assert _has_partial_byte_overlap(b"", b"", anchor=5, interior=0) is False
    assert _has_partial_byte_overlap(a, b"", anchor=5, interior=0) is False


def test_slice_ce_mutant():
    # Build a model whose logprobs has nonfinite target at index 1 and 5.
    import tmt3.eval.ce_ruler as cr

    class M:
        def logprobs(self, data):
            n = len(data)
            lp = np.zeros((n, 256))
            # make target at position 1 nonfinite
            arr = np.frombuffer(data, dtype=np.uint8)
            # index in lp corresponds to byte position; target = data[1:]
            # set lp[1, arr[1]] = nan
            lp[1, int(arr[1])] = float("-inf")
            lp[5, int(arr[5])] = float("-inf")
            return lp

    data = bytes(range(20))  # 20 bytes
    with pytest.raises(ValueError) as exc:
        _slice_ce(M(), "d", data)
    assert "position 1" in str(exc.value)
    # later index: need first finite? Actually first bad is 1, so test 5 separately by fixing index1
    class M2:
        def logprobs(self, data):
            n = len(data)
            lp = np.zeros((n, 256))
            arr = np.frombuffer(data, dtype=np.uint8)
            lp[5, int(arr[5])] = float("-inf")
            return lp
    with pytest.raises(ValueError) as exc:
        _slice_ce(M2(), "d", data)
    assert "position 5" in str(exc.value)
