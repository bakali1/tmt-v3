"""Gate for the D2-locked MiniLM embedder (W-A7).

CPU-only. Skips cleanly when torch is absent (offline CPU build via
``TMT_TORCH_SITE``) and when the locked MiniLM snapshot is not on the machine.
The encoder hash is never asserted against a re-hash of a possibly-mutated
snapshot: the D2 lock itself is verified by ``tools/check_embedder.py``, this
gate checks the stamp and the embedding contract.
"""

from __future__ import annotations

import numpy as np
import pytest

from tmt3.store import minilm

torch = minilm._load_torch()
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; set TMT_TORCH_SITE to the offline CPU build",
)


@pytest.fixture(scope="module")
def embedder():
    if torch is None:
        pytest.skip("torch not installed; set TMT_TORCH_SITE to the offline CPU build")
    try:
        return minilm.MinilmEmbedder()
    except FileNotFoundError as exc:
        pytest.skip(f"locked MiniLM snapshot absent: {exc}")


def test_without_torch_is_a_clean_error(monkeypatch):
    monkeypatch.setattr(minilm, "_load_torch", lambda: None)
    with pytest.raises(RuntimeError, match="torch"):
        minilm.MinilmEmbedder()


@requires_torch
def test_encoder_version_hash_is_the_d2_lock(embedder):
    assert embedder.encoder_version_hash.startswith("minilm:")
    assert "50131cfb8d6a8203" in embedder.encoder_version_hash
    assert minilm.LOCKED_ENCODER_HASH.startswith("50131cfb8d6a8203")
    assert embedder.dim == 384


@requires_torch
def test_embedding_is_384d_unit_norm(embedder):
    vector = np.asarray(embedder.encode("A-0001: kd qw zm tn"), dtype=np.float64)
    assert vector.shape == (384,)
    assert np.isfinite(vector).all()
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)


@requires_torch
def test_embedding_is_deterministic(embedder):
    text = "what was A-0001?"
    assert embedder.encode(text) == embedder.encode(text)


@requires_torch
def test_different_texts_differ(embedder):
    a = np.asarray(embedder.encode("A-0001: kd qw zm tn"))
    b = np.asarray(embedder.encode("C-0002: k3 9q x7 b2"))
    assert not np.allclose(a, b)
    assert float(a @ b) < 0.999


@requires_torch
def test_paraphrase_beats_unrelated_text(embedder):
    # Forward-pass sanity: a real MiniLM puts paraphrases closer together than
    # unrelated text (a broken forward would not separate them).
    query = np.asarray(embedder.encode("what was A-0001?"))
    paraphrase = np.asarray(embedder.encode("recall A-0001"))
    unrelated = np.asarray(embedder.encode("the quiet river moved past the old mill"))
    assert float(query @ paraphrase) > float(query @ unrelated)


@requires_torch
def test_above_128_wordpieces_is_rejected(embedder):
    with pytest.raises(minilm.EmbedderInputTooLong):
        embedder.encode("the quick brown fox " * 40)
    # at the cap it still runs: 128 single-piece words
    text = " ".join(["the"] * 128)
    assert len(embedder.wordpiece_ids(text)) == 128
    assert np.asarray(embedder.encode(text)).shape == (384,)
