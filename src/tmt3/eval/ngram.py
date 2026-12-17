"""Order-8 byte n-gram baseline (unified plan §7.1; finding F1).

Ported-and-trimmed from the fork's ``tools/ngram_ce.py``: exact uint64 gram
keying (no hashing, no aliasing), Jelinek-Mercer interpolation with the fork's
default ``r = 0.7``, and the byte-matched ruler protocol.  The n-gram is a
permanent baseline: beating it is a floor, not a goal (unified plan F1).

Protocol of :func:`order8_nll`
------------------------------
``order8_nll(data)`` is the prequential (online) code length of ``data``: at
every position ``t = 1 .. len(data)-1`` the model predicts ``data[t]`` from
counts of ``data[:t]`` only, and is updated with ``data[t]`` afterwards::

    P1(w) = (count(w) + 1) / (t + 256)                    add-one unigram
    Pj(w) = (1 - lam_j) * P_{j-1}(w) + lam_j * count(ctx, w) / count(ctx)
            lam_j = 1 - r**(j-1),  r = 0.7
    Pj = P_{j-1} when count(ctx) == 0                     back off one order
    NLL  = mean_t -log P8(data[t] | data[:t])             nats/byte

No byte is scored with a count it contributed to, so the number is honest
held-out NLL even though the interface takes one argument (the new repo
commits no training corpus).

``order8_nll(data, train=train_bytes)`` ingests ``train_bytes`` into the
counts first and, by default (``adapt=False``), freezes them while scoring:
that is the fork's byte-matched two-table protocol (train on the training
bytes, score the held-out bytes), so a CE result can quote the baseline the
fork quoted.  ``adapt=True`` keeps learning while scoring.

Deviation from the fork, recorded rather than hidden: the fork's
``score_sequence`` interpolates with the lower-order probability shifted one
position (``back[t] = f[j-1][t-1]``); this port uses the standard same-target
backoff ``P_{j-1}(w | c')``, which is a proper predictive distribution.
Keying and counting are ported exactly, and :func:`gram_key` is gated against
a pure-Python count.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

#: highest order modelled exactly (an order-8 gram is exactly 8 bytes -> uint64)
MAX_ORDER = 8
#: Jelinek-Mercer geometric weight, the fork default
R = 0.7
#: byte vocabulary
VOCAB = 256
_MASK64 = (1 << 64) - 1


def _as_bytes(data: Any) -> bytes:
    if isinstance(data, np.ndarray):
        return np.ascontiguousarray(data, dtype=np.uint8).tobytes()
    return bytes(data)


# ---------------------------------------------------------------------------
# exact keying (ported from the fork; the packing is injective for order <= 8)
# ---------------------------------------------------------------------------
def gram_key(buf: Any, order: int) -> np.ndarray:
    """uint64 key per position: the ``order``-gram ENDING there, left-aligned
    big-endian, zeros below.  Injective for ``order <= 8``.

    Positions before the gram is complete carry a short gram left-aligned
    (the fork's convention); callers scoring a full stream drop the first
    ``order-1`` positions.
    """
    arr = np.frombuffer(_as_bytes(buf), dtype=np.uint8)
    order = int(order)
    if not 1 <= order <= MAX_ORDER:
        raise ValueError(f"order must be in 1..{MAX_ORDER}; got {order}")
    n = len(arr)
    key = np.zeros(n, dtype=np.uint64)
    ar = np.arange(n)
    for i in range(order):  # i = 0 is the OLDEST byte of the gram
        pos = ar - (order - 1) + i
        ok = pos >= 0
        vals = np.zeros(n, dtype=np.uint64)
        vals[ok] = arr[pos[ok]].astype(np.uint64)
        key |= vals << np.uint64(8 * (7 - i))
    return key


# ---------------------------------------------------------------------------
# prequential Jelinek-Mercer scorer
# ---------------------------------------------------------------------------
def _new_state() -> dict[str, Any]:
    return {
        "uni": np.zeros(VOCAB, dtype=np.float64),
        # order j -> {left-aligned (j-1)-byte context: count} / {pair key: count}
        "ctx": [None] + [{} for _ in range(MAX_ORDER)],
        "pair": [None] + [{} for _ in range(MAX_ORDER)],
        "n": 0,
    }


def _prob(state: dict[str, Any], sym: int, win: int) -> float:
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


def _update(state: dict[str, Any], sym: int, win: int) -> None:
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


def _run(state: dict[str, Any], buf: bytes, *, score: bool,
         adapt: bool) -> tuple[float, int]:
    win = 0
    total = 0.0
    m = 0
    for i, sym in enumerate(buf):
        sym = int(sym)
        if score and i > 0:
            p = _prob(state, sym, win)
            total += -math.log(max(p, 1e-300))
            m += 1
        if (not score) or adapt:
            _update(state, sym, win)
        win = ((win << 8) | sym) & _MASK64
    return total, m


def order8_nll(data: bytes, train: bytes | None = None,
               adapt: bool | None = None) -> float:
    """Order-8 byte n-gram NLL of ``data`` in nats/byte (see module docstring).

    ``train=None``: prequential (predict-then-update) coding of ``data``.
    ``train=bytes``: ingest the training bytes first; ``adapt`` defaults to
    False there (the fork's frozen two-table protocol), True keeps learning
    on the scored bytes as well.

    Returns NaN for fewer than 2 bytes: there is no prediction to score and
    an unmeasured baseline is never a number.
    """
    buf = _as_bytes(data)
    if len(buf) < 2:
        return float("nan")
    if adapt is None:
        adapt = train is None
    if train is None and not adapt:
        raise ValueError("nothing to train on: train=None requires adapt=True")
    state = _new_state()
    if train is not None:
        _run(state, _as_bytes(train), score=False, adapt=True)
    total, m = _run(state, buf, score=True, adapt=adapt)
    return total / m
