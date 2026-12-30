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

import hashlib
import math
from collections import OrderedDict
from typing import Any, NamedTuple

import numpy as np

#: highest order modelled exactly (an order-8 gram is exactly 8 bytes -> uint64)
MAX_ORDER = 8
#: Jelinek-Mercer geometric weight, the fork default
R = 0.7
#: precomputed Jelinek-Mercer weights indexed by order j (2..MAX_ORDER)
LAM: list[float | None] = [None, None] + [
    1.0 - R ** (j - 1) for j in range(2, MAX_ORDER + 1)
]
#: byte vocabulary
VOCAB = 256
_MASK64 = (1 << 64) - 1
_PAIR_SHIFTS = tuple(0 if j < 2 else 64 - 8 * j for j in range(MAX_ORDER + 1))
_CTX_SHIFTS = tuple(0 if j < 2 else 64 - 8 * (j - 1) for j in range(MAX_ORDER + 1))

#: bounded LRU cache for immutable frozen training tables (adapt=False only)
_TRAIN_TABLE_CACHE_MAX = 2


class _FrozenTable(NamedTuple):
    n: int
    uni: np.ndarray
    p2_table: np.ndarray | None
    tables: list[tuple[np.ndarray, np.ndarray] | None]
    last_ctx: list[int]


_TRAIN_TABLE_CACHE: OrderedDict[tuple[str, int], _FrozenTable] = OrderedDict()


def _clear_train_table_cache() -> None:
    """Clear cached frozen order-8 training tables."""
    _TRAIN_TABLE_CACHE.clear()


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
        "uni": [0.0] * VOCAB,
        # order j -> {left-aligned (j-1)-byte context: count} / {pair key: count}
        "ctx": [None] + [{} for _ in range(MAX_ORDER)],
        "pair": [None] + [{} for _ in range(MAX_ORDER)],
        "n": 0,
    }


def _prob(state: dict[str, Any], sym: int, win: int) -> float:
    n = state["n"]
    uni = state["uni"]
    ctx_all = state["ctx"]
    pair_all = state["pair"]
    lam_all = LAM
    mask = _MASK64
    ctx_shifts = _CTX_SHIFTS
    pair_shifts = _PAIR_SHIFTS
    p = (uni[sym] + 1.0) / (n + VOCAB)
    for j in range(2, MAX_ORDER + 1):
        if n < j - 1:
            break
        c = (win << ctx_shifts[j]) & mask
        n_ctx = ctx_all[j].get(c, 0)
        if n_ctx:
            lam = lam_all[j]
            assert lam is not None
            pair = pair_all[j].get(c | (sym << pair_shifts[j]), 0)
            p = (1.0 - lam) * p + lam * (pair / n_ctx)
    return p


def _update(state: dict[str, Any], sym: int, win: int) -> None:
    n = state["n"]
    ctx_all = state["ctx"]
    pair_all = state["pair"]
    mask = _MASK64
    ctx_shifts = _CTX_SHIFTS
    pair_shifts = _PAIR_SHIFTS
    for j in range(2, MAX_ORDER + 1):
        if n < j - 1:
            break
        c = (win << ctx_shifts[j]) & mask
        ctx = ctx_all[j]
        ctx[c] = ctx.get(c, 0) + 1
        pk = c | (sym << pair_shifts[j])
        pair = pair_all[j]
        pair[pk] = pair.get(pk, 0) + 1
    state["uni"][sym] += 1.0
    state["n"] = n + 1


def _run(state: dict[str, Any], buf: bytes, *, score: bool,
         adapt: bool) -> tuple[float, int]:
    win = 0
    total = 0.0
    m = 0
    mlog = math.log
    mask = _MASK64
    uni = state["uni"]
    ctx_all = state["ctx"]
    pair_all = state["pair"]
    lam_all = LAM
    ctx_shifts = _CTX_SHIFTS
    pair_shifts = _PAIR_SHIFTS
    n = state["n"]
    vocab = VOCAB
    max_order = MAX_ORDER
    do_update = (not score) or adapt
    for i, sym in enumerate(buf):
        if score and i > 0:
            p = (uni[sym] + 1.0) / (n + vocab)
            for j in range(2, max_order + 1):
                if n < j - 1:
                    break
                c = (win << ctx_shifts[j]) & mask
                n_ctx = ctx_all[j].get(c, 0)
                if n_ctx:
                    lam = lam_all[j]
                    pair = pair_all[j].get(c | (sym << pair_shifts[j]), 0)
                    p = (1.0 - lam) * p + lam * (pair / n_ctx)
            total += -mlog(p if p > 1e-300 else 1e-300)
            m += 1
        if do_update:
            for j in range(2, max_order + 1):
                if n < j - 1:
                    break
                c = (win << ctx_shifts[j]) & mask
                ctx = ctx_all[j]
                ctx[c] = ctx.get(c, 0) + 1
                pk = c | (sym << pair_shifts[j])
                pair = pair_all[j]
                pair[pk] = pair.get(pk, 0) + 1
            uni[sym] += 1.0
            n += 1
        win = ((win << 8) | sym) & mask
    state["n"] = n
    return total, m


# ---------------------------------------------------------------------------
# immutable frozen training-table scorer (exact IEEE-754 float64 parity)
# ---------------------------------------------------------------------------
def _rolling_keys(arr: np.ndarray, order: int) -> np.ndarray:
    """Left-aligned big-endian uint64 keys for all full ``order``-grams."""
    m = len(arr) - order + 1
    if m <= 0:
        return np.empty(0, dtype=np.uint64)
    out = arr[:m].astype(np.uint64) << np.uint64(56)
    for i in range(1, order):
        out |= arr[i:i + m].astype(np.uint64) << np.uint64(8 * (7 - i))
    return out


def _build_frozen_table(train_bytes: bytes) -> _FrozenTable:
    """Build an immutable exact count table for frozen (``adapt=False``) scoring.

    For every order ``j >= 2``, the context count ``ctx[j][c]`` over
    ``train_bytes`` equals ``pair[j-1][c]`` (with ``pair[1] == uni``) minus 1
    for the single trailing ``(j-1)``-gram at the end of ``train_bytes``.
    Storing only ``pair[j]`` and ``last_ctx[j]`` halves build time and memory
    with identical exact integer counts.
    """
    arr = np.frombuffer(train_bytes, dtype=np.uint8)
    n = len(arr)
    uni = np.bincount(arr, minlength=VOCAB).astype(np.int64)
    count_dtype = np.int32 if n < (1 << 31) else np.int64
    p2_table: np.ndarray | None = None
    if n >= 2:
        p2_idx = (
            (arr[:-1].astype(np.uint32) << np.uint32(8))
            | arr[1:].astype(np.uint32)
        )
        p2_table = np.bincount(p2_idx, minlength=65536).astype(count_dtype)
    tables: list[tuple[np.ndarray, np.ndarray] | None] = [None, None, None]
    for j in range(3, MAX_ORDER + 1):
        if n < j:
            tables.append((
                np.empty(0, dtype=np.uint64),
                np.empty(0, dtype=count_dtype),
            ))
            continue
        keys = _rolling_keys(arr, j)
        keys.sort()
        uniq_mask = np.empty(len(keys), dtype=bool)
        uniq_mask[0] = True
        uniq_mask[1:] = keys[1:] != keys[:-1]
        starts = np.flatnonzero(uniq_mask)
        ukeys = keys[starts]
        counts = np.empty(len(starts), dtype=count_dtype)
        counts[:-1] = np.diff(starts)
        counts[-1] = len(keys) - starts[-1]
        tables.append((ukeys, counts))
    last_ctx = [-1, -1]
    for j in range(2, MAX_ORDER + 1):
        k = j - 1
        if n >= k:
            val = 0
            for i in range(k):
                val |= int(arr[n - k + i]) << (8 * (7 - i))
            last_ctx.append(val)
        else:
            last_ctx.append(-1)
    return _FrozenTable(
        n=n,
        uni=uni,
        p2_table=p2_table,
        tables=tables,
        last_ctx=last_ctx,
    )


def _get_frozen_table(train_bytes: bytes) -> _FrozenTable:
    key = (hashlib.sha256(train_bytes).hexdigest(), len(train_bytes))
    cached = _TRAIN_TABLE_CACHE.get(key)
    if cached is not None:
        _TRAIN_TABLE_CACHE.move_to_end(key)
        return cached
    table = _build_frozen_table(train_bytes)
    while len(_TRAIN_TABLE_CACHE) >= _TRAIN_TABLE_CACHE_MAX:
        _TRAIN_TABLE_CACHE.popitem(last=False)
    _TRAIN_TABLE_CACHE[key] = table
    return table


def _lookup_sorted(
    ukeys: np.ndarray, counts: np.ndarray, probes: np.ndarray
) -> np.ndarray:
    size = len(ukeys)
    out = np.zeros(len(probes), dtype=np.int64)
    if size == 0 or len(probes) == 0:
        return out
    pos = np.searchsorted(ukeys, probes)
    np.clip(pos, 0, size - 1, out=pos)
    hit = ukeys[pos] == probes
    out[hit] = counts[pos[hit]]
    return out


def _score_frozen(table: _FrozenTable, data_bytes: bytes) -> float:
    n = table.n
    uni = table.uni
    p2_table = table.p2_table
    tables = table.tables
    last_ctx = table.last_ctx
    lam_all = LAM
    arr = np.frombuffer(data_bytes, dtype=np.uint8)
    m = len(arr) - 1
    syms = arr[1:]
    p = (uni[syms].astype(np.float64) + 1.0) / float(n + VOCAB)

    if n >= 1:
        prev = arr[:-1]
        n_ctx = uni[prev].copy()
        lc2 = last_ctx[2]
        if lc2 >= 0:
            n_ctx[prev == (lc2 >> 56)] -= 1
        nz = n_ctx > 0
        if np.any(nz):
            lam = lam_all[2]
            assert lam is not None
            if p2_table is not None:
                p2_idx = (
                    (prev[nz].astype(np.uint32) << np.uint32(8))
                    | syms[nz].astype(np.uint32)
                )
                pair_c = p2_table[p2_idx].astype(np.float64)
            else:
                pair_c = np.zeros(int(np.count_nonzero(nz)), dtype=np.float64)
            p[nz] = (1.0 - lam) * p[nz] + lam * (pair_c / n_ctx[nz].astype(np.float64))

        if n >= 2:
            prev_u64 = prev.astype(np.uint64)
            ctx = prev_u64 << np.uint64(56)
            syms_u64 = syms.astype(np.uint64)
            for j in range(3, MAX_ORDER + 1):
                if n < j - 1:
                    break
                shifted = np.empty(m, dtype=np.uint64)
                shifted[0] = 0
                shifted[1:] = ctx[:-1]
                ctx = shifted | (prev_u64 << np.uint64(64 - 8 * (j - 1)))
                if j == 3:
                    if p2_table is not None:
                        c_idx = (ctx >> np.uint64(48)).astype(np.uint32)
                        n_ctx = p2_table[c_idx].astype(np.int64)
                    else:
                        n_ctx = np.zeros(m, dtype=np.int64)
                else:
                    prev_entry = tables[j - 1]
                    assert prev_entry is not None
                    n_ctx = _lookup_sorted(prev_entry[0], prev_entry[1], ctx)
                lc = last_ctx[j]
                if lc >= 0:
                    n_ctx[ctx == np.uint64(lc)] -= 1
                nz = n_ctx > 0
                if np.any(nz):
                    lam = lam_all[j]
                    assert lam is not None
                    pk = ctx[nz] | (syms_u64[nz] << np.uint64(64 - 8 * j))
                    cur_entry = tables[j]
                    assert cur_entry is not None
                    pair_c = _lookup_sorted(
                        cur_entry[0], cur_entry[1], pk
                    ).astype(np.float64)
                    p[nz] = (1.0 - lam) * p[nz] + lam * (
                        pair_c / n_ctx[nz].astype(np.float64)
                    )

    total = 0.0
    mlog = math.log
    for pv in p.tolist():
        total += -mlog(pv if pv > 1e-300 else 1e-300)
    return total / m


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
    if train is not None and not adapt:
        table = _get_frozen_table(_as_bytes(train))
        return _score_frozen(table, buf)
    state = _new_state()
    if train is not None:
        _run(state, _as_bytes(train), score=False, adapt=True)
    total, m = _run(state, buf, score=True, adapt=adapt)
    return total / m
