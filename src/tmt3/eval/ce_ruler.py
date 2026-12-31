"""CE ruler: held-out nats/byte ± SE, multi-domain (unified plan §7.1 ruler 1).

Held-out nats/byte ± SE over >= 3 slices x >= 20k bytes per domain,
multi-domain (in-domain + shift + cross-domain), overlap guard enforced.
Every result is reported beside the per-domain order-8 n-gram and, when
supplied, the previous checkpoint: a CE without its SE is not a result.

Model protocol
--------------
``model_or_ckpt`` is either a model object or a path to a checkpoint.

A model object provides ONE of

* ``logprobs(data: bytes) -> array (len(data), 256)``
      row t = log P(data[t] | data[:t]); row 0 is ignored by the ruler;
* ``next_byte_logprobs(prefix: bytes) -> array (256,)``
      log P(next byte | prefix), called once per scored position;
* ``__call__(prefix: bytes) -> array (256,)``  (same contract).

A checkpoint path is loaded with :func:`load_checkpoint`: the ruler-local npz
byte-table format defined there (the Phase-0 checkpoint-validation gate).  It
is not the TMT engine; once the engine lands, a model object wrapping it is
passed instead and the checkpoint route belongs to the checkpoint hub.

Slices
------
``slices`` is either

* a mapping ``domain -> bytes``: each blob is cut into ``n_slices`` disjoint
  windows of ``slice_bytes`` bytes (the fork ``tools/eval.py:_slices``
  protocol), or
* a sequence of :class:`CESlice` (already-cut slices; each carries a domain
  label and optional training bytes for the overlap guard).

Aggregation
-----------
``per_domain[d]`` is the mean slice CE in domain d; ``nats_per_byte`` is the
unweighted mean of the per-domain means (domains weigh equally, so a large
in-domain corpus cannot drown the cross-domain number); ``se`` propagates the
per-domain SEs of those means: ``se = sqrt(sum_d se_d^2) / n_domains``.

Overlap guard
-------------
Held-out bytes that occur in the bytes the model trained on measure
memorisation, not generalisation (fork tools/eval.py's hard guard).  Training
bytes come from ``CESlice.train`` or the ``train_data`` argument (bytes, or a
mapping domain -> bytes); an overlap raises :class:`OverlapError`.

N-gram baseline
---------------
The order-8 baseline's training table is built from ``CESlice.train``, else
``ngram_train`` when supplied, else ``train_data``.  ``train_data`` stays the
FULL training corpus - the overlap guard is a containment check over all of
it - while ``ngram_train`` is an optional bounded, deterministic sample for
the expensive pure-Python n-gram ingest: on a large corpus the full bytes are
not a viable baseline table.
"""

from __future__ import annotations

import hashlib
import math
import operator
import sys
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .ngram import MAX_ORDER, R, order8_nll

#: the ruler's floor: >= 3 disjoint slices ...
MIN_SLICES = 3
#: ... of >= 20k scored bytes each (a slice is len(data)-1 scored positions)
MIN_SLICE_BYTES = 20_000
#: defaults used when a domain blob is cut internally
DEFAULT_SLICES = 3
DEFAULT_SLICE_BYTES = MIN_SLICE_BYTES
# Phase 5's more expensive disjoint ruler is explicitly opt-in.  The v2
# contract (three slices) remains the default for historical comparability.
PHASE5_RULER_VERSION = 3
PHASE5_MIN_SLICES = 16
PHASE5_MAX_SLICES = 32
#: versioned slicing modes (disjoint is the Phase 5 default; legacy_overlap
#: preserves historical RESULTS.md comparability)
SLICE_MODE_DISJOINT = "disjoint"
SLICE_MODE_LEGACY_OVERLAP = "legacy_overlap"
SLICE_MODES = (SLICE_MODE_DISJOINT, SLICE_MODE_LEGACY_OVERLAP)
DEFAULT_SLICE_MODE = SLICE_MODE_DISJOINT
#: minimum anchor length for raw-byte partial-overlap detection when CESlice
#: entries do not carry explicit (start, end) offsets
OVERLAP_ANCHOR_BYTES = 128
#: minimum interior-only common substring length for raw-byte partial-overlap
#: detection; kept higher than the 128 B strict boundary anchor so short
#: cross-document boilerplate (~205-213 B) does not false-positive
INTERIOR_OVERLAP_BYTES = 512
#: byte vocabulary
VOCAB = 256
#: longest context a checkpoint table can address (the order-8 gram)
MAX_CONTEXT = 8
#: magic of the ruler-local checkpoint format
CHECKPOINT_FORMAT = "tmt3.ce_checkpoint.v1"
# Repeated CL stages score identical immutable slices against the same frozen
# order-8 training bytes. Retain exact scalar results under a strict byte
# budget; model logits are never cached.
_NGRAM_CACHE_LIMIT_BYTES = 32 * 1024 * 1024
_NGRAM_CACHE: OrderedDict[tuple[bytes, bytes | None], float] = OrderedDict()
_NGRAM_CACHE_BYTES = 0
# In-process memoization for verified-clean overlap guard checks (#82).
# Keyed by immutable SHA-256 digests + slice metadata + mode + thresholds.
# ONLY clean (non-overlapping) results are cached; overlapping bytes ALWAYS
# raise OverlapError. Model logits are never cached here.
_OVERLAP_CLEAN_CACHE_MAX = 256
_OVERLAP_CLEAN_CACHE: OrderedDict[tuple[Any, ...], bool] = OrderedDict()
_OVERLAP_CACHE_HITS = 0
_OVERLAP_CACHE_MISSES = 0
# Secondary hash-keyed scalar caches (SHA-256 + length + float64 only;
# never raw corpus bytes, ADR-0016):
# - _NGRAM_SCALAR_CACHE records computed/hit scalars for export_ngram_cache so
#   large evaluations (e.g. CE v3 with 32-96+ slices x 1 MiB train) never lose
#   scores to the raw-byte _NGRAM_CACHE LRU limit. It is NEVER used for memo
#   lookup, keeping _NGRAM_CACHE byte-eviction semantics exact.
# - _IMPORTED_NGRAM_HASH_CACHE holds scalars imported from validated persisted
#   T0 snapshots and is kept strictly separate so t0_cache.evaluate can clear
#   imported state on contract changes/misses in the same process.
_NGRAM_HASH_CACHE_MAX_ENTRIES = 4096
_NGRAM_SCALAR_CACHE: OrderedDict[
    tuple[str, int, str, int, int, float], float
] = OrderedDict()
_IMPORTED_NGRAM_HASH_CACHE: OrderedDict[
    tuple[str, int, str, int, int, float], float
] = OrderedDict()
# Public-compatible alias pointing at the imported hash cache object.
_NGRAM_HASH_CACHE = _IMPORTED_NGRAM_HASH_CACHE
_NGRAM_CACHE_HAS_IMPORTED = False
# Per-(train_sha, train_len, order, r) mapping domain -> list of distinct
# slice-group lists ``[[(slice_sha, slice_len), ...], ...]`` populated by
# evaluate_ce so t0_cache._restore can cross-check imported snapshot scalars
# against point's recorded ngram_baseline_bpb values even when two eval sets
# (e.g. eval/probe.txt and eval_shift/probe.txt) share the same filename.
_NGRAM_SCALAR_DOMAIN_KEYS: dict[
    tuple[str, int, int, float], dict[str, list[list[tuple[str, int]]]]
] = {}
_NGRAM_MAX_NLL = 700.0
_NGRAM_CACHE_ENTRY_KEYS = frozenset({
    "slice_sha256",
    "slice_len",
    "train_sha256",
    "train_len",
    "order",
    "r",
    "nll",
})


def _sha256_hex(buf: bytes) -> str:
    return hashlib.sha256(buf).hexdigest()


def _is_sha256_hex(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in value)


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _safe_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        fval = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(fval):
        return None
    return fval


def _is_finite_number(value: Any) -> bool:
    return _safe_finite_float(value) is not None


def _is_valid_nll(value: Any) -> float | None:
    fval = _safe_finite_float(value)
    if fval is None or not (0.0 <= fval <= _NGRAM_MAX_NLL):
        return None
    return fval


def _is_valid_r(value: Any) -> float | None:
    fval = _safe_finite_float(value)
    if fval is None or not (0.0 < fval < 1.0):
        return None
    return fval


def _train_identity(train: bytes | None) -> tuple[str, int]:
    if train is None:
        return "", -1
    return _sha256_hex(train), len(train)


def _record_ngram_scalar(
    data: bytes, train: bytes | None, value: float
) -> None:
    nll = _is_valid_nll(value)
    if nll is None:
        return
    train_sha, train_len = _train_identity(train)
    hash_key = (
        _sha256_hex(data),
        len(data),
        train_sha,
        train_len,
        MAX_ORDER,
        float(R),
    )
    _NGRAM_SCALAR_CACHE[hash_key] = nll
    _NGRAM_SCALAR_CACHE.move_to_end(hash_key)
    while len(_NGRAM_SCALAR_CACHE) > _NGRAM_HASH_CACHE_MAX_ENTRIES:
        _NGRAM_SCALAR_CACHE.popitem(last=False)


def _record_ngram_domain_slices(
    domain_slices: Mapping[str, list[tuple[str, int]]],
    train: bytes | None,
) -> None:
    train_sha, train_len = _train_identity(train)
    bucket_key = (train_sha, train_len, MAX_ORDER, float(R))
    bucket = _NGRAM_SCALAR_DOMAIN_KEYS.setdefault(bucket_key, {})
    for dom, refs in domain_slices.items():
        groups = bucket.setdefault(str(dom), [])
        group = list(refs)
        if group not in groups:
            groups.append(group)


def _store_ngram_cache(key: tuple[bytes, bytes | None], value: float) -> None:
    global _NGRAM_CACHE_BYTES
    size = len(key[0]) + (len(key[1]) if key[1] is not None else 0)
    if size > _NGRAM_CACHE_LIMIT_BYTES:
        return
    if key in _NGRAM_CACHE:
        _NGRAM_CACHE[key] = value
        _NGRAM_CACHE.move_to_end(key)
        return
    while (
        _NGRAM_CACHE
        and _NGRAM_CACHE_BYTES + size > _NGRAM_CACHE_LIMIT_BYTES
    ):
        old_key, _ = _NGRAM_CACHE.popitem(last=False)
        _NGRAM_CACHE_BYTES -= len(old_key[0]) + (
            len(old_key[1]) if old_key[1] is not None else 0
        )
    _NGRAM_CACHE[key] = value
    _NGRAM_CACHE_BYTES += size


def _cached_ngram_nll(data: bytes, train: bytes | None) -> float:
    """Exact bounded memoization for frozen training-table n-gram scores."""
    key = (data, train)
    cached = _NGRAM_CACHE.get(key)
    if cached is not None:
        _NGRAM_CACHE.move_to_end(key)
        _record_ngram_scalar(data, train, cached)
        return cached
    if _IMPORTED_NGRAM_HASH_CACHE:
        train_sha, train_len = _train_identity(train)
        hash_key = (
            _sha256_hex(data),
            len(data),
            train_sha,
            train_len,
            MAX_ORDER,
            float(R),
        )
        hash_cached = _IMPORTED_NGRAM_HASH_CACHE.get(hash_key)
        if hash_cached is not None:
            _IMPORTED_NGRAM_HASH_CACHE.move_to_end(hash_key)
            val = float(hash_cached)
            _store_ngram_cache(key, val)
            _record_ngram_scalar(data, train, val)
            return val
    result = order8_nll(data, train=train)
    _store_ngram_cache(key, result)
    _record_ngram_scalar(data, train, result)
    return result


def export_ngram_cache(train_bytes: bytes | None) -> list[dict[str, Any]]:
    """Export cached n-gram scalars for ``train_bytes`` without raw bytes.

    Each entry carries only SHA-256 digests, byte lengths, ``order``, ``r``,
    and the finite float64 ``nll`` score (ADR-0016). Exports from the bounded
    hash-scalar cache as well as ``_NGRAM_CACHE`` so CE v3 evaluations (32–96+
    slices) survive raw-byte LRU eviction.
    """
    train = None if train_bytes is None else _as_bytes(train_bytes)
    target_sha, target_len = _train_identity(train)
    target_r = float(R)
    entries: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()

    def _emit(s_sha: str, s_len: int, val: Any) -> None:
        nll = _is_valid_nll(val)
        if nll is None:
            return
        ident = (s_sha, s_len)
        if ident in seen:
            return
        seen.add(ident)
        entries.append({
            "slice_sha256": s_sha,
            "slice_len": s_len,
            "train_sha256": target_sha,
            "train_len": target_len,
            "order": MAX_ORDER,
            "r": target_r,
            "nll": nll,
        })

    for (s_sha, s_len, t_sha, t_len, order, r_val), val in _NGRAM_SCALAR_CACHE.items():
        if (t_sha, t_len, order, r_val) == (target_sha, target_len, MAX_ORDER, target_r):
            _emit(s_sha, s_len, val)

    for (data, entry_train), val in _NGRAM_CACHE.items():
        if entry_train == train:
            _emit(_sha256_hex(data), len(data), val)

    for (s_sha, s_len, t_sha, t_len, order, r_val), val in _IMPORTED_NGRAM_HASH_CACHE.items():
        if (t_sha, t_len, order, r_val) == (target_sha, target_len, MAX_ORDER, target_r):
            _emit(s_sha, s_len, val)

    return entries


def export_ngram_domains(train_bytes: bytes | None) -> dict[str, list[list[list[Any]]]]:
    """Export domain -> list of slice-groups ``[[[slice_sha256, slice_len], ...], ...]``.

    Contains no raw corpus bytes (ADR-0016). Storing a list of slice-groups per
    domain preserves distinct eval sets that share a probe filename (e.g.
    ``eval/probe.txt`` and ``eval_shift/probe.txt``). Used by ``t0_cache`` to
    bind persisted per-slice n-gram scalars to ``point``'s recorded
    ``ngram_baseline_bpb`` values.
    """
    train = None if train_bytes is None else _as_bytes(train_bytes)
    target_sha, target_len = _train_identity(train)
    bucket_key = (target_sha, target_len, MAX_ORDER, float(R))
    bucket = _NGRAM_SCALAR_DOMAIN_KEYS.get(bucket_key, {})
    return {
        dom: [[[s_sha, int(s_len)] for s_sha, s_len in group] for group in groups]
        for dom, groups in bucket.items()
    }


def import_ngram_cache(
    entries: Any,
    *,
    train_bytes: bytes | None,
    max_order: int,
    r: float,
    strict: bool = False,
) -> int:
    """Validate and load persisted n-gram scalars into ``_IMPORTED_NGRAM_HASH_CACHE``.

    Invalid, malformed, overflowing, or mismatched entries are strictly
    rejected/ignored without raising. When ``strict=True``, any malformed,
    extra-field, or duplicate ``(slice_sha256, slice_len)`` entry rejects the
    entire batch and imports 0 entries. Returns the count of valid entries
    imported.
    """
    global _NGRAM_CACHE_HAS_IMPORTED
    if not _is_exact_int(max_order) or max_order != MAX_ORDER:
        return 0
    r_checked = _is_valid_r(r)
    if r_checked is None or r_checked != float(R):
        return 0
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes, bytearray)):
        return 0

    train = None if train_bytes is None else _as_bytes(train_bytes)
    expected_train_sha, expected_train_len = _train_identity(train)
    if expected_train_len > sys.maxsize:
        return 0
    expected_r = float(R)
    validated: list[tuple[tuple[str, int, str, int, int, float], float]] = []
    seen_idents: set[tuple[str, int]] = set()

    for entry in entries:
        if not isinstance(entry, Mapping):
            if strict:
                return 0
            continue
        if frozenset(entry.keys()) != _NGRAM_CACHE_ENTRY_KEYS:
            if strict:
                return 0
            continue
        s_sha = entry["slice_sha256"]
        s_len = entry["slice_len"]
        t_sha = entry["train_sha256"]
        t_len = entry["train_len"]
        order = entry["order"]
        r_val = _is_valid_r(entry["r"])
        nll = _is_valid_nll(entry["nll"])

        if not _is_sha256_hex(s_sha):
            if strict:
                return 0
            continue
        if not _is_exact_int(s_len) or not (2 <= s_len <= sys.maxsize):
            if strict:
                return 0
            continue
        if expected_train_len >= 0:
            if not _is_sha256_hex(t_sha) or t_sha != expected_train_sha:
                if strict:
                    return 0
                continue
        else:
            if t_sha != "":
                if strict:
                    return 0
                continue
        if not _is_exact_int(t_len) or t_len != expected_train_len or t_len > sys.maxsize:
            if strict:
                return 0
            continue
        if not _is_exact_int(order) or order != MAX_ORDER:
            if strict:
                return 0
            continue
        if r_val is None or r_val != expected_r:
            if strict:
                return 0
            continue
        if nll is None:
            if strict:
                return 0
            continue

        ident = (s_sha, s_len)
        if ident in seen_idents:
            if strict:
                return 0
            continue
        seen_idents.add(ident)
        hash_key = (s_sha, s_len, expected_train_sha, expected_train_len, MAX_ORDER, expected_r)
        validated.append((hash_key, nll))

    imported = 0
    for hash_key, nll in validated:
        _IMPORTED_NGRAM_HASH_CACHE[hash_key] = nll
        _IMPORTED_NGRAM_HASH_CACHE.move_to_end(hash_key)
        while len(_IMPORTED_NGRAM_HASH_CACHE) > _NGRAM_HASH_CACHE_MAX_ENTRIES:
            _IMPORTED_NGRAM_HASH_CACHE.popitem(last=False)
        imported += 1

    if imported > 0:
        _NGRAM_CACHE_HAS_IMPORTED = True
    return imported


def _clear_imported_ngram_cache() -> None:
    """Clear snapshot-imported n-gram scalars (and promoted entries if any)."""
    global _NGRAM_CACHE_BYTES, _NGRAM_CACHE_HAS_IMPORTED
    _IMPORTED_NGRAM_HASH_CACHE.clear()
    if _NGRAM_CACHE_HAS_IMPORTED:
        _NGRAM_CACHE.clear()
        _NGRAM_CACHE_BYTES = 0
        _NGRAM_SCALAR_CACHE.clear()
        _NGRAM_SCALAR_DOMAIN_KEYS.clear()
        _NGRAM_CACHE_HAS_IMPORTED = False


def _clear_ngram_cache() -> None:
    """Clear memoized baseline scalars (used by deterministic parity tests)."""
    global _NGRAM_CACHE_BYTES, _NGRAM_CACHE_HAS_IMPORTED
    _NGRAM_CACHE.clear()
    _NGRAM_CACHE_BYTES = 0
    _IMPORTED_NGRAM_HASH_CACHE.clear()
    _NGRAM_SCALAR_CACHE.clear()
    _NGRAM_SCALAR_DOMAIN_KEYS.clear()
    _NGRAM_CACHE_HAS_IMPORTED = False


def _clear_overlap_cache() -> None:
    """Clear memoized verified-clean overlap guard checks."""
    global _OVERLAP_CACHE_HITS, _OVERLAP_CACHE_MISSES
    _OVERLAP_CLEAN_CACHE.clear()
    _OVERLAP_CACHE_HITS = 0
    _OVERLAP_CACHE_MISSES = 0


class CheckpointError(ValueError):
    """A checkpoint is unreadable, malformed, tampered with or degenerate."""


class OverlapError(ValueError):
    """Held-out bytes are reachable from the bytes the model trained on."""


# ---------------------------------------------------------------------------
# result
# ---------------------------------------------------------------------------
@dataclass
class CEResult:
    """One CE measurement: the number, its SE, and what it must be read with.

    ``nats_per_byte`` without ``se`` is not a result; ``ngram_baseline`` is the
    per-domain order-8 n-gram floor every model number is quoted against;
    ``previous`` is the previous checkpoint's per-domain CE when supplied.
    ``per_domain_se``, ``n_slices`` and ``n_bytes`` are reported extensions
    (the frozen field names above are unchanged).
    """

    nats_per_byte: float
    se: float
    per_domain: dict[str, float] = field(default_factory=dict)
    ngram_baseline: dict[str, float] = field(default_factory=dict)
    per_domain_se: dict[str, float] = field(default_factory=dict)
    previous: dict[str, float] = field(default_factory=dict)
    n_slices: int = 0
    n_bytes: int = 0
    slice_mode: str = DEFAULT_SLICE_MODE
    ruler_version: int = 2

    def as_row(self) -> dict[str, Any]:
        """Flat dict for a run_card / RESULTS.md row."""
        row: dict[str, Any] = {
            "ce_nats_per_byte": self.nats_per_byte,
            "ce_se": self.se,
            "ce_n_slices": self.n_slices,
            "ce_n_bytes": self.n_bytes,
            "ce_slice_mode": self.slice_mode,
            "ce_ruler_version": self.ruler_version,
        }
        for dom, ce in self.per_domain.items():
            row[f"ce[{dom}]"] = ce
            row[f"ce_se[{dom}]"] = self.per_domain_se.get(dom)
            row[f"ngram8[{dom}]"] = self.ngram_baseline.get(dom)
            if dom in self.previous:
                row[f"ce_prev[{dom}]"] = self.previous[dom]
        return row


@dataclass(frozen=True)
class CESlice:
    """One held-out slice: domain label, bytes, optional training bytes.

    ``data`` must hold >= 20,001 bytes (20k scored positions).  ``train`` is
    the bytes the model was trained on for this domain; it feeds both the
    overlap guard and the n-gram baseline's frozen-table protocol.  Optional
    half-open offsets ``[start, end)`` and ``source_id`` enable exact
    interval-overlap checks in ``disjoint`` mode.
    """

    domain: str
    data: bytes
    train: bytes | None = None
    start: int | None = None
    end: int | None = None
    source_id: str | None = None


def _as_bytes(data: Any) -> bytes:
    if isinstance(data, np.ndarray):
        return np.ascontiguousarray(data, dtype=np.uint8).tobytes()
    return bytes(data)


# ---------------------------------------------------------------------------
# checkpoint format (ruler-local reference model; validated hard)
# ---------------------------------------------------------------------------
@dataclass
class TableByteModel:
    """Longest-matching-context byte table: a checkpoint's in-memory form.

    ``contexts`` are uint64 left-aligned big-endian byte contexts (0 = empty,
    required); ``table`` rows are normalized log-probability vectors (256).
    Lookup backs off to shorter contexts and finally to row 0.
    """

    contexts: np.ndarray
    table: np.ndarray

    def logprobs(self, data: bytes) -> np.ndarray:
        buf = np.frombuffer(_as_bytes(data), dtype=np.uint8)
        n = len(buf)
        if n == 0:
            return np.zeros((0, VOCAB), dtype=np.float64)
        out = np.repeat(self.table[0][None, :], n, axis=0)
        filled = np.zeros(n, dtype=bool)
        for j in range(min(MAX_CONTEXT, n), 0, -1):
            if n <= j:
                continue
            keys = np.zeros(n, dtype=np.uint64)
            for i in range(j):
                keys[j:] |= (buf[i:n - j + i].astype(np.uint64)
                             << np.uint64(8 * (7 - i)))
            sel = ~filled[j:]
            if not sel.any():
                continue
            probe = keys[j:][sel]
            pos = np.searchsorted(self.contexts, probe)
            posc = np.clip(pos, 0, len(self.contexts) - 1)
            hit = self.contexts[posc] == probe
            rows = np.flatnonzero(sel) + j
            rows = rows[hit]
            out[rows] = self.table[posc[hit]]
            filled[rows] = True
        return out


def _canonical_table_bytes(contexts: np.ndarray, logprobs: np.ndarray) -> bytes:
    return (np.ascontiguousarray(contexts, dtype="<u8").tobytes()
            + np.ascontiguousarray(logprobs, dtype="<f8").tobytes())


def checkpoint_digest(contexts: np.ndarray, logprobs: np.ndarray) -> str:
    """sha256 of the canonical (little-endian u8/f8) table bytes."""
    return hashlib.sha256(
        _canonical_table_bytes(np.asarray(contexts), np.asarray(logprobs))
    ).hexdigest()


def _check_table(contexts: np.ndarray, logprobs: np.ndarray) -> None:
    if contexts.ndim != 1 or contexts.size == 0:
        raise CheckpointError("contexts must be a non-empty 1-D array")
    if logprobs.ndim != 2 or logprobs.shape != (len(contexts), VOCAB):
        raise CheckpointError(
            f"logprobs must be ({len(contexts)}, {VOCAB}); got {logprobs.shape}")
    if contexts[0] != 0:
        raise CheckpointError(
            "contexts[0] must be the empty context (0): it is the backoff row")
    if len(contexts) > 1 and not np.all(contexts[1:] > contexts[:-1]):
        raise CheckpointError("contexts must be strictly increasing")
    if np.isnan(logprobs).any() or np.isposinf(logprobs).any():
        raise CheckpointError("logprobs contain NaN or +inf")
    mx = logprobs.max(axis=1)
    if not np.isfinite(mx).all():
        raise CheckpointError("every logprob row needs at least one finite entry")
    lse = mx + np.log(np.exp(logprobs - mx[:, None]).sum(axis=1))
    if not np.all(np.abs(lse) <= 1e-6):
        bad = int(np.flatnonzero(np.abs(lse) > 1e-6)[0])
        raise CheckpointError(
            f"logprob row {bad} is not a normalized distribution "
            f"(logsumexp = {lse[bad]:.6f}, must be 0)")


def write_checkpoint(path: str | Path, contexts: Any, logprobs: Any) -> str:
    """Write and validate a checkpoint; returns its sha256 digest.

    The npz carries ``format``, ``contexts`` (uint64), ``logprobs``
    (float64, normalized rows) and ``sha256`` of the canonical table bytes.
    """
    ctx = np.ascontiguousarray(contexts, dtype=np.uint64).ravel()
    lp = np.ascontiguousarray(logprobs, dtype=np.float64)
    _check_table(ctx, lp)
    digest = checkpoint_digest(ctx, lp)
    np.savez(path, format=np.array(CHECKPOINT_FORMAT), contexts=ctx,
             logprobs=lp, sha256=np.array(digest))
    return digest


def load_checkpoint(path: str | Path) -> TableByteModel:
    """Load and fully validate a checkpoint; any defect is a
    :class:`CheckpointError`.

    Checks: readable npz, all keys present, format magic, array shapes,
    content hash, strictly increasing contexts starting at the empty context,
    finite log-probs and normalized rows.
    """
    try:
        with np.load(path, allow_pickle=False) as d:
            keys = set(d.files)
            missing = {"format", "contexts", "logprobs", "sha256"} - keys
            if missing:
                raise CheckpointError(
                    f"checkpoint {path} is missing {sorted(missing)}")
            fmt = np.asarray(d["format"]).item()
            contexts = np.asarray(d["contexts"])
            logprobs = np.asarray(d["logprobs"])
            sha = np.asarray(d["sha256"]).item()
    except CheckpointError:
        raise
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from exc
    if str(fmt) != CHECKPOINT_FORMAT:
        raise CheckpointError(
            f"checkpoint {path}: format {fmt!r} != {CHECKPOINT_FORMAT!r}")
    if contexts.dtype.kind not in "ui" or logprobs.dtype.kind != "f":
        raise CheckpointError(
            f"checkpoint {path}: contexts must be integer and logprobs float; "
            f"got {contexts.dtype} and {logprobs.dtype}")
    contexts = np.ascontiguousarray(contexts, dtype=np.uint64).ravel()
    logprobs = np.ascontiguousarray(logprobs, dtype=np.float64)
    digest = checkpoint_digest(contexts, logprobs)
    if str(sha) != digest:
        raise CheckpointError(
            f"checkpoint {path}: sha256 mismatch (manifest {str(sha)[:16]}..., "
            f"content {digest[:16]}...) -- the file was corrupted or edited")
    _check_table(contexts, logprobs)
    return TableByteModel(contexts=contexts, table=logprobs)


# ---------------------------------------------------------------------------
# model protocol
# ---------------------------------------------------------------------------
def _resolve_model(model_or_ckpt: Any) -> Any:
    if isinstance(model_or_ckpt, (str, Path)):
        return load_checkpoint(model_or_ckpt)
    return model_or_ckpt


def _check_row(row: np.ndarray, where: str) -> np.ndarray:
    row = np.asarray(row, dtype=np.float64).ravel()
    if row.shape != (VOCAB,):
        raise ValueError(f"{where}: expected a ({VOCAB},) log-prob vector; "
                         f"got {row.shape}")
    if np.isnan(row).any() or np.isposinf(row).any():
        raise ValueError(f"{where}: log-probs contain NaN or +inf")
    return row


def _logprobs(model: Any, data: bytes) -> np.ndarray:
    """(len(data), 256) log P(data[t] | data[:t]) from any supported protocol."""
    n = len(data)
    if hasattr(model, "logprobs"):
        lp = np.asarray(model.logprobs(data), dtype=np.float64)
        if lp.shape != (n, VOCAB):
            raise ValueError(f"model.logprobs must return ({n}, {VOCAB}); "
                             f"got {lp.shape}")
        if np.isnan(lp).any() or np.isposinf(lp).any():
            raise ValueError("model.logprobs returned NaN or +inf")
        return lp
    if hasattr(model, "next_byte_logprobs"):
        fn = model.next_byte_logprobs
    elif callable(model):
        fn = model
    else:
        raise TypeError(
            "model_or_ckpt must be a checkpoint path or a model with "
            "logprobs / next_byte_logprobs / __call__")
    out = np.full((n, VOCAB), np.nan)
    for t in range(1, n):  # row 0 is never scored
        out[t] = _check_row(fn(data[:t]), f"next_byte_logprobs at t={t}")
    return out


def _slice_ce(model: Any, domain: str, data: bytes) -> float:
    lp = _logprobs(model, data)
    target = np.frombuffer(data, dtype=np.uint8)[1:]
    vals = lp[np.arange(1, len(data)), target]
    bad = ~np.isfinite(vals)
    if bad.any():
        pos = int(np.flatnonzero(bad)[0]) + 1
        raise ValueError(
            f"slice {domain!r}: non-finite log P for the held-out byte at "
            f"position {pos}: the CE is not a result")
    return float(-vals.mean())


# ---------------------------------------------------------------------------
# slices, overlap guard, aggregation
# ---------------------------------------------------------------------------
def _validate_slice_mode(slice_mode: str) -> str:
    mode = str(slice_mode)
    if mode not in SLICE_MODES:
        raise ValueError(
            f"unknown slice_mode {slice_mode!r}; expected one of {SLICE_MODES}"
        )
    return mode


def min_disjoint_bytes(n_slices: int, n_bytes: int) -> int:
    """Minimum blob length for strictly non-overlapping windows.

    Each slice holds ``n_bytes + 1`` bytes (``n_bytes`` scored targets plus 1
    leading context byte).  With ``stride = (len(raw) - n_bytes) // n_slices``,
    requiring ``stride >= n_bytes + 1`` gives
    ``len(raw) >= n_slices * (n_bytes + 1) + n_bytes``.
    """
    n_slices, n_bytes = int(n_slices), int(n_bytes)
    if n_slices < 1 or n_bytes < 1:
        raise ValueError("n_slices and slice_bytes must be >= 1")
    return n_slices * (n_bytes + 1) + n_bytes


def validate_ruler_config(n_slices: int, ruler_version: int = 2) -> tuple[int, int]:
    """Validate versioned slice counts and return ``(version, count)``.

    Version 2 preserves the legacy default and accepts the existing minimum
    count. Version 3 is the opt-in Phase 5 ruler and requires 16–32 disjoint
    slices so each reported SE is based on a useful number of independent
    windows.
    """
    def _integer(value: Any, name: str) -> int:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be an integer, not bool")
        try:
            return operator.index(value)
        except TypeError as exc:
            raise ValueError(f"{name} must be an integer") from exc

    version = _integer(ruler_version, "ruler_version")
    count = _integer(n_slices, "n_slices")
    if version == 2:
        if count < MIN_SLICES:
            raise ValueError(f"CE ruler v2 needs >= {MIN_SLICES} slices")
    elif version == PHASE5_RULER_VERSION:
        if not PHASE5_MIN_SLICES <= count <= PHASE5_MAX_SLICES:
            raise ValueError(
                f"CE ruler v3 requires {PHASE5_MIN_SLICES}–{PHASE5_MAX_SLICES} slices"
            )
    else:
        raise ValueError(f"unsupported CE ruler version {version}; expected 2 or 3")
    return version, count


def _split_slices_with_spans(
    raw: bytes,
    n_slices: int,
    n_bytes: int,
    *,
    slice_mode: str = DEFAULT_SLICE_MODE,
) -> list[tuple[int, int, bytes]]:
    """Cut ``n_slices`` windows from ``raw`` returning ``(start, end, data)``."""
    n_slices, n_bytes = int(n_slices), int(n_bytes)
    mode = _validate_slice_mode(slice_mode)
    if n_slices < 1 or n_bytes < 1:
        raise ValueError("n_slices and slice_bytes must be >= 1")
    win = n_bytes + 1
    if mode == SLICE_MODE_DISJOINT:
        need = min_disjoint_bytes(n_slices, n_bytes)
        if len(raw) < need:
            raise ValueError(
                f"domain blob of {len(raw)} bytes is too small: {n_slices} "
                f"disjoint slices of {n_bytes} scored bytes need at least "
                f"{need} bytes (n_slices * (n_bytes + 1) + n_bytes)"
            )
        stride = (len(raw) - n_bytes) // n_slices
        if stride < win:
            raise ValueError(
                f"domain blob of {len(raw)} bytes yields stride {stride} < "
                f"window {win}: cannot hold {n_slices} disjoint {n_bytes}-byte windows"
            )
    else:
        if len(raw) <= win:
            raise ValueError(
                f"domain blob of {len(raw)} bytes is too small: {n_slices} "
                f"legacy_overlap slices of {n_bytes} scored bytes need more than "
                f"{win} bytes"
            )
        stride = (len(raw) - n_bytes) // n_slices
        if stride < 1:
            raise ValueError(
                f"domain blob of {len(raw)} bytes cannot hold {n_slices} "
                f"legacy_overlap {n_bytes}-byte windows"
            )
    return [
        (i * stride, i * stride + win, raw[i * stride : i * stride + win])
        for i in range(n_slices)
    ]


def _split_slices(
    raw: bytes,
    n_slices: int,
    n_bytes: int,
    *,
    slice_mode: str = DEFAULT_SLICE_MODE,
) -> list[bytes]:
    """``n_slices`` windows spread across ``raw`` (default: strictly disjoint)."""
    return [
        data
        for _start, _end, data in _split_slices_with_spans(
            raw, n_slices, n_bytes, slice_mode=slice_mode
        )
    ]


def _expand_slices(
    slices: Any,
    n_slices: int,
    slice_bytes: int,
    *,
    slice_mode: str = DEFAULT_SLICE_MODE,
) -> list[CESlice]:
    if isinstance(slices, CESlice):
        return [slices]
    if isinstance(slices, Mapping):
        out: list[CESlice] = []
        for domain, raw in slices.items():
            dom = str(domain)
            for start, end, window in _split_slices_with_spans(
                _as_bytes(raw), n_slices, slice_bytes, slice_mode=slice_mode
            ):
                out.append(
                    CESlice(
                        domain=dom,
                        data=window,
                        start=start,
                        end=end,
                        source_id=dom,
                    )
                )
        return out
    if isinstance(slices, Sequence) and not isinstance(slices, (str, bytes)):
        out = []
        for s in slices:
            if not isinstance(s, CESlice):
                raise TypeError(
                    "a slice sequence must contain CESlice objects; "
                    f"got {type(s).__name__}"
                )
            out.append(s)
        return out
    raise TypeError(
        "slices must be a mapping domain -> bytes or a sequence of CESlice")


def _validate_slices(
    sl: list[CESlice], *, ruler_version: int = 2, n_slices: int = DEFAULT_SLICES
) -> None:
    if len(sl) < MIN_SLICES:
        raise ValueError(
            f"the CE ruler needs >= {MIN_SLICES} slices; got {len(sl)} "
            "(a CE without its SE is not a result)")
    per: dict[str, int] = {}
    for s in sl:
        n = len(_as_bytes(s.data))
        if n < MIN_SLICE_BYTES + 1:
            raise ValueError(
                f"slice {s.domain!r} has {n} bytes; the ruler needs >= "
                f"{MIN_SLICE_BYTES + 1} (>= {MIN_SLICE_BYTES} scored positions)")
        per[s.domain] = per.get(s.domain, 0) + 1
    for domain, count in per.items():
        required = n_slices if ruler_version == PHASE5_RULER_VERSION else MIN_SLICES
        if ruler_version == PHASE5_RULER_VERSION and count != required:
            raise ValueError(
                f"domain {domain!r} has {count} slices; CE ruler v3 requires "
                f"exactly {required}"
            )
        if count < required:
            raise ValueError(
                f"domain {domain!r} has {count} slices; >= {required} are "
                "required for its SE (a CE without its SE is not a result)")


def _effective_train(s: CESlice, train_data: Any) -> bytes | None:
    if s.train is not None:
        return _as_bytes(s.train)
    if train_data is None:
        return None
    if isinstance(train_data, Mapping):
        raw = train_data.get(s.domain)
        return None if raw is None else _as_bytes(raw)
    return _as_bytes(train_data)


def _maximal_common_span_length(
    a: bytes, b: bytes, apos: int, bpos: int, w: int, cap: int
) -> int:
    """Longest common substring through the aligned window
    ``a[apos:apos + w] == b[bpos:bpos + w]``.

    Each side is extended byte by byte; ``cap`` bounds how far either side
    may extend, which is all the caller needs to know whether the span
    reaches ``k``.
    """
    left = 0
    while (
        left < cap
        and apos - left > 0
        and bpos - left > 0
        and a[apos - left - 1] == b[bpos - left - 1]
    ):
        left += 1
    right = 0
    while (
        right < cap
        and apos + w + right < len(a)
        and bpos + w + right < len(b)
        and a[apos + w + right] == b[bpos + w + right]
    ):
        right += 1
    return left + w + right


def _has_interior_byte_overlap(
    a: bytes, b: bytes, k: int = INTERIOR_OVERLAP_BYTES
) -> bool:
    """Return True if ``a`` and ``b`` share a common substring of length >= ``k``.

    No boundary anchor is required: any common substring of length >= ``k``
    contains a window of length ``w = max(1, k // 2)`` that starts at an
    offset of ``a`` on the ``w``-stride (a span of length >= ``k`` cannot
    dodge every ``w``-aligned window of length ``w`` inside it), so sampling
    ``a``'s windows at step ``w`` and confirming the full span >= ``k``
    gives 100% recall for overlaps >= ``k`` while random-byte matches stay
    at (negligible) false positives: a stray ``w``-byte match only counts
    once it extends to a common span of >= ``k`` bytes.
    """
    k = int(k)
    if k <= 0 or len(a) < k or len(b) < k:
        return False
    w = max(1, k // 2)
    n = len(a)
    p = 0
    while p + w <= n:
        chunk = a[p:p + w]
        idx = b.find(chunk)
        while idx != -1:
            if _maximal_common_span_length(a, b, p, idx, w, k) >= k:
                return True
            idx = b.find(chunk, idx + 1)
        p += w
    return False


def _has_partial_byte_overlap(
    a: bytes,
    b: bytes,
    anchor: int = OVERLAP_ANCHOR_BYTES,
    *,
    interior: int = INTERIOR_OVERLAP_BYTES,
) -> bool:
    """Return True if ``a`` and ``b`` share ``anchor`` boundary bytes or
    ``interior`` interior-only bytes.

    Boundary anchors (head/tail windows of ``anchor`` bytes) are checked
    first; interior-only common windows of length >= ``interior`` are caught
    by :func:`_has_interior_byte_overlap`.
    """
    k = min(int(anchor), len(a), len(b))
    if k <= 0:
        return False
    if (
        a[:k] in b
        or a[-k:] in b
        or b[:k] in a
        or b[-k:] in a
    ):
        return True
    interior_k = int(interior)
    if interior_k > 0 and len(a) >= interior_k and len(b) >= interior_k:
        return _has_interior_byte_overlap(a, b, interior_k)
    return False


def _overlap_guard(
    sl: list[CESlice],
    train_data: Any,
    *,
    slice_mode: str = DEFAULT_SLICE_MODE,
) -> None:
    global _OVERLAP_CACHE_HITS, _OVERLAP_CACHE_MISSES
    mode = _validate_slice_mode(slice_mode)
    boundary = int(OVERLAP_ANCHOR_BYTES)
    interior = int(INTERIOR_OVERLAP_BYTES)

    # Pre-resolve bytes and immutable SHA-256 digests once per unique input so
    # repeated clean evaluations over the same frozen slice/train set skip
    # redundant substring scans while guaranteeing overlapping inputs always
    # raise OverlapError.
    global_train_bytes: bytes | None = None
    global_train_id: tuple[str, int] = ("", -1)
    if train_data is not None and not isinstance(train_data, Mapping):
        global_train_bytes = _as_bytes(train_data)
        global_train_id = (_sha256_hex(global_train_bytes), len(global_train_bytes))
    mapping_train_ids: dict[str, tuple[str, int]] = {}

    prepared: list[tuple[CESlice, bytes, bytes | None]] = []
    slice_keys: list[tuple[Any, ...]] = []
    for s in sl:
        data = _as_bytes(s.data)
        if s.train is not None:
            train = _as_bytes(s.train)
            eff_id = (_sha256_hex(train), len(train))
        elif train_data is None:
            train = None
            eff_id = ("", -1)
        elif isinstance(train_data, Mapping):
            raw = train_data.get(s.domain)
            if raw is None:
                train = None
                eff_id = ("", -1)
            else:
                train = _as_bytes(raw)
                eff_id = mapping_train_ids.get(s.domain)
                if eff_id is None:
                    eff_id = (_sha256_hex(train), len(train))
                    mapping_train_ids[s.domain] = eff_id
        else:
            train = global_train_bytes
            eff_id = global_train_id
        prepared.append((s, data, train))
        slice_keys.append((
            _sha256_hex(data),
            len(data),
            eff_id[0],
            eff_id[1],
            s.domain,
            s.source_id,
            s.start,
            s.end,
        ))

    # Key includes (train_data_sha256, tuple(slice_sha256s...), slice_mode,
    # boundary=128, interior=512).
    cache_key = (
        global_train_id[0],
        global_train_id[1],
        tuple(slice_keys),
        mode,
        boundary,
        interior,
    )
    if cache_key in _OVERLAP_CLEAN_CACHE:
        _OVERLAP_CLEAN_CACHE.move_to_end(cache_key)
        _OVERLAP_CACHE_HITS += 1
        return
    _OVERLAP_CACHE_MISSES += 1

    seen: dict[bytes, str] = {}
    span_groups: dict[tuple[str, str], list[tuple[int, int, str]]] = {}
    raw_entries: list[tuple[CESlice, bytes]] = []
    for s, data, train in prepared:
        if data in seen:
            raise OverlapError(
                f"identical held-out slices in domains {seen[data]!r} and "
                f"{s.domain!r}: overlapping slices make the SE dishonest")
        seen[data] = s.domain
        if train is not None:
            if data in train:
                raise OverlapError(
                    f"slice {s.domain!r} is reachable from the training bytes: "
                    "reserving bytes you also train on measures memorization, "
                    "not generalization")
            if _has_partial_byte_overlap(data, train, anchor=boundary, interior=interior):
                raise OverlapError(
                    f"slice {s.domain!r} has partial byte overlap with the "
                    "training bytes: reserving bytes that overlap training "
                    "data measures memorization, not generalization")
        if mode == SLICE_MODE_DISJOINT:
            has_span = s.start is not None and s.end is not None
            if has_span:
                start, end = int(s.start), int(s.end)
                if start < 0:
                    raise OverlapError(
                        f"slice {s.domain!r} has negative start offset {start}"
                    )
                if end <= start:
                    raise OverlapError(
                        f"slice {s.domain!r} has invalid span [{start}, {end})"
                    )
                if end - start != len(data):
                    raise OverlapError(
                        f"slice {s.domain!r} span [{start}, {end}) length "
                        f"({end - start}) != data length ({len(data)})"
                    )
                key = (s.domain, s.source_id if s.source_id is not None else s.domain)
                span_groups.setdefault(key, []).append((start, end, s.domain))
            raw_entries.append((s, data))

    if mode == SLICE_MODE_DISJOINT:
        for (domain, source_id), intervals in span_groups.items():
            ordered = sorted(intervals, key=lambda t: (t[0], t[1]))
            for prev, cur in zip(ordered, ordered[1:]):
                if cur[0] < prev[1]:
                    overlap = prev[1] - cur[0]
                    raise OverlapError(
                        f"overlapping held-out slices in domain {domain!r} "
                        f"(source={source_id!r}): [{prev[0]}, {prev[1]}) and "
                        f"[{cur[0]}, {cur[1]}) overlap by {overlap} bytes"
                    )
        # For offset-less slices within the same domain (or sharing a
        # non-None source_id), catch partial raw-byte overlap (prefix/suffix/
        # interior anchors) without false-positiving on shared boilerplate
        # across distinct domains.
        for idx in range(len(raw_entries)):
            sa, da = raw_entries[idx]
            sa_has_span = sa.start is not None and sa.end is not None
            for jdx in range(idx + 1, len(raw_entries)):
                sb, db = raw_entries[jdx]
                sb_has_span = sb.start is not None and sb.end is not None
                same_source = (
                    sa.domain == sb.domain
                    or (sa.source_id is not None and sa.source_id == sb.source_id)
                )
                if not same_source:
                    continue
                if (
                    sa_has_span
                    and sb_has_span
                    and (sa.domain, sa.source_id or sa.domain)
                    == (sb.domain, sb.source_id or sb.domain)
                ):
                    continue
                if _has_partial_byte_overlap(da, db, anchor=boundary, interior=interior):
                    raise OverlapError(
                        f"partial byte overlap detected between held-out slices "
                        f"{sa.domain!r} and {sb.domain!r}: overlapping slices "
                        "make the SE dishonest"
                    )

    # Record ONLY verified-clean checks.
    _OVERLAP_CLEAN_CACHE[cache_key] = True
    _OVERLAP_CLEAN_CACHE.move_to_end(cache_key)
    while len(_OVERLAP_CLEAN_CACHE) > _OVERLAP_CLEAN_CACHE_MAX:
        _OVERLAP_CLEAN_CACHE.popitem(last=False)


def _mean_se(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(len(arr)))
    return mean, se


def _aggregate(per_domain_ces: dict[str, list[float]]
               ) -> tuple[float, float, dict[str, float], dict[str, float]]:
    per_domain: dict[str, float] = {}
    per_domain_se: dict[str, float] = {}
    for domain, ces in per_domain_ces.items():
        per_domain[domain], per_domain_se[domain] = _mean_se(ces)
    n_dom = len(per_domain)
    nats = float(np.mean(list(per_domain.values())))
    se = float(math.sqrt(sum(v * v for v in per_domain_se.values())) / n_dom)
    return nats, se, per_domain, per_domain_se


# ---------------------------------------------------------------------------
# the ruler
# ---------------------------------------------------------------------------
def evaluate_ce(model_or_ckpt: Any, slices: Any, *,
                previous: Any = None, train_data: Any = None,
                ngram_train: Any = None,
                n_slices: int = DEFAULT_SLICES,
                slice_bytes: int = DEFAULT_SLICE_BYTES,
                slice_mode: str = DEFAULT_SLICE_MODE,
                ruler_version: int = 2) -> CEResult:
    """Score one model on a multi-domain held-out slice set.

    ``model_or_ckpt``: a model object or a checkpoint path (see module
    docstring).  ``previous``: a previous :class:`CEResult`, a mapping
    domain -> CE, or another model/checkpoint to score on the same slices.
    ``train_data``: training bytes (or domain -> bytes) for the overlap guard:
    it is checked in full, so pass the whole training corpus here.
    ``ngram_train``: optional bounded, deterministic sample of the training
    bytes used ONLY as the order-8 baseline's training table (falls back to
    ``train_data`` when None); it never weakens the overlap guard, which
    always checks the full ``train_data``.
    ``slice_mode``: ``"disjoint"`` (default for Phase 5; enforces
    ``len(raw) >= n_slices * (slice_bytes + 1) + slice_bytes`` and full
    byte-range disjointness) or ``"legacy_overlap"`` (reproduces historical
    overlapping strides for comparing against pre-Phase-5 ``RESULTS.md`` rows).
    """
    version, n_slices = validate_ruler_config(n_slices, ruler_version)
    mode = _validate_slice_mode(slice_mode)
    if version == PHASE5_RULER_VERSION and mode != SLICE_MODE_DISJOINT:
        raise ValueError("CE ruler v3 requires disjoint slices")
    model = _resolve_model(model_or_ckpt)
    sl = _expand_slices(
        slices, n_slices=n_slices, slice_bytes=slice_bytes, slice_mode=mode
    )
    _validate_slices(sl, ruler_version=version, n_slices=n_slices)
    _overlap_guard(sl, train_data, slice_mode=mode)
    baseline_train = ngram_train if ngram_train is not None else train_data

    per_domain_ces: dict[str, list[float]] = {}
    per_domain_ng: dict[str, list[float]] = {}
    domain_refs_by_train: dict[bytes | None, dict[str, list[tuple[str, int]]]] = {}
    n_bytes = 0
    for s in sl:
        data = _as_bytes(s.data)
        eff_train = _effective_train(s, baseline_train)
        per_domain_ces.setdefault(s.domain, []).append(
            _slice_ce(model, s.domain, data))
        per_domain_ng.setdefault(s.domain, []).append(
            _cached_ngram_nll(data, eff_train))
        domain_refs_by_train.setdefault(eff_train, {}).setdefault(
            s.domain, []
        ).append((_sha256_hex(data), len(data)))
        n_bytes += len(data) - 1
    for eff_train, dom_refs in domain_refs_by_train.items():
        _record_ngram_domain_slices(dom_refs, eff_train)

    nats, se, per_domain, per_domain_se = _aggregate(per_domain_ces)
    ngram_baseline = {d: float(np.mean(v)) for d, v in per_domain_ng.items()}

    prev: dict[str, float] = {}
    if previous is not None:
        if isinstance(previous, CEResult):
            prev = dict(previous.per_domain)
        elif isinstance(previous, Mapping):
            prev = {str(k): float(v) for k, v in previous.items()}
        else:
            prev_model = _resolve_model(previous)
            prev_ces: dict[str, list[float]] = {}
            for s in sl:
                prev_ces.setdefault(s.domain, []).append(
                    _slice_ce(prev_model, s.domain, _as_bytes(s.data)))
            prev = {d: float(np.mean(v)) for d, v in prev_ces.items()}

    return CEResult(
        nats_per_byte=nats, se=se, per_domain=per_domain,
        ngram_baseline=ngram_baseline, per_domain_se=per_domain_se,
        previous=prev, n_slices=len(sl), n_bytes=n_bytes, slice_mode=mode,
        ruler_version=version)
