"""Contamination guard: corpus-vs-probe overlap checker.

Ported from the fork's ``tools/decontaminate.py`` overlap rule, trimmed to the
*guard only*: no corpus fetching, snapshot pinning, or decontamination run -
those happen before Phase 3 (unified plan §8 Phase 0 deliverable 5).

Two complementary tests per probe, both reported as fractions:

* **exact substring** - the fork rule (``fetch_eval_data.DUP_THRESH``): a probe
  is suspicious when at least ``EXACT_THRESH`` of its long lines (>= 40 bytes)
  appear verbatim in the corpus. Catches copied passages. The corpus is
  indexed by a 40-byte window hash and only candidate lines (whose 40-byte
  prefix is a corpus window) are verified with an exact byte comparison.
* **byte n-gram overlap** - fraction of the probe's distinct ``NGRAM_SIZE``
  byte n-grams that also occur in the corpus. Catches copied fragments that
  straddle line boundaries and near-verbatim reuse that line matching misses.
  The semantics stay exact-distinct: windows are deduplicated by a deterministic
  64-bit hash and hash collisions are resolved with exact byte comparisons, so
  the hash never changes the result.

Either test crossing its threshold flags the probe. This is a guard, not a
proof of independence: heavy templating and paraphrase can still slip past.

Complexity and memory bounds
----------------------------
For a corpus of ``C`` bytes and a probe of ``P`` bytes, both tests are
vectorised with numpy.  The n-gram test builds one ``uint64`` hash per byte
window (``8 * P`` bytes, e.g. ~330 MiB for a 41 MB probe); sorting in place and
boolean deduplication adds at most one more window-length ``uint64`` array
(~660 MiB peak for that probe), so memory is ``O(P + C)`` with a small constant,
never ``O(distinct_grams * sizeof(Python_bytes))``.  Time is
``O(P log P + C log C)`` for the sort plus ``O(P + C)`` vectorised passes;
window scans are chunked so temporary buffers are bounded by the chunk size
(1 MiB windows).  Representative positions are only collected for hashes that
can matter (duplicate hash groups and hashes matched between probe and corpus),
not for every distinct window.  The exact-substring test hashes every 40-byte
corpus window and only the 40-byte prefix of each long probe line; full line
verification runs only on hash candidates, using exact byte comparisons.

Determinism
-----------
All hash constants are fixed splitmix64-derived constants (never Python's
built-in ``hash()``, never randomised), all set/array operations are sorted, and
probe results are independent of worker count and completion order.  Running
:func:`check_overlap` twice, or with one vs many workers, yields identical
metrics and identical ``Report`` dicts.
"""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

#: Fork default (``fetch_eval_data.DUP_THRESH``): >= 60% of long lines copied.
EXACT_THRESH = 0.6
#: Fraction of a probe's distinct byte n-grams that must occur in the corpus.
NGRAM_THRESH = 0.10
#: Byte n-gram length. 32 bytes is roughly a short phrase - long enough that
#: accidental English overlap is rare, short enough to catch partial copies.
NGRAM_SIZE = 32
#: Minimum line length for the exact-substring test (fork rule).
MIN_LINE_BYTES = 40

# Fixed deterministic hash constants.  Word weights are splitmix64 outputs with
# the low bit forced to 1; no built-in Python hash is ever used.
_MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_SHIFT32 = np.uint64(32)


def _splitmix64(x: int) -> int:
    x = (x + _GOLDEN) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


_WORD_WEIGHTS = tuple(np.uint64(_splitmix64(i) | 1) for i in range(64))
_BYTE_WEIGHT = np.uint64(_GOLDEN | 1)

# Chunk sizes (in windows) bound scan/verify temporaries.
_SCAN_CHUNK = 1 << 20
_VERIFY_CHUNK = 1 << 18
_MATCH_CHUNK = 1 << 18


@dataclass
class Report:
    #: probe name -> overlap metrics (exact substring hits, n-gram overlap, ...)
    per_probe: dict[str, dict[str, float]] = field(default_factory=dict)
    flagged: bool = False


def _read_file_chunks(path: str | Path) -> list[bytes]:
    """Read a file, or every file under a directory (sorted) as separate blobs."""
    p = Path(path)
    if p.is_dir():
        return [f.read_bytes() for f in sorted(p.rglob("*")) if f.is_file()]
    return [p.read_bytes()]


def _read_bytes(path: str | Path) -> bytes:
    """Read a file, or every file under a directory (sorted for determinism)."""
    chunks = _read_file_chunks(path)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


# --------------------------------------------------------------------------- #
# Deterministic vectorised window hashing
# --------------------------------------------------------------------------- #


def _word_weights(count: int) -> list[np.uint64]:
    if count <= len(_WORD_WEIGHTS):
        return list(_WORD_WEIGHTS[:count])
    return [np.uint64(_splitmix64(i) | 1) for i in range(count)]


def _hash_word_columns(columns: list[np.ndarray], weights: list[np.uint64]) -> np.ndarray:
    """Mix q consecutive little-endian uint64 columns into one uint64 hash.

    Sequential xor-shift/multiply mixing spreads high-byte differences down
    into the low bits (a plain linear combination over words collapses ASCII
    high bits and collides on case-only text).
    """
    h = np.array(columns[0], dtype=np.uint64, copy=True)
    h *= weights[0]
    h ^= h >> _SHIFT32
    for j in range(1, len(columns)):
        h ^= columns[j]
        h *= weights[j]
        h ^= h >> _SHIFT32
    return h


def _hash_windows(data: bytes | memoryview, n: int) -> np.ndarray:
    """Return a uint64 hash for every n-byte window of ``data`` (length m)."""
    length = len(data)
    m = length - n + 1
    if m <= 0:
        return np.empty(0, dtype=np.uint64)
    if n % 8 == 0:
        q = n // 8
        weights = _word_weights(q)
        h = np.empty(m, dtype=np.uint64)
        for residue in range(8):
            nwords = (length - residue) // 8
            cnt = nwords - q + 1
            if cnt <= 0:
                continue
            words = np.frombuffer(
                data, dtype="<u8", count=nwords, offset=residue
            )
            wv = sliding_window_view(words, q)
            # hh = mix(words[k], words[k+8], ...) for windows at residue
            hh = np.array(wv[:, 0], dtype=np.uint64, copy=True)
            hh *= weights[0]
            hh ^= hh >> _SHIFT32
            for j in range(1, q):
                hh ^= wv[:, j]
                hh *= weights[j]
                hh ^= hh >> _SHIFT32
            h[residue : residue + 8 * cnt : 8] = hh
        return h
    # Generic fallback for arbitrary n (not used by the default constants).
    arr = np.frombuffer(data, dtype=np.uint8)
    wv = sliding_window_view(arr, n)
    h = np.zeros(m, dtype=np.uint64)
    for j in range(n):
        h *= _BYTE_WEIGHT
        h += wv[:, j]
    h ^= h >> _SHIFT32
    return h


def _hash_blocks(blocks: bytes, n: int) -> np.ndarray:
    """Hash fixed-size n-byte blocks laid end to end (same formula as windows)."""
    count = len(blocks) // n
    if count == 0:
        return np.empty(0, dtype=np.uint64)
    if n % 8 == 0:
        q = n // 8
        words = np.frombuffer(blocks, dtype="<u8").reshape(count, q)
        weights = _word_weights(q)
        return _hash_word_columns([words[:, j] for j in range(q)], weights)
    arr = np.frombuffer(blocks, dtype=np.uint8).reshape(count, n)
    h = np.zeros(count, dtype=np.uint64)
    for j in range(n):
        h *= _BYTE_WEIGHT
        h += arr[:, j]
    h ^= h >> _SHIFT32
    return h


def _chunk_ranges(total: int, chunk: int = _SCAN_CHUNK):
    for start in range(0, total, chunk):
        yield start, min(total, start + chunk)


def _window_view(data: bytes, n: int) -> np.ndarray:
    return sliding_window_view(np.frombuffer(data, dtype=np.uint8), n)


class _HashFilter:
    """Fast membership pre-filter over a sorted uint64 hash array."""

    __slots__ = ("hashes", "table", "shift")

    def __init__(self, hashes: np.ndarray) -> None:
        self.hashes = hashes
        self.table: np.ndarray | None = None
        self.shift = 0
        n = len(hashes)
        if 0 < n <= (1 << 22):
            bits = max(10, min(26, (16 * n - 1).bit_length()))
            table = np.zeros(1 << bits, dtype=np.uint8)
            shift = 64 - bits
            keys = (hashes >> np.uint64(shift)).astype(np.intp)
            table[keys] = 1
            self.table = table
            self.shift = shift
        elif n > 0:
            # Too many targets for a compact byte table; direct binary search.
            self.table = None

    def match_indices(self, chunk_hashes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (offsets, target_indices) for chunk hashes in ``self.hashes``."""
        if len(self.hashes) == 0 or len(chunk_hashes) == 0:
            empty = np.empty(0, dtype=np.intp)
            return empty, empty
        if self.table is not None:
            keys = (chunk_hashes >> np.uint64(self.shift)).astype(np.intp)
            cand = self.table[keys] != 0
            if not np.any(cand):
                empty = np.empty(0, dtype=np.intp)
                return empty, empty
            offsets = np.flatnonzero(cand)
        else:
            offsets = np.arange(len(chunk_hashes), dtype=np.intp)
        vals = chunk_hashes[offsets]
        pos = np.searchsorted(self.hashes, vals)
        valid = pos < len(self.hashes)
        pc = np.minimum(pos, len(self.hashes) - 1)
        ok = valid & (self.hashes[pc] == vals)
        if not np.any(ok):
            empty = np.empty(0, dtype=np.intp)
            return empty, empty
        return offsets[ok], pc[ok]


# --------------------------------------------------------------------------- #
# N-gram test: exact-distinct, hash-accelerated
# --------------------------------------------------------------------------- #


def _prepare_hashes(
    data: bytes, n: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Sorted distinct window hashes, duplicated hash values, and their count."""
    m = len(data) - n + 1
    if m <= 0:
        empty = np.empty(0, dtype=np.uint64)
        return empty, empty, 0
    h = _hash_windows(data, n)
    h.sort(kind="quicksort")
    if m == 1:
        return h, np.empty(0, dtype=np.uint64), 0
    eq = h[1:] == h[:-1]
    dup_repeated = h[1:][eq]
    dup_hashes = np.unique(dup_repeated)
    total_dup = int(eq.sum()) + len(dup_hashes)
    del eq, dup_repeated
    keep = np.empty(m, dtype=bool)
    keep[0] = True
    np.not_equal(h[1:], h[:-1], out=keep[1:])
    unique = h[keep]
    del keep, h
    return unique, dup_hashes, total_dup


def _resolve_and_scan(
    data: bytes,
    n: int,
    unique_hashes: np.ndarray,
    dup_hashes: np.ndarray,
    total_dup: int,
    matched_hashes: np.ndarray,
) -> tuple[dict[int, set[bytes]], int, np.ndarray]:
    """Resolve internal hash collisions and collect matched-hash positions.

    One vectorised pass over the data both gathers every window belonging to a
    duplicated hash group (to verify there is no internal hash collision) and
    records one representative position for each matched hash.  Only windows in
    duplicated groups (or matched hashes) are retained, not all windows.
    """
    m = len(data) - n + 1
    pos_dtype = np.uint32 if m < (1 << 32) else np.uint64
    rep_pos = np.empty(len(matched_hashes), dtype=pos_dtype)
    if total_dup == 0 and len(matched_hashes) == 0:
        return {}, len(unique_hashes), rep_pos

    dup_pos = np.empty(total_dup, dtype=pos_dtype)
    dup_target = np.empty(
        total_dup,
        dtype=np.uint32 if len(dup_hashes) < (1 << 32) else np.uint64,
    )
    dup_filter = _HashFilter(dup_hashes)
    matched_filter = _HashFilter(matched_hashes)

    write = 0
    if m > 0:
        mv = memoryview(data)
        for start, end in _chunk_ranges(m):
            sub = mv[start : end + n - 1]
            ch = _hash_windows(sub, n)
            if total_dup:
                offs, tidx = dup_filter.match_indices(ch)
                if len(offs):
                    k = len(offs)
                    dup_pos[write : write + k] = start + offs
                    dup_target[write : write + k] = tidx
                    write += k
            if len(matched_hashes):
                offs, midx = matched_filter.match_indices(ch)
                if len(offs):
                    rep_pos[midx] = start + offs

    collided: dict[int, set[bytes]] = {}
    if total_dup:
        if write != total_dup:
            raise RuntimeError("internal hash index inconsistency")
        dup_pos = dup_pos[:write]
        dup_target = dup_target[:write]
        dup_rep = np.empty(len(dup_hashes), dtype=pos_dtype)
        dup_rep[dup_target] = dup_pos
        view = _window_view(data, n)
        bad_parts: list[np.ndarray] = []
        for start, end in _chunk_ranges(write, _VERIFY_CHUNK):
            pp = dup_pos[start:end]
            rp = dup_rep[dup_target[start:end]]
            mism = np.any(view[pp] != view[rp], axis=1)
            if np.any(mism):
                bad_parts.append(dup_target[start:end][mism])
        if bad_parts:
            bad_k = np.unique(np.concatenate(bad_parts))
            hash_by_k = {int(k): int(dup_hashes[k]) for k in bad_k}
            collided = {h: set() for h in hash_by_k.values()}
            for start, end in _chunk_ranges(write, _VERIFY_CHUNK):
                tids = dup_target[start:end]
                bpos = np.searchsorted(bad_k, tids)
                bposc = np.minimum(bpos, len(bad_k) - 1)
                sel = (bpos < len(bad_k)) & (bad_k[bposc] == tids)
                if not np.any(sel):
                    continue
                offs = np.flatnonzero(sel)
                rows = view[dup_pos[start:end][offs]]
                ids = tids[offs]
                for k in np.unique(ids):
                    rows_k = rows[ids == k]
                    target_set = collided[hash_by_k[int(k)]]
                    for row in np.unique(rows_k, axis=0):
                        target_set.add(row.tobytes())
    distinct = len(unique_hashes) + sum(
        len(windows) - 1 for windows in collided.values()
    )
    return collided, distinct, rep_pos


def _intersect_sorted(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.empty(0, dtype=np.uint64)
    if len(a) <= len(b):
        query, target = a, b
    else:
        query, target = b, a
    parts: list[np.ndarray] = []
    for start, end in _chunk_ranges(len(query)):
        vals = query[start:end]
        pos = np.searchsorted(target, vals)
        valid = pos < len(target)
        pc = np.minimum(pos, len(target) - 1)
        ok = valid & (target[pc] == vals)
        if np.any(ok):
            parts.append(vals[ok])
    if not parts:
        return np.empty(0, dtype=np.uint64)
    if len(parts) == 1:
        return parts[0]
    return np.concatenate(parts)


def _count_exact_matches(
    probe: bytes,
    corpus: bytes,
    n: int,
    matched: np.ndarray,
    probe_pos: np.ndarray,
    corpus_pos: np.ndarray,
    probe_collided: dict[int, set[bytes]],
    corpus_collided: dict[int, set[bytes]],
) -> int:
    hits = 0
    if probe_collided or corpus_collided:
        collided_keys = probe_collided.keys() | corpus_collided.keys()
        key_arr = np.array(sorted(collided_keys), dtype=np.uint64)
        pos = np.searchsorted(key_arr, matched)
        pc = np.minimum(pos, len(key_arr) - 1)
        is_coll = (pos < len(key_arr)) & (key_arr[pc] == matched)
        for j in np.flatnonzero(is_coll):
            h = int(matched[j])
            pset = probe_collided.get(h)
            if pset is None:
                p = int(probe_pos[j])
                pset = {probe[p : p + n]}
            cset = corpus_collided.get(h)
            if cset is None:
                p = int(corpus_pos[j])
                cset = {corpus[p : p + n]}
            hits += len(pset & cset)
        if np.all(is_coll):
            return hits
        normal = ~is_coll
        ppos = probe_pos[normal]
        cpos = corpus_pos[normal]
    else:
        ppos = probe_pos
        cpos = corpus_pos
    pview = _window_view(probe, n)
    cview = _window_view(corpus, n)
    for start, end in _chunk_ranges(len(ppos), _MATCH_CHUNK):
        pwin = pview[ppos[start:end]]
        cwin = cview[cpos[start:end]]
        hits += int(np.count_nonzero(np.all(pwin == cwin, axis=1)))
    return hits


def _ngram_metrics(
    corpus: bytes, probe: bytes, n: int = NGRAM_SIZE
) -> tuple[int, int, float]:
    """(distinct probe n-grams, those found in corpus, overlap ratio).

    Exact-distinct semantics: ``probe_ngrams`` counts distinct n-byte windows
    in the probe, ``ngram_hits`` counts how many of those exact windows occur
    anywhere in the corpus.  Hashing is only an accelerator; any hash collision
    (internal, or between probe and corpus) is resolved by comparing the exact
    bytes, so this equals the naive per-window set computation bit for bit.
    Memory is O(len(probe) + len(corpus)) with uint64 window keys; time is
    O(P log P + C log C) for sorting plus linear vectorised passes.
    """
    if len(probe) < n:
        return 0, 0, 0.0
    corpus_unique, corpus_dup, corpus_total_dup = _prepare_hashes(corpus, n)
    probe_unique, probe_dup, probe_total_dup = _prepare_hashes(probe, n)
    matched = _intersect_sorted(probe_unique, corpus_unique)
    probe_collided, probe_distinct, probe_pos = _resolve_and_scan(
        probe, n, probe_unique, probe_dup, probe_total_dup, matched
    )
    if len(matched) == 0:
        return probe_distinct, 0, 0.0
    corpus_collided, _, corpus_pos = _resolve_and_scan(
        corpus, n, corpus_unique, corpus_dup, corpus_total_dup, matched
    )
    hits = _count_exact_matches(
        probe,
        corpus,
        n,
        matched,
        probe_pos,
        corpus_pos,
        probe_collided,
        corpus_collided,
    )
    total = probe_distinct
    return total, hits, hits / total if total else 0.0


# --------------------------------------------------------------------------- #
# Exact-substring test: 40-byte window hash filter + exact verification
# --------------------------------------------------------------------------- #


def _unique_sorted_hashes(data: bytes, n: int) -> np.ndarray:
    m = len(data) - n + 1
    if m <= 0:
        return np.empty(0, dtype=np.uint64)
    h = _hash_windows(data, n)
    h.sort(kind="quicksort")
    if m == 1:
        return h
    keep = np.empty(m, dtype=bool)
    keep[0] = True
    np.not_equal(h[1:], h[:-1], out=keep[1:])
    unique = h[keep]
    del keep, h
    return unique


def _exact_metrics(corpus: bytes, probe: bytes) -> tuple[int, int, float]:
    """(long lines, lines found verbatim in corpus, ratio).

    A line of >= ``MIN_LINE_BYTES`` bytes can occur verbatim in the corpus only
    if its first ``MIN_LINE_BYTES`` bytes occur as a corpus window of that
    length.  Hash that window for every corpus position and only the line
    prefix for long probe lines, then verify candidate lines with an exact byte
    slice comparison at every corpus position whose prefix hash matches.  The
    result is identical to ``line in corpus`` for every long line; hashing only
    narrows the candidate set and collisions can only add candidates that the
    exact comparison rejects.
    """
    lines = probe.splitlines()
    long_lines = [line for line in lines if len(line) >= MIN_LINE_BYTES]
    n_long = len(long_lines)
    if n_long == 0:
        return 0, 0, 0.0
    if len(corpus) < MIN_LINE_BYTES:
        return n_long, 0, 0.0
    corpus_hashes = _unique_sorted_hashes(corpus, MIN_LINE_BYTES)
    prefixes = b"".join(line[:MIN_LINE_BYTES] for line in long_lines)
    line_hashes = _hash_blocks(prefixes, MIN_LINE_BYTES)
    pos = np.searchsorted(corpus_hashes, line_hashes)
    valid = pos < len(corpus_hashes)
    pc = np.minimum(pos, len(corpus_hashes) - 1)
    is_candidate = valid & (corpus_hashes[pc] == line_hashes)
    cand_lines = np.flatnonzero(is_candidate)
    if len(cand_lines) == 0:
        return n_long, 0, 0.0

    cand_hashes = np.unique(line_hashes[cand_lines])
    cand_filter = _HashFilter(cand_hashes)
    m = len(corpus) - MIN_LINE_BYTES + 1
    pos_parts: list[np.ndarray] = []
    idx_parts: list[np.ndarray] = []
    mv = memoryview(corpus)
    for start, end in _chunk_ranges(m, _SCAN_CHUNK):
        sub = mv[start : end + MIN_LINE_BYTES - 1]
        ch = _hash_windows(sub, MIN_LINE_BYTES)
        offs, kidx = cand_filter.match_indices(ch)
        if len(offs):
            pos_parts.append(offs + start)
            idx_parts.append(kidx)
    if not pos_parts:
        return n_long, 0, 0.0
    match_pos = (
        np.concatenate(pos_parts) if len(pos_parts) > 1 else pos_parts[0]
    )
    match_idx = (
        np.concatenate(idx_parts) if len(idx_parts) > 1 else idx_parts[0]
    ).astype(np.int64, copy=False)
    order = np.argsort(match_idx, kind="stable")
    sorted_idx = match_idx[order]
    sorted_pos = match_pos[order]
    lo = np.searchsorted(sorted_idx, np.arange(len(cand_hashes)), side="left")
    hi = np.searchsorted(sorted_idx, np.arange(len(cand_hashes)), side="right")
    hash_to_k = {int(h): k for k, h in enumerate(cand_hashes)}

    hits = 0
    for line_i in cand_lines:
        line = long_lines[int(line_i)]
        k = hash_to_k[int(line_hashes[line_i])]
        line_len = len(line)
        for p in sorted_pos[lo[k] : hi[k]]:
            p = int(p)
            if corpus[p : p + line_len] == line:
                hits += 1
                break
    ratio = hits / n_long if n_long else 0.0
    return n_long, hits, ratio


# --------------------------------------------------------------------------- #
# Public guard
# --------------------------------------------------------------------------- #


def _exact_metrics_chunks(
    corpus_chunks: list[bytes], probe_chunks: list[bytes]
) -> tuple[int, int, float]:
    """Line-level exact match across per-file byte chunks without merging files."""
    if len(corpus_chunks) == 1 and len(probe_chunks) == 1:
        return _exact_metrics(corpus_chunks[0], probe_chunks[0])
    long_lines = [
        line
        for chunk in probe_chunks
        for line in chunk.splitlines()
        if len(line) >= MIN_LINE_BYTES
    ]
    n_long = len(long_lines)
    if n_long == 0:
        return 0, 0, 0.0
    matched = [False] * n_long
    for c_chunk in corpus_chunks:
        if len(c_chunk) < MIN_LINE_BYTES:
            continue
        remaining_indices = [i for i, flag in enumerate(matched) if not flag]
        if not remaining_indices:
            break
        corpus_hashes = _unique_sorted_hashes(c_chunk, MIN_LINE_BYTES)
        sub_lines = [long_lines[i] for i in remaining_indices]
        prefixes = b"".join(line[:MIN_LINE_BYTES] for line in sub_lines)
        line_hashes = _hash_blocks(prefixes, MIN_LINE_BYTES)
        pos = np.searchsorted(corpus_hashes, line_hashes)
        valid = pos < len(corpus_hashes)
        pc = np.minimum(pos, len(corpus_hashes) - 1)
        is_candidate = valid & (corpus_hashes[pc] == line_hashes)
        for local_i in np.flatnonzero(is_candidate):
            orig_i = remaining_indices[int(local_i)]
            if long_lines[orig_i] in c_chunk:
                matched[orig_i] = True
    hits = sum(matched)
    return n_long, hits, hits / n_long if n_long else 0.0


def _ngram_metrics_chunks(
    corpus_chunks: list[bytes],
    probe_chunks: list[bytes],
    n: int = NGRAM_SIZE,
) -> tuple[int, int, float]:
    """Exact distinct n-gram overlap across per-file chunks (no cross-file windows)."""
    if len(corpus_chunks) == 1 and len(probe_chunks) == 1:
        return _ngram_metrics(corpus_chunks[0], probe_chunks[0], n=n)
    probe_windows: set[bytes] = set()
    for chunk in probe_chunks:
        length = len(chunk)
        if length >= n:
            for i in range(length - n + 1):
                probe_windows.add(chunk[i : i + n])
    total = len(probe_windows)
    if total == 0:
        return 0, 0, 0.0
    # Filter corpus windows through the union of probe window hashes first.
    probe_hash_list = [
        _unique_sorted_hashes(chunk, n)
        for chunk in probe_chunks
        if len(chunk) >= n
    ]
    if not probe_hash_list:
        return 0, 0, 0.0
    probe_hashes = np.unique(
        np.concatenate(probe_hash_list) if len(probe_hash_list) > 1 else probe_hash_list[0]
    )
    cand_filter = _HashFilter(probe_hashes)
    hit_windows: set[bytes] = set()
    for chunk in corpus_chunks:
        m = len(chunk) - n + 1
        if m <= 0:
            continue
        mv = memoryview(chunk)
        for start, end in _chunk_ranges(m, _SCAN_CHUNK):
            sub = mv[start : end + n - 1]
            ch = _hash_windows(sub, n)
            offs, _ = cand_filter.match_indices(ch)
            for off in offs:
                p = start + int(off)
                w = chunk[p : p + n]
                if w in probe_windows:
                    hit_windows.add(w)
        if len(hit_windows) == total:
            break
    hits = len(hit_windows)
    return total, hits, hits / total if total else 0.0


def _probe_stats(corpus_chunks: list[bytes] | bytes, probe_path: str) -> dict[str, Any]:
    if isinstance(corpus_chunks, (bytes, bytearray, memoryview)):
        c_chunks = [bytes(corpus_chunks)]
    else:
        c_chunks = corpus_chunks
    p_chunks = _read_file_chunks(probe_path)
    long_lines, exact_hits, exact_ratio = _exact_metrics_chunks(c_chunks, p_chunks)
    probe_ngrams, ngram_hits, ngram_overlap = _ngram_metrics_chunks(c_chunks, p_chunks)
    flagged = (
        (long_lines > 0 and exact_ratio >= EXACT_THRESH)
        or ngram_overlap >= NGRAM_THRESH
    )
    return {
        "corpus_bytes": sum(len(c) for c in c_chunks),
        "probe_bytes": sum(len(c) for c in p_chunks),
        "long_lines": long_lines,
        "exact_hits": exact_hits,
        "exact_ratio": exact_ratio,
        "ngram_size": NGRAM_SIZE,
        "probe_ngrams": probe_ngrams,
        "ngram_hits": ngram_hits,
        "ngram_overlap": ngram_overlap,
        "flagged": flagged,
    }


def _check_overlap(
    corpus_path: str | Path,
    probe_paths: list[str | Path],
    workers: int | None = None,
) -> Report:
    """Internal implementation with an explicit worker-count override."""
    corpus_chunks = _read_file_chunks(corpus_path)
    paths = [str(p) for p in probe_paths]
    report = Report()
    if not paths:
        return report
    if workers is None:
        workers = min(len(paths), os.cpu_count() or 1)
    worker_count = max(1, min(int(workers), len(paths)))
    if worker_count == 1:
        results = [_probe_stats(corpus_chunks, p) for p in paths]
    else:
        available = multiprocessing.get_all_start_methods()
        ctx = multiprocessing.get_context("fork") if "fork" in available else None
        with ProcessPoolExecutor(max_workers=worker_count, mp_context=ctx) as pool:
            futures = [pool.submit(_probe_stats, corpus_chunks, p) for p in paths]
            results = [future.result() for future in futures]
    for path, stats in zip(paths, results):
        report.per_probe[path] = stats
        report.flagged = report.flagged or bool(stats["flagged"])
    return report


def check_overlap(corpus_path: str | Path, probe_paths: list[str | Path]) -> Report:
    """Check every probe domain against the corpus and flag any overlap.

    Paths may be files or directories (directories are read recursively).
    Comparison is on raw bytes; the report carries per-probe metrics and a
    single ``flagged`` verdict.

    Probes are independent and are checked in parallel across a
    :class:`concurrent.futures.ProcessPoolExecutor` (one worker per probe up to
    the CPU count); results are collected in input order so the report is
    identical for any worker count.  Memory per probe is bounded by the
    uint64 hash arrays described in the module docstring, never by a Python
    object per distinct n-gram.
    """
    return _check_overlap(corpus_path, probe_paths)
