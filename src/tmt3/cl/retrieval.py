"""A4 retrieval context over current + prior task train docs and synth cards.

The retrieval store is non-parametric: a frozen base model sees a bounded
(<= 512-byte) prefix built from the top-3 cosine-similar documents for the
query.  Encoding uses the local locked MiniLM embedder when a snapshot is
available (``--retriever-dir`` or ``$TMT_MINILM_DIR``), otherwise the CPU
``HashingEmbedder`` stand-in (``stand-in:hashing:v1``, plumbing only).

The index is built ONLY from ``T1..T_i`` train documents (current + prior
task train splits) and the ``synth_train`` cards.  Domain eval slices,
``fw_retain_eval``, probes and held-out ``synth_fact_eval`` cards are never
indexed.

Because the MiniLM encoder raises above its locked 128-wordpiece cap, documents
are split into word-aligned chunks and every encode call is guarded by
:func:`encode_safe`, which deterministically shortens the input until it fits
(instead of silently truncating a wordpiece stream or crashing on a long
document).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from tmt3.store.embedding import HashingEmbedder

#: retrieval settings pinned by the Phase 4a design
TOP_K = 3
MAX_PREFIX_BYTES = 512
DEFAULT_CHUNK_CHARS = 384
MAX_QUERY_CHARS = 512

_EMBEDDER_CACHE: dict[tuple[str, str], np.ndarray] = {}


def _embedder_version(embedder) -> str:
    return str(getattr(embedder, "encoder_version_hash", type(embedder).__name__))


def _normalise(vec: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


def truncate_utf8(text: str, max_bytes: int) -> str:
    """Longest prefix of ``text`` whose UTF-8 encoding is <= ``max_bytes``."""
    max_bytes = max(0, int(max_bytes))
    data = text.encode("utf-8")
    if len(data) <= max_bytes:
        return text
    cut = data[:max_bytes]
    # Drop a split trailing UTF-8 sequence.
    while cut and (cut[-1] & 0xC0) == 0x80:
        cut = cut[:-1]
    try:
        return cut.decode("utf-8")
    except UnicodeDecodeError:
        return cut.decode("utf-8", errors="ignore")


def chunk_text(text: str, max_chars: int = DEFAULT_CHUNK_CHARS) -> list[str]:
    """Split text into deterministic word-aligned chunks <= ``max_chars``."""
    max_chars = max(1, int(max_chars))
    words = str(text).split()
    if not words:
        return []
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for word in words:
        extra = len(word) + (1 if current else 0)
        if current and current_len + extra > max_chars:
            chunks.append(" ".join(current))
            current = []
            current_len = 0
        if len(word) > max_chars:
            # A single very long token: hard-split it into bounded pieces.
            for start in range(0, len(word), max_chars):
                piece = word[start : start + max_chars]
                if current:
                    chunks.append(" ".join(current))
                    current = []
                    current_len = 0
                chunks.append(piece)
            continue
        current.append(word)
        current_len += len(word) + (1 if len(current) > 1 else 0)
    if current:
        chunks.append(" ".join(current))
    return chunks


def _is_too_long(exc: BaseException) -> bool:
    name = type(exc).__name__
    message = str(exc).lower()
    return name == "EmbedderInputTooLong" or "wordpieces" in message


def encode_safe(embedder, text: str, *, cache: dict | None = None) -> np.ndarray:
    """Encode ``text`` to an L2-normalised vector, shortening until it fits.

    The MiniLM encoder enforces its locked 128-wordpiece limit by raising;
    this helper deterministically trims the text (word boundary, then binary
    shortening) until the encoder accepts it.  Other errors propagate.
    """
    text = str(text)
    version = _embedder_version(embedder)
    store = _EMBEDDER_CACHE if cache is None else cache
    key = (version, text)
    cached = store.get(key)
    if cached is not None:
        return cached
    candidate = text
    while True:
        try:
            vec = _normalise(embedder.encode(candidate))
            break
        except Exception as exc:  # noqa: BLE001 - only size errors are retried
            if not _is_too_long(exc):
                raise
            if not candidate:
                vec = _normalise(embedder.encode(""))
                break
            # Trim to a strictly shorter word-aligned prefix first.
            words = candidate.split()
            if len(words) > 1:
                candidate = " ".join(words[: max(1, len(words) // 2)])
            else:
                candidate = candidate[: max(0, len(candidate) // 2)]
    store[key] = vec
    return vec


def resolve_embedder(
    retriever_dir: str | None = None,
    *,
    force_hashing: bool = False,
    hashing_dim: int = 384,
):
    """Return ``(embedder, kind, note)`` using MiniLM when available else hashing.

    An explicit ``--retriever-dir`` must be a valid MiniLM snapshot (an
    explicit path that does not work is an error, not a silent downgrade).
    Without it, discovery is attempted; failure falls back to the CPU hashing
    stand-in and records the reason.
    """
    if force_hashing:
        return HashingEmbedder(dim=hashing_dim), "hashing", "forced hashing fallback"
    from tmt3.store.minilm import MinilmEmbedder

    if retriever_dir is not None:
        embedder = MinilmEmbedder(retriever_dir)
        return embedder, "minilm", f"explicit retriever dir {retriever_dir}"
    try:
        embedder = MinilmEmbedder()
    except Exception as exc:  # noqa: BLE001 - discovery failure falls back
        return (
            HashingEmbedder(dim=hashing_dim),
            "hashing",
            f"MiniLM snapshot unavailable ({type(exc).__name__}: {exc}); "
            "using CPU hashing stand-in (plumbing only)",
        )
    return embedder, "minilm", "discovered local MiniLM snapshot"


@dataclass
class RetrievalHit:
    """One retrieval call: prefix bytes plus provenance and scores."""

    query_sha256: str
    prefix_bytes: bytes
    doc_ids: list[str]
    scores: list[float]
    chunk_indices: list[int]
    sources: list[str]
    candidate_prefix_bytes: int = 0

    @property
    def prefix_bytes_len(self) -> int:
        return len(self.prefix_bytes)

    def summary(self) -> dict[str, Any]:
        return {
            "query_sha256": self.query_sha256,
            "prefix_bytes": len(self.prefix_bytes),
            "candidate_prefix_bytes": self.candidate_prefix_bytes,
            "hit_doc_ids": list(self.doc_ids),
            "hit_scores": [float(s) for s in self.scores],
            "hit_chunk_indices": list(self.chunk_indices),
            "hit_sources": list(self.sources),
        }


@dataclass
class RetrievalIndex:
    """Dense top-k document index with a bounded prefix builder."""

    embedder: Any
    embedder_kind: str
    embedder_version: str
    stage_index: int
    entries: list[dict[str, Any]]
    vectors: np.ndarray
    doc_ids: list[str]
    doc_starts: np.ndarray
    doc_lengths: np.ndarray
    doc_sources: list[str]
    doc_texts: list[str]
    top_k: int = TOP_K
    max_prefix_bytes: int = MAX_PREFIX_BYTES
    embed_cache: dict | None = None
    calls: int = 0
    total_prefix_bytes: int = 0
    max_observed_prefix_bytes: int = 0
    recent_hits: list[dict[str, Any]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.doc_ids)

    @property
    def n_chunks(self) -> int:
        return len(self.entries)

    def doc_index(self) -> dict[str, Any]:
        return {
            "stage_index": int(self.stage_index),
            "embedder_kind": self.embedder_kind,
            "embedder_version": self.embedder_version,
            "documents": len(self.doc_ids),
            "chunks": len(self.entries),
            "dim": int(self.vectors.shape[1]) if self.vectors.ndim == 2 else 0,
            "top_k": int(self.top_k),
            "max_prefix_bytes": int(self.max_prefix_bytes),
            "sources": sorted(set(self.doc_sources)),
        }

    def stats(self) -> dict[str, Any]:
        return {
            "calls": int(self.calls),
            "total_prefix_bytes": int(self.total_prefix_bytes),
            "max_prefix_bytes": int(self.max_observed_prefix_bytes),
            "mean_prefix_bytes": (
                float(self.total_prefix_bytes) / self.calls if self.calls else 0.0
            ),
            "recent_hits": list(self.recent_hits[-16:]),
            "index": self.doc_index(),
        }

    # -- retrieval --------------------------------------------------------
    def prefix_for(
        self,
        query: str | bytes,
        *,
        k: int | None = None,
        max_bytes: int | None = None,
        record: bool = True,
    ) -> RetrievalHit:
        if isinstance(query, (bytes, bytearray, memoryview)):
            query_text = bytes(query).decode("utf-8", errors="replace")
        else:
            query_text = str(query)
        query_text = truncate_utf8(query_text, MAX_QUERY_CHARS)
        query_sha = hashlib.sha256(query_text.encode("utf-8")).hexdigest()
        k = int(self.top_k if k is None else k)
        max_bytes = int(self.max_prefix_bytes if max_bytes is None else max_bytes)
        if max_bytes < 0:
            raise ValueError("max_bytes must be non-negative")
        if k < 0:
            raise ValueError("k must be non-negative")
        if not self.doc_ids or k == 0 or max_bytes == 0:
            hit = RetrievalHit(
                query_sha256=query_sha,
                prefix_bytes=b"",
                doc_ids=[],
                scores=[],
                chunk_indices=[],
                sources=[],
            )
            if record:
                self._record(hit)
            return hit

        q = encode_safe(self.embedder, query_text, cache=self.embed_cache)
        if q.shape[0] != self.vectors.shape[1]:
            raise ValueError(
                f"query dim {q.shape[0]} != index dim {self.vectors.shape[1]}"
            )
        chunk_scores = self.vectors @ q
        doc_scores = np.maximum.reduceat(chunk_scores, self.doc_starts)
        order = np.argsort(-doc_scores, kind="stable")[: min(k, len(self.doc_ids))]

        chosen_docs: list[int] = []
        chosen_chunks: list[int] = []
        chosen_scores: list[float] = []
        for doc_pos in order:
            doc_pos = int(doc_pos)
            start = int(self.doc_starts[doc_pos])
            length = int(self.doc_lengths[doc_pos])
            local = chunk_scores[start : start + length]
            best = int(np.argmax(local)) if length else 0
            chosen_docs.append(doc_pos)
            chosen_chunks.append(int(self.entries[start + best]["chunk_index"]))
            chosen_scores.append(float(doc_scores[doc_pos]))

        # Build the bounded prefix from the best-matching chunk of each doc.
        pieces: list[bytes] = []
        remaining = max_bytes
        for pos, chunk_idx in zip(chosen_docs, chosen_chunks):
            start = int(self.doc_starts[pos])
            length = int(self.doc_lengths[pos])
            local = chunk_scores[start : start + length]
            best_local = int(np.argmax(local)) if length else 0
            text = self.entries[start + best_local]["text"]
            text = truncate_utf8(text, max(0, remaining))
            data = text.encode("utf-8")
            if not data:
                continue
            if pieces:
                if remaining <= 1:
                    break
                pieces.append(b"\n")
                remaining -= 1
            take = data[:remaining]
            # Keep UTF-8 valid when trimming to the remaining budget.
            try:
                take.decode("utf-8")
            except UnicodeDecodeError:
                take = truncate_utf8(take.decode("utf-8", errors="ignore"), len(take)).encode("utf-8")
            if not take:
                if pieces and pieces[-1] == b"\n":
                    pieces.pop()
                break
            pieces.append(take)
            remaining -= len(take)
            if remaining <= 0:
                break
        prefix = b"".join(pieces)
        if len(prefix) > max_bytes:  # defensive; construction is bounded
            prefix = prefix[:max_bytes]
        doc_ids = [self.doc_ids[p] for p in chosen_docs]
        sources = [self.doc_sources[p] for p in chosen_docs]
        hit = RetrievalHit(
            query_sha256=query_sha,
            prefix_bytes=prefix,
            doc_ids=doc_ids,
            scores=chosen_scores,
            chunk_indices=chosen_chunks,
            sources=sources,
        )
        if record:
            self._record(hit)
        return hit

    def _record(self, hit: RetrievalHit) -> None:
        self.calls += 1
        size = len(hit.prefix_bytes)
        self.total_prefix_bytes += size
        self.max_observed_prefix_bytes = max(self.max_observed_prefix_bytes, size)
        self.recent_hits.append(hit.summary())
        if len(self.recent_hits) > 64:
            del self.recent_hits[:-64]


def build_retrieval_index(
    corpus,
    *,
    stage_index: int,
    task_order=None,
    embedder: Any | None = None,
    retriever_dir: str | None = None,
    force_hashing: bool = False,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    top_k: int = TOP_K,
    max_prefix_bytes: int = MAX_PREFIX_BYTES,
    embed_cache: dict | None = None,
) -> RetrievalIndex:
    """Index ``T1..T_stage`` train docs + synth_train cards (never eval bytes).

    ``stage_index`` is zero-based in the requested order; ``-1`` indexes only the
    synthetic fact cards (the pre-task T0 store).  Higher values include all
    prior task train splits (cumulative store) but never a held-out slice.
    """
    if embedder is None:
        embedder, kind, _note = resolve_embedder(
            retriever_dir, force_hashing=force_hashing
        )
    else:
        kind = "minilm" if type(embedder).__name__ == "MinilmEmbedder" else "hashing"
    order = tuple(corpus.tasks if task_order is None else task_order)
    if len(order) != len(corpus.tasks) or set(order) != set(corpus.tasks):
        raise ValueError("task_order must be a permutation of corpus tasks")
    if stage_index < -1 or stage_index >= len(order):
        raise ValueError(f"stage_index must be -1..{len(order)-1}, got {stage_index!r}")
    cache = {} if embed_cache is None else embed_cache
    docs: list[tuple[str, str, str]] = []  # (doc_id, source, text)
    for task_pos in range(stage_index + 1):
        task_name = order[task_pos]
        split = corpus.tasks[task_name]
        for doc_index, raw in enumerate(split.train_docs):
            docs.append(
                (
                    f"{task_name}:{doc_index:06d}",
                    f"{task_name}_train",
                    raw.decode("utf-8", errors="replace"),
                )
            )
    for card_index, card in enumerate(corpus.synth_train_cards):
        docs.append(
            (
                f"synth:{card_index:06d}",
                "synth_train",
                card.text,
            )
        )

    entries: list[dict[str, Any]] = []
    vectors_list: list[np.ndarray] = []
    doc_ids: list[str] = []
    doc_sources: list[str] = []
    doc_texts: list[str] = []
    doc_starts: list[int] = []
    doc_lengths: list[int] = []
    for doc_id, source, text in docs:
        chunks = chunk_text(text, chunk_chars)
        if not chunks:
            chunks = [""]
        start = len(entries)
        for chunk_index, chunk in enumerate(chunks):
            vec = encode_safe(embedder, chunk, cache=cache)
            entries.append(
                {
                    "doc_id": doc_id,
                    "source": source,
                    "chunk_index": chunk_index,
                    "text": chunk,
                }
            )
            vectors_list.append(vec)
        doc_ids.append(doc_id)
        doc_sources.append(source)
        doc_texts.append(text)
        doc_starts.append(start)
        doc_lengths.append(len(chunks))

    if vectors_list:
        vectors = np.stack(vectors_list, axis=0).astype(np.float32, copy=False)
    else:
        dim = int(getattr(embedder, "dim", getattr(embedder, "dim", 384)))
        vectors = np.zeros((0, dim), dtype=np.float32)
    return RetrievalIndex(
        embedder=embedder,
        embedder_kind=kind,
        embedder_version=_embedder_version(embedder),
        stage_index=int(stage_index),
        entries=entries,
        vectors=vectors,
        doc_ids=doc_ids,
        doc_starts=np.asarray(doc_starts, dtype=np.int64),
        doc_lengths=np.asarray(doc_lengths, dtype=np.int64),
        doc_sources=doc_sources,
        doc_texts=doc_texts,
        top_k=int(top_k),
        max_prefix_bytes=int(max_prefix_bytes),
        embed_cache=cache,
    )


__all__ = [
    "DEFAULT_CHUNK_CHARS",
    "MAX_PREFIX_BYTES",
    "TOP_K",
    "RetrievalHit",
    "RetrievalIndex",
    "build_retrieval_index",
    "chunk_text",
    "encode_safe",
    "resolve_embedder",
    "truncate_utf8",
]
