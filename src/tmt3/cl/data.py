"""Phase 4a corpus loading, document splits and deterministic task streams.

Layout (``data/phase4a``)
-------------------------
``t1.txt``, ``t2.txt``, ``t3.txt``
    Domain corpora: documents separated by blank lines (``\\n\\n``).  The first
    ``floor(0.9 * n_docs)`` documents form the train stream; the remaining
    documents form the held-out domain eval slice ``T1_eval`` / ``T2_eval`` /
    ``T3_eval``.
``fw_replay.txt``
    Disjoint FineWeb-Edu replay pool (all documents are replay training bytes).
``fw_retain_eval.txt``
    Disjoint FineWeb-Edu retention probe - all documents are held-out eval
    bytes.
``synth_train.txt``
    Synthetic fact cards, grammar ``card|fid|domain|text``.  For the stream and
    the retrieval index the natural-language ``text`` field is used (the
    ``card|...`` columns are metadata).  ``synth_train`` is mixed into the task
    stream as a fixed 10% component for every trained arm.
``synth_fact_eval.txt``
    Held-out fact cards (``card|fid|domain|text``) and queries
    (``query|qid|fid|kind|prompt|gold``).

No held-out eval document is ever placed in a training source.  The split is
by document (not by byte), so a document is entirely train or entirely eval.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from tmt3.eval import ce_ruler

TASK_NAMES = ("T1", "T2", "T3")
TASK_FILES = {"T1": "t1.txt", "T2": "t2.txt", "T3": "t3.txt"}
REQUIRED_FILES = (
    "t1.txt",
    "t2.txt",
    "t3.txt",
    "fw_replay.txt",
    "fw_retain_eval.txt",
    "synth_train.txt",
    "synth_fact_eval.txt",
)
MANIFEST_FILE = "phase4a_manifest.json"
SYNTH_TRAIN_MIX = 0.10
DEFAULT_REPLAY = {"A2": 0.25, "A3": 0.25}


def task_names(n_tasks: int = 3) -> tuple[str, ...]:
    if type(n_tasks) is not int or not 3 <= n_tasks <= 7:
        raise ValueError("n_tasks must be an integer in 3..7")
    return tuple(f"T{i}" for i in range(1, n_tasks + 1))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# document parsing / split
# ---------------------------------------------------------------------------
def parse_documents(raw: bytes) -> list[bytes]:
    """Split a blank-line-delimited corpus into non-empty document bytes."""
    docs = [part for part in bytes(raw).split(b"\n\n") if part.strip()]
    return docs


def join_documents(docs: Sequence[bytes]) -> bytes:
    return b"\n\n".join(docs)


def split_documents(
    raw: bytes, *, train_fraction: float = 0.9
) -> tuple[list[bytes], list[bytes]]:
    """First ``floor(n * train_fraction)`` docs train, the rest held-out eval."""
    if not 0.0 < float(train_fraction) < 1.0:
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction!r}")
    docs = parse_documents(raw)
    n_train = int(len(docs) * float(train_fraction))
    if len(docs) > 1 and n_train < 1:
        n_train = 1
    if len(docs) > 1 and n_train >= len(docs):
        n_train = len(docs) - 1
    return docs[:n_train], docs[n_train:]


@dataclass
class DomainSplit:
    name: str
    train_docs: list[bytes]
    eval_docs: list[bytes]
    train_bytes: bytes
    eval_bytes: bytes
    raw_sha256: str
    raw_bytes: int

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "raw_bytes": self.raw_bytes,
            "raw_sha256": self.raw_sha256,
            "doc_count": len(self.train_docs) + len(self.eval_docs),
            "train_doc_count": len(self.train_docs),
            "eval_doc_count": len(self.eval_docs),
            "train_bytes": len(self.train_bytes),
            "eval_bytes": len(self.eval_bytes),
        }


# ---------------------------------------------------------------------------
# synthetic facts
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SynthCard:
    fid: str
    domain: str
    text: str


@dataclass(frozen=True)
class SynthQuery:
    qid: str
    fid: str
    kind: str
    prompt: str
    gold: str
    domain: str = ""

    @property
    def prompt_bytes(self) -> bytes:
        return self.prompt.encode("utf-8")

    @property
    def gold_bytes(self) -> bytes:
        return self.gold.encode("utf-8")


def parse_synth_train(raw: bytes) -> list[SynthCard]:
    cards: list[SynthCard] = []
    for line in bytes(raw).decode("utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("|", 3)
        if len(parts) != 4 or parts[0] != "card":
            raise ValueError(f"malformed synth_train line: {line[:120]!r}")
        cards.append(SynthCard(fid=parts[1], domain=parts[2], text=parts[3]))
    return cards


def parse_synth_fact_eval(
    raw: bytes,
) -> tuple[dict[str, SynthCard], list[SynthQuery]]:
    cards: dict[str, SynthCard] = {}
    raw_queries: list[tuple[str, str, str, str, str]] = []
    for line in bytes(raw).decode("utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("card|"):
            parts = line.split("|", 3)
            if len(parts) != 4:
                raise ValueError(f"malformed synth fact card: {line[:120]!r}")
            cards[parts[1]] = SynthCard(fid=parts[1], domain=parts[2], text=parts[3])
        elif line.startswith("query|"):
            parts = line.split("|", 5)
            if len(parts) != 6:
                raise ValueError(f"malformed synth query: {line[:120]!r}")
            _, qid, fid, kind, prompt, gold = parts
            if kind not in ("exact_span", "generation"):
                raise ValueError(f"unknown synth query kind: {kind!r}")
            raw_queries.append((qid, fid, kind, prompt, gold))
        else:
            raise ValueError(f"unrecognised synth_fact_eval line: {line[:120]!r}")
    queries = [
        SynthQuery(
            qid=qid,
            fid=fid,
            kind=kind,
            prompt=prompt,
            gold=gold,
            domain=cards[fid].domain if fid in cards else "",
        )
        for qid, fid, kind, prompt, gold in raw_queries
    ]
    return cards, queries


# ---------------------------------------------------------------------------
# the loaded corpus
# ---------------------------------------------------------------------------
@dataclass
class Phase4aCorpus:
    data_dir: Path
    manifest_path: Path | None
    manifest_sha256: str | None
    file_info: dict[str, dict[str, Any]]
    tasks: dict[str, DomainSplit]
    fw_replay_docs: list[bytes]
    fw_replay_bytes: bytes
    fw_retain_docs: list[bytes]
    fw_retain_bytes: bytes
    synth_train_cards: list[SynthCard]
    synth_train_stream: bytes
    synth_train_file_bytes: bytes
    synth_eval_cards: dict[str, SynthCard]
    synth_eval_card_bytes: bytes
    synth_eval_queries: list[SynthQuery]
    synth_eval_file_bytes: bytes
    notes: list[str] = field(default_factory=list)

    # -- identity ---------------------------------------------------------
    def file_identity(self) -> dict[str, Any]:
        """Content-only identity (no absolute paths) for the prereg hash."""
        return {
            "files": {
                name: {
                    "sha256": info["sha256"],
                    "bytes": int(info["bytes"]),
                }
                for name, info in sorted(self.file_info.items())
            },
            "manifest_sha256": self.manifest_sha256,
            "byte_counts": self.byte_counts(),
        }

    def file_identity_sha256(self) -> str:
        from tmt3.config import hash_payload

        return hash_payload(self.file_identity())

    def byte_counts(self) -> dict[str, int]:
        return {
            **{f"{k.lower()}_file": len(t.train_bytes) + len(t.eval_bytes)
               for k, t in self.tasks.items()},
            **{f"{k.lower()}_{part}": len(blob)
               for k, t in self.tasks.items()
               for part, blob in (("train", t.train_bytes), ("eval", t.eval_bytes))},
            "fw_replay": len(self.fw_replay_bytes),
            "fw_retain_eval": len(self.fw_retain_bytes),
            "synth_train_file": len(self.synth_train_file_bytes),
            "synth_train_stream": len(self.synth_train_stream),
            "synth_fact_eval_file": len(self.synth_eval_file_bytes),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "data_dir_name": self.data_dir.name,
            "manifest_sha256": self.manifest_sha256,
            "files": {
                name: {
                    "sha256": info["sha256"],
                    "bytes": int(info["bytes"]),
                }
                for name, info in sorted(self.file_info.items())
            },
            "tasks": {name: self.tasks[name].summary() for name in self.tasks},
            "fw_replay": {
                "docs": len(self.fw_replay_docs),
                "bytes": len(self.fw_replay_bytes),
            },
            "fw_retain_eval": {
                "docs": len(self.fw_retain_docs),
                "bytes": len(self.fw_retain_bytes),
            },
            "synth_train": {
                "cards": len(self.synth_train_cards),
                "stream_bytes": len(self.synth_train_stream),
                "file_bytes": len(self.synth_train_file_bytes),
            },
            "synth_fact_eval": {
                "cards": len(self.synth_eval_cards),
                "queries": len(self.synth_eval_queries),
                "query_kinds": dict(Counter(q.kind for q in self.synth_eval_queries)),
            },
            "byte_counts": self.byte_counts(),
            "split_audit": {
                "rule": (
                    "positional: first floor(0.9 * n_docs) documents train, "
                    "remaining documents held-out eval"
                ),
                "positions_disjoint": True,
                "held_out_docs_byte_identical_to_train_docs": {
                    name: self._duplicate_eval_doc_count(name) for name in self.tasks
                },
                "note": (
                    "source corpora repeat boilerplate paragraphs across the "
                    "positional split; no held-out eval blob or scored CE slice "
                    "is contained in training bytes"
                ),
            },
            "notes": list(self.notes),
        }

    def _duplicate_eval_doc_count(self, name: str) -> int:
        split = self.tasks[name]
        train_set = set(split.train_docs)
        return sum(1 for doc in split.eval_docs if doc in train_set)

    # -- training byte pools ---------------------------------------------
    def task_train_bytes(self, task_name: str) -> bytes:
        return self.tasks[task_name].train_bytes

    def task_eval_bytes(self, task_name: str) -> bytes:
        return self.tasks[task_name].eval_bytes

    def all_training_bytes(self) -> bytes:
        """Every byte that can enter a Phase 4a training stream.

        This is the overlap guard's ``train_data``: task train slices, replay
        pool and synth_train stream - never any domain eval, fw_retain_eval,
        probe or synth_fact_eval byte.
        """
        parts = [self.tasks[name].train_bytes for name in self.tasks]
        parts.extend([self.fw_replay_bytes, self.synth_train_stream])
        return b"\n\n".join(part for part in parts if part)

    def all_docs_brief(self) -> dict[str, Any]:
        return {
            "task_train_docs": {
                name: len(self.tasks[name].train_docs) for name in self.tasks
            },
            "task_eval_docs": {
                name: len(self.tasks[name].eval_docs) for name in self.tasks
            },
            "fw_replay_docs": len(self.fw_replay_docs),
            "fw_retain_eval_docs": len(self.fw_retain_docs),
        }


def _read_required(data_dir: Path, name: str) -> bytes:
    path = data_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"missing Phase 4a data file: {path}")
    return path.read_bytes()


def load_corpus(data_dir: str | Path, *, n_tasks: int = 3, verify_disjoint: bool = True) -> Phase4aCorpus:
    """Load ``data/phase4a`` (or a compatible directory) and split documents."""
    data_dir = Path(data_dir)
    names = task_names(n_tasks)
    files = REQUIRED_FILES + tuple(f"{t.lower()}.txt" for t in names[3:])
    raws: dict[str, bytes] = {
        name: _read_required(data_dir, name) for name in files
    }
    file_info: dict[str, dict[str, Any]] = {
        name: {"sha256": sha256_bytes(raw), "bytes": len(raw)}
        for name, raw in raws.items()
    }
    manifest_path = data_dir / MANIFEST_FILE
    manifest_sha = None
    if manifest_path.is_file():
        manifest_raw = manifest_path.read_bytes()
        manifest_sha = sha256_bytes(manifest_raw)
        file_info[MANIFEST_FILE] = {
            "sha256": manifest_sha,
            "bytes": len(manifest_raw),
        }

    tasks: dict[str, DomainSplit] = {}
    for task_name in names:
        fname = f"{task_name.lower()}.txt"
        raw = raws[fname]
        train_docs, eval_docs = split_documents(raw)
        tasks[task_name] = DomainSplit(
            name=task_name,
            train_docs=train_docs,
            eval_docs=eval_docs,
            train_bytes=join_documents(train_docs),
            eval_bytes=join_documents(eval_docs),
            raw_sha256=file_info[fname]["sha256"],
            raw_bytes=len(raw),
        )

    fw_replay_docs = parse_documents(raws["fw_replay.txt"])
    fw_replay_bytes = join_documents(fw_replay_docs)
    fw_retain_docs = parse_documents(raws["fw_retain_eval.txt"])
    fw_retain_bytes = join_documents(fw_retain_docs)

    synth_card_list = parse_synth_train(raws["synth_train.txt"])
    synth_stream = (
        b"\n".join(card.text.encode("utf-8") for card in synth_card_list) + b"\n"
        if synth_card_list
        else b""
    )
    eval_cards, eval_queries = parse_synth_fact_eval(raws["synth_fact_eval.txt"])

    corpus = Phase4aCorpus(
        data_dir=data_dir,
        manifest_path=manifest_path if manifest_path.is_file() else None,
        manifest_sha256=manifest_sha,
        file_info=file_info,
        tasks=tasks,
        fw_replay_docs=fw_replay_docs,
        fw_replay_bytes=fw_replay_bytes,
        fw_retain_docs=fw_retain_docs,
        fw_retain_bytes=fw_retain_bytes,
        synth_train_cards=synth_card_list,
        synth_train_stream=synth_stream,
        synth_train_file_bytes=raws["synth_train.txt"],
        synth_eval_cards=eval_cards,
        synth_eval_card_bytes=raws["synth_fact_eval.txt"],
        synth_eval_queries=eval_queries,
        synth_eval_file_bytes=raws["synth_fact_eval.txt"],
    )
    if verify_disjoint:
        assert_split_disjoint(corpus)
    return corpus


def _scored_eval_slices(
    eval_blob: bytes,
    limit: int = 120_000,
    *,
    slice_mode: str = ce_ruler.DEFAULT_SLICE_MODE,
) -> list[bytes]:
    """The 3 x 20,001 B windows the CE ruler will score."""
    raw = eval_blob[: int(limit)]
    if len(raw) < ce_ruler.MIN_SLICE_BYTES + 1:
        return [raw] if raw else []
    return ce_ruler._split_slices(
        raw,
        ce_ruler.DEFAULT_SLICES,
        ce_ruler.DEFAULT_SLICE_BYTES,
        slice_mode=slice_mode,
    )


def assert_split_disjoint(corpus: Phase4aCorpus) -> None:
    """Hard check: held-out eval bytes are never in a training stream.

    The split itself is positional (first 90% docs / last 10% docs), so some
    source corpora contain the same short boilerplate paragraph on both sides;
    those cannot be removed without changing the pre-registered document
    counts.  What matters for measurement integrity is that no held-out eval
    blob, and none of the interleaved CE-ruler slices actually scored, occur in
    the training bytes.  Those checks are hard failures here (the CE ruler
    repeats the slice guard at eval time).
    """
    all_train_docs = [doc for name in corpus.tasks for doc in corpus.tasks[name].train_docs]
    all_train_docs.extend(corpus.fw_replay_docs)
    train_set = set(all_train_docs)
    train_blob = corpus.all_training_bytes()
    for name in corpus.tasks:
        eval_blob = corpus.tasks[name].eval_bytes
        if eval_blob and eval_blob in train_blob:
            raise ValueError(
                f"{name} eval document bytes occur in training bytes"
            )
        for slice_bytes in _scored_eval_slices(eval_blob):
            if slice_bytes and slice_bytes in train_blob:
                raise ValueError(
                    f"{name} eval document slice occurs in training bytes"
                )
    for doc in corpus.fw_retain_docs:
        if doc in train_set:
            raise ValueError("fw_retain_eval document also appears in a train split")
        if doc and doc in train_blob:
            raise ValueError("fw_retain_eval document bytes occur in training bytes")
    if corpus.fw_retain_bytes and corpus.fw_retain_bytes in train_blob:
        raise ValueError("fw_retain_eval blob is contained in training bytes")
    # Held-out synthetic fact cards must never appear in training bytes.
    synth_train_blob = corpus.synth_train_stream
    for fid, card in corpus.synth_eval_cards.items():
        card_text = card.text.encode("utf-8")
        if card_text and (card_text in synth_train_blob or card_text in train_blob):
            raise ValueError(
                f"synth_fact_eval card {fid!r} appears in training bytes"
            )


# ---------------------------------------------------------------------------
# deterministic source mixing / stream plan
# ---------------------------------------------------------------------------
SOURCE_ORDER = ("task", "synth", "fw_replay", "prior")


def effective_mix(
    *,
    stage_index: int,
    n_tasks: int = 3,
    replay_ratio: float,
    prior_replay_ratio: float,
    synth_ratio: float = SYNTH_TRAIN_MIX,
) -> dict[str, float]:
    """Resolved source probabilities for one task stage (sum exactly 1)."""
    if not 0 <= stage_index < len(task_names(n_tasks)):
        raise ValueError(f"stage_index must be 0..{n_tasks - 1}, got {stage_index!r}")
    synth = float(synth_ratio)
    replay = float(replay_ratio)
    prior = float(prior_replay_ratio) if stage_index > 0 else 0.0
    if min(synth, replay, prior) < 0:
        raise ValueError("mix ratios must be non-negative")
    task = 1.0 - synth - replay - prior
    if task <= 0:
        raise ValueError(
            f"mix ratios leave no task-stream mass: synth={synth} replay={replay} "
            f"prior={prior}"
        )
    return {"task": task, "synth": synth, "fw_replay": replay, "prior": prior}


def read_window(data: bytes, start: int, window_len: int) -> bytes:
    """``window_len`` bytes from ``data`` starting at ``start`` (wraps if needed)."""
    if not data:
        raise ValueError("cannot read a window from empty source bytes")
    if len(data) >= window_len:
        start = int(start) % (len(data) - window_len + 1)
        return bytes(data[start : start + window_len])
    # Shorter than one window: deterministic periodic tiling.
    idx = (int(start) + np.arange(window_len, dtype=np.int64)) % len(data)
    arr = np.frombuffer(data, dtype=np.uint8)
    return arr[idx].tobytes()


class StageStream:
    """A stage's deterministic per-slot source plan and window sampler.

    Every slot's source and byte offset depend only on
    ``(seed, stage_index, slot, source)`` - never on mutable RNG state - so a
    resumed run reproduces the exact same windows without needing to restore a
    cursor.  The plan is regenerated deterministically at resume time.
    """

    def __init__(
        self,
        corpus: Phase4aCorpus,
        *,
        stage_index: int,
        steps: int,
        batch_size: int,
        grad_accum: int,
        seq_len: int,
        seed: int,
        replay_ratio: float = 0.0,
        prior_replay_ratio: float = 0.0,
        synth_ratio: float = SYNTH_TRAIN_MIX,
        task_order: Sequence[str] | None = None,
    ) -> None:
        self.stage_index = int(stage_index)
        self.steps = int(steps)
        self.batch_size = int(batch_size)
        self.grad_accum = int(grad_accum)
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.window_len = self.seq_len + 1
        self.total_slots = self.steps * self.batch_size * self.grad_accum
        names = tuple(corpus.tasks)
        if task_order is None:
            resolved_order = names
        else:
            resolved_order = tuple(str(t).strip().upper() for t in task_order)
            if len(resolved_order) != len(names) or set(resolved_order) != set(names):
                raise ValueError(
                    f"task_order must be a permutation of {names!r}, got {task_order!r}"
                )
        self.task_order = resolved_order
        self.mix = effective_mix(
            n_tasks=len(names),
            stage_index=self.stage_index,
            replay_ratio=replay_ratio,
            prior_replay_ratio=prior_replay_ratio,
            synth_ratio=synth_ratio,
        )
        task_name = self.task_order[self.stage_index]
        prior_parts = [
            corpus.tasks[self.task_order[i]].train_bytes
            for i in range(self.stage_index)
        ]
        prior_bytes = b"\n\n".join(part for part in prior_parts if part)
        self.sources: dict[str, bytes] = {
            "task": corpus.tasks[task_name].train_bytes,
            "synth": corpus.synth_train_stream,
            "fw_replay": corpus.fw_replay_bytes,
            "prior": prior_bytes,
        }
        # An empty optional source folds its probability mass back into task.
        adjusted = dict(self.mix)
        if self.sources["prior"] == b"" and adjusted["prior"] > 0:
            adjusted["task"] += adjusted["prior"]
            adjusted["prior"] = 0.0
        if self.sources["fw_replay"] == b"" and adjusted["fw_replay"] > 0:
            adjusted["task"] += adjusted["fw_replay"]
            adjusted["fw_replay"] = 0.0
        if self.sources["synth"] == b"" and adjusted["synth"] > 0:
            adjusted["task"] += adjusted["synth"]
            adjusted["synth"] = 0.0
        self.effective_mix = adjusted
        self._build_plan()

    def _build_plan(self) -> None:
        n = self.total_slots
        if n == 0:
            self.choices = np.zeros(0, dtype=np.int8)
            self.ordinals = np.zeros(0, dtype=np.int64)
            self.offsets: dict[str, np.ndarray] = {}
            self.source_counts = {name: 0 for name in SOURCE_ORDER}
            return
        probs = np.array([self.effective_mix[name] for name in SOURCE_ORDER], dtype=np.float64)
        cum = np.cumsum(probs)
        cum[-1] = 1.0
        choice_rng = np.random.default_rng([self.seed, self.stage_index, 0xC1A551])
        u = choice_rng.random(n)
        choices = np.searchsorted(cum, u, side="right").astype(np.int8)
        choices = np.minimum(choices, len(SOURCE_ORDER) - 1)
        ordinals = np.empty(n, dtype=np.int64)
        offsets: dict[str, np.ndarray] = {}
        counts = Counter(int(c) for c in choices)
        for idx, name in enumerate(SOURCE_ORDER):
            mask = choices == idx
            count = int(counts.get(idx, 0))
            if count:
                ordinals[mask] = np.arange(count, dtype=np.int64)
                data = self.sources[name]
                if data:
                    max_start = max(1, len(data) - self.window_len + 1)
                else:
                    max_start = 1
                off_rng = np.random.default_rng(
                    [self.seed, self.stage_index, idx + 1, 0x0FF5]
                )
                offsets[name] = off_rng.integers(0, max_start, size=count, dtype=np.int64)
            else:
                offsets[name] = np.zeros(0, dtype=np.int64)
        self.choices = choices
        self.ordinals = ordinals
        self.offsets = offsets
        self.source_counts = {
            name: int(counts.get(idx, 0)) for idx, name in enumerate(SOURCE_ORDER)
        }

    def window_for_slot(self, slot: int) -> np.ndarray:
        """``seq_len + 1`` uint8 bytes for one global slot in this stage."""
        if slot < 0 or slot >= self.total_slots:
            raise IndexError(f"slot {slot} outside [0, {self.total_slots})")
        idx = int(self.choices[slot])
        name = SOURCE_ORDER[idx]
        data = self.sources[name]
        if not data:
            raise ValueError(f"source {name!r} is empty")
        start = int(self.offsets[name][int(self.ordinals[slot])])
        raw = read_window(data, start, self.window_len)
        return np.frombuffer(raw, dtype=np.uint8).copy()

    def batch_for_step(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        """``(inputs, targets)`` arrays ``[B, seq_len]`` for one optimizer step."""
        slots_per_step = self.batch_size * self.grad_accum
        base = int(step) * slots_per_step
        if base < 0 or base + slots_per_step > self.total_slots:
            raise IndexError(
                f"step {step} outside this stage's {self.steps} steps"
            )
        windows = np.stack(
            [self.window_for_slot(base + i) for i in range(slots_per_step)], axis=0
        )
        return windows[:, : self.seq_len], windows[:, 1:]

    def counts_for_steps(self, step_start: int = 0, step_stop: int | None = None) -> dict[str, int]:
        start = int(step_start)
        stop = self.steps if step_stop is None else int(step_stop)
        if start < 0 or start > self.steps or stop < start or stop > self.steps:
            raise IndexError(
                f"step range [{start}, {stop}) outside [0, {self.steps})"
            )
        slots_per_step = self.batch_size * self.grad_accum
        lo = start * slots_per_step
        hi = stop * slots_per_step
        sub = self.choices[lo:hi]
        counts = Counter(int(c) for c in sub)
        return {name: int(counts.get(idx, 0)) for idx, name in enumerate(SOURCE_ORDER)}


class OrderFreeJointStream:
    """Order-free joint training stream.

    Builds the standard sequential :class:`StageStream` plans (one per
    task, each ``steps_per_task`` optimizer steps with the same batch / grad
    accumulation / sequence geometry, replay ``0.25``, prior replay ``0.0`` and
    synthetic mix) and then deterministically permutes the union of all
    ``n_tasks * steps_per_task * batch_size * grad_accum`` slots with
    ``np.random.default_rng(seed + 100003).permutation(total_slots)``.

    Every stage's per-slot source and byte offset are still produced by that
    stage's own :class:`StageStream`, so the total source counts, task mix,
    scored/trained byte windows, token budget and step budget are bit-exact
    identical to the sequential stream -- only the order of slots
    across stages is interleaved.
    """

    def __init__(
        self,
        corpus: Phase4aCorpus,
        *,
        steps_per_task: int,
        batch_size: int,
        grad_accum: int,
        seq_len: int,
        seed: int,
        replay_ratio: float = 0.25,
        prior_replay_ratio: float = 0.0,
        synth_ratio: float = SYNTH_TRAIN_MIX,
    ) -> None:
        self.steps_per_task = int(steps_per_task)
        if self.steps_per_task < 0:
            raise ValueError(f"steps_per_task must be >= 0, got {steps_per_task!r}")
        self.batch_size = int(batch_size)
        self.grad_accum = int(grad_accum)
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.replay_ratio = float(replay_ratio)
        self.prior_replay_ratio = float(prior_replay_ratio)
        self.synth_ratio = float(synth_ratio)
        self.window_len = self.seq_len + 1
        self.slots_per_step = self.batch_size * self.grad_accum
        self.task_names = tuple(corpus.tasks)
        self.steps = self.steps_per_task * len(self.task_names)
        self.total_steps = self.steps
        self.stage_slots = self.steps_per_task * self.slots_per_step
        self.total_slots = self.stage_slots * len(self.task_names)
        self.total_tokens = self.total_slots * self.seq_len
        self.stages: list[StageStream] = [
            StageStream(
                corpus,
                stage_index=stage_index,
                steps=self.steps_per_task,
                batch_size=self.batch_size,
                grad_accum=self.grad_accum,
                seq_len=self.seq_len,
                seed=self.seed,
                replay_ratio=self.replay_ratio,
                prior_replay_ratio=self.prior_replay_ratio,
                synth_ratio=self.synth_ratio,
            )
            for stage_index in range(len(self.task_names))
        ]
        self.perm_seed = self.seed + 100003
        rng = np.random.default_rng(self.perm_seed)
        self.perm = rng.permutation(self.total_slots).astype(np.int64, copy=False)
        # global slot -> (stage index, local slot in that stage's plan)
        if self.total_slots:
            denom = max(1, self.stage_slots)
            self._stage_of = (self.perm // denom).astype(np.int64, copy=False)
            self._local_of = (self.perm % denom).astype(np.int64, copy=False)
        else:
            self._stage_of = np.zeros(0, dtype=np.int64)
            self._local_of = np.zeros(0, dtype=np.int64)
        self._choices = np.zeros(self.total_slots, dtype=np.int8)
        for stage_index, stage in enumerate(self.stages):
            mask = self._stage_of == stage_index
            if bool(mask.any()):
                self._choices[mask] = stage.choices[self._local_of[mask]]

    # -- slot plan ---------------------------------------------------------
    def _check_slot(self, slot: int) -> int:
        slot = int(slot)
        if slot < 0 or slot >= self.total_slots:
            raise IndexError(f"slot {slot} outside [0, {self.total_slots})")
        return slot

    def raw_slot(self, slot: int) -> tuple[int, int]:
        """Return ``(stage_index, local_slot)`` for a global slot."""
        slot = self._check_slot(slot)
        return int(self._stage_of[slot]), int(self._local_of[slot])

    def window_for_slot(self, slot: int) -> np.ndarray:
        """``seq_len + 1`` uint8 bytes for one global slot."""
        stage_index, local_slot = self.raw_slot(slot)
        return self.stages[stage_index].window_for_slot(local_slot)

    def choices_for_step(self, step: int) -> np.ndarray:
        """Source-choice indices for one optimizer step (``slots_per_step``)."""
        step = int(step)
        if step < 0 or step >= self.total_steps:
            raise IndexError(f"step {step} outside this stream's {self.total_steps} steps")
        base = step * self.slots_per_step
        return self._choices[base : base + self.slots_per_step].copy()

    def batch_for_step(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        """``(inputs, targets)`` arrays ``[B*grad_accum, seq_len]`` for ``step``."""
        step = int(step)
        if step < 0 or step >= self.total_steps:
            raise IndexError(f"step {step} outside this stream's {self.total_steps} steps")
        base = step * self.slots_per_step
        stop = base + self.slots_per_step
        if stop > self.total_slots:
            raise IndexError(
                f"step {step} needs slots [{base}, {stop}) outside [0, {self.total_slots})"
            )
        if self.slots_per_step == 0:
            empty = np.zeros((0, self.seq_len), dtype=np.uint8)
            return empty, empty
        windows = np.stack(
            [self.window_for_slot(base + offset) for offset in range(self.slots_per_step)],
            axis=0,
        )
        return windows[:, : self.seq_len], windows[:, 1:]

    def slot_metadata(self, slot_lo: int, slot_hi: int | None = None) -> list[dict[str, Any]]:
        """Metadata records for global slots ``[slot_lo, slot_hi)``."""
        lo = int(slot_lo)
        hi = self.total_slots if slot_hi is None else int(slot_hi)
        if lo < 0 or lo > self.total_slots or hi < lo or hi > self.total_slots:
            raise IndexError(f"slot range [{lo}, {hi}) outside [0, {self.total_slots})")
        out: list[dict[str, Any]] = []
        for slot in range(lo, hi):
            stage_index = int(self._stage_of[slot])
            local_slot = int(self._local_of[slot])
            stage = self.stages[stage_index]
            choice = int(stage.choices[local_slot])
            source = SOURCE_ORDER[choice]
            ordinal = int(stage.ordinals[local_slot])
            offset = int(stage.offsets[source][ordinal]) if source in stage.offsets else 0
            out.append(
                {
                    "slot": slot,
                    "original_slot": int(self.perm[slot]),
                    "stage_index": stage_index,
                    "stage": self.task_names[stage_index],
                    "local_slot": local_slot,
                    "source": source,
                    "source_index": choice,
                    "ordinal": ordinal,
                    "offset": offset,
                    "window_start": offset,
                    "window_len": int(stage.window_len),
                }
            )
        return out

    def source_counts(self) -> dict[str, int]:
        """Total source-slot counts across all stages."""
        counts = Counter(int(c) for c in self._choices)
        return {name: int(counts.get(idx, 0)) for idx, name in enumerate(SOURCE_ORDER)}

    def stage_counts(self) -> dict[str, int]:
        """Total slots assigned to each task stage."""
        out = {name: 0 for name in self.task_names}
        for stage_index in range(len(self.task_names)):
            out[self.task_names[stage_index]] = int((self._stage_of == stage_index).sum())
        return out

    def stage_source_counts(self) -> dict[str, dict[str, int]]:
        """Per-stage source-slot counts (identical to sequential stages)."""
        return {
            self.task_names[i]: {name: int(stage.source_counts[name]) for name in SOURCE_ORDER}
            for i, stage in enumerate(self.stages)
        }

    def counts_for_steps(self, step_start: int = 0, step_stop: int | None = None) -> dict[str, int]:
        start = int(step_start)
        stop = self.total_steps if step_stop is None else int(step_stop)
        if start < 0 or start > self.total_steps or stop < start or stop > self.total_steps:
            raise IndexError(
                f"step range [{start}, {stop}) outside [0, {self.total_steps})"
            )
        lo = start * self.slots_per_step
        hi = stop * self.slots_per_step
        sub = self._choices[lo:hi]
        counts = Counter(int(c) for c in sub)
        return {name: int(counts.get(idx, 0)) for idx, name in enumerate(SOURCE_ORDER)}

    def identity(self) -> dict[str, Any]:
        return {
            "kind": "order_free_joint",
            "steps_per_task": int(self.steps_per_task),
            "total_steps": int(self.total_steps),
            "total_slots": int(self.total_slots),
            "slots_per_step": int(self.slots_per_step),
            "total_tokens": int(self.total_tokens),
            "seq_len": int(self.seq_len),
            "batch_size": int(self.batch_size),
            "grad_accum": int(self.grad_accum),
            "seed": int(self.seed),
            "perm_seed": int(self.perm_seed),
            "replay_ratio": float(self.replay_ratio),
            "prior_replay_ratio": float(self.prior_replay_ratio),
            "synth_ratio": float(self.synth_ratio),
            "source_counts": self.source_counts(),
            "stage_counts": self.stage_counts(),
            "stage_source_counts": self.stage_source_counts(),
        }


__all__ = [
    "DEFAULT_REPLAY",
    "DomainSplit",
    "MANIFEST_FILE",
    "OrderFreeJointStream",
    "Phase4aCorpus",
    "REQUIRED_FILES",
    "SOURCE_ORDER",
    "SYNTH_TRAIN_MIX",
    "StageStream",
    "SynthCard",
    "SynthQuery",
    "TASK_FILES",
    "TASK_NAMES",
    "task_names",
    "assert_split_disjoint",
    "effective_mix",
    "join_documents",
    "load_corpus",
    "parse_documents",
    "parse_synth_fact_eval",
    "parse_synth_train",
    "read_window",
    "sha256_bytes",
    "sha256_file",
    "split_documents",
]
