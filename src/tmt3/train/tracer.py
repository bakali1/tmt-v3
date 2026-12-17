"""Tiny-core tracer: wake stream -> store -> one sleep cycle -> recall after lags.

Phase 1a tracer (unified plan §8 Phase 1a, §7.1). One :func:`run_trace` call is
one compressed life:

  WAKE   consume the synthetic stream. Facts / external observations become T1
         slots in the episodic store and rank into the surprise buffer. Probe
         facts are quarantined from BOTH (never written, never buffered).
         Anything the core itself emits at wake is logged as T0
         ``assistant_unverified`` and is never retrievable.
  SLEEP  one consolidation cycle: train the tiny core on the T1/T2 backlog only
         (T0 and unverified model text are excluded - the self-toxic rule), a
         few epochs on CPU.
  EVAL   recall after lags. Retrieval recall@k (from the retrieval ruler) is
         reported SEPARATELY from end-to-end answer recall. Controls: the
         no-store arm (no prepended slots) and raw exact-substring lookup over
         the stored payloads.

The tiny core is a byte-level causal Transformer configured by
:data:`TRACER_CORE_CONFIG`: d_model=192, 4 layers, 4 heads, d_ff=384, max_len
320, tied byte embedding -> about 1.3M parameters, inside the Phase-1a 1-5M
budget. It reads the prepended context from :func:`pack_context` and answers by
predicting the gold fact's continuation bytes.

torch is an optional runner dependency; the offline CPU build is imported from
``$TMT_TORCH_SITE`` when set. Without torch :func:`run_trace` raises a clear
RuntimeError while the bookkeeping helpers (:func:`run_wake`,
:func:`sleep_cycle`, :func:`retrieval_recall`, :func:`raw_lexical_recall`) stay
usable with numpy-only fakes.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import re
import sys
from dataclasses import dataclass, field

import numpy as np

from tmt3.data.synthetic import recall_queries
from tmt3.eval.retrieval import Query, Slot, SlotIndex, recall_at_k
from tmt3.formats.lifelog import MAX_PAYLOAD_TOKENS, SlotRecord, count_core_tokens
from tmt3.store.embedding import HashingEmbedder
from tmt3.store.read_path import READ_ARMS, PackedContext, pack_context
from tmt3.store.slot_store import SlotStore, SurpriseBuffer

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
#: The tiny core. Byte-level (vocab 256), pre-norm causal Transformer:
#: tok 256*192 + pos 320*192 + 4 blocks x (2 norms, qkv+out 4*192^2, mlp
#: 2*192*384) + final norm, head tied to the byte embedding.
TRACER_CORE_CONFIG = {
    "vocab_size": 256,
    "d_model": 192,
    "n_layers": 4,
    "n_heads": 4,
    "d_ff": 384,
    "max_len": 320,
    "tie_weights": True,
}
#: Phase-1a parameter budget for the tracer core (unified plan §8 Phase 1a).
TRACER_PARAM_BUDGET = (1_000_000, 5_000_000)
#: Sleep-cycle defaults (a few CPU epochs over the backlog).
SLEEP_EPOCHS = 3
SLEEP_LR = 3e-3
#: Bytes of model output generated per wake query (the T0 log payload).
GENERATE_BYTES = 16
#: The k values the retrieval ruler reports.
DEFAULT_KS = (1, 4, 8)
#: Prompt the core answers after the prepended context.
QUERY_PROMPT = "recall {fact_id}:\n"


# ---------------------------------------------------------------------------
# optional torch
# ---------------------------------------------------------------------------
def _load_torch():
    """Import torch, falling back to the offline CPU build at $TMT_TORCH_SITE."""
    try:
        import torch  # noqa: F401  (re-imported below for the return value)
        return torch
    except ModuleNotFoundError:
        site = os.environ.get("TMT_TORCH_SITE")
        if not site:
            return None
        if site not in sys.path:
            sys.path.append(site)
        try:
            import torch
            return torch
        except ModuleNotFoundError:
            return None


#: The torch module (or None). Tests may monkeypatch this to simulate absence.
torch = _load_torch()


def _require_torch():
    if torch is None:
        raise RuntimeError(
            "the tracer core needs torch; install it or point TMT_TORCH_SITE at "
            "the offline CPU build. The bookkeeping helpers (run_wake, "
            "sleep_cycle, retrieval_recall, raw_lexical_recall) run without it."
        )
    return torch


# ---------------------------------------------------------------------------
# the tiny byte-level core (torch)
# ---------------------------------------------------------------------------
if torch is not None:  # pragma: no branch - the classes exist iff torch does

    class _Block(torch.nn.Module):
        def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.d_head = d_model // n_heads
            self.ln1 = torch.nn.LayerNorm(d_model)
            self.qkv = torch.nn.Linear(d_model, 3 * d_model)
            self.out = torch.nn.Linear(d_model, d_model)
            self.ln2 = torch.nn.LayerNorm(d_model)
            self.up = torch.nn.Linear(d_model, d_ff)
            self.down = torch.nn.Linear(d_ff, d_model)

        def forward(self, x):
            b, t, _ = x.shape
            h = self.ln1(x)
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = q.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
            k = k.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
            v = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
            mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
            att = att.masked_fill(mask, float("-inf"))
            att = torch.softmax(att, dim=-1)
            a = (att @ v).transpose(1, 2).reshape(b, t, -1)
            x = x + self.out(a)
            x = x + self.down(torch.nn.functional.gelu(self.up(self.ln2(x))))
            return x

    class _ByteTransformer(torch.nn.Module):
        """Byte-level causal Transformer; parameter count is the tracer's."""

        def __init__(self, config: dict) -> None:
            super().__init__()
            d = int(config["d_model"])
            self.config = dict(config)
            self.tok = torch.nn.Embedding(int(config["vocab_size"]), d)
            self.pos = torch.nn.Embedding(int(config["max_len"]), d)
            self.blocks = torch.nn.ModuleList(
                _Block(d, int(config["n_heads"]), int(config["d_ff"]))
                for _ in range(int(config["n_layers"])))
            self.ln_f = torch.nn.LayerNorm(d)
            self.head = torch.nn.Linear(d, int(config["vocab_size"]), bias=False)
            if config.get("tie_weights"):
                self.head.weight = self.tok.weight

        def forward(self, ids):
            b, t = ids.shape
            x = self.tok(ids) + self.pos(torch.arange(t)[None, :])
            for block in self.blocks:
                x = block(x)
            return self.head(self.ln_f(x))

else:  # pragma: no cover - exercised only where torch is not installed
    _Block = None
    _ByteTransformer = None


class TinyByteCore:
    """Byte-level causal Transformer core (about 1.3M params at the default config).

    Deterministic given ``seed``: the weight init is seeded and sleep shuffles
    with a seeded ``random.Random``. CPU only in Phase 1a.
    """

    def __init__(self, seed: int = 0, config: dict | None = None) -> None:
        _require_torch()
        self.config = dict(config or TRACER_CORE_CONFIG)
        torch.manual_seed(int(seed))
        self.net = _ByteTransformer(self.config)
        self.net.eval()

    @property
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    # -- helpers ---------------------------------------------------------
    def _ids(self, text: str):
        data = list(text.encode("utf-8"))[: self.config["max_len"]]
        return torch.tensor([data], dtype=torch.long)

    # -- read-only -------------------------------------------------------
    def loss(self, text: str) -> float:
        """Mean next-byte CE of ``text`` under the current weights (read-only)."""
        ids = self._ids(text)
        if ids.shape[1] < 2:
            return 0.0
        with torch.no_grad():
            logits = self.net(ids[:, :-1])
            nll = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        return float(nll)

    def generate(self, prompt: str, max_new_bytes: int | None = None) -> str:
        """Greedy byte continuation of ``prompt`` (at most ``max_new_bytes``)."""
        max_new_bytes = GENERATE_BYTES if max_new_bytes is None else int(max_new_bytes)
        self.net.eval()
        ids = list(prompt.encode("utf-8"))
        out = bytearray()
        with torch.no_grad():
            for _ in range(max(0, max_new_bytes)):
                ctx = torch.tensor([ids[-self.config["max_len"]:]], dtype=torch.long)
                logits = self.net(ctx)[0, -1]
                nxt = int(torch.argmax(logits))
                out.append(nxt)
                ids.append(nxt)
        return out.decode("utf-8", errors="replace")

    def answers(self, context: str, continuation: str) -> bool:
        """True iff greedy argmax reproduces every byte of ``continuation``.

        Teacher-forced (one forward pass): the context is kept whole up to the
        window, the continuation is clipped to the remaining room.
        """
        ctx = context.encode("utf-8")
        gold = continuation.encode("utf-8")
        if not gold:
            return False
        room = self.config["max_len"] - len(gold)
        if room < 1:
            gold = gold[: self.config["max_len"] - 1]
            room = self.config["max_len"] - len(gold)
        if not gold:
            return False
        ctx = ctx[-room:] if len(ctx) > room else ctx
        if not ctx:
            return False
        ids = list(ctx + gold)
        with torch.no_grad():
            logits = self.net(torch.tensor([ids[:-1]], dtype=torch.long))
        pred = logits[0].argmax(-1)
        target = torch.tensor(ids[1:], dtype=torch.long)
        start = len(ctx) - 1
        return bool(torch.equal(pred[start:], target[start:]))

    # -- sleep -----------------------------------------------------------
    def train(self, texts: list[str], epochs: int | None = None,
              seed: int = 0, lr: float | None = None) -> dict:
        """A few Adam epochs over the backlog; returns loss bookkeeping."""
        torch_ = _require_torch()
        epochs = SLEEP_EPOCHS if epochs is None else int(epochs)
        lr = SLEEP_LR if lr is None else float(lr)
        texts = [t for t in texts if len(t.encode("utf-8")) >= 2]
        self.net.train()
        opt = torch_.optim.Adam(self.net.parameters(), lr=lr)
        rng = random.Random(int(seed))
        losses: list[float] = []
        for _ in range(max(0, epochs)):
            order = list(texts)
            rng.shuffle(order)
            for text in order:
                ids = torch.tensor(
                    [list(text.encode("utf-8"))[: self.config["max_len"]]],
                    dtype=torch.long)
                if ids.shape[1] < 2:  # pragma: no cover - filtered above
                    continue
                opt.zero_grad()
                logits = self.net(ids[:, :-1])
                loss = torch_.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
                loss.backward()
                opt.step()
                losses.append(loss.detach().item())
        self.net.eval()
        return {
            "epochs": epochs,
            "n_texts": len(texts),
            "steps": len(losses),
            "final_loss": losses[-1] if losses else None,
            "mean_loss": (sum(losses) / len(losses)) if losses else None,
        }


# ---------------------------------------------------------------------------
# the result
# ---------------------------------------------------------------------------
@dataclass
class TraceResult:
    arm: str
    k: int
    slot_tokens: int
    retrieval_recall: dict[int, float] = field(default_factory=dict)  # k -> recall@k
    end_to_end_recall: float = 0.0
    no_store_recall: float = 0.0
    raw_lexical_recall: float = 0.0
    n_params: int = 0
    notes: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# wake loop
# ---------------------------------------------------------------------------
@dataclass
class WakeState:
    """What one wake pass wrote, in write order."""

    written: list[SlotRecord] = field(default_factory=list)
    fact_slots: dict[str, list[int]] = field(default_factory=dict)
    query_outputs: list[int] = field(default_factory=list)
    probe_skipped: int = 0
    n_facts: int = 0
    n_distractors: int = 0
    n_queries: int = 0


def split_slots(text: str, cap: int = MAX_PAYLOAD_TOKENS) -> list[str]:
    """Split ``text`` into chunks of at most ``cap`` core tokens.

    The slot-length guard of §4.2: a payload is never silently longer than
    the cap. Words are the split unit; an oversized single word is hard-split.
    """
    cap = max(1, min(int(cap), MAX_PAYLOAD_TOKENS))
    if count_core_tokens(text) <= cap:
        return [text]
    chunks: list[str] = []
    current = ""
    for piece in re.findall(r"\S+\s*", text):
        while count_core_tokens(piece) > cap:
            if current.strip():
                chunks.append(current.strip())
                current = ""
            room = max(1, cap * 4)  # conservative bytes for one cap of tokens
            chunks.append(piece[:room].strip())
            piece = piece[room:]
        candidate = current + piece
        if current and count_core_tokens(candidate) > cap:
            chunks.append(current.strip())
            current = piece
        else:
            current = candidate
    if current.strip():
        chunks.append(current.strip())
    return [chunk for chunk in chunks if chunk]


def _slot_record(item, chunk: str, chunk_idx: int, embedder, stream_hash: str) -> SlotRecord:
    provenance = {
        "source": f"stream:{item.kind}",
        "stream_hash": stream_hash,
        "step": int(item.step),
    }
    if item.fact_id:
        provenance["fact_id"] = item.fact_id
    return SlotRecord(
        slot_id=0,  # the store assigns the real id on append
        episode_id=f"{stream_hash[:8]}-{int(item.step)}",
        chunk_idx=chunk_idx,
        key_vector=list(embedder.encode(chunk)),
        payload_raw_text=chunk,
        provenance=provenance,
        trust_tier="T1",
        role="external",
        created_at_step=int(item.step),
        encoder_version_hash=embedder.encoder_version_hash,
        status="active",
    )


def _clip_payload(text: str, cap: int = MAX_PAYLOAD_TOKENS) -> str:
    """Keep a payload within the slot cap (first chunk of a split)."""
    if count_core_tokens(text) <= cap:
        return text
    return split_slots(text, cap)[0]


def _t0_record(item, output: str, embedder, stream_hash: str) -> SlotRecord:
    output = _clip_payload(output)
    return SlotRecord(
        slot_id=0,
        episode_id=f"{stream_hash[:8]}-{int(item.step)}",
        chunk_idx=0,
        key_vector=list(embedder.encode(output or " ")),
        payload_raw_text=output,
        provenance={
            "source": "core:unverified",
            "stream_hash": stream_hash,
            "step": int(item.step),
        },
        trust_tier="T0",
        role="assistant_unverified",
        created_at_step=int(item.step),
        encoder_version_hash=embedder.encoder_version_hash,
        status="quarantined",
    )


def run_wake(
    stream,
    *,
    store,
    surprise,
    core,
    embedder,
    slot_tokens: int = MAX_PAYLOAD_TOKENS,
    stream_hash: str = "stream",
    generate_bytes: int | None = None,
) -> WakeState:
    """Consume one stream: role-split writes, probe quarantine, T0 logging.

    * fact / distractor items -> T1 ``external`` slots (append-only) and the
      surprise buffer (score = current core CE on the payload, a read-only
      forward);
    * probe items -> skipped entirely: no store write, no surprise entry;
    * query items -> the core answers, and that output is logged as a T0
      ``assistant_unverified`` slot with status ``quarantined`` (never
      retrievable, never in the surprise buffer, never in sleep).
    """
    generate_bytes = GENERATE_BYTES if generate_bytes is None else int(generate_bytes)
    state = WakeState()
    for item in stream:
        kind = getattr(item, "kind", None)
        if kind in ("fact", "distractor"):
            if getattr(item, "is_probe", False):
                state.probe_skipped += 1
                continue
            if kind == "fact":
                state.n_facts += 1
            else:
                state.n_distractors += 1
            for chunk_idx, chunk in enumerate(split_slots(item.text, slot_tokens)):
                if not chunk:  # pragma: no cover - split_slots never emits empty chunks
                    continue
                record = _slot_record(item, chunk, chunk_idx, embedder, stream_hash)
                record.slot_id = len(store)  # best guess; the store's return is authoritative
                slot_id = store.append(record)
                record.slot_id = slot_id
                state.written.append(record)
                if item.fact_id:
                    state.fact_slots.setdefault(item.fact_id, []).append(slot_id)
                surprise.add(slot_id, float(core.loss(chunk)))
        elif kind == "query":
            output = core.generate(item.text, max_new_bytes=generate_bytes)
            record = _t0_record(item, output, embedder, stream_hash)
            record.slot_id = len(store)
            slot_id = store.append(record)
            record.slot_id = slot_id
            state.written.append(record)
            state.query_outputs.append(slot_id)
            state.n_queries += 1
        else:
            raise ValueError(f"unknown stream item kind {kind!r}")
    return state


# ---------------------------------------------------------------------------
# sleep cycle
# ---------------------------------------------------------------------------
def sleep_backlog(records) -> list[str]:
    """The consolidatable backlog: T1/T2 active text, never T0/unverified.

    Trust tiers (§6.3): T0 model output is log-only and probes never reached
    the store; ``assistant_unverified`` is excluded even if it claimed T1.
    Text is deduplicated, in store order.
    """
    texts: list[str] = []
    seen: set[str] = set()
    for record in records:
        if record.trust_tier not in ("T1", "T2"):
            continue
        if record.role == "assistant_unverified":
            continue
        if record.status != "active":
            continue
        text = record.payload_raw_text
        if not text or text in seen:
            continue
        seen.add(text)
        texts.append(text)
    return texts


def sleep_cycle(core, records, epochs: int | None = None, seed: int = 0) -> dict:
    """One consolidation cycle: train the core on the T1/T2 backlog."""
    epochs = SLEEP_EPOCHS if epochs is None else int(epochs)
    texts = sleep_backlog(records)
    info = core.train(texts, epochs=epochs, seed=int(seed))
    return {"n_backlog": len(texts), **info}


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
_ARM_TO_RULER = {"dense": "dense", "bm25": "bm25", "hybrid_rrf": "hybrid_rrf"}


def retrieval_recall(
    records,
    queries,
    embedder,
    *,
    arm: str = "dense",
    fact_slots: dict[str, list[int]] | None = None,
    ks=DEFAULT_KS,
) -> dict[int, float]:
    """recall@k of the gold slot from the retrieval ruler, per k.

    The ruler (``tmt3.eval.retrieval.recall_at_k``) ranks the retrievable
    slots; the gold slot of a query is the first stored slot of its fact.
    ``no_store`` has no retrieval by construction: every k is 0.0.
    ``k`` is clamped to the number of slots when the store is smaller.
    """
    out = {int(k): 0.0 for k in ks}
    if arm == "no_store":
        return out
    ruler_arm = _ARM_TO_RULER[arm]
    slots = [
        Slot(
            slot_id=str(record.slot_id),
            key_vector=np.asarray(record.key_vector, dtype=np.float64),
            text=record.payload_raw_text,
        )
        for record in records
        if record.is_retrievable
    ]
    if not slots:
        return out
    index = SlotIndex(slots)
    present = {slot.slot_id for slot in slots}
    ruler_queries = []
    for query in queries:
        gold = next(
            (str(sid) for sid in (fact_slots or {}).get(query.fact_id, [])
             if str(sid) in present),
            None,
        )
        if gold is None:
            continue
        ruler_queries.append(Query(
            query_vector=np.asarray(embedder.encode(query.fact_id), dtype=np.float64),
            text=query.fact_id,
            gold_slot_id=gold,
        ))
    if not ruler_queries:
        return out
    for k in out:
        kk = min(int(k), len(slots))
        result = recall_at_k(index, ruler_queries, kk)
        out[k] = float(result.per_arm[ruler_arm][kk])
    return out


def raw_lexical_recall(records, queries, *, fact_slots=None, k: int = 4) -> float:
    """Raw exact-substring control: the dumbest possible retriever.

    For every query the stored payloads containing the query string (the
    fact id) are ranked in store order; the query counts as a hit when the
    gold slot is among the first ``k`` matches.
    """
    queries = list(queries)
    if not queries:
        return 0.0
    payloads = [(r.slot_id, r.payload_raw_text) for r in records if r.is_retrievable]
    hits = 0
    for query in queries:
        gold = set((fact_slots or {}).get(query.fact_id, []))
        if not gold:
            continue
        matches = [sid for sid, text in payloads if query.fact_id in text]
        if any(match in gold for match in matches[: max(1, int(k))]):
            hits += 1
    return hits / len(queries)


def _query_prompt(fact_id: str) -> str:
    return QUERY_PROMPT.format(fact_id=fact_id)


def end_to_end_recall(core, queries, context_fn) -> float:
    """Fraction of queries whose gold continuation the core reproduces exactly."""
    queries = list(queries)
    if not queries:
        return 0.0
    hits = sum(1 for query in queries if core.answers(context_fn(query), query.gold_text))
    return hits / len(queries)


def _stream_hash(stream) -> str:
    digest = hashlib.sha256()
    for item in stream:
        digest.update(repr((item.step, item.kind, item.text, item.fact_id,
                            item.is_probe)).encode("utf-8"))
    return digest.hexdigest()[:16]


# ---------------------------------------------------------------------------
# the tracer
# ---------------------------------------------------------------------------
def run_trace(
    stream,
    arm: str = "dense",
    k: int = 4,
    slot_tokens: int = 64,
    seed: int = 0,
    embedder=None,
) -> TraceResult:
    """One compressed life on the synthetic stream; fills a :class:`TraceResult`.

    See the module docstring for the wake / sleep / eval split. Retrieval
    recall@k is computed by the retrieval ruler and reported separately from
    end-to-end recall so a retrieval failure is never misread as a mechanism
    failure.
    """
    _require_torch()
    if arm not in READ_ARMS:
        raise ValueError(f"arm must be one of {READ_ARMS}; got {arm!r}")
    stream = list(stream)
    embedder = HashingEmbedder() if embedder is None else embedder
    stream_hash = _stream_hash(stream)

    store = SlotStore()
    surprise = SurpriseBuffer()
    core = TinyByteCore(seed=seed)

    # WAKE: role-split writes, probe quarantine, T0 logging.
    wake = run_wake(
        stream,
        store=store,
        surprise=surprise,
        core=core,
        embedder=embedder,
        slot_tokens=slot_tokens,
        stream_hash=stream_hash,
    )

    # SLEEP: one consolidation cycle over the T1/T2 backlog.
    sleep_info = sleep_cycle(core, wake.written, epochs=SLEEP_EPOCHS, seed=seed)

    # EVAL: recall after lags.
    queries = list(recall_queries(stream))
    eval_queries = [q for q in queries if q.fact_id in wake.fact_slots]
    ks = DEFAULT_KS
    retrieval = retrieval_recall(
        wake.written, eval_queries, embedder, arm=arm,
        fact_slots=wake.fact_slots, ks=ks)

    prepended = {"slots": 0}

    def context_for(query):
        if arm == "no_store":
            packed = PackedContext(text="", slots=[], n_tokens=0, arm=arm)
        else:
            packed = pack_context(
                store,
                query.fact_id,
                embedder.encode(query.fact_id),
                arm=arm,
                k=k,
                slot_tokens=slot_tokens,
            )
        prepended["slots"] += len(packed.slots)
        return packed.text + _query_prompt(query.fact_id)

    end_to_end = end_to_end_recall(core, eval_queries, context_for)
    no_store = end_to_end_recall(core, eval_queries, lambda q: _query_prompt(q.fact_id))
    lexical = raw_lexical_recall(wake.written, eval_queries, fact_slots=wake.fact_slots, k=k)

    return TraceResult(
        arm=arm,
        k=k,
        slot_tokens=slot_tokens,
        retrieval_recall=retrieval,
        end_to_end_recall=end_to_end,
        no_store_recall=no_store,
        raw_lexical_recall=lexical,
        n_params=core.n_params,
        notes={
            "embedder": embedder.encoder_version_hash,
            # dense/hybrid read-path verdict is pending the D2 embedder lock
            # while the hashing stand-in is in use.
            "retrieval_verdict": (
                "PENDING-D2"
                if embedder.encoder_version_hash.startswith("stand-in:")
                else "D2-LOCKED"
            ),
            "core": {**core.config, "n_params": core.n_params},
            "sleep": sleep_info,
            "stream_hash": stream_hash,
            "n_queries": len(eval_queries),
            "n_queries_dropped": len(queries) - len(eval_queries),
            "n_slots": len(store),
            "n_facts": wake.n_facts,
            "n_distractors": wake.n_distractors,
            "n_probes_skipped": wake.probe_skipped,
            "n_t0_outputs": len(wake.query_outputs),
            "prepended_slots_total": prepended["slots"],
            "raw_lexical_k": k,
            "query_prompt": QUERY_PROMPT.format(fact_id="<fact_id>"),
            "retrieval_ks": list(ks),
        },
    )
