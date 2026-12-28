"""Primary CE/bpb ruler, synthetic-fact scoring, generation recall and derived metrics.

Primary ruler
-------------
Teacher-forced CE/bpb +/- SE through :mod:`tmt3.eval.ce_ruler` with an
``ArmLogprobs`` adapter that mirrors ``tools/run_phase3.py`` (chunked cached
window-layer forward).  Eval blobs are bounded deterministically (default
120,000 bytes per domain blob, overridable with ``--max-eval-bytes``), and the
overlap guard always receives the full training byte corpus while the order-8
baseline gets a bounded deterministic 1 MiB sample labelled as such.

A4 retrieval injection
----------------------
When ``ArmLogprobs`` carries a :class:`~tmt3.cl.retrieval.RetrievalIndex`, a
retrieval query (default: the first 512 bytes of the scored slice; explicit
``query=`` for synthetic prompts) produces a <= 512-byte prefix that is fed to
the model before the scored bytes.  The scored bytes retain their exact
teacher-forcing alignment; only the left context changes.

Synthetic facts
---------------
``synth_fact_eval`` queries are scored as teacher-forced CE over the gold
bytes given ``prompt + " "`` as context, broken down by query kind
(``exact_span`` / ``generation``) and card domain (T1/T2/T3).  Optional greedy
generation recall uses the serving decode path
(:func:`tmt3.core.decode.serving_prefill` / ``serving_step``).

Derived metrics
---------------
``ACQUIRE_i``, ``RETAIN_i``, ``NO_REGRESSION`` and ``BWT`` are computed from
the raw per-stage measurements by :func:`compute_derived_metrics`.
"""

from __future__ import annotations

from collections import OrderedDict
import copy
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from tmt3.eval import ce_ruler
from tmt3.train import pretrain

LN2 = math.log(2.0)
DEFAULT_MAX_EVAL_BYTES = 120_000
DEFAULT_N_SLICES = 3
DEFAULT_SLICE_BYTES = 20_000
NGRAM_TRAIN_BYTES = 1_048_576
STAGE_LABELS = ("T0", "after_T1", "after_T2", "after_T3")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def bpb_from_nats(nats_per_byte: float) -> float:
    return float(nats_per_byte) / LN2


def bounded_blob(raw: bytes | bytearray | memoryview, max_eval_bytes: int | None) -> bytes:
    """Deterministically bound a domain eval blob to ``max_eval_bytes`` bytes."""
    data = bytes(raw)
    if max_eval_bytes is None:
        return data
    limit = int(max_eval_bytes)
    if limit <= 0:
        raise ValueError(f"max_eval_bytes must be positive, got {max_eval_bytes!r}")
    return data[:limit]


def corpus_sample_bytes(data: bytes, limit_bytes: int = NGRAM_TRAIN_BYTES) -> bytes:
    """Bounded deterministic sample of the training bytes for order-8 only."""
    data = bytes(data)
    limit = max(0, int(limit_bytes))
    return data[: min(limit, len(data))]


# ---------------------------------------------------------------------------
# ArmLogprobs protocol adapter (cached window forward, optional A4 prefix)
# ---------------------------------------------------------------------------
class ArmLogprobs:
    """CE-ruler model protocol over a trained (or LoRA-adapted) ArmModel."""

    def __init__(
        self,
        model,
        *,
        block: int,
        device,
        amp: bool = False,
        vocab: int = 256,
        retrieval=None,
        retrieval_query_bytes: int = 512,
    ) -> None:
        self.model = model
        self.block = int(block)
        self.device = device
        self.amp = bool(amp)
        self.vocab = int(vocab)
        self.retrieval = retrieval
        self.retrieval_query_bytes = int(retrieval_query_bytes)
        self._caches: list[Any] = []
        # The CL evaluator reuses one adapter while visiting the same eval
        # slices at each stage. Keep only prepared byte-id tensors here: model
        # activations and KV caches remain stage-local and are always rebuilt.
        # Account for both the immutable key and the int64 tensor, and bound
        # retained host/device memory so unusually large inputs bypass caching.
        self._token_tensors: OrderedDict[bytes, Any] = OrderedDict()
        self._token_tensor_bytes = 0
        self._token_tensor_cache_limit = 8 * 1024 * 1024
        self._token_tensor_cache_hits = 0

    def _token_tensor(self, data: bytes):
        """Return reusable device token IDs for an immutable eval input."""
        torch = pretrain.torch
        tensor = self._token_tensors.get(data)
        if tensor is not None:
            self._token_tensors.move_to_end(data)
            self._token_tensor_cache_hits += 1
            return tensor

        # A full input tensor is transferred once, then sliced for each
        # forward block. This avoids repeating uint8->int64 conversions and
        # host-to-device copies for every block and every repeated stage.
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        tensor = torch.from_numpy(arr).to(self.device)
        size = len(data) + arr.nbytes
        if size <= self._token_tensor_cache_limit:
            while (
                self._token_tensors
                and self._token_tensor_bytes + size > self._token_tensor_cache_limit
            ):
                old_data, old_tensor = self._token_tensors.popitem(last=False)
                self._token_tensor_bytes -= (
                    len(old_data) + old_tensor.numel() * old_tensor.element_size()
                )
            self._token_tensors[data] = tensor
            self._token_tensor_bytes += size
        return tensor

    def _forward(self, ids):
        model = self.model
        x = model.frontend.embed(ids)
        for index, (holder, norm, mlp_norm, mlp) in enumerate(
            zip(model.blocks, model.norms, model.mlp_norms, model.mlps)
        ):
            if holder.kind != "window":
                raise ValueError(
                    "cached eval is exact for window layers only; got "
                    f"{holder.kind!r} at layer {index}"
                )
            out, self._caches[index] = holder.block.forward(
                norm(x), self._caches[index]
            )
            x = x + out
            x = x + mlp(mlp_norm(x))
        return model.frontend.logits(model.final_norm(x))

    def _logprobs_combined(self, combined: bytes) -> np.ndarray:
        torch = pretrain.torch
        if torch is None:  # pragma: no cover - callers gate on torch first
            raise RuntimeError("external eval needs torch")
        buf = np.frombuffer(combined, dtype=np.uint8)
        n = int(buf.size)
        out = np.full((n, self.vocab), -np.inf, dtype=np.float64)
        if n == 0:
            return out
        out[0] = -math.log(self.vocab)  # row 0 is never scored by the ruler
        self._caches = [None] * len(self.model.blocks)
        carry = None
        token_ids = self._token_tensor(combined)
        for start in range(0, n, self.block):
            stop = min(start + self.block, n)
            ids = token_ids[start:stop][None]
            with torch.no_grad(), torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.amp,
            ):
                logits = self._forward(ids)
            logp = torch.log_softmax(logits[0].float(), dim=-1).cpu().numpy()
            if carry is not None:
                out[start] = carry
            out[start + 1 : stop] = logp[: stop - start - 1]
            carry = logp[-1]
        return out

    def logprobs(
        self,
        data: bytes,
        *,
        query: str | bytes | None = None,
        prefix: bytes | None = None,
    ) -> np.ndarray:
        """``(len(data), vocab)`` teacher-forced log-probabilities.

        If a retrieval index is attached, a retrieval prefix is built from
        ``query`` (or from the first ``retrieval_query_bytes`` of ``data``)
        and prepended to the model input; the returned rows still align one to
        one with ``data``.
        """
        raw = bytes(data)
        if prefix is None:
            prefix = b""
            if self.retrieval is not None:
                if query is None:
                    query = raw[: self.retrieval_query_bytes]
                prefix = self.retrieval.prefix_for(query).prefix_bytes
        else:
            prefix = bytes(prefix)
            if self.retrieval is not None:
                q = query if query is not None else raw[: self.retrieval_query_bytes]
                prefix = self.retrieval.prefix_for(q).prefix_bytes + prefix
        combined = prefix + raw
        full = self._logprobs_combined(combined)
        if not prefix:
            return full
        return full[len(prefix) :]

    def score_span_ce(
        self,
        prefix: bytes,
        span: bytes,
        *,
        query: str | bytes | None = None,
    ) -> float:
        """Teacher-forced CE (nats/byte) of ``span`` given ``prefix`` context."""
        prefix = bytes(prefix)
        span = bytes(span)
        if not span:
            raise ValueError("cannot score an empty span")
        combined = prefix + span
        lp = self.logprobs(combined, query=query)
        start = len(prefix)
        positions = np.arange(start, len(combined))
        targets = np.frombuffer(span, dtype=np.uint8)
        vals = lp[positions, targets]
        if not np.all(np.isfinite(vals)):
            raise ValueError("non-finite log-probability while scoring a span")
        return float(-vals.mean())


# ---------------------------------------------------------------------------
# CE ruler wrapper
# ---------------------------------------------------------------------------
def evaluate_ce_sets(
    adapter: ArmLogprobs,
    slices: Mapping[str, bytes],
    *,
    train_data: bytes | None = None,
    ngram_train: bytes | None = None,
    n_slices: int = DEFAULT_N_SLICES,
    slice_bytes: int = DEFAULT_SLICE_BYTES,
    max_eval_bytes: int | None = DEFAULT_MAX_EVAL_BYTES,
    slice_mode: str = ce_ruler.DEFAULT_SLICE_MODE,
    ruler_version: int = 2,
) -> dict[str, Any]:
    """Score bounded held-out domain blobs through ``tmt3.eval.ce_ruler``.

    ``train_data`` is the FULL training corpus for the overlap guard;
    ``ngram_train`` is the bounded deterministic sample for the order-8
    baseline only.
    """
    ruler_version, n_slices = ce_ruler.validate_ruler_config(
        n_slices, ruler_version
    )
    mode = ce_ruler._validate_slice_mode(slice_mode)
    if ruler_version == ce_ruler.PHASE5_RULER_VERSION and mode != ce_ruler.SLICE_MODE_DISJOINT:
        raise ValueError("CE ruler v3 requires disjoint slices")
    bounded: dict[str, bytes] = {}
    bounds: dict[str, dict[str, int]] = {}
    for domain, raw in slices.items():
        raw = bytes(raw)
        blob = bounded_blob(raw, max_eval_bytes)
        need = (
            ce_ruler.min_disjoint_bytes(n_slices, slice_bytes)
            if mode == ce_ruler.SLICE_MODE_DISJOINT
            else slice_bytes + max(2, int(n_slices))
        )
        if len(blob) < need:
            raise ValueError(
                f"domain {domain!r}: bounded blob has {len(blob)} bytes; "
                f"the CE ruler needs >= {need} for {n_slices} {mode} slices "
                f"of {slice_bytes} scored bytes"
            )
        bounded[str(domain)] = blob
        bounds[str(domain)] = {
            "raw_bytes": len(raw),
            "bounded_bytes": len(blob),
            "slice_bytes": int(slice_bytes),
            "n_slices": int(n_slices),
            "scored_bytes": int(n_slices * slice_bytes),
        }
    result = ce_ruler.evaluate_ce(
        adapter,
        bounded,
        train_data=train_data,
        ngram_train=ngram_train,
        n_slices=n_slices,
        slice_bytes=slice_bytes,
        slice_mode=mode,
        ruler_version=ruler_version,
    )
    per_domain_bpb = {d: bpb_from_nats(v) for d, v in result.per_domain.items()}
    per_domain_se_bpb = {
        d: bpb_from_nats(v) for d, v in result.per_domain_se.items()
    }
    ngram_bpb = {d: bpb_from_nats(v) for d, v in result.ngram_baseline.items()}
    row = result.as_row()
    row["eval_max_bytes"] = max_eval_bytes
    return {
        "status": "MEASURED",
        "row": row,
        "nats_per_byte": result.nats_per_byte,
        "bpb": bpb_from_nats(result.nats_per_byte),
        "nats_per_byte_se": result.se,
        "se_bpb": bpb_from_nats(result.se),
        "se": result.se,
        "per_domain_nats_per_byte": dict(result.per_domain),
        "per_domain_se_nats_per_byte": dict(result.per_domain_se),
        "per_domain_bpb": per_domain_bpb,
        "per_domain_se_bpb": per_domain_se_bpb,
        "ngram_baseline_nats_per_byte": dict(result.ngram_baseline),
        "ngram_baseline_bpb": ngram_bpb,
        "n_slices": result.n_slices,
        "n_bytes": result.n_bytes,
        "overlap_guard": bool(train_data is not None),
        "overlap_guard_bytes": None if train_data is None else len(bytes(train_data)),
        "ngram_train_bytes": (
            None
            if ngram_train is None
            else len(bytes(ngram_train))
        ),
        "ngram_baseline_policy": (
            "deterministic bounded sample of training bytes "
            f"(min({NGRAM_TRAIN_BYTES} B, corpus)); never the full corpus"
        ),
        "bounds": bounds,
        "max_eval_bytes": max_eval_bytes,
        "eval_max_bytes": max_eval_bytes,
    }


# ---------------------------------------------------------------------------
# synthetic fact evaluation
# ---------------------------------------------------------------------------
def _mean_se(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1) / math.sqrt(arr.size))


def _synth_group_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "n_queries": 0,
            "n_bytes": 0,
            "nats_per_byte": None,
            "bpb": None,
            "se_bpb": None,
            "fact_bpb": None,
        }
    vals = [float(r["nats_per_byte"]) for r in records]
    mean_nats, se_nats = _mean_se(vals)
    return {
        "n_queries": len(records),
        "n_bytes": int(sum(int(r["n_bytes"]) for r in records)),
        "nats_per_byte": mean_nats,
        "bpb": bpb_from_nats(mean_nats),
        "se_bpb": bpb_from_nats(se_nats) if math.isfinite(se_nats) else None,
        "fact_bpb": bpb_from_nats(mean_nats),
    }


def score_synth_fact_eval(
    adapter: ArmLogprobs,
    cards: Mapping[str, Any],
    queries: Sequence[Any],
    *,
    train_data: bytes | None = None,
    check_overlap: bool = True,
) -> dict[str, Any]:
    """Exact-span CE over held-out synthetic facts, broken down by kind/domain.

    Every query is teacher-forced with context ``prompt + " "`` and scored
    over its gold bytes.  The held-out fact cards are checked against the
    training bytes (full card text containment) when ``check_overlap`` is on.
    """
    if check_overlap and train_data is not None:
        train_blob = bytes(train_data)
        for fid, card in cards.items():
            card_bytes = card.text.encode("utf-8")
            if card_bytes and card_bytes in train_blob:
                raise ce_ruler.OverlapError(
                    f"held-out synth card {fid!r} appears in the training bytes"
                )

    records: list[dict[str, Any]] = []
    for query in queries:
        domain = getattr(query, "domain", "")
        if not domain and query.fid in cards:
            domain = cards[query.fid].domain
        context = query.prompt.encode("utf-8") + b" "
        gold = query.gold.encode("utf-8")
        nll = adapter.score_span_ce(context, gold, query=query.prompt)
        records.append(
            {
                "qid": query.qid,
                "fid": query.fid,
                "kind": query.kind,
                "domain": domain,
                "n_bytes": len(gold),
                "nats_per_byte": nll,
                "bpb": bpb_from_nats(nll),
            }
        )
    overall = _synth_group_summary(records)
    by_kind = {
        kind: _synth_group_summary([r for r in records if r["kind"] == kind])
        for kind in ("exact_span", "generation")
    }
    domains = sorted({r["domain"] for r in records if r["domain"]})
    by_domain = {
        domain: _synth_group_summary([r for r in records if r["domain"] == domain])
        for domain in domains
    }
    return {
        "status": "MEASURED",
        "n_cards": len(cards),
        "n_queries": len(records),
        "n_bytes": overall["n_bytes"],
        "nats_per_byte": overall["nats_per_byte"],
        "bpb": overall["bpb"],
        "fact_bpb": overall["fact_bpb"],
        "se_bpb": overall["se_bpb"],
        "by_kind": by_kind,
        "by_domain": by_domain,
        "overlap_guard": bool(check_overlap and train_data is not None),
        "scoring": "teacher-forced CE over gold bytes with prompt + ' ' context",
        "per_query": records,
    }


# ---------------------------------------------------------------------------
# generation recall (serving decode path)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GenerationCase:
    case_id: str
    group: str
    prompt: bytes
    gold: bytes
    source: str = ""


def synth_generation_cases(queries: Sequence[Any]) -> list[GenerationCase]:
    """All synth_fact_eval queries as generation cases (prompt + ' ' context)."""
    cases = []
    for query in queries:
        prompt = query.prompt.encode("utf-8") + b" "
        cases.append(
            GenerationCase(
                case_id=query.qid,
                group=query.kind,
                prompt=prompt,
                gold=query.gold.encode("utf-8"),
                source="synth_fact_eval",
            )
        )
    return cases


def short_domain_prompt_cases(
    corpus,
    *,
    prompt_bytes: int = 64,
    gold_bytes: int = 16,
    tasks: Sequence[str] = ("T1", "T2", "T3"),
) -> list[GenerationCase]:
    """Short held-out continuation cases from each task's eval split.

    Prompt is the first ``prompt_bytes`` of the first eval doc; gold is the
    following ``gold_bytes`` (used as a short T1-T3 generation prompt).  These
    eval bytes are only read, never trained on or retrieved.
    """
    cases: list[GenerationCase] = []
    for task in tasks:
        split = corpus.tasks[task]
        if not split.eval_docs:
            continue
        raw = split.eval_docs[0]
        need = int(prompt_bytes) + int(gold_bytes)
        if len(raw) < need:
            continue
        prompt = raw[: int(prompt_bytes)]
        gold = raw[int(prompt_bytes) : need]
        # Prompt must not end inside a UTF-8 sequence; bytes are fine for the
        # byte model, but keep a deterministic label.
        cases.append(
            GenerationCase(
                case_id=f"{task}_eval_prompt_0",
                group=task,
                prompt=prompt,
                gold=gold,
                source=f"{task}_eval",
            )
        )
    return cases


def _select_next_token(logits, history_ids: Sequence[int], repetition_penalty: float):
    torch = pretrain.torch
    scores = logits[:, -1, :].float()
    if repetition_penalty and float(repetition_penalty) != 1.0:
        penalty = float(repetition_penalty)
        if not (penalty > 0.0):
            raise ValueError("repetition_penalty must be > 0")
        seen = set(int(i) for i in history_ids)
        if seen:
            idx = torch.tensor(sorted(seen), dtype=torch.long, device=scores.device)
            vals = scores[0, idx]
            vals = torch.where(vals > 0, vals / penalty, vals * penalty)
            scores = scores.clone()
            scores[0, idx] = vals
    return torch.argmax(scores, dim=-1, keepdim=True)


def evaluate_generation_recall(
    model,
    cases: Sequence[GenerationCase],
    *,
    device=None,
    retrieval=None,
    retrieval_query_bytes: int = 512,
    max_new_tokens: int | None = None,
    repetition_penalty: float = 1.0,
    eval_mode: bool = True,
) -> dict[str, Any]:
    """Greedy generation recall on the serving decode path (fp32 inference).

    For each case the model prefills ``retrieval_prefix + prompt`` via
    :func:`tmt3.core.decode.serving_prefill` and generates tokens with
    :func:`tmt3.core.decode.serving_step` (greedy; optional mild repetition
    penalty).  A generated byte sequence ``g`` is compared with ``gold``:

    * ``exact_match`` - ``g.rstrip() == gold.rstrip()``
    * ``prefix_recall`` - ``gold`` is a prefix of ``g``
    * ``prefix_fraction`` - longest common prefix bytes / len(gold)
    """
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("generation recall needs torch; set TMT_TORCH_SITE")
    from tmt3.core import decode

    was_training = getattr(model, "training", False)
    if eval_mode and hasattr(model, "eval"):
        model.eval()
    if device is None:
        device = next(model.parameters()).device
    results: list[dict[str, Any]] = []
    try:
        for case in cases:
            prefix = b""
            if retrieval is not None:
                query = case.prompt[: min(len(case.prompt), retrieval_query_bytes)]
                prefix = retrieval.prefix_for(query).prefix_bytes
            prompt = prefix + bytes(case.prompt)
            ids = torch.tensor(list(prompt) or [0], dtype=torch.long, device=device)[None]
            limit = int(
                max_new_tokens
                if max_new_tokens is not None
                else max(len(case.gold) + 4, 8)
            )
            limit = max(1, min(limit, 64))
            generated: list[int] = []
            with torch.inference_mode():
                logits, state = decode.serving_prefill(model, ids)
                next_id = _select_next_token(
                    logits, list(prompt) + generated, repetition_penalty
                )
                for step_index in range(limit):
                    token = int(next_id.item())
                    generated.append(token)
                    if token == 10:  # newline stop
                        break
                    if step_index + 1 >= limit:
                        break
                    logits, state = decode.serving_step(model, next_id, state)
                    next_id = _select_next_token(
                        logits, list(prompt) + generated, repetition_penalty
                    )
            gen_bytes = bytes(b & 0xFF for b in generated)
            stripped = gen_bytes.rstrip()
            gold = bytes(case.gold)
            lcp = 0
            for a, b in zip(stripped, gold):
                if a != b:
                    break
                lcp += 1
            exact = stripped == gold.rstrip()
            prefix_hit = stripped.startswith(gold.rstrip()) if gold.rstrip() else False
            results.append(
                {
                    "case_id": case.case_id,
                    "group": case.group,
                    "source": case.source,
                    "prompt_bytes": len(case.prompt),
                    "retrieval_prefix_bytes": len(prefix),
                    "gold": gold.decode("utf-8", errors="replace"),
                    "generated": gen_bytes.decode("utf-8", errors="replace"),
                    "exact_match": bool(exact),
                    "prefix_recall": bool(prefix_hit),
                    "prefix_fraction": float(lcp) / len(gold) if gold else 0.0,
                    "n_generated": len(generated),
                }
            )
    finally:
        if eval_mode and was_training and hasattr(model, "train"):
            model.train()

    def _agg(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {
                "n_cases": 0,
                "exact_match": None,
                "prefix_recall": None,
                "prefix_fraction": None,
            }
        return {
            "n_cases": len(rows),
            "exact_match": float(np.mean([r["exact_match"] for r in rows])),
            "prefix_recall": float(np.mean([r["prefix_recall"] for r in rows])),
            "prefix_fraction": float(np.mean([r["prefix_fraction"] for r in rows])),
        }

    groups = sorted({r["group"] for r in results})
    return {
        "status": "MEASURED",
        "n_cases": len(results),
        "exact_match": _agg(results)["exact_match"],
        "prefix_recall": _agg(results)["prefix_recall"],
        "prefix_fraction": _agg(results)["prefix_fraction"],
        "by_group": {g: _agg([r for r in results if r["group"] == g]) for g in groups},
        "repetition_penalty": float(repetition_penalty),
        "max_new_tokens_policy": (
            "max_new_tokens override"
            if max_new_tokens is not None
            else "max(len(gold)+4, 8), capped at 64"
        ),
        "serving_path": "decode.serving_prefill + decode.serving_step (inference_mode)",
        "cases": results,
    }


# ---------------------------------------------------------------------------
# derived continual-learning metrics
# ---------------------------------------------------------------------------
def _get_bpb(points: Mapping[str, Any], stage: str, set_name: str) -> float | None:
    point = points.get(stage)
    if not isinstance(point, Mapping):
        return None
    entry = point.get(set_name)
    if not isinstance(entry, Mapping):
        return None
    if entry.get("status", "MEASURED") != "MEASURED":
        return None
    value = entry.get("bpb")
    if value is None:
        value = entry.get("fact_bpb")
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _get_synth_bpb(
    points: Mapping[str, Any], stage: str, *, group: str | None = None,
    domain: str | None = None,
) -> float | None:
    point = points.get(stage)
    if not isinstance(point, Mapping):
        return None
    entry = point.get("synth_fact_eval")
    if not isinstance(entry, Mapping) or entry.get("status", "MEASURED") != "MEASURED":
        return None
    if domain is not None:
        entry = (entry.get("by_domain") or {}).get(domain)
    elif group is not None:
        entry = (entry.get("by_kind") or {}).get(group)
    if not isinstance(entry, Mapping):
        return None
    value = entry.get("fact_bpb")
    if value is None:
        value = entry.get("bpb")
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _task_derived(
    points: Mapping[str, Any],
    getter,
    *,
    task_order: tuple[str, ...] = ("T1", "T2", "T3"),
) -> dict[str, Any]:
    acquire: dict[str, float | None] = {}
    retain: dict[str, float | None] = {}
    final_stage = f"after_{task_order[-1]}"
    for task in task_order:
        stage_after = f"after_{task}"
        t0 = getter(points, "T0", task)
        after = getter(points, stage_after, task)
        after_final = getter(points, final_stage, task)
        acquire[task] = None if t0 is None or after is None else after - t0
        retain[task] = None if after is None or after_final is None else after_final - after
    retain_values = [v for v in retain.values() if v is not None]
    bwt = float(np.mean(retain_values)) if retain_values else None
    return {"ACQUIRE": acquire, "RETAIN": retain, "BWT": bwt}


def compute_derived_metrics(
    eval_points: Mapping[str, Any],
    *,
    task_order: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """ACQUIRE / RETAIN / NO_REGRESSION / BWT from per-stage eval points.

    Definitions (bpb, lower is better):

    * ``ACQUIRE_i = bpb(T_i_eval after T_i) - bpb(T_i_eval at T0)``
    * ``RETAIN_i  = bpb(T_i_eval after T_final) - bpb(T_i_eval after T_i)``
    * ``NO_REGRESSION = bpb(after T_final) - bpb(T0)`` on ``fw_retain_eval``,
      ``probes_eval`` (eval) and ``probes_eval_shift`` (eval_shift)
    * ``BWT = mean_i RETAIN_i``

    Synthetic-fact ACQUIRE/RETAIN/BWT are reported on the same stage grid
    (overall, by card domain T1/T2/T3, and by query kind).
    """
    order = tuple(task_order) if task_order is not None else ("T1", "T2", "T3")
    final_task = order[-1]
    final_stage = f"after_{final_task}"
    stage_labels = ("T0",) + tuple(f"after_{t}" for t in order)

    def task_getter(points, stage, task):
        return _get_bpb(points, stage, f"{task}_eval")

    tasks = _task_derived(eval_points, task_getter, task_order=order)
    no_regression: dict[str, Any] = {}
    for set_name in ("fw_retain_eval", "probes_eval", "probes_eval_shift"):
        b0 = _get_bpb(eval_points, "T0", set_name)
        b_final = _get_bpb(eval_points, final_stage, set_name)
        no_regression[set_name] = {
            "bpb_T0": b0,
            f"bpb_{final_stage}": b_final,
            "delta_bpb": None if b0 is None or b_final is None else b_final - b0,
            "per_stage": {
                stage: _get_bpb(eval_points, stage, set_name)
                for stage in stage_labels
            },
        }
        if final_stage != "after_T3":
            no_regression[set_name]["bpb_after_T3"] = _get_bpb(
                eval_points, "after_T3", set_name
            )
    # Brief-facing aliases: eval / eval_shift.
    no_regression["eval"] = copy.deepcopy(no_regression["probes_eval"])
    no_regression["eval_shift"] = copy.deepcopy(no_regression["probes_eval_shift"])

    # Synth overall: ACQUIRE_i = after_T_i - T0, RETAIN_i = after_final - after_T_i.
    synth_acq: dict[str, float | None] = {}
    synth_ret: dict[str, float | None] = {}
    for task in order:
        b0 = _get_synth_bpb(eval_points, "T0")
        after = _get_synth_bpb(eval_points, f"after_{task}")
        after_final = _get_synth_bpb(eval_points, final_stage)
        synth_acq[task] = None if b0 is None or after is None else after - b0
        synth_ret[task] = None if after is None or after_final is None else after_final - after
    ret_vals = [v for v in synth_ret.values() if v is not None]
    synth_by_domain: dict[str, Any] = {}
    for domain in ("T1", "T2", "T3"):
        def domain_getter(points, stage, task, _d=domain):
            return _get_synth_bpb(points, stage, domain=_d)
        entry = _task_derived(eval_points, domain_getter, task_order=order)
        synth_by_domain[domain] = entry
    synth_by_kind: dict[str, Any] = {}
    for kind in ("exact_span", "generation"):
        def kind_getter(points, stage, task, _k=kind):
            return _get_synth_bpb(points, stage, group=_k)
        synth_by_kind[kind] = _task_derived(eval_points, kind_getter, task_order=order)

    out = {
        "definitions": {
            "ACQUIRE_i": "bpb(T_i_eval after T_i) - bpb(T_i_eval at T0)",
            "RETAIN_i": f"bpb(T_i_eval after {final_task}) - bpb(T_i_eval after T_i)",
            "NO_REGRESSION": f"bpb(after {final_task}) - bpb(T0) on retention/transfer sets",
            "BWT": "mean_i RETAIN_i",
            "units": "bits per byte (nats/byte / ln 2); lower is better",
        },
        "ACQUIRE": tasks["ACQUIRE"],
        "RETAIN": tasks["RETAIN"],
        "BWT": tasks["BWT"],
        "NO_REGRESSION": no_regression,
        "synth": {
            "ACQUIRE": synth_acq,
            "RETAIN": synth_ret,
            "BWT": float(np.mean(ret_vals)) if ret_vals else None,
            "by_domain": synth_by_domain,
            "by_kind": synth_by_kind,
        },
    }
    if order != ("T1", "T2", "T3"):
        out["task_order"] = list(order)
        out["final_stage"] = final_stage
    return out


__all__ = [
    "ArmLogprobs",
    "DEFAULT_MAX_EVAL_BYTES",
    "DEFAULT_N_SLICES",
    "DEFAULT_SLICE_BYTES",
    "GenerationCase",
    "LN2",
    "NGRAM_TRAIN_BYTES",
    "STAGE_LABELS",
    "bounded_blob",
    "bpb_from_nats",
    "compute_derived_metrics",
    "corpus_sample_bytes",
    "evaluate_ce_sets",
    "evaluate_generation_recall",
    "score_synth_fact_eval",
    "short_domain_prompt_cases",
    "synth_generation_cases",
]
