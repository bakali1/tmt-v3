#!/usr/bin/env python
"""Phase 1a tracer sweep: arms x k x slot length x seeds -> verdict + autopsy.

Plan: TMT-UNIFIED-PLAN.md §8 Phase 1a (synthetic tracer, CPU) and §7.1 ruler 5
(retrieval ruler); D4 (store read path).

What it measures
----------------
For every seed and slot length one compressed life is built from the committed
tracer pieces (:func:`tmt3.train.tracer.run_wake` then
:func:`~tmt3.train.tracer.sleep_cycle`), and every read-path arm
(:data:`tmt3.store.read_path.READ_ARMS`) is measured at every k:

* ``retrieval_recall`` - recall@k of the gold slot, from the retrieval ruler,
  reported SEPARATELY from
* ``end_to_end_recall`` - does the core reproduce the gold fact after the
  retrieved slots are prepended.

The wake + sleep pass is shared across arms and k for one (seed, slot_tokens):
sleep training is the dominant cost and it does not depend on the read arm.
The gate (tests/test_1a_harness.py) pins the shared pipeline's numbers to a
genuine :func:`tmt3.train.tracer.run_trace` call so the sharing can never
silently drift from the tracer.

Controls (the kill criterion compares the best retrieval arm against BOTH)
---------------------------------------------------------------------------
* ``no_store`` - the same core with no prepended context (end-to-end recall).
* raw lexical - exact substring of the query against the stored payloads
  (:func:`tmt3.train.tracer.raw_lexical_recall`), a retrieval-level control.

Kill criterion (§8 Phase 1a): if the best retrieval arm does not beat both
controls the verdict is KILL and the plumbing autopsy is printed (per arm:
gold slot missing, ranked low, budget-dropped, answer wrong, answer ok).

Verdict attribution (1a iteration 2): an arm is only KILLed when the tracer can
answer at all - at least one retrieval arm's end-to-end recall is > 0. When
every retrieval arm answers nothing (as when the tiny core cannot copy from a
prepended slot), the verdict is UNRESOLVED-CORE, never KILL: the kill
criterion would otherwise measure the core's copy ability, not the store. The
plumbing autopsy still prints, since it separates retrieval failures from
answer failures.

Exact comparison semantics (recorded in the artefact):

* beating no-store is strict: an arm tied at 0.0 has demonstrated nothing;
* the raw lexical control is "not worse than" (>=): on the synthetic stream
  every query id occurs verbatim in its own payload, so raw lexical sits at
  the 1.0 ceiling and a strict requirement would be unsatisfiable by
  construction. Both the strict and the non-strict flags are recorded.

Probe quarantine is verified from the actual store and surprise buffer for
every pipeline (probe payloads / fact ids in the store, probe slots in the
surprise buffer, T0 slots in the retrieval index) and the counts travel with
every cell.

While the embedder is the :class:`~tmt3.store.embedding.HashingEmbedder`
stand-in (hash prefixed ``stand-in:``; the default, ``--embedder hashing``),
the dense / hybrid_rrf verdicts are recorded as ``PENDING-D2``: a stand-in
number is a plumbing check, never a D2 measurement. ``--embedder minilm``
runs the D2-locked MiniLM (torch, ``minilm:`` hash) and those verdicts are
decided normally. BM25 and the no-store control are embedder-independent and
may be final either way.

Usage
  python tools/run_1a_tracer.py            # small default sweep (CPU, ~1-2 min)
  python tools/run_1a_tracer.py --quick    # gate-sized sweep
  python tools/run_1a_tracer.py --embedder minilm   # D2-locked MiniLM (torch)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from tmt3.data.synthetic import generate_stream, recall_queries
from tmt3.eval.retrieval import RRF_K, _BM25, _tokenize
from tmt3.store.embedding import HashingEmbedder
from tmt3.store.read_path import READ_ARMS, PackedContext, pack_context
from tmt3.store.slot_store import SlotStore, SurpriseBuffer
from tmt3.train import tracer

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "results" / "1a_tracer.json"

#: Retrieval arms of the sweep (the no-store arm is the control).
RETRIEVAL_ARMS = tuple(arm for arm in READ_ARMS if arm != "no_store")
#: Arms whose numbers depend on the (unlocked) D2 embedder choice.
PENDING_D2_ARMS = ("dense", "hybrid_rrf")
#: k values of the sweep / retrieval ruler.
KS = (1, 4, 8)
#: Slot lengths of the sweep (unified plan §4.2 cap is 64).
SLOT_TOKENS = (32, 64)

#: Outcome labels of the plumbing autopsy.
AUTOPSY_OUTCOMES = (
    "gold_slot_missing",
    "ranked_low",
    "budget_dropped",
    "answer_wrong",
    "answer_ok",
)

TORCH_MISSING_REASON = (
    "torch is not importable: the tracer core cannot run. Install torch or set "
    "TMT_TORCH_SITE to the offline CPU build. Nothing was measured "
    "(UNMEASURED != PASS)."
)


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SweepSettings:
    """One sweep configuration: the grid, the seeds and the stream size."""

    arms: tuple[str, ...] = READ_ARMS
    ks: tuple[int, ...] = KS
    slot_tokens: tuple[int, ...] = SLOT_TOKENS
    seeds: tuple[int, ...] = (0, 1)
    n_steps: int = 256
    probe_rate: float = 0.05
    distractor_rate: float = 0.3
    epochs: int | None = None  # None -> tracer.COPY_EPOCHS
    autopsy: bool = True

    def validate(self) -> None:
        if not self.arms:
            raise ValueError("arms must not be empty")
        for arm in self.arms:
            if arm not in READ_ARMS:
                raise ValueError(f"unknown read arm {arm!r}; known arms: {READ_ARMS}")
        for k in self.ks:
            if isinstance(k, bool) or not isinstance(k, int) or k < 1:
                raise ValueError(f"k must be an int >= 1, got {k!r}")
        for slot in self.slot_tokens:
            if isinstance(slot, bool) or not isinstance(slot, int) or slot < 1:
                raise ValueError(f"slot_tokens must be an int >= 1, got {slot!r}")
        if not self.seeds:
            raise ValueError("at least one seed is required")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"seeds must be unique, got {self.seeds}")
        if self.n_steps < 0:
            raise ValueError(f"n_steps must be >= 0, got {self.n_steps}")
        for name, rate in (("probe_rate", self.probe_rate),
                           ("distractor_rate", self.distractor_rate)):
            if not 0.0 <= float(rate) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {rate!r}")


#: Gate-sized sweep (fast enough for `pytest`): same arms/ks/slot lengths,
#: one seed and a tiny stream. The default sweep keeps both seeds.
QUICK = SweepSettings(n_steps=64, seeds=(0,))
#: Default sweep: both seeds, both slot lengths, a small stream (CPU, a few
#: minutes: the sleep training is shared per seed via the sleep cache).
DEFAULT = SweepSettings()


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def git_sha(root: Path = REPO_ROOT) -> str | None:
    """Current git SHA, or None when git / the repository is not available."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else None


def stream_digest(stream) -> str:
    """Short content hash of a synthetic stream (same fields as the tracer's)."""
    digest = hashlib.sha256()
    for item in stream:
        digest.update(
            repr((item.step, item.kind, item.text, item.fact_id, item.is_probe)).encode("utf-8")
        )
    return digest.hexdigest()[:16]


def build_stream(settings: SweepSettings, seed: int) -> list:
    """The deterministic A/B/C fact stream for one seed."""
    return generate_stream(
        seed=int(seed),
        n_steps=settings.n_steps,
        probe_rate=settings.probe_rate,
        distractor_rate=settings.distractor_rate,
    )


def _jsonable(payload):
    """Recursively convert numpy scalars/arrays so the artefact always dumps."""
    if isinstance(payload, dict):
        return {str(key): _jsonable(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [_jsonable(value) for value in payload]
    if isinstance(payload, np.integer):
        return int(payload)
    if isinstance(payload, np.floating):
        return float(payload)
    if isinstance(payload, np.ndarray):
        return payload.tolist()
    if isinstance(payload, np.bool_):
        return bool(payload)
    return payload


def _summary(values: dict) -> dict:
    """Mean, spread (sample stdev), min/max and per-seed values of one metric."""
    seeds = sorted(values)
    arr = np.asarray([values[seed] for seed in seeds], dtype=np.float64)
    spread = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {
        "mean": float(arr.mean()),
        "spread": spread,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n_seeds": int(len(arr)),
        "per_seed": {str(seed): float(values[seed]) for seed in seeds},
    }


# ---------------------------------------------------------------------------
# one compressed life (wake + sleep shared across arms and k)
# ---------------------------------------------------------------------------
@dataclass
class Pipeline:
    """One (seed, slot_tokens) life: store, core and the wake/sleep bookkeeping."""

    seed: int
    slot_tokens: int
    stream: list
    stream_hash: str
    embedder: object
    core: object
    store: SlotStore
    surprise: SurpriseBuffer
    wake: object
    sleep: dict
    queries: list
    n_queries_total: int
    quarantine: dict

    @property
    def dropped_queries(self) -> int:
        """Queries whose target fact was never stored (probe targets), dropped."""
        return self.n_queries_total - len(self.queries)


def verify_quarantine(stream, store, surprise, wake) -> dict:
    """Check the probe / T0 quarantine against the real store and surprise buffer.

    Returns counts, with ``clean`` True only when every invariant holds:
    no probe fact reached the store, no probe text reached the surprise
    buffer, and no T0 slot is in the retrieval index.
    """
    probe_items = [item for item in stream if item.kind == "fact" and item.is_probe]
    probe_ids = {item.fact_id for item in probe_items if item.fact_id}
    probe_texts = [item.text for item in probe_items]

    records = [store.get_record(sid) for sid, _ in store.iter_payloads(retrievable_only=False)]
    retrievable_ids = {sid for sid, _ in store.iter_payloads(retrievable_only=True)}
    stored_fact_ids = {rec.provenance.get("fact_id") for rec in records}
    stored_payloads = [rec.payload_raw_text for rec in records]

    leaked_ids = sorted(probe_ids & stored_fact_ids)
    leaked_texts = [
        text for text in stored_payloads if any(probe in text for probe in probe_texts)
    ]

    surprise_ids = {sid for sid, _ in surprise.items()}
    surprise_probe_hits = 0
    surprise_non_t1 = 0
    for sid in surprise_ids:
        record = store.get_record(sid)
        if record.trust_tier != "T1" or record.role == "assistant_unverified":
            surprise_non_t1 += 1
        if any(probe in record.payload_raw_text for probe in probe_texts):
            surprise_probe_hits += 1

    t0_ids = {rec.slot_id for rec in records if rec.trust_tier == "T0"}
    t0_retrievable = len(t0_ids & retrievable_ids)

    return {
        "probe_facts": len(probe_items),
        "probe_skipped_at_wake": int(wake.probe_skipped),
        "probe_fact_ids_in_store": len(leaked_ids),
        "probe_payloads_in_store": len(leaked_texts),
        "probe_slots_in_surprise": surprise_probe_hits,
        "t0_slots": len(t0_ids),
        "t0_slots_retrievable": t0_retrievable,
        "surprise_entries": len(surprise_ids),
        "surprise_entries_non_t1": surprise_non_t1,
        "store_slots": len(store),
        "store_slots_retrievable": len(retrievable_ids),
        "clean": bool(
            not leaked_ids
            and not leaked_texts
            and not surprise_probe_hits
            and not surprise_non_t1
            and not t0_retrievable
            and int(wake.probe_skipped) == len(probe_items)
        ),
    }


def build_pipeline(seed: int, slot_tokens: int, settings: SweepSettings, embedder,
                   sleep_cache: dict | None = None) -> Pipeline:
    """WAKE + SLEEP once for one (seed, slot_tokens); the arms only change EVAL.

    Sleep depends only on (copy pool, epochs, seed), and the pool is usually
    identical across slot lengths (facts are short), so ``sleep_cache`` (keyed
    by (seed, epochs, pool)) reuses the trained weights instead of retraining
    the same life. Wake still runs per pipeline with a fresh core.
    """
    stream = build_stream(settings, seed)
    stream_hash = stream_digest(stream)
    core = tracer.TinyByteCore(seed=int(seed))
    store = SlotStore()
    surprise = SurpriseBuffer()
    wake = tracer.run_wake(
        stream,
        store=store,
        surprise=surprise,
        core=core,
        embedder=embedder,
        slot_tokens=int(slot_tokens),
        stream_hash=stream_hash,
    )
    epochs = tracer.COPY_EPOCHS if settings.epochs is None else int(settings.epochs)
    pool = tracer.copy_pool(wake.written)
    cache_key = (int(seed), epochs, tuple(pool))
    if sleep_cache is not None and cache_key in sleep_cache:
        core.net.load_state_dict(sleep_cache[cache_key])
        sleep = {"n_backlog": len(tracer.sleep_backlog(wake.written)),
                 "n_copy_facts": len(pool), "epochs": epochs, "examples": None,
                 "steps": 0, "final_loss": None, "mean_loss": None,
                 "cached": True}
    else:
        sleep = tracer.sleep_cycle(core, wake.written, epochs=epochs, seed=int(seed))
        if sleep_cache is not None:
            sleep_cache[cache_key] = {
                key: value.detach().clone() for key, value in core.net.state_dict().items()
            }
    all_queries = recall_queries(stream)
    queries = [query for query in all_queries if query.fact_id in wake.fact_slots]
    quarantine = verify_quarantine(stream, store, surprise, wake)
    return Pipeline(
        seed=int(seed),
        slot_tokens=int(slot_tokens),
        stream=stream,
        stream_hash=stream_hash,
        embedder=embedder,
        core=core,
        store=store,
        surprise=surprise,
        wake=wake,
        sleep=sleep,
        queries=queries,
        n_queries_total=len(all_queries),
        quarantine=quarantine,
    )


# ---------------------------------------------------------------------------
# one cell (arm, k, slot_tokens) on a pipeline: the tracer's measurement
# ---------------------------------------------------------------------------
def measure_cell(pipeline: Pipeline, arm: str, k: int, ruler_recall: dict) -> tracer.TraceResult:
    """EVAL one arm at one k on a pipeline; same numbers as ``run_trace``.

    ``ruler_recall`` is the retrieval ruler's per-k dict, computed once per
    (pipeline, arm) because it does not depend on the packing k. The prepended
    context is budgeted to the core window exactly like the tracer does
    (:func:`tmt3.train.tracer.fit_context_to_window`): highest-ranked slots
    kept whole, lowest-ranked dropped whole, never a partial slot.
    """
    k = int(k)
    prepended = {"slots": 0, "dropped": 0}

    def context_for(query):
        if arm == "no_store":
            packed = PackedContext(text="", slots=[], n_tokens=0, arm=arm)
        else:
            packed = pack_context(
                pipeline.store,
                query.fact_id,
                pipeline.embedder.encode(query.fact_id),
                arm=arm,
                k=k,
                slot_tokens=pipeline.slot_tokens,
            )
        context, kept, dropped = tracer.fit_context_to_window(
            pipeline.store,
            packed,
            tail=f"{query.fact_id}{tracer.QUERY_PROMPT.format(fact_id=query.fact_id)}",
            max_len=pipeline.core.config["max_len"],
            reserve=len(query.gold_text.encode("utf-8")),
        )
        prepended["slots"] += len(kept)
        prepended["dropped"] += len(dropped)
        return context

    end_to_end = tracer.end_to_end_recall(pipeline.core, pipeline.queries, context_for)
    no_store = tracer.end_to_end_recall(
        pipeline.core,
        pipeline.queries,
        lambda query: tracer.QUERY_PROMPT.format(fact_id=query.fact_id),
    )
    lexical = tracer.raw_lexical_recall(
        pipeline.wake.written,
        pipeline.queries,
        fact_slots=pipeline.wake.fact_slots,
        k=k,
    )
    embedder_hash = str(pipeline.embedder.encoder_version_hash)
    stand_in = embedder_hash.startswith("stand-in:")
    return tracer.TraceResult(
        arm=arm,
        k=k,
        slot_tokens=pipeline.slot_tokens,
        retrieval_recall=dict(ruler_recall),
        end_to_end_recall=end_to_end,
        no_store_recall=no_store,
        raw_lexical_recall=lexical,
        n_params=pipeline.core.n_params,
        notes={
            "seed": pipeline.seed,
            "embedder": embedder_hash,
            "retrieval_verdict": "PENDING-D2" if stand_in else "D2-LOCKED",
            "core": {**pipeline.core.config, "n_params": pipeline.core.n_params},
            "sleep": dict(pipeline.sleep),
            "stream_hash": pipeline.stream_hash,
            "n_queries": len(pipeline.queries),
            "n_queries_dropped": pipeline.dropped_queries,
            "n_slots": len(pipeline.store),
            "n_facts": pipeline.wake.n_facts,
            "n_distractors": pipeline.wake.n_distractors,
            "n_probes_skipped": pipeline.wake.probe_skipped,
            "n_t0_outputs": len(pipeline.wake.query_outputs),
            "prepended_slots_total": prepended["slots"],
            "dropped_slots_total": prepended["dropped"],
            "window_bytes": pipeline.core.config["max_len"],
            "raw_lexical_k": k,
            "query_prompt": tracer.QUERY_PROMPT.format(fact_id="<fact_id>"),
            "retrieval_ks": list(tracer.DEFAULT_KS),
            "wake_sleep_shared": True,
        },
    )


def sweep_cells(settings: SweepSettings, embedder) -> tuple[dict, dict]:
    """Every (arm, k, slot_tokens) x seed cell; returns (results, pipelines)."""
    results: dict = {}
    pipelines: dict = {}
    sleep_cache: dict = {}
    for seed in settings.seeds:
        for slot_tokens in settings.slot_tokens:
            pipeline = build_pipeline(seed, slot_tokens, settings, embedder,
                                      sleep_cache=sleep_cache)
            pipelines[(int(seed), int(slot_tokens))] = pipeline
            ruler = {
                arm: tracer.retrieval_recall(
                    pipeline.wake.written,
                    pipeline.queries,
                    pipeline.embedder,
                    arm=arm,
                    fact_slots=pipeline.wake.fact_slots,
                    ks=tracer.DEFAULT_KS,
                )
                for arm in settings.arms
            }
            for arm in settings.arms:
                for k in settings.ks:
                    result = measure_cell(pipeline, arm, k, ruler[arm])
                    results.setdefault((arm, int(k), int(slot_tokens)), {})[
                        int(seed)
                    ] = result
    return results, pipelines


# ---------------------------------------------------------------------------
# aggregation + verdict
# ---------------------------------------------------------------------------
def control_flags(row: dict, no_store_row: dict | None) -> tuple:
    """(beats_no_store, beats_raw_lexical, passes) for one cell row.

    Strict against no-store; the raw lexical control is "not worse than"
    (>=) because it sits at the 1.0 ceiling on this stream by construction.
    """
    if row["arm"] == "no_store" or no_store_row is None:
        return None, None, False
    beats_no_store = bool(
        row["end_to_end_recall"]["mean"] > no_store_row["end_to_end_recall"]["mean"]
    )
    beats_raw_lexical = bool(
        row["retrieval_recall"]["mean"] >= row["raw_lexical_recall"]["mean"]
    )
    return beats_no_store, beats_raw_lexical, beats_no_store and beats_raw_lexical


def summarize_cells(results: dict, quarantine: dict | None = None) -> list[dict]:
    """Seed mean/spread per cell plus the control flags.

    ``quarantine`` maps (seed, slot_tokens) -> the pipeline's quarantine
    counts; each cell carries the counts of every seed it was measured on.
    """
    rows: list[dict] = []
    for (arm, k, slot), per_seed in sorted(
        results.items(), key=lambda item: (item[0][1], item[0][2], READ_ARMS.index(item[0][0]))
    ):
        first = per_seed[sorted(per_seed)[0]]
        seeds = sorted(per_seed)
        rows.append(
            {
                "arm": arm,
                "k": k,
                "slot_tokens": slot,
                "seeds": seeds,
                "retrieval_recall": _summary(
                    {seed: res.retrieval_recall.get(k, 0.0) for seed, res in per_seed.items()}
                ),
                "retrieval_recall_all_k": {
                    str(kk): _summary(
                        {seed: res.retrieval_recall.get(kk, 0.0)
                         for seed, res in per_seed.items()}
                    )
                    for kk in tracer.DEFAULT_KS
                },
                "end_to_end_recall": _summary(
                    {seed: res.end_to_end_recall for seed, res in per_seed.items()}
                ),
                "no_store_recall": _summary(
                    {seed: res.no_store_recall for seed, res in per_seed.items()}
                ),
                "raw_lexical_recall": _summary(
                    {seed: res.raw_lexical_recall for seed, res in per_seed.items()}
                ),
                "n_params": first.n_params,
                "quarantine": {
                    str(seed): quarantine[(seed, slot)]
                    for seed in seeds
                    if quarantine is not None and (seed, slot) in quarantine
                },
                "notes": first.notes,
            }
        )
    by_cell: dict = {}
    for row in rows:
        by_cell.setdefault((row["k"], row["slot_tokens"]), {})[row["arm"]] = row
    for arms in by_cell.values():
        control = arms.get("no_store")
        for row in arms.values():
            beats_no_store, beats_raw, passes = control_flags(row, control)
            row["beats_no_store"] = beats_no_store
            row["beats_raw_lexical"] = beats_raw
            row["beats_raw_lexical_strict"] = (
                None
                if row["arm"] == "no_store"
                else bool(
                    row["retrieval_recall"]["mean"] > row["raw_lexical_recall"]["mean"]
                )
            )
            row["passes_controls"] = passes
    return rows


def arm_verdict(arm: str, passes: bool, stand_in: bool, core_can_answer: bool = True) -> str:
    """Per-arm verdict.

    ``no_store`` is the control; ``dense``/``hybrid_rrf`` are PENDING-D2 while
    the stand-in embedder is in use; an arm that fails is only KILLed when the
    tracer can answer at all (``core_can_answer``), otherwise UNRESOLVED-CORE.
    """
    if arm == "no_store":
        return "CONTROL"
    if stand_in and arm in PENDING_D2_ARMS:
        return "PENDING-D2"
    if passes:
        return "CONTINUE"
    if not core_can_answer:
        return "UNRESOLVED-CORE"
    return "KILL"


def core_can_answer(rows: list[dict]) -> bool:
    """Whether any retrieval arm answered anything: end-to-end recall > 0."""
    return any(
        row["end_to_end_recall"]["mean"] > 0.0
        for row in rows
        if row["arm"] != "no_store"
    )


def decide_verdict(rows: list[dict], embedder_hash: str, quarantine_ok: bool = True) -> dict:
    """Apply the §8 Phase 1a kill criterion to summarized cells.

    Pure function over the cell summaries (no model, no store): the gate
    exercises it with synthetic rows.
    """
    embedder_hash = str(embedder_hash)
    stand_in = embedder_hash.startswith("stand-in:")
    by_cell: dict = {}
    for row in rows:
        by_cell.setdefault((int(row["k"]), int(row["slot_tokens"])), {})[row["arm"]] = row

    cell_verdicts: list[dict] = []
    for (k, slot), arms in sorted(by_cell.items()):
        control = arms.get("no_store")
        candidates = [arm for arm in RETRIEVAL_ARMS if arm in arms]
        if control is None or not candidates:
            cell_verdicts.append(
                {
                    "k": k,
                    "slot_tokens": slot,
                    "status": "INCOMPLETE",
                    "reason": "the no-store control or a retrieval arm is missing",
                    "best_arm": None,
                    "best_arm_passes": False,
                    "passing_arms": [],
                }
            )
            continue
        flags = {arm: control_flags(arms[arm], control) for arm in candidates}
        passing = [arm for arm in candidates if flags[arm][2]]
        best = max(
            candidates,
            key=lambda arm: (
                arms[arm]["end_to_end_recall"]["mean"],
                arms[arm]["retrieval_recall"]["mean"],
                -RETRIEVAL_ARMS.index(arm),
            ),
        )
        cell_verdicts.append(
            {
                "k": k,
                "slot_tokens": slot,
                "status": "OK",
                "best_arm": best,
                "best_arm_passes": flags[best][2],
                "passing_arms": passing,
                "no_store_end_to_end": control["end_to_end_recall"]["mean"],
                "raw_lexical": arms[best]["raw_lexical_recall"]["mean"],
                "raw_lexical_at_ceiling": bool(
                    arms[best]["raw_lexical_recall"]["mean"] >= 1.0
                ),
                "controls": {
                    arm: {
                        "beats_no_store": flags[arm][0],
                        "beats_raw_lexical": flags[arm][1],
                        "passes": flags[arm][2],
                    }
                    for arm in candidates
                },
            }
        )

    per_arm = {}
    answered = core_can_answer(rows)
    measured_arms = [arm for arm in READ_ARMS if any(row["arm"] == arm for row in rows)]
    for arm in measured_arms:
        passes = any(arm in cell["passing_arms"] for cell in cell_verdicts)
        verdict = arm_verdict(arm, passes, stand_in, core_can_answer=answered)
        if verdict == "CONTROL":
            reason = "baseline control: no retrieval by construction"
        elif verdict == "PENDING-D2":
            reason = (
                "stand-in embedder in use: D2 is not locked, so this arm's "
                "numbers are plumbing checks, never a D2 measurement"
            )
        elif verdict == "CONTINUE":
            reason = "beat both controls in at least one cell"
        elif verdict == "UNRESOLVED-CORE":
            reason = (
                "no retrieval arm answered anything (end-to-end recall 0 "
                "everywhere): the core cannot copy from the prepended context, "
                "so the kill criterion is unmeasurable - not a store failure"
            )
        else:
            reason = "did not beat both controls in any cell"
        per_arm[arm] = {
            "verdict": verdict,
            "reason": reason,
            "passes_any_cell": bool(passes),
        }

    passing_final = [
        (arm, cell["k"], cell["slot_tokens"])
        for cell in cell_verdicts
        for arm in cell["passing_arms"]
        if per_arm[arm]["verdict"] not in ("PENDING-D2", "CONTROL")
    ]
    passing_pending = [
        (arm, cell["k"], cell["slot_tokens"])
        for cell in cell_verdicts
        for arm in cell["passing_arms"]
        if per_arm[arm]["verdict"] == "PENDING-D2"
    ]

    if not quarantine_ok:
        verdict = "KILL"
        reason = (
            "probe quarantine violated: probe facts reached the store or the "
            "surprise buffer (see quarantine counts) - the measurements are invalid"
        )
    elif passing_final:
        arm, k, slot = passing_final[0]
        verdict = "CONTINUE"
        reason = f"retrieval arm {arm!r} beat both controls at k={k}, slot_tokens={slot}"
    elif passing_pending:
        arm, k, slot = passing_pending[0]
        verdict = "PENDING-D2"
        reason = (
            f"retrieval arm {arm!r} beat both controls at k={k}, slot_tokens={slot}, "
            "but its numbers depend on the unlocked D2 embedder (stand-in in use)"
        )
    elif not answered:
        verdict = "UNRESOLVED-CORE"
        reason = (
            "no retrieval arm answered anything (end-to-end recall 0 everywhere, "
            "even where retrieval recall is high): the tiny core cannot copy from "
            "the prepended context, so the Phase-1a kill criterion is measurably "
            "about the core, not the store - do not KILL the store on this run"
        )
    elif stand_in:
        verdict = "PENDING-D2"
        reason = (
            "no retrieval arm beat both controls yet; dense/hybrid_rrf cannot be "
            "judged with the stand-in embedder (D2 not locked)"
        )
    else:
        verdict = "KILL"
        reason = (
            "no retrieval arm beat both the no-store arm and the raw lexical "
            "lookup in any cell"
        )
    return {
        "verdict": verdict,
        "reason": reason,
        "stand_in": stand_in,
        "embedder": embedder_hash,
        "core_can_answer": bool(answered),
        "per_arm": per_arm,
        "cells": cell_verdicts,
        "passing_final": passing_final,
        "passing_pending": passing_pending,
        "criterion": (
            "pass = end_to_end_recall > no-store end_to_end_recall (strict) and "
            "retrieval_recall@k >= raw lexical recall@k (non-strict: the raw "
            "lexical control sits at the 1.0 ceiling by construction); the plan's "
            "'best retrieval arm' is recorded per cell, and any passing arm is "
            "treated as a constructive proof for the overall verdict. KILL "
            "requires that at least one retrieval arm answered (end-to-end "
            "recall > 0); otherwise the verdict is UNRESOLVED-CORE."
        ),
    }


# ---------------------------------------------------------------------------
# plumbing autopsy
# ---------------------------------------------------------------------------
def _full_rankings(pipeline: Pipeline, query, payloads: list[tuple[int, str]]) -> dict:
    """1-based rank of every retrievable slot under each arm's full ranking."""
    if not payloads:
        return {"dense": {}, "bm25": {}, "hybrid_rrf": {}}
    ids = [sid for sid, _ in payloads]
    texts = [text for _, text in payloads]
    query_vector = np.asarray(pipeline.embedder.encode(query.fact_id), dtype=np.float64)
    dense_hits = pipeline.store.query(query_vector.tolist(), k=len(payloads))
    dense_order = [hit.slot_id for hit in dense_hits]
    scorer = _BM25([_tokenize(text) for text in texts])
    scores = scorer.scores(_tokenize(query.fact_id))
    bm_order = [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-float(scores[i]), ids[i]))]
    dense_rank = {sid: rank for rank, sid in enumerate(dense_order, start=1)}
    bm_rank = {sid: rank for rank, sid in enumerate(bm_order, start=1)}
    fused: dict = {}
    for sid in set(dense_rank) | set(bm_rank):
        score = 0.0
        if sid in dense_rank:
            score += 1.0 / (RRF_K + dense_rank[sid])
        if sid in bm_rank:
            score += 1.0 / (RRF_K + bm_rank[sid])
        fused[sid] = score
    rrf_order = sorted(fused, key=lambda sid: (-fused[sid], sid))
    rrf_rank = {sid: rank for rank, sid in enumerate(rrf_order, start=1)}
    return {"dense": dense_rank, "bm25": bm_rank, "hybrid_rrf": rrf_rank}


def run_autopsy(
    pipeline: Pipeline, k: int, slot_tokens: int, arms=RETRIEVAL_ARMS
) -> dict:
    """Per query, per arm: where retrieval failed - missing / ranked low / answer wrong."""
    payloads = list(pipeline.store.iter_payloads(retrievable_only=True))
    retrievable = {sid for sid, _ in payloads}
    counts = {arm: Counter() for arm in arms}
    ranks: dict = {arm: [] for arm in arms}
    per_query: list[dict] = []
    for query in pipeline.queries:
        gold = next(
            (sid for sid in pipeline.wake.fact_slots.get(query.fact_id, []) if sid in retrievable),
            None,
        )
        row = {"fact_id": query.fact_id, "gold_slot": gold, "arms": {}}
        if gold is None:
            for arm in arms:
                counts[arm]["gold_slot_missing"] += 1
            per_query.append(row)
            continue
        full = _full_rankings(pipeline, query, payloads)
        for arm in arms:
            packed = pack_context(
                pipeline.store,
                query.fact_id,
                pipeline.embedder.encode(query.fact_id),
                arm=arm,
                k=int(k),
                slot_tokens=int(slot_tokens),
            )
            context, kept, dropped = tracer.fit_context_to_window(
                pipeline.store,
                packed,
                tail=f"{query.fact_id}{tracer.QUERY_PROMPT.format(fact_id=query.fact_id)}",
                max_len=pipeline.core.config["max_len"],
                reserve=len(query.gold_text.encode("utf-8")),
            )
            rank = full.get(arm, {}).get(gold)
            answered = pipeline.core.answers(context, query.gold_text)
            if rank is None or rank > k:
                outcome = "ranked_low"
            elif gold not in kept:
                outcome = "budget_dropped"
            elif not answered:
                outcome = "answer_wrong"
            else:
                outcome = "answer_ok"
            counts[arm][outcome] += 1
            if rank is not None:
                ranks[arm].append(rank)
            row["arms"][arm] = {
                "rank": rank,
                "packed": gold in kept,
                "dropped_by_window": len(dropped),
                "answered": answered,
                "outcome": outcome,
            }
        per_query.append(row)
    return {
        "seed": pipeline.seed,
        "k": int(k),
        "slot_tokens": int(slot_tokens),
        "n_eval_queries": len(pipeline.queries),
        "n_queries_dropped_no_gold": pipeline.dropped_queries,
        "arms": {
            arm: {
                **{name: counts[arm].get(name, 0) for name in AUTOPSY_OUTCOMES},
                "mean_gold_rank": float(np.mean(ranks[arm])) if ranks[arm] else None,
            }
            for arm in arms
        },
        "per_query": per_query,
    }


def pick_autopsy_cell(rows: list[dict], decision: dict) -> tuple:
    """(k, slot_tokens, arm): a passing cell if one exists, else the best e2e cell."""
    passing = [cell for cell in decision["cells"] if cell["passing_arms"]]
    if passing:
        cell = passing[0]
        return cell["k"], cell["slot_tokens"], cell["passing_arms"][0]
    best = max(
        (row for row in rows if row["arm"] != "no_store"),
        key=lambda row: (row["end_to_end_recall"]["mean"], row["retrieval_recall"]["mean"]),
    )
    return best["k"], best["slot_tokens"], best["arm"]


# ---------------------------------------------------------------------------
# provenance + artefact
# ---------------------------------------------------------------------------
def build_provenance(settings: SweepSettings, embedder, pipelines: dict | None = None) -> dict:
    """Run identity: git SHA (if available), seeds, sizes, embedder hash."""
    sha = git_sha()
    provenance = {
        "git_sha": sha,
        "git_sha_available": sha is not None,
        "embedder": str(embedder.encoder_version_hash),
        "embedder_class": type(embedder).__name__,
        "embedder_dim": getattr(embedder, "dim", None),
        "embedder_is_stand_in": str(embedder.encoder_version_hash).startswith("stand-in:"),
        "seeds": list(settings.seeds),
        "grid": {
            "arms": list(settings.arms),
            "ks": list(settings.ks),
            "slot_tokens": list(settings.slot_tokens),
        },
        "stream": {
            "generator": "tmt3.data.synthetic.generate_stream",
            "n_steps": settings.n_steps,
            "probe_rate": settings.probe_rate,
            "distractor_rate": settings.distractor_rate,
            "stream_hashes": {},
        },
        "sleep_epochs": (
            tracer.COPY_EPOCHS if settings.epochs is None else int(settings.epochs)
        ),
        "environment": {
            "python": platform.python_version(),
            "torch": getattr(tracer.torch, "__version__", None),
            "host": platform.node(),
            "platform": platform.platform(),
        },
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if pipelines:
        for (seed, _slot), pipeline in sorted(pipelines.items()):
            provenance["stream"]["stream_hashes"].setdefault(str(seed), pipeline.stream_hash)
        provenance["sizes"] = [
            {
                "seed": pipeline.seed,
                "slot_tokens": pipeline.slot_tokens,
                "stream_hash": pipeline.stream_hash,
                "n_slots": len(pipeline.store),
                "n_facts": pipeline.wake.n_facts,
                "n_distractors": pipeline.wake.n_distractors,
                "n_probes": pipeline.wake.probe_skipped,
                "n_t0_outputs": len(pipeline.wake.query_outputs),
                "n_queries": len(pipeline.queries),
                "n_queries_dropped": pipeline.dropped_queries,
                "sleep_steps": pipeline.sleep.get("steps"),
                "core_params": pipeline.core.n_params,
            }
            for pipeline in pipelines.values()
        ]
    return provenance


def write_artifact(artifact: dict, path: Path) -> Path:
    """Write the JSON artefact (atomic replace). results/*.json is gitignored."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_jsonable(artifact), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def select_embedder(name: str):
    """The addressing embedder for the sweep: the stand-in (default) or MiniLM.

    ``hashing`` is the plumbing stand-in (dense/hybrid verdicts stay
    PENDING-D2); ``minilm`` is the D2-locked MiniLM, which needs torch.
    """
    if name == "hashing":
        return HashingEmbedder()
    if name == "minilm":
        from tmt3.store.minilm import MinilmEmbedder

        return MinilmEmbedder()
    raise ValueError(f"unknown embedder {name!r}; expected 'hashing' or 'minilm'")


def run_sweep(settings: SweepSettings | None = None, embedder=None) -> dict:
    """Run the whole grid and return the JSON-ready artefact.

    torch absent is a reported PENDING, never a crash: the artifact carries
    ``verdict='PENDING'`` and a ``pending_reason``.
    """
    settings = DEFAULT if settings is None else settings
    settings.validate()
    embedder = HashingEmbedder() if embedder is None else embedder
    embedder_hash = str(embedder.encoder_version_hash)
    mode = "quick" if settings == QUICK else ("default" if settings == DEFAULT else "custom")

    if tracer.torch is None:
        provenance = build_provenance(settings, embedder)
        return {
            "tool": "run_1a_tracer",
            "plan": "TMT-UNIFIED-PLAN.md §8 Phase 1a + §7.1 ruler 5",
            "mode": mode,
            "date": provenance["timestamp_utc"],
            "provenance": provenance,
            "verdict": "PENDING",
            "verdict_reason": TORCH_MISSING_REASON,
            "pending_reason": TORCH_MISSING_REASON,
            "per_arm": {
                arm: {"verdict": "PENDING", "reason": TORCH_MISSING_REASON}
                for arm in settings.arms
            },
            "cells": [],
            "quarantine": {},
            "quarantine_ok": None,
            "autopsy": None,
        }

    results, pipelines = sweep_cells(settings, embedder)
    quarantine_by_pipeline = {
        (seed, slot_tokens): dict(pipeline.quarantine)
        for (seed, slot_tokens), pipeline in sorted(pipelines.items())
    }
    rows = summarize_cells(results, quarantine_by_pipeline)
    quarantine = {
        f"{seed}/{slot_tokens}": counts
        for (seed, slot_tokens), counts in quarantine_by_pipeline.items()
    }
    quarantine_ok = all(pipeline.quarantine["clean"] for pipeline in pipelines.values())
    decision = decide_verdict(rows, embedder_hash, quarantine_ok=quarantine_ok)

    autopsy = None
    if settings.autopsy:
        k, slot_tokens, _arm = pick_autopsy_cell(rows, decision)
        pipeline = pipelines[(settings.seeds[0], slot_tokens)]
        autopsy = run_autopsy(pipeline, k, slot_tokens)

    provenance = build_provenance(settings, embedder, pipelines)
    return {
        "tool": "run_1a_tracer",
        "plan": "TMT-UNIFIED-PLAN.md §8 Phase 1a + §7.1 ruler 5",
        "mode": mode,
        "date": provenance["timestamp_utc"],
        "provenance": provenance,
        "verdict": decision["verdict"],
        "verdict_reason": decision["reason"],
        "pending_reason": None,
        "core_can_answer": decision["core_can_answer"],
        "per_arm": decision["per_arm"],
        "kill_criterion": {
            "rule": (
                "§8 Phase 1a: if the best retrieval arm does not beat no-store AND "
                "raw lexical lookup (probes quarantined) -> KILL + plumbing autopsy. "
                "KILL only when at least one retrieval arm answered (end-to-end "
                "recall > 0); otherwise UNRESOLVED-CORE."
            ),
            "criterion": decision["criterion"],
            "core_can_answer": decision["core_can_answer"],
            "cells": decision["cells"],
            "passing_final": decision["passing_final"],
            "passing_pending": decision["passing_pending"],
        },
        "quarantine": quarantine,
        "quarantine_ok": quarantine_ok,
        "cells": rows,
        "autopsy": autopsy,
    }


# ---------------------------------------------------------------------------
# printing
# ---------------------------------------------------------------------------
def _fmt(summary: dict) -> str:
    return f"{summary['mean']:.3f}±{summary['spread']:.3f}"


def format_table(rows: list[dict]) -> str:
    """Compact one-line-per-cell table (mean±spread over seeds)."""
    if not rows:
        return "(no cells measured)"
    header = (
        f"{'arm':<10} {'k':>2} {'slot':>4} {'recall@k':>15} {'end-to-end':>15} "
        f"{'no-store':>9} {'raw-lex':>9}  controls"
    )
    lines = [header]
    for row in rows:
        if row["arm"] == "no_store":
            mark = "control"
        elif row["passes_controls"]:
            mark = "PASS"
        elif row["passes_controls"] is None:
            mark = "-"
        else:
            fails = []
            if not row["beats_no_store"]:
                fails.append("e2e<=no-store")
            if not row["beats_raw_lexical"]:
                fails.append("recall<raw-lex")
            mark = "fail:" + ",".join(fails)
        lines.append(
            f"{row['arm']:<10} {row['k']:>2} {row['slot_tokens']:>4} "
            f"{_fmt(row['retrieval_recall']):>15} {_fmt(row['end_to_end_recall']):>15} "
            f"{_fmt(row['no_store_recall']):>9} {_fmt(row['raw_lexical_recall']):>9}  {mark}"
        )
    return "\n".join(lines)


def format_verdict(artifact: dict) -> str:
    """Verdict lines + (on KILL / PENDING-D2) the plumbing autopsy."""
    lines = ["", "=== verdict (unified plan §8 Phase 1a kill criterion) ==="]
    lines.append(f"OVERALL: {artifact['verdict']} - {artifact['verdict_reason']}")
    for arm, info in artifact["per_arm"].items():
        lines.append(f"  {arm:<10} {info['verdict']:<10} {info.get('reason', '')}")
    autopsy = artifact.get("autopsy")
    if autopsy and artifact["verdict"] != "CONTINUE":
        lines.append("")
        lines.append(
            "--- plumbing autopsy (seed {seed}, k={k}, slot_tokens={slot}) ---".format(
                seed=autopsy["seed"], k=autopsy["k"], slot=autopsy["slot_tokens"]
            )
        )
        lines.append(
            f"  eval queries: {autopsy['n_eval_queries']} "
            f"(dropped, no gold stored: {autopsy['n_queries_dropped_no_gold']})"
        )
        lines.append(
            f"  {'arm':<10} {'missing':>7} {'low':>4} {'budget':>6} "
            f"{'wrong':>5} {'ok':>3} {'mean rank':>9}"
        )
        for arm, counts in autopsy["arms"].items():
            rank = counts["mean_gold_rank"]
            lines.append(
                f"  {arm:<10} {counts['gold_slot_missing']:>7} {counts['ranked_low']:>4} "
                f"{counts['budget_dropped']:>6} {counts['answer_wrong']:>5} "
                f"{counts['answer_ok']:>3} {('-' if rank is None else f'{rank:.1f}'):>9}"
            )
        lines.append(
            "  where retrieval failed: missing = gold slot not stored/retrievable, "
            "low = gold ranked below k, budget = gold in top-k but dropped by the "
            "token budget, wrong = gold prepended but the answer was wrong"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="gate-sized sweep")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--no-autopsy", action="store_true")
    parser.add_argument("--no-write", action="store_true", help="do not write the artefact")
    parser.add_argument("--json", action="store_true", help="also print the full JSON")
    parser.add_argument(
        "--embedder",
        choices=("hashing", "minilm"),
        default="hashing",
        help=(
            "addressing embedder: 'hashing' is the stand-in (default; dense/hybrid "
            "verdicts stay PENDING-D2) and 'minilm' is the D2-locked MiniLM "
            "(torch; verdicts are final)"
        ),
    )
    args = parser.parse_args(argv)

    settings = QUICK if args.quick else DEFAULT
    overrides = {}
    if args.seeds:
        overrides["seeds"] = tuple(args.seeds)
    if args.n_steps is not None:
        overrides["n_steps"] = args.n_steps
    if args.no_autopsy:
        overrides["autopsy"] = False
    if overrides:
        settings = replace(settings, **overrides)

    embedder = None
    if args.embedder != "hashing":
        embedder = select_embedder(args.embedder)
    artifact = run_sweep(settings, embedder=embedder)
    print(format_table(artifact["cells"]))
    print(format_verdict(artifact))

    if artifact["verdict"] == "PENDING":
        print(artifact["pending_reason"], file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(_jsonable(artifact), indent=2))
    if not args.no_write:
        write_artifact(artifact, args.out)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
