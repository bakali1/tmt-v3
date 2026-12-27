#!/usr/bin/env python3
"""Opt-in 0-CU Phase 5 prototype helpers and causal router benchmark.

Standalone stdlib-only module (no torch/numpy required, does NOT alter any
production default in ``src/tmt3/`` or ``tools/run_phase35_upcycle.py``).

Provides three reusable Phase 5 building blocks:
1. Non-overlapping ``n >= 16`` CE-slice generator & validator addressing
   Issue #20 (enforces ``len(raw) >= n_slices * (slice_bytes + 1) + slice_bytes``
   and pairwise half-open byte-interval disjointness plus optional train check).
2. Multi-prefix (``64, 128, 256, 512, 1024``) causal routing evaluation harness
   and summary loader for ``docs/diagnostics/adr0006_router_anatomy.json``.
3. Opt-in replay-slot exclusion helper (``select_freeze_slot_excluding_replay``)
   preventing the Batch 1 ``s2`` premature ``slot 1`` freeze failure mode.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_PREFIX_LENS: tuple[int, ...] = (64, 128, 256, 512, 1024)
DEFAULT_REPLAY_SOURCES: tuple[str, ...] = ("fw_replay", "synth")
DEFAULT_PHASE5_MIN_SLICES = 16


# ---------------------------------------------------------------------------
# 1. Non-overlapping slice generator & validator (Issue #20)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SliceSpan:
    """One half-open byte span ``[start, start + slice_bytes + 1)``."""

    domain: str
    start: int
    end: int  # exclusive: start + slice_bytes + 1
    data: bytes


def min_disjoint_bytes(n_slices: int, slice_bytes: int) -> int:
    """Return the exact minimum blob length for strictly disjoint slices.

    Each slice covers ``slice_bytes + 1`` bytes (``slice_bytes`` scored targets
    plus 1 leading context byte), matching ``src/tmt3/cl/eval.py:232-243``.
    With stride ``(len(raw) - slice_bytes) // n_slices >= slice_bytes + 1``,
    disjointness requires ``len(raw) >= n_slices * (slice_bytes + 1) + slice_bytes``.
    """
    n_slices, slice_bytes = int(n_slices), int(slice_bytes)
    if n_slices < 1 or slice_bytes < 1:
        raise ValueError("n_slices and slice_bytes must be >= 1")
    return n_slices * (slice_bytes + 1) + slice_bytes


def generate_disjoint_slices(
    raw: bytes,
    *,
    domain: str = "default",
    n_slices: int = DEFAULT_PHASE5_MIN_SLICES,
    slice_bytes: int = 4096,
    min_slices: int = DEFAULT_PHASE5_MIN_SLICES,
    train_blob: bytes | None = None,
) -> list[SliceSpan]:
    """Cut ``n_slices`` strictly non-overlapping slices from ``raw``.

    Fails fast if ``n_slices < min_slices``, if ``raw`` is too short for
    disjoint coverage, or if any slice appears inside ``train_blob``.
    """
    n_slices, slice_bytes, min_slices = int(n_slices), int(slice_bytes), int(min_slices)
    if n_slices < min_slices:
        raise ValueError(
            f"n_slices={n_slices} is below required min_slices={min_slices}"
        )
    need = min_disjoint_bytes(n_slices, slice_bytes)
    if len(raw) < need:
        raise ValueError(
            f"domain {domain!r} blob has {len(raw)} bytes; need >= {need} for "
            f"{n_slices} strictly disjoint {slice_bytes}-byte slices"
        )
    stride = (len(raw) - slice_bytes) // n_slices
    win = slice_bytes + 1
    if stride < win:
        raise ValueError(
            f"computed stride {stride} < window {win}; slices would overlap"
        )
    spans = [
        SliceSpan(
            domain=str(domain),
            start=i * stride,
            end=i * stride + win,
            data=bytes(raw[i * stride : i * stride + win]),
        )
        for i in range(n_slices)
    ]
    validate_disjoint_slices(
        spans,
        slice_bytes=slice_bytes,
        min_slices=min_slices,
        train_blob=train_blob,
    )
    return spans


def validate_disjoint_slices(
    spans: Sequence[SliceSpan],
    *,
    slice_bytes: int | None = None,
    min_slices: int = DEFAULT_PHASE5_MIN_SLICES,
    train_blob: bytes | None = None,
) -> dict[str, Any]:
    """Validate count, length, pairwise interval disjointness, and uniqueness."""
    if len(spans) < int(min_slices):
        raise ValueError(
            f"expected >= {min_slices} slices, got {len(spans)}"
        )
    by_domain: dict[str, list[SliceSpan]] = {}
    seen_data: dict[bytes, SliceSpan] = {}
    for sp in spans:
        if sp.end <= sp.start:
            raise ValueError(f"invalid empty/inverted span [{sp.start}, {sp.end})")
        if len(sp.data) != sp.end - sp.start:
            raise ValueError(
                f"span byte length {len(sp.data)} != end-start ({sp.end - sp.start})"
            )
        if slice_bytes is not None and len(sp.data) != int(slice_bytes) + 1:
            raise ValueError(
                f"domain {sp.domain!r} slice has {len(sp.data)} bytes; "
                f"expected {int(slice_bytes) + 1}"
            )
        if sp.data in seen_data:
            prev = seen_data[sp.data]
            raise ValueError(
                f"duplicate slice content between {prev.domain!r}[{prev.start}:{prev.end}] "
                f"and {sp.domain!r}[{sp.start}:{sp.end}]"
            )
        seen_data[sp.data] = sp
        if train_blob is not None and sp.data in train_blob:
            raise ValueError(
                f"domain {sp.domain!r} slice [{sp.start}:{sp.end}] occurs in train_blob"
            )
        by_domain.setdefault(sp.domain, []).append(sp)

    total_scored = 0
    for domain, items in by_domain.items():
        ordered = sorted(items, key=lambda s: (s.start, s.end))
        for prev, cur in zip(ordered, ordered[1:]):
            if cur.start < prev.end:
                overlap = prev.end - cur.start
                raise ValueError(
                    f"domain {domain!r} slices overlap by {overlap} bytes: "
                    f"[{prev.start}, {prev.end}) vs [{cur.start}, {cur.end})"
                )
        total_scored += sum((s.end - s.start - 1) for s in ordered)

    return {
        "n_slices": len(spans),
        "n_domains": len(by_domain),
        "total_scored_bytes": total_scored,
        "all_disjoint": True,
    }


# ---------------------------------------------------------------------------
# 2. Multi-prefix causal routing harness (pure Python)
# ---------------------------------------------------------------------------
def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        fx, fy = float(x), float(y)
        dot += fx * fy
        na += fx * fx
        nb += fy * fy
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / math.sqrt(na * nb)


def _mean_prefix_vector(
    token_vectors: Sequence[Sequence[float]],
    prefix_len: int,
    proto_mean: Sequence[float] | None = None,
) -> list[float]:
    if not token_vectors:
        raise ValueError("token_vectors must be non-empty")
    k = max(1, min(int(prefix_len), len(token_vectors)))
    dim = len(token_vectors[0])
    acc = [0.0] * dim
    for vec in token_vectors[:k]:
        if len(vec) != dim:
            raise ValueError(f"inconsistent vector dim: expected {dim}, got {len(vec)}")
        for j, val in enumerate(vec):
            acc[j] += float(val)
    inv_k = 1.0 / float(k)
    if proto_mean is not None:
        if len(proto_mean) != dim:
            raise ValueError(f"proto_mean dim {len(proto_mean)} != {dim}")
        return [acc[j] * inv_k - float(proto_mean[j]) for j in range(dim)]
    return [acc[j] * inv_k for j in range(dim)]


def evaluate_causal_prefixes(
    samples: Sequence[Mapping[str, Any]],
    centroids: Sequence[Sequence[float]],
    *,
    prefix_lens: Sequence[int] = DEFAULT_PREFIX_LENS,
    proto_mean: Sequence[float] | None = None,
) -> dict[int, dict[str, Any]]:
    """Evaluate causal top-1 cosine routing across multiple prefix lengths.

    Each item in ``samples`` must contain:
      - ``token_vectors``: sequence of hidden vectors (one per token/position)
      - ``label``: optional expected slot index (int or None for OOD/probes)
      - ``group``: optional dataset/domain group name (default ``"default"``)
    """
    if not centroids:
        raise ValueError("centroids must be non-empty")
    n_slots = len(centroids)
    centered_centroids = [
        [float(c[j]) - (float(proto_mean[j]) if proto_mean is not None else 0.0) for j in range(len(c))]
        for c in centroids
    ]

    results: dict[int, dict[str, Any]] = {}
    for plen in (int(p) for p in prefix_lens):
        if plen < 1:
            raise ValueError(f"prefix_len must be >= 1, got {plen}")
        by_group: dict[str, list[dict[str, Any]]] = {}
        for item in samples:
            group = str(item.get("group", "default"))
            label = item.get("label")
            q = _mean_prefix_vector(item["token_vectors"], plen, proto_mean=proto_mean)
            scores = [_cosine(q, c) for c in centered_centroids]
            order = sorted(range(n_slots), key=lambda i: scores[i], reverse=True)
            top1 = order[0]
            top2_score = scores[order[1]] if n_slots > 1 else 0.0
            margin = scores[top1] - top2_score
            by_group.setdefault(group, []).append(
                {
                    "pred": top1,
                    "label": label,
                    "top1_cos": scores[top1],
                    "margin": margin,
                }
            )

        summary_groups: dict[str, dict[str, Any]] = {}
        for group, recs in by_group.items():
            counts = [0] * n_slots
            correct = 0
            labeled = 0
            for r in recs:
                counts[r["pred"]] += 1
                if r["label"] is not None:
                    labeled += 1
                    if int(r["label"]) == r["pred"]:
                        correct += 1
            n = len(recs)
            summary_groups[group] = {
                "n": n,
                "slot_counts": counts,
                "accuracy": (correct / labeled) if labeled > 0 else None,
                "top1_mean": sum(r["top1_cos"] for r in recs) / n,
                "margin_mean": sum(r["margin"] for r in recs) / n,
            }
        results[plen] = summary_groups
    return results


def summarize_router_anatomy_json(
    path: str | Path,
    *,
    arm: str = "CL_frozen_s0",
    prefix_lens: Sequence[int] = DEFAULT_PREFIX_LENS,
    keys: Sequence[str] = (
        "many:T1_eval",
        "many:T2_eval",
        "many:T3_eval",
        "many:fw_retain_eval",
        "std:probes_eval",
        "std:probes_eval_shift",
    ),
) -> list[dict[str, Any]]:
    """Extract a compact multi-prefix summary from ``adr0006_router_anatomy.json``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    by_plen = data["arms"][arm]["by_prefix_len"]
    rows: list[dict[str, Any]] = []
    for plen in (int(p) for p in prefix_lens):
        bucket = by_plen[str(plen)]
        row: dict[str, Any] = {"prefix_len": plen}
        for key in keys:
            entry = bucket.get(key)
            if entry is None:
                continue
            row[key] = {
                "n": entry["n"],
                "accuracy": entry.get("accuracy"),
                "frac_s1": entry.get("frac_s1"),
                "frac_s3": entry.get("frac_s3"),
                "margin_mean": entry.get("margin_mean"),
                "top1_mean": entry.get("top1_mean"),
            }
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 3. Opt-in replay-slot exclusion freeze helper (Batch 1 s2 fix prototype)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FreezeSlotDecision:
    """Decision record returned by ``select_freeze_slot_excluding_replay``."""

    selected_slot: int | None
    excluded_replay_slots: tuple[int, ...]
    already_frozen: tuple[int, ...]
    task_counts: tuple[int, ...]
    replay_counts: tuple[int, ...]
    reason: str


def select_freeze_slot_excluding_replay(
    source_routing: Mapping[str, Sequence[int]],
    *,
    replay_sources: Sequence[str] = DEFAULT_REPLAY_SOURCES,
    already_frozen: Sequence[int] = (),
    min_task_docs: int = 1,
    replay_dominance_share: float = 0.25,
) -> FreezeSlotDecision:
    """Select a completed stage's task slot to freeze without freezing replay slots.

    Prevents the Batch 1 ``CL_frozen_s2`` failure mode where ``slot 1`` carried
    both heavy replay traffic (``fw_replay`` + ``synth``) and a transient ``T2``
    task spike (``3,944`` vs ``823`` in ``slot 2``), causing
    ``dominant_task_slot_at_stage_end`` to freeze ``slot 1`` and skip ``451``
    ``synth`` / ``1,114`` ``fw_replay`` docs during ``T3``.

    Exclusion rules (strictly opt-in; never mutates input or global state):
      1. Any slot in ``already_frozen`` is ineligible.
      2. For each replay source in ``replay_sources`` with non-zero total docs,
         its argmax slot AND any slot carrying ``>= replay_dominance_share`` of
         that replay source's traffic are marked as replay-protected.
      3. Among remaining slots with ``task_count >= min_task_docs``, return the
         slot with the highest ``task`` doc count (ties broken by lowest index).
         Returns ``selected_slot=None`` if no eligible slot remains.
    """
    task_counts = [int(v) for v in (source_routing.get("task") or ())]
    frozen_set = {int(s) for s in already_frozen}
    if not task_counts:
        return FreezeSlotDecision(
            selected_slot=None,
            excluded_replay_slots=(),
            already_frozen=tuple(sorted(frozen_set)),
            task_counts=(),
            replay_counts=(),
            reason="no_task_counts",
        )

    n_slots = len(task_counts)
    replay_totals = [0] * n_slots
    replay_protected: set[int] = set()
    for src in replay_sources:
        raw_counts = source_routing.get(src)
        if not raw_counts:
            continue
        counts = [int(v) for v in raw_counts]
        if len(counts) != n_slots:
            raise ValueError(
                f"source {src!r} length {len(counts)} != task length {n_slots}"
            )
        total = sum(counts)
        if total <= 0:
            continue
        for i, c in enumerate(counts):
            replay_totals[i] += c
        # Protect argmax slot for this replay source
        top_val = max(counts)
        for i, c in enumerate(counts):
            if c == top_val or (c / float(total)) >= float(replay_dominance_share):
                replay_protected.add(i)

    candidates = [
        (task_counts[i], -i, i)
        for i in range(n_slots)
        if i not in frozen_set
        and i not in replay_protected
        and task_counts[i] >= int(min_task_docs)
    ]
    if not candidates:
        return FreezeSlotDecision(
            selected_slot=None,
            excluded_replay_slots=tuple(sorted(replay_protected)),
            already_frozen=tuple(sorted(frozen_set)),
            task_counts=tuple(task_counts),
            replay_counts=tuple(replay_totals),
            reason="no_eligible_non_replay_slot",
        )

    _, _, chosen = max(candidates)
    return FreezeSlotDecision(
        selected_slot=chosen,
        excluded_replay_slots=tuple(sorted(replay_protected)),
        already_frozen=tuple(sorted(frozen_set)),
        task_counts=tuple(task_counts),
        replay_counts=tuple(replay_totals),
        reason="selected_max_task_excluding_replay",
    )


def _cli(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--anatomy-json",
        default=None,
        help="Path to docs/diagnostics/adr0006_router_anatomy.json",
    )
    p.add_argument("--arm", default="CL_frozen_s0")
    p.add_argument("--json-out", default=None)
    args = p.parse_args(argv)

    if args.anatomy_json is None:
        print("benchmark_causal_router: pass --anatomy-json <path> (or import helpers).")
        return 0

    rows = summarize_router_anatomy_json(args.anatomy_json, arm=args.arm)
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps({"arm": args.arm, "rows": rows}, indent=2),
            encoding="utf-8",
        )
    print(f"arm={args.arm}")
    print(
        f"{'plen':>5} | {'T1':>5} | {'T2':>5} | {'T3':>5} | {'FW':>5} | "
        f"{'probes s1/s3 (mgn)':>20} | {'shift s1/s3 (mgn)':>20}"
    )
    for row in rows:
        t1 = row.get("many:T1_eval", {}).get("accuracy")
        t2 = row.get("many:T2_eval", {}).get("accuracy")
        t3 = row.get("many:T3_eval", {}).get("accuracy")
        fw = row.get("many:fw_retain_eval", {}).get("accuracy")
        pr = row.get("std:probes_eval", {})
        sh = row.get("std:probes_eval_shift", {})
        fmt = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) else "  -  "
        print(
            f"{row['prefix_len']:>5} | {fmt(t1):>5} | {fmt(t2):>5} | "
            f"{fmt(t3):>5} | {fmt(fw):>5} | "
            f"{pr.get('frac_s1', 0):.2f}/{pr.get('frac_s3', 0):.2f} "
            f"({pr.get('margin_mean', 0):.3f})      | "
            f"{sh.get('frac_s1', 0):.2f}/{sh.get('frac_s3', 0):.2f} "
            f"({sh.get('margin_mean', 0):.3f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
