#!/usr/bin/env python3
"""Build a pinned ``eval_v2+`` 0-CU evaluation manifest from local byte blobs.

The builder is intentionally pure Python 3 stdlib (no numpy / torch) so it runs
on CPU-only hosts.  It implements the specification in
``docs/eval_v2plus_spec_2026-12-28.md``:

* larger strictly disjoint CE suites: ``n=16`` and ``n=32`` windows of
  20,001 bytes (20,000 scored bytes each) per domain;
* short-prefix routing-stress slices for ``prefix_len`` in
  ``[64, 128, 256, 512, 1024]`` with spans disjoint from every other slice;
* a deterministic code-heavy ``E49`` rare-byte diagnostic probe exercising
  ``{`` (0x7b), ``\\t`` (0x09) and ``\\r`` (0x0d) against frequent ASCII
  anchors, with explicit frequency floors;
* a hard overlap audit: exact containment, boundary-anchor partial overlap
  (128 bytes, matching ``tmt3.eval.ce_ruler.OVERLAP_ANCHOR_BYTES``), and
  half-open span disjointness against train blobs, other held-out slices and
  between slices.

Output is a deterministic ``.json`` manifest (never ``.jsonl``: corpus-format
extensions are rejected by ``tools/check_secrets.sh``).

Example CLI::

    python3 tools/build_eval_v2plus.py \
        --train data/phase4a/t1.txt \
        --train data/phase4a/fw_replay.txt \
        --domain T1=data/phase4a/t1.txt \
        --out results/eval_v2plus_manifest.json

    python3 tools/build_eval_v2plus.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "tmt3.eval_v2plus.v1"
E49_GENERATOR_NAME = "deterministic_code_heavy_v1"

SLICE_BYTES = 20_000
CONTEXT_BYTES = 1
WINDOW_BYTES = SLICE_BYTES + CONTEXT_BYTES  # 20,001

DEFAULT_CE_N_SLICES = (16, 32)
DEFAULT_PREFIX_LENS = (64, 128, 256, 512, 1024)
DEFAULT_ROUTING_SLICES_PER_PREFIX = 4
OVERLAP_ANCHOR_BYTES = 128

#: E49 collapsed-cluster bytes called out in docs/p5-prereq-0cu_results.md
E49_RARE_BYTES = (0x7B, 0x09, 0x0D)  # '{', TAB, CR
#: frequent ASCII controls / anchors to compare against
E49_FREQUENT_ANCHORS = (0x0A, 0x20, 0x65, 0x74)  # LF, SPACE, 'e', 't'
E49_TRACKED_BYTES = E49_RARE_BYTES + E49_FREQUENT_ANCHORS
E49_SLICE_COUNT = 4
E49_FREQUENCY_FLOOR_COUNT = 200
E49_FREQUENCY_FLOOR_DENSITY = 0.0025  # 0.25% of scored positions

#: SE reduction vs n=6 and n=8 under the i.i.d. sqrt(n) scaling
SE_BASELINES = (6, 8)


class EvalV2PlusError(ValueError):
    """Base error for the eval_v2+ builder."""


class LayoutError(EvalV2PlusError):
    """A domain blob is too small for the requested disjoint layout."""


class OverlapError(EvalV2PlusError):
    """Exact, partial or span overlap detected in held-out bytes."""


# ---------------------------------------------------------------------------
# hashing / small helpers
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(bytes(data)).hexdigest()


def hex_byte(value: int) -> str:
    return f"0x{int(value):02x}"


def min_disjoint_bytes(n_slices: int, slice_bytes: int = SLICE_BYTES) -> int:
    """Minimum blob length for ``n_slices`` strictly disjoint windows.

    Matches ``tmt3.eval.ce_ruler.min_disjoint_bytes``: each slice window is
    ``slice_bytes + 1`` bytes (one leading context byte plus scored targets),
    so ``stride >= slice_bytes + 1`` requires
    ``len(raw) >= n_slices * (slice_bytes + 1) + slice_bytes``.
    """
    n_slices, slice_bytes = int(n_slices), int(slice_bytes)
    if n_slices < 1 or slice_bytes < 1:
        raise ValueError("n_slices and slice_bytes must be >= 1")
    return n_slices * (slice_bytes + 1) + slice_bytes


# ---------------------------------------------------------------------------
# deterministic domain layout
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DomainLayout:
    slice_bytes: int
    window_bytes: int
    ce_n_slices: tuple[int, ...]
    prefix_lens: tuple[int, ...]
    slices_per_prefix: int
    ce_regions: dict[int, tuple[int, int]]
    routing_start: int
    routing_bytes: int
    total_bytes: int


def plan_domain_layout(
    *,
    slice_bytes: int = SLICE_BYTES,
    ce_n_slices: Sequence[int] = DEFAULT_CE_N_SLICES,
    prefix_lens: Sequence[int] = DEFAULT_PREFIX_LENS,
    slices_per_prefix: int = DEFAULT_ROUTING_SLICES_PER_PREFIX,
) -> DomainLayout:
    """Deterministic byte layout for one domain blob.

    Regions are laid out consecutively and never reused:

    1. for each ``n`` in sorted ``ce_n_slices``: a region of
       ``min_disjoint_bytes(n, slice_bytes)`` bytes, with slices placed at
       ``region_start + i * (slice_bytes + 1)`` for ``i in range(n)`` (the
       final ``slice_bytes`` bytes of the region are the conventional stride
       tail and stay unused);
    2. routing stress units: ``len(prefix_lens) * slices_per_prefix``
       consecutive ``slice_bytes + 1`` windows.
    """
    slice_bytes = int(slice_bytes)
    if slice_bytes < 1:
        raise ValueError("slice_bytes must be >= 1")
    n_list = tuple(sorted({int(n) for n in ce_n_slices}))
    if not n_list:
        raise ValueError("ce_n_slices must not be empty")
    pref_list = tuple(int(p) for p in prefix_lens)
    if not pref_list:
        raise ValueError("prefix_lens must not be empty")
    if any(p < 1 for p in pref_list):
        raise ValueError("prefix_lens must all be >= 1")
    if len(set(pref_list)) != len(pref_list):
        raise ValueError("prefix_lens must not contain duplicates")
    per_prefix = int(slices_per_prefix)
    if per_prefix < 1:
        raise ValueError("slices_per_prefix must be >= 1")

    window = slice_bytes + CONTEXT_BYTES
    offset = 0
    ce_regions: dict[int, tuple[int, int]] = {}
    for n in n_list:
        region_bytes = min_disjoint_bytes(n, slice_bytes)
        ce_regions[n] = (offset, region_bytes)
        offset += region_bytes
    routing_start = offset
    routing_bytes = len(pref_list) * per_prefix * window
    offset += routing_bytes
    return DomainLayout(
        slice_bytes=slice_bytes,
        window_bytes=window,
        ce_n_slices=n_list,
        prefix_lens=pref_list,
        slices_per_prefix=per_prefix,
        ce_regions=ce_regions,
        routing_start=routing_start,
        routing_bytes=routing_bytes,
        total_bytes=offset,
    )


# ---------------------------------------------------------------------------
# E49 deterministic code-heavy probe
# ---------------------------------------------------------------------------
def generate_e49_probe(
    seed: int = 0,
    *,
    slice_count: int = E49_SLICE_COUNT,
    slice_len: int = WINDOW_BYTES,
) -> list[bytes]:
    """Deterministic code-heavy rare-byte probe slices.

    Every slice has a unique header/footer nonce and every body line carries a
    unique token, so no boundary anchor (or long interior substring) is shared
    between slices or with unrelated train blobs.  Body lines contain braces,
    tabs, CRLF line endings, spaces and common letters in known proportions.
    """
    seed = int(seed)
    slice_count = int(slice_count)
    slice_len = int(slice_len)
    if slice_count < 1:
        raise ValueError("slice_count must be >= 1")
    if slice_len < 512:
        raise ValueError("slice_len must be >= 512 for the E49 probe")

    slices: list[bytes] = []
    for idx in range(slice_count):
        hdr_key = hashlib.sha256(
            f"eval_v2plus:e49:header:{seed}:{idx}".encode("utf-8")
        ).hexdigest()
        ftr_key = hashlib.sha256(
            f"eval_v2plus:e49:footer:{seed}:{idx}".encode("utf-8")
        ).hexdigest()
        header = (
            f"// e49-v1 seed={seed} slice={idx} hdr={hdr_key} {hdr_key}\n"
        ).encode("ascii")
        footer = (
            f"// e49-v1 end seed={seed} slice={idx} ftr={ftr_key} {ftr_key}\n"
        ).encode("ascii")
        body_len = slice_len - len(header) - len(footer)
        if body_len < 1:
            raise ValueError("slice_len too small for E49 header/footer")

        body = bytearray()
        line_idx = 0
        while len(body) < body_len:
            tok = hashlib.sha256(
                f"eval_v2plus:e49:body:{seed}:{idx}:{line_idx}".encode("utf-8")
            ).hexdigest()[:16]
            num = int(tok[:8], 16)
            line = (
                f"\tif item_{tok} {{\r\n"
                f"\t\tmap[\"key_{tok}\"] = {{\"n\": {num}, \"tag\": \"t_{tok}\"}};\r\n"
                f"\t}}\r\n"
            ).encode("ascii")
            body.extend(line)
            line_idx += 1
        raw = header + bytes(body[:body_len]) + footer
        if len(raw) != slice_len:  # pragma: no cover - defensive
            raise EvalV2PlusError("E49 slice length invariant violated")
        slices.append(raw)
    return slices


def _e49_byte_summary(slices: Sequence[bytes]) -> tuple[int, dict[str, Any]]:
    if not slices:
        raise EvalV2PlusError("E49 probe has no slices")
    scored_positions = sum(len(s) - CONTEXT_BYTES for s in slices)
    if scored_positions <= 0:
        raise EvalV2PlusError("E49 probe has no scored positions")
    per_byte: dict[str, Any] = {}
    floor_ok = True
    for b in E49_TRACKED_BYTES:
        count = sum(int(s[CONTEXT_BYTES:].count(b)) for s in slices)
        density = float(count) / float(scored_positions)
        role = "rare_target" if b in E49_RARE_BYTES else "frequent_anchor"
        meets = (
            count >= E49_FREQUENCY_FLOOR_COUNT
            and density >= E49_FREQUENCY_FLOOR_DENSITY
        )
        floor_ok = floor_ok and meets
        per_byte[hex_byte(b)] = {
            "byte": hex_byte(b),
            "ascii_repr": repr(chr(b))[1:-1] if 32 <= b < 127 else None,
            "role": role,
            "count": count,
            "density": density,
            "meets_frequency_floor": bool(meets),
        }
    if not floor_ok:
        weak = [
            key
            for key, info in per_byte.items()
            if not info["meets_frequency_floor"]
        ]
        raise EvalV2PlusError(
            "E49 probe violates the frequency floor (min_count="
            f"{E49_FREQUENCY_FLOOR_COUNT}, min_density="
            f"{E49_FREQUENCY_FLOOR_DENSITY}) for: {', '.join(weak)}"
        )
    return scored_positions, per_byte


# ---------------------------------------------------------------------------
# held-out slice records and overlap audit
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HeldOutSlice:
    suite: str
    group: str
    unit_id: str
    source_id: str
    start: int
    end: int
    data: bytes
    prefix_len: int | None = None


def has_partial_byte_overlap(
    a: bytes,
    b: bytes,
    anchor: int = OVERLAP_ANCHOR_BYTES,
) -> bool:
    """Boundary-anchor partial overlap (same protocol as ``ce_ruler``).

    True when a leading/trailing anchor of ``min(anchor, len(a), len(b))``
    bytes from either blob occurs anywhere in the other blob.
    """
    k = min(int(anchor), len(a), len(b))
    if k <= 0:
        return False
    return (
        a[:k] in b
        or a[-k:] in b
        or b[:k] in a
        or b[-k:] in a
    )


def audit_overlaps(
    slices: Sequence[HeldOutSlice],
    train_blobs: Mapping[str, bytes],
    *,
    anchor: int = OVERLAP_ANCHOR_BYTES,
) -> dict[str, Any]:
    """Hard overlap audit; raises :class:`OverlapError` on any violation."""
    anchor = int(anchor)
    if anchor < 1:
        raise ValueError("overlap anchor must be >= 1")
    train = {str(k): bytes(v) for k, v in train_blobs.items()}

    # 1) half-open span disjointness per source blob
    by_source: dict[str, list[HeldOutSlice]] = {}
    for s in slices:
        if s.start < 0:
            raise OverlapError(
                f"{s.unit_id}: negative span start {s.start}"
            )
        if s.end <= s.start:
            raise OverlapError(
                f"{s.unit_id}: invalid span [{s.start}, {s.end})"
            )
        if s.end - s.start != len(s.data):
            raise OverlapError(
                f"{s.unit_id}: span [{s.start}, {s.end}) length "
                f"{s.end - s.start} != data length {len(s.data)}"
            )
        by_source.setdefault(s.source_id, []).append(s)

    span_checks = 0
    for source_id, group in sorted(by_source.items()):
        ordered = sorted(group, key=lambda s: (s.start, s.end, s.unit_id))
        for prev, cur in zip(ordered, ordered[1:]):
            if cur.start < prev.end:
                overlap = prev.end - cur.start
                raise OverlapError(
                    f"span overlap in source {source_id!r}: {prev.unit_id} "
                    f"[{prev.start}, {prev.end}) and {cur.unit_id} "
                    f"[{cur.start}, {cur.end}) overlap by {overlap} bytes"
                )
            span_checks += 1

    # 2) exact duplicates between held-out slices
    seen: dict[bytes, str] = {}
    for s in slices:
        if s.data in seen:
            raise OverlapError(
                f"exact duplicate held-out bytes between {seen[s.data]} and "
                f"{s.unit_id}"
            )
        seen[s.data] = s.unit_id

    # 3) exact containment against train blobs
    train_exact_checks = 0
    for s in slices:
        for label, blob in sorted(train.items()):
            train_exact_checks += 1
            if s.data and s.data in blob:
                raise OverlapError(
                    f"exact overlap: held-out slice {s.unit_id} occurs in "
                    f"train blob {label!r}"
                )

    # 4) partial boundary-anchor overlap between held-out slices
    pair_checks = 0
    for i in range(len(slices)):
        a = slices[i]
        for j in range(i + 1, len(slices)):
            b = slices[j]
            pair_checks += 1
            if has_partial_byte_overlap(a.data, b.data, anchor=anchor):
                raise OverlapError(
                    f"partial byte overlap detected between held-out slices "
                    f"{a.unit_id} and {b.unit_id} (anchor={anchor}B)"
                )

    # 5) partial boundary-anchor overlap against train blobs
    partial_train_checks = 0
    for s in slices:
        for label, blob in sorted(train.items()):
            partial_train_checks += 1
            if has_partial_byte_overlap(s.data, blob, anchor=anchor):
                raise OverlapError(
                    f"partial byte overlap detected between held-out slice "
                    f"{s.unit_id} and train blob {label!r} (anchor={anchor}B)"
                )

    return {
        "anchor_bytes": anchor,
        "n_held_out_slices": len(slices),
        "n_train_blobs": len(train),
        "span_checks": span_checks,
        "slice_pair_checks": pair_checks,
        "slice_train_exact_checks": train_exact_checks,
        "slice_train_partial_checks": partial_train_checks,
        "span_overlaps": 0,
        "exact_between_slices": 0,
        "partial_between_slices": 0,
        "exact_against_train": 0,
        "partial_against_train": 0,
        "zero_overlap": True,
        "rules": [
            "half-open spans within a source blob are pairwise disjoint and "
            "non-overlapping across every suite",
            "no held-out slice byte-equals another held-out slice or occurs "
            "as a contiguous byte run in a train blob",
            "no boundary anchor (first/last min(anchor, len) bytes) of one "
            "held-out slice occurs in another held-out slice or in a train "
            "blob, nor a train boundary anchor in a held-out slice",
        ],
    }


# ---------------------------------------------------------------------------
# manifest builder
# ---------------------------------------------------------------------------
def _se_ratio_table(n: int) -> dict[str, dict[str, float]]:
    return {
        f"n{n}": {
            f"vs_n{base}": {
                "se_ratio": math.sqrt(float(base) / float(n)),
                "se_reduction_fraction": 1.0 - math.sqrt(float(base) / float(n)),
            }
            for base in SE_BASELINES
        }
    }[f"n{n}"]


def build_manifest(
    train_blobs: Mapping[str, bytes],
    domain_blobs: Mapping[str, bytes],
    *,
    seed: int = 0,
    slice_bytes: int = SLICE_BYTES,
    ce_n_slices: Sequence[int] = DEFAULT_CE_N_SLICES,
    prefix_lens: Sequence[int] = DEFAULT_PREFIX_LENS,
    slices_per_prefix: int = DEFAULT_ROUTING_SLICES_PER_PREFIX,
    e49_slices: Sequence[bytes] | None = None,
) -> dict[str, Any]:
    """Build and audit the full ``eval_v2+`` manifest."""
    seed = int(seed)
    slice_bytes = int(slice_bytes)
    window = slice_bytes + CONTEXT_BYTES
    if not train_blobs:
        raise EvalV2PlusError("at least one train blob is required")
    if not domain_blobs:
        raise EvalV2PlusError("at least one domain blob is required")

    layout = plan_domain_layout(
        slice_bytes=slice_bytes,
        ce_n_slices=ce_n_slices,
        prefix_lens=prefix_lens,
        slices_per_prefix=slices_per_prefix,
    )
    train: dict[str, bytes] = {
        str(label): bytes(blob) for label, blob in train_blobs.items()
    }
    domains: dict[str, bytes] = {
        str(name): bytes(blob) for name, blob in domain_blobs.items()
    }
    for label, blob in train.items():
        if not isinstance(blob, (bytes, bytearray)):
            raise TypeError(f"train blob {label!r} must be bytes")
    for name, blob in domains.items():
        if len(blob) < layout.total_bytes:
            raise LayoutError(
                f"domain {name!r} blob has {len(blob)} bytes; eval_v2+ needs "
                f">= {layout.total_bytes} bytes for CE n="
                f"{list(layout.ce_n_slices)}, prefix_lens="
                f"{list(layout.prefix_lens)} x {layout.slices_per_prefix} "
                f"slices and {window}-byte windows"
            )

    if e49_slices is None:
        e49_data = generate_e49_probe(seed=seed, slice_len=window)
    else:
        e49_data = [bytes(s) for s in e49_slices]
        if not e49_data:
            raise EvalV2PlusError("e49_slices must not be empty")
        for i, s in enumerate(e49_data):
            if len(s) != window:
                raise EvalV2PlusError(
                    f"E49 slice {i} has {len(s)} bytes; expected {window}"
                )
    scored_e49, e49_per_byte = _e49_byte_summary(e49_data)
    e49_probe_bytes = b"".join(e49_data)
    e49_probe_sha = sha256_bytes(e49_probe_bytes)

    held_out: list[HeldOutSlice] = []
    ce_per_domain: dict[int, dict[str, Any]] = {
        n: {} for n in layout.ce_n_slices
    }
    routing_per_domain: dict[str, Any] = {}

    for domain_name, blob in domains.items():
        blob_sha = sha256_bytes(blob)
        source_id = f"domain:{domain_name}"
        for n in layout.ce_n_slices:
            region_start, region_len = layout.ce_regions[n]
            region_end = region_start + region_len
            slices_json: list[dict[str, Any]] = []
            for i in range(n):
                start = region_start + i * window
                end = start + window
                data = blob[start:end]
                unit_id = f"ce.n{n}.{domain_name}.s{i:02d}"
                rec = HeldOutSlice(
                    suite=f"ce.n{n}",
                    group=domain_name,
                    unit_id=unit_id,
                    source_id=source_id,
                    start=start,
                    end=end,
                    data=data,
                )
                held_out.append(rec)
                slices_json.append(
                    {
                        "slice_index": i,
                        "unit_id": unit_id,
                        "start": start,
                        "end": end,
                        "length": len(data),
                        "context_bytes": CONTEXT_BYTES,
                        "scored_bytes": len(data) - CONTEXT_BYTES,
                        "sha256": sha256_bytes(data),
                    }
                )
            ce_per_domain[n][domain_name] = {
                "source_id": source_id,
                "blob_bytes": len(blob),
                "blob_sha256": blob_sha,
                "region": {
                    "start": region_start,
                    "end": region_end,
                    "bytes": region_len,
                },
                "scored_bytes": n * slice_bytes,
                "slices": slices_json,
            }

        units_json: list[dict[str, Any]] = []
        unit_index = 0
        for prefix_index, prefix_len in enumerate(layout.prefix_lens):
            if prefix_len > window:
                raise LayoutError(
                    f"prefix_len {prefix_len} exceeds window {window}"
                )
            for copy_index in range(layout.slices_per_prefix):
                start = layout.routing_start + unit_index * window
                end = start + window
                data = blob[start:end]
                unit_id = (
                    f"routing.{domain_name}.p{prefix_len:04d}.r{copy_index}"
                )
                rec = HeldOutSlice(
                    suite="routing_stress",
                    group=domain_name,
                    unit_id=unit_id,
                    source_id=source_id,
                    start=start,
                    end=end,
                    data=data,
                    prefix_len=prefix_len,
                )
                held_out.append(rec)
                prefix = data[:prefix_len]
                units_json.append(
                    {
                        "unit_id": unit_id,
                        "prefix_index": prefix_index,
                        "copy_index": copy_index,
                        "prefix_len": prefix_len,
                        "start": start,
                        "end": end,
                        "length": len(data),
                        "scored_bytes": len(data) - CONTEXT_BYTES,
                        "prefix_sha256": sha256_bytes(prefix),
                        "slice_sha256": sha256_bytes(data),
                    }
                )
                unit_index += 1
        routing_per_domain[domain_name] = {
            "source_id": source_id,
            "blob_bytes": len(blob),
            "blob_sha256": blob_sha,
            "region": {
                "start": layout.routing_start,
                "end": layout.routing_start + layout.routing_bytes,
                "bytes": layout.routing_bytes,
            },
            "units": units_json,
        }

    e49_slices_json: list[dict[str, Any]] = []
    e49_source_id = f"e49:{seed}"
    for i, data in enumerate(e49_data):
        start = i * window
        end = start + window
        unit_id = f"e49.rare.s{i:02d}"
        held_out.append(
            HeldOutSlice(
                suite="e49",
                group="e49_code_heavy",
                unit_id=unit_id,
                source_id=e49_source_id,
                start=start,
                end=end,
                data=data,
            )
        )
        per_slice_counts = {
            hex_byte(b): int(data[CONTEXT_BYTES:].count(b))
            for b in E49_TRACKED_BYTES
        }
        e49_slices_json.append(
            {
                "slice_index": i,
                "unit_id": unit_id,
                "start": start,
                "end": end,
                "length": len(data),
                "context_bytes": CONTEXT_BYTES,
                "scored_bytes": len(data) - CONTEXT_BYTES,
                "sha256": sha256_bytes(data),
                "per_byte_counts": per_slice_counts,
            }
        )

    audit = audit_overlaps(held_out, train, anchor=OVERLAP_ANCHOR_BYTES)

    ce_suites: dict[str, Any] = {}
    for n in layout.ce_n_slices:
        ce_suites[f"n{n}"] = {
            "suite": f"ce.n{n}",
            "n_slices": n,
            "slice_bytes": slice_bytes,
            "window_bytes": window,
            "context_bytes": CONTEXT_BYTES,
            "scored_bytes_per_domain": n * slice_bytes,
            "min_blob_bytes_per_domain": min_disjoint_bytes(n, slice_bytes),
            "expected_se_reduction": _se_ratio_table(n),
            "per_domain": ce_per_domain[n],
        }

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "suite": "eval_v2plus",
        "generated_by": "tools/build_eval_v2plus.py",
        "seed": seed,
        "sources": {
            "train": {
                label: {"bytes": len(blob), "sha256": sha256_bytes(blob)}
                for label, blob in sorted(train.items())
            },
            "domains": {
                name: {"bytes": len(blob), "sha256": sha256_bytes(blob)}
                for name, blob in sorted(domains.items())
            },
        },
        "conventions": {
            "slice_bytes": slice_bytes,
            "context_bytes": CONTEXT_BYTES,
            "window_bytes": window,
            "overlap_anchor_bytes": OVERLAP_ANCHOR_BYTES,
            "min_disjoint_formula": "n_slices * (slice_bytes + 1) + slice_bytes",
            "e49_rare_bytes": [hex_byte(b) for b in E49_RARE_BYTES],
            "e49_frequent_anchors": [
                hex_byte(b) for b in E49_FREQUENT_ANCHORS
            ],
        },
        "layout": {
            "domain": {
                "ce_regions": {
                    f"n{n}": {
                        "start": region_start,
                        "bytes": region_len,
                        "end": region_start + region_len,
                        "slice_count": n,
                        "min_disjoint_bytes": region_len,
                        "slice_bytes": slice_bytes,
                        "scored_bytes": n * slice_bytes,
                    }
                    for n, (region_start, region_len)
                    in sorted(layout.ce_regions.items())
                },
                "routing": {
                    "start": layout.routing_start,
                    "bytes": layout.routing_bytes,
                    "end": layout.routing_start + layout.routing_bytes,
                    "prefix_lens": list(layout.prefix_lens),
                    "slices_per_prefix": layout.slices_per_prefix,
                    "unit_count": (
                        len(layout.prefix_lens) * layout.slices_per_prefix
                    ),
                },
                "total_bytes_required": layout.total_bytes,
            }
        },
        "suites": {
            "ce": ce_suites,
            "routing_stress": {
                "prefix_lens": list(layout.prefix_lens),
                "slices_per_prefix": layout.slices_per_prefix,
                "slice_bytes": slice_bytes,
                "window_bytes": window,
                "context_bytes": CONTEXT_BYTES,
                "scored_bytes_per_unit": window - CONTEXT_BYTES,
                "abstention_sentinels": [None, -1],
                "confusion_matrix": {
                    "rows": "expected_slot (0..K-1) plus 'unlabelled'",
                    "columns": "predicted_slot (0..K-1) plus 'abstain'",
                    "normalization": (
                        "None or -1 -> explicit abstain; integer 0..K-1 -> "
                        "slot; any other value -> invalid prediction counted "
                        "in the abstain column"
                    ),
                    "metrics": [
                        "n_units",
                        "n_labelled",
                        "n_explicit_abstain",
                        "n_invalid_prediction",
                        "n_abstain",
                        "abstention_rate",
                        "coverage",
                        "n_correct",
                        "accuracy",
                        "selective_accuracy",
                        "purity_non_abstain",
                        "slot_confusion",
                        "predicted_histogram",
                        "per_expected_recall",
                    ],
                },
                "per_domain": routing_per_domain,
            },
            "e49": {
                "probe_id": "e49_code_heavy",
                "generator": {
                    "name": E49_GENERATOR_NAME,
                    "seed": seed,
                    "slice_count": len(e49_data),
                    "window_bytes": window,
                    "reproduce": (
                        "tools/build_eval_v2plus.py:generate_e49_probe("
                        f"seed={seed}, slice_count={len(e49_data)}, "
                        f"slice_len={window})"
                    ),
                },
                "probe_sha256": e49_probe_sha,
                "raw_bytes": len(e49_probe_bytes),
                "scored_bytes": scored_e49,
                "rare_bytes": [hex_byte(b) for b in E49_RARE_BYTES],
                "frequent_anchor_bytes": [
                    hex_byte(b) for b in E49_FREQUENT_ANCHORS
                ],
                "tracked_bytes": [hex_byte(b) for b in E49_TRACKED_BYTES],
                "frequency_floor": {
                    "min_count": E49_FREQUENCY_FLOOR_COUNT,
                    "min_density": E49_FREQUENCY_FLOOR_DENSITY,
                    "density_denominator": "scored positions across all slices",
                    "applies_to": "all tracked bytes (rare targets mandatory)",
                },
                "frequency_floor_pass": True,
                "per_byte": e49_per_byte,
                "slices": e49_slices_json,
            },
        },
        "overlap_audit": audit,
    }
    return finalize_manifest(manifest)


# ---------------------------------------------------------------------------
# manifest hashing / IO
# ---------------------------------------------------------------------------
def content_sha256(manifest: Mapping[str, Any]) -> str:
    body = {k: v for k, v in manifest.items() if k != "content_sha256"}
    canonical = json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def finalize_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(manifest)
    out["content_sha256"] = content_sha256(out)
    return out


def verify_manifest_digest(manifest: Mapping[str, Any]) -> bool:
    return manifest.get("content_sha256") == content_sha256(manifest)


def manifest_json(manifest: Mapping[str, Any]) -> str:
    return json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def write_manifest(path: str | Path, manifest: Mapping[str, Any]) -> Path:
    target = Path(path)
    if target.suffix.lower() != ".json":
        raise EvalV2PlusError(
            "manifest output must use the .json extension (not .jsonl: "
            f"corpus-format extensions are rejected); got {target.name!r}"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(manifest_json(manifest), encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# self-test / CLI
# ---------------------------------------------------------------------------
def _synthetic_blob(seed: int, label: str, size: int) -> bytes:
    digest = hashlib.sha256(f"eval_v2plus:blob:{seed}:{label}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    return rng.randbytes(int(size))


def run_self_test(seed: int = 0, out_path: str | Path | None = None) -> dict[str, Any]:
    seed = int(seed)
    layout = plan_domain_layout()
    train_blobs = {
        "train_0": _synthetic_blob(seed, "train_0", 131_071),
    }
    domain_blobs = {
        "D1": _synthetic_blob(seed, "domain_D1", layout.total_bytes),
        "D2": _synthetic_blob(seed, "domain_D2", layout.total_bytes),
    }
    manifest = build_manifest(train_blobs, domain_blobs, seed=seed)
    if out_path is not None:
        target = write_manifest(out_path, manifest)
    else:
        with tempfile.TemporaryDirectory(prefix="eval_v2plus_selftest_") as td:
            target = write_manifest(
                Path(td) / "eval_v2plus_manifest.json", manifest
            )
            loaded = json.loads(target.read_text(encoding="utf-8"))
            if not verify_manifest_digest(loaded):
                raise EvalV2PlusError("self-test manifest digest mismatch")
    ce_n16 = sum(
        len(d["slices"])
        for d in manifest["suites"]["ce"]["n16"]["per_domain"].values()
    )
    ce_n32 = sum(
        len(d["slices"])
        for d in manifest["suites"]["ce"]["n32"]["per_domain"].values()
    )
    routing_units = sum(
        len(d["units"])
        for d in manifest["suites"]["routing_stress"]["per_domain"].values()
    )
    e49 = manifest["suites"]["e49"]
    rare_counts = {
        key: e49["per_byte"][key]["count"]
        for key in e49["rare_bytes"]
    }
    print("build_eval_v2plus self-test: OK")
    print(f"  seed: {seed}")
    print(f"  manifest: {target}")
    print(f"  content_sha256: {manifest['content_sha256']}")
    print(f"  domains: {len(domain_blobs)}")
    print(f"  ce slices: n16={ce_n16}, n32={ce_n32}")
    print(f"  routing units: {routing_units}")
    print(
        "  e49: slices="
        f"{len(e49['slices'])}, scored_bytes={e49['scored_bytes']}, "
        f"rare_counts={rare_counts}"
    )
    print(
        "  overlap audit: zero_overlap="
        f"{manifest['overlap_audit']['zero_overlap']} "
        f"(checked {manifest['overlap_audit']['n_held_out_slices']} slices)"
    )
    return manifest


def _parse_named_blob(spec: str, *, default_label: str | None) -> tuple[str, Path]:
    if "=" in spec:
        label, raw_path = spec.split("=", 1)
        label = label.strip()
        raw_path = raw_path.strip()
        if not label or not raw_path:
            raise EvalV2PlusError(f"malformed LABEL=PATH argument: {spec!r}")
        return label, Path(raw_path)
    if default_label is None:
        raise EvalV2PlusError(
            f"expected NAME=PATH for domain blob, got {spec!r}"
        )
    return default_label, Path(spec)


def _load_train_args(specs: Sequence[str]) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for idx, spec in enumerate(specs):
        label, path = _parse_named_blob(spec, default_label=f"train_{idx}")
        if label in out:
            raise EvalV2PlusError(f"duplicate train label {label!r}")
        out[label] = path.read_bytes()
    return out


def _load_domain_args(specs: Sequence[str]) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for spec in specs:
        name, path = _parse_named_blob(spec, default_label=None)
        if name in out:
            raise EvalV2PlusError(f"duplicate domain name {name!r}")
        out[name] = path.read_bytes()
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build the pinned eval_v2+ manifest (pure stdlib; no torch)."
        )
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run on synthetic in-memory/tmp blobs and exit",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="deterministic seed (E49 probe generation; default 0)",
    )
    parser.add_argument(
        "--train",
        action="append",
        default=[],
        metavar="[LABEL=]PATH",
        help="training byte blob for the overlap audit (repeatable)",
    )
    parser.add_argument(
        "--domain",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="held-out domain byte blob (repeatable)",
    )
    parser.add_argument(
        "--out",
        default=None,
        metavar="MANIFEST.json",
        help="output manifest path (must end in .json)",
    )
    parser.add_argument(
        "--slices-per-prefix",
        type=int,
        default=DEFAULT_ROUTING_SLICES_PER_PREFIX,
        help="routing slices per prefix length per domain (default 4)",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test(seed=args.seed, out_path=args.out)
        return 0

    if not args.train:
        parser.error("--train is required unless --self-test is used")
    if not args.domain:
        parser.error("--domain NAME=PATH is required unless --self-test is used")
    if not args.out:
        parser.error("--out MANIFEST.json is required unless --self-test is used")

    train_blobs = _load_train_args(args.train)
    domain_blobs = _load_domain_args(args.domain)
    manifest = build_manifest(
        train_blobs,
        domain_blobs,
        seed=args.seed,
        slices_per_prefix=args.slices_per_prefix,
    )
    target = write_manifest(args.out, manifest)
    print(
        f"wrote {target} content_sha256={manifest['content_sha256']} "
        f"zero_overlap={manifest['overlap_audit']['zero_overlap']}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
