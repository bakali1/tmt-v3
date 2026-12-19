#!/usr/bin/env python3
"""Gate A1: exact-bytes contamination gate for the Phase 4a dataset.

Hard-stop gate.  Using the repository's own contamination machinery
(:func:`tmt3.data.contamination.check_overlap`, 32-byte exact-distinct
n-grams and the 40-byte exact-substring rule) on the **full bytes** of every
file:

1. every training domain ``{t1, t2, t3, synth_train, fw_replay}`` is checked
   against each probe target ``{eval/*, eval_shift/*, fw_retain_eval}``;
2. every ordered pair of training domains ``(A, B)`` is checked (A as corpus,
   B as probe) so both directions of every unordered pair are covered.  The
   ``fw_replay`` / ``fw_retain_eval`` pair in this block is also the byte-level
   disjointness proof for the FineWeb-Edu split.

A pair passes only when the strict Phase 4 thresholds hold::

    exact_hits == 0  AND  ngram_overlap < 0.005   (32-byte, distinct)

These are tighter than :mod:`tmt3.data.contamination`'s own flag thresholds
(0.6 / 0.10); ``check_overlap`` supplies the metrics and this tool applies the
Phase 4 decision rule.  Any failed pair makes the gate FAIL and the process
exit non-zero - thresholds are never loosened.

Supplementary (non-decisional): an order-8 byte n-gram baseline computed from
a deterministic **1 MiB prefix sample** of each corpus file, labelled
``supplementary_order8_baseline_1MiB_prefix_sample`` in the output.  It is only
there to show why an 8-gram guard would be swamped by ordinary English.

Output: ``results/phase4a/gate_a1.json`` (gitignored artifact), and the
``gate_a1`` block of the two manifest copies is updated with the verdict.

Usage::

    .venv/bin/python tools/gate_a1.py
    .venv/bin/python tools/gate_a1.py --data data/phase4a --out results/phase4a/gate_a1.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tmt3.data import contamination  # noqa: E402

TRAIN_FILES = (
    "t1.txt",
    "t2.txt",
    "t3.txt",
    "synth_train.txt",
    "fw_replay.txt",
)
RETAIN_PROBE = "fw_retain_eval.txt"

#: Strict Phase 4 rule (design draft section c).
MAX_EXACT_HITS = 0
MAX_NGRAM_OVERLAP = 0.005  # exclusive
NGRAM_SIZE = contamination.NGRAM_SIZE  # 32

ORDER8_SAMPLE_BYTES = 1 << 20  # 1 MiB deterministic prefix sample


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_pair(corpus_path: Path, probe_path: Path) -> dict[str, Any]:
    """Full-byte check_overlap for one (corpus, probe) pair, single worker."""
    report = contamination.check_overlap(corpus_path, [probe_path])
    stats = report.per_probe[str(probe_path)]
    exact_hits = int(stats["exact_hits"])
    ngram_overlap = float(stats["ngram_overlap"])
    passed = exact_hits <= MAX_EXACT_HITS and ngram_overlap < MAX_NGRAM_OVERLAP
    return {
        "corpus": corpus_path.name,
        "probe": probe_path.name,
        "probe_path": _display(probe_path),
        "corpus_bytes": int(stats["corpus_bytes"]),
        "probe_bytes": int(stats["probe_bytes"]),
        "long_lines": int(stats["long_lines"]),
        "exact_hits": exact_hits,
        "exact_ratio": float(stats["exact_ratio"]),
        "ngram_size": int(stats["ngram_size"]),
        "probe_ngrams": int(stats["probe_ngrams"]),
        "ngram_hits": int(stats["ngram_hits"]),
        "ngram_overlap": ngram_overlap,
        "pass": bool(passed),
    }


def _display(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _order8_probe_grams(probe_bytes: bytes) -> np.ndarray:
    """Distinct 8-byte window hashes of the full probe (hash-table estimate)."""
    return contamination._unique_sorted_hashes(probe_bytes, 8)


def _order8_overlap(corpus_bytes: bytes, probe_grams: np.ndarray) -> float:
    """Fraction of probe 8-grams present in the 1 MiB corpus prefix sample."""
    if len(probe_grams) == 0:
        return 0.0
    sample = corpus_bytes[:ORDER8_SAMPLE_BYTES]
    sample_grams = contamination._unique_sorted_hashes(sample, 8)
    pos = np.searchsorted(sample_grams, probe_grams)
    valid = pos < len(sample_grams)
    pc = np.minimum(pos, len(sample_grams) - 1)
    matched = valid & (sample_grams[pc] == probe_grams)
    return float(np.count_nonzero(matched) / len(probe_grams))


def _resolve_probe_files(eval_dir: Path, eval_shift_dir: Path) -> list[tuple[str, Path]]:
    targets: list[tuple[str, Path]] = []
    for group, directory in (("eval", eval_dir), ("eval_shift", eval_shift_dir)):
        if not directory.is_dir():
            raise FileNotFoundError(f"probe directory missing: {directory}")
        for f in sorted(directory.iterdir()):
            if f.is_file():
                targets.append((group, f))
    if not targets:
        raise FileNotFoundError("no probe files found")
    return targets


def _patch_manifest(path: Path, gate_block: dict[str, Any]) -> None:
    if not path.is_file():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["gate_a1"] = gate_block
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=str(ROOT / "data/phase4a"))
    parser.add_argument(
        "--eval-dir",
        default=str(ROOT.parent / "test-model-thing/data/eval"),
    )
    parser.add_argument(
        "--eval-shift-dir",
        default=str(ROOT.parent / "test-model-thing/data/eval_shift"),
    )
    parser.add_argument("--out", default=str(ROOT / "results/phase4a/gate_a1.json"))
    parser.add_argument(
        "--manifest",
        action="append",
        default=None,
        help="manifest JSON to patch with the gate verdict (repeatable)",
    )
    args = parser.parse_args(argv)

    data = Path(args.data)
    eval_dir = Path(args.eval_dir)
    eval_shift_dir = Path(args.eval_shift_dir)
    out_path = Path(args.out)
    manifests = (
        [Path(p) for p in args.manifest]
        if args.manifest
        else [
            data / "phase4a_manifest.json",
            ROOT / "docs/notes/phase4a-data-manifest.json",
        ]
    )

    t0 = time.time()
    train_paths = [data / name for name in TRAIN_FILES]
    for p in train_paths:
        if not p.is_file():
            print(f"error: missing training file {p}", file=sys.stderr)
            return 2
    retain_path = data / RETAIN_PROBE
    if not retain_path.is_file():
        print(f"error: missing retain probe {retain_path}", file=sys.stderr)
        return 2

    probe_targets = _resolve_probe_files(eval_dir, eval_shift_dir)
    probe_targets.append(("fw_retain_eval", retain_path))

    files_info: dict[str, dict[str, Any]] = {}
    for p in train_paths + [path for _, path in probe_targets]:
        files_info[p.name] = {
            "path": _display(p),
            "bytes": p.stat().st_size,
            "sha256": _sha256(p),
        }

    # 1. cross-pair matrix: training domains x probe targets
    cross: list[dict[str, Any]] = []
    print(f"[gate] cross matrix: {len(train_paths)} x {len(probe_targets)}", file=sys.stderr)
    for corpus in train_paths:
        for group, probe in probe_targets:
            row = _check_pair(corpus, probe)
            row["probe_group"] = group
            cross.append(row)

    # 2. ordered pairwise training domains (both directions of every pair)
    pairwise: list[dict[str, Any]] = []
    print(f"[gate] pairwise training: {len(train_paths) * (len(train_paths) - 1)}", file=sys.stderr)
    for a in train_paths:
        for b in train_paths:
            if a == b:
                continue
            pairwise.append(_check_pair(a, b))

    # 3. supplementary order-8 baseline on a deterministic 1 MiB prefix sample
    order8: list[dict[str, Any]] = []
    print("[gate] order-8 1 MiB baseline (supplementary)", file=sys.stderr)
    train_bytes = {p.name: p.read_bytes() for p in train_paths}
    for _, probe in probe_targets:
        grams = _order8_probe_grams(probe.read_bytes())
        for corpus in train_paths:
            order8.append(
                {
                    "corpus": corpus.name,
                    "probe": probe.name,
                    "probe_distinct_8grams": int(len(grams)),
                    "overlap_vs_1MiB_sample": round(
                        _order8_overlap(train_bytes[corpus.name], grams), 6
                    ),
                }
            )
        del grams

    all_rows = cross + pairwise
    failed = [r for r in all_rows if not r["pass"]]
    max_exact = max((r["exact_hits"] for r in all_rows), default=0)
    max_overlap = max((r["ngram_overlap"] for r in all_rows), default=0.0)
    verdict = "PASS" if not failed and max_exact <= MAX_EXACT_HITS and max_overlap < MAX_NGRAM_OVERLAP else "FAIL"

    result: dict[str, Any] = {
        "gate": "A1",
        "schema_version": 1,
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": verdict,
        "thresholds": {
            "exact_hits_max": MAX_EXACT_HITS,
            "ngram_overlap_max_exclusive": MAX_NGRAM_OVERLAP,
            "ngram_size": NGRAM_SIZE,
            "full_bytes": True,
            "machinery": "tmt3.data.contamination.check_overlap (32-byte exact-distinct; 40-byte exact lines)",
        },
        "summary": {
            "pairs_checked": len(all_rows),
            "cross_pairs": len(cross),
            "pairwise_training_pairs": len(pairwise),
            "max_exact_hits": int(max_exact),
            "max_ngram_overlap": float(max_overlap),
            "failed_pairs": [
                {"corpus": r["corpus"], "probe": r["probe"]} for r in failed
            ],
        },
        "files": files_info,
        "train_domains": list(TRAIN_FILES),
        "probe_targets": [
            {"group": g, "file": p.name} for g, p in probe_targets
        ],
        "cross_matrix": cross,
        "pairwise_training": pairwise,
        "order8_baseline": {
            "label": "supplementary_order8_baseline_1MiB_prefix_sample",
            "decisional": False,
            "note": (
                "NOT part of Gate A1. Deterministic 1 MiB prefix sample of each "
                "corpus file; distinct 8-byte window hashes (hash-table estimate) "
                "of the full probe, fraction present in the sample"
            ),
            "sample_bytes": ORDER8_SAMPLE_BYTES,
            "rows": order8,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    gate_block = {
        "status": verdict,
        "result_path": _display(out_path),
        "result_sha256": _sha256(out_path),
        "result_bytes": out_path.stat().st_size,
        "pairs_checked": len(all_rows),
        "max_exact_hits": int(max_exact),
        "max_ngram_overlap": float(max_overlap),
        "failed_pairs": len(failed),
        "thresholds": result["thresholds"],
        "checked_utc": result["built_utc"],
    }
    for manifest in manifests:
        _patch_manifest(manifest, gate_block)

    print(
        json.dumps(
            {
                "verdict": verdict,
                "pairs_checked": len(all_rows),
                "max_exact_hits": int(max_exact),
                "max_ngram_overlap": float(max_overlap),
                "failed_pairs": gate_block["failed_pairs"],
                "result": str(out_path),
            },
            indent=2,
        )
    )
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
