#!/usr/bin/env python3
"""Build a deterministic, contamination-guarded corpus sample for Phase 2.

FULL PIN BEFORE PHASE 3 - this tool produces the *Phase 2 screening sample*
only, not the gestation corpus.  Before Phase 3 starts, the gestation snapshot
(FineWeb-Edu subset ~1.2B tok + TinyStories train slice) must be pinned by
hash and decontaminated against every Phase-4/6 probe and test domain
(unified plan §8; ADR-0016/0021).  Never train the final core on this sample
without that pin.

This tool never downloads.  Point ``--source`` (repeatable) at text already on
disk; with no ``--source`` the local pipeline defaults are searched
(``$TMT_CORPUS_SOURCES``, then the repo ``data/`` dir and the sibling
``test-model-thing/data`` checkout).  Fetching FineWeb-Edu/TinyStories is a
separate, documented step and is out of scope here.

Usage::

    .venv/bin/python tools/make_corpus_sample.py --out data/corpus-sample \\
        --max-bytes 50000000 --seed 0 --probe data/probes/eval \\
        --source /path/to/local/text

The manifest is printed as JSON and written to ``<out>/manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tmt3.data import corpus  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        required=True,
        help="output directory (inside the repo: data/ only - it is gitignored)",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=50_000_000,
        help="sample size budget in bytes (default: 50000000)",
    )
    parser.add_argument("--seed", type=int, default=0, help="sampling seed")
    parser.add_argument(
        "--probe",
        action="append",
        default=[],
        help="probe/test domain path checked against the sample (repeatable)",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="local source text root or file (repeatable; overrides the defaults)",
    )
    args = parser.parse_args(argv)
    if args.source:
        corpus.DEFAULT_SOURCE_DIRS = tuple(args.source)
    try:
        manifest = corpus.build_sample(
            args.out,
            max_bytes=args.max_bytes,
            seed=args.seed,
            probe_paths=tuple(args.probe),
        )
    except (corpus.CorpusError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(asdict(manifest), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
