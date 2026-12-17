#!/usr/bin/env python3
"""Self-check for the TMT ADR seed (Phase 0, W8).

Checks, in order
----------------
1. Coverage - every decision in the unified plan's decisions log (D1-D9,
   TMT-UNIFIED-PLAN.md §11) and every locked user decision (§0, items 1-5) is
   claimed by exactly one ADR. An ADR claims items on a metadata line::

       - **Plan items:** D5
       - **Plan items:** §0.4

   Only that line is parsed; cross-references in prose ("see D5") do not
   count. Unknown ids (a typo such as D10 or §0.6) are reported as warnings,
   so a future decision cannot silently reuse an id.
2. Index - the table in docs/adr/README.md lists every ADR exactly once and
   no listed ADR is missing on disk.
3. No measurement claims - a deliberately simple heuristic, not a proof.
   Outside fenced code blocks and inline code spans, a line is flagged when it
   contains a claim word (PASS or MEASURED, case-insensitive), a digit, and
   none of the qualifier words (gate, target, tolerance, pending, unmeasured,
   expected, budget, cap, plan, planned) or the symbols ≈ / ~. For example
   "CL arm PASS 0.8906" is flagged while "UNMEASURED != PASS" is not. ADRs
   record decisions and gates, not results; numeric results belong in
   RESULTS.md and results/*.json.

Exit status: 0 clean, 1 violations found.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ADR_DIR = Path(__file__).resolve().parents[1] / "docs" / "adr"
README = ADR_DIR / "README.md"
TEMPLATE = ADR_DIR / "template.md"

#: Unified-plan items every ADR seed must cover: §11 decisions and §0 items.
REQUIRED_IDS = [f"D{i}" for i in range(1, 10)] + [f"§0.{i}" for i in range(1, 6)]

PLAN_ITEMS = re.compile(r"^\s*-\s*\*\*Plan items:\*\*\s*(.*)$")
ITEM_ID = re.compile(r"(?<![A-Za-z0-9])D\d+|§0\.\d+")
ADR_ID = re.compile(r"ADR-(\d{4})")
FENCE = re.compile(r"^\s*(?:```|~~~)")
INLINE_CODE = re.compile(r"`[^`]*`")
CLAIM_WORD = re.compile(r"\b(?:PASS|MEASURED)\b", re.IGNORECASE)
#: The ADR id (``ADR-0013``) is an identifier, not a numeric result.
ADR_REFERENCE = re.compile(r"ADR-\d{4}")
DIGIT = re.compile(r"\d")
QUALIFIER = re.compile(
    r"\b(?:gate|gates|target|tolerance|pending|unmeasured|expected|budget|cap|plan|planned)\b"
    r"|≈|~",
    re.IGNORECASE,
)


def adr_files() -> list[Path]:
    """All ADR files, excluding the template and the index."""
    return sorted(p for p in ADR_DIR.glob("*.md") if p not in (TEMPLATE, README))


def claimed_items(path: Path) -> list[str]:
    """Ids claimed on ``Plan items`` metadata lines of one ADR."""
    found: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = PLAN_ITEMS.match(line)
        if match:
            found.extend(ITEM_ID.findall(match.group(1)))
    return found


def scannable_lines(text: str) -> list[tuple[int, str]]:
    """(line number, line) pairs with fenced blocks and inline code removed."""
    kept: list[tuple[int, str]] = []
    in_fence = False
    for number, line in enumerate(text.splitlines(), start=1):
        if FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        kept.append((number, INLINE_CODE.sub("", line)))
    return kept


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []
    files = adr_files()

    # 1. Coverage: each required item claimed exactly once.
    claims: dict[str, list[str]] = {}
    for path in files:
        for item in claimed_items(path):
            claims.setdefault(item, []).append(path.name)
    for required in REQUIRED_IDS:
        where = claims.get(required, [])
        if not where:
            errors.append(f"missing: {required} is not claimed by any ADR")
        elif len(where) > 1:
            errors.append(f"duplicate: {required} claimed by {', '.join(where)}")
    for item in sorted(claims):
        if item not in REQUIRED_IDS:
            warnings.append(f"unknown plan item {item!r} (future decision or typo?)")

    # 2. Index: every ADR on disk listed exactly once in the README table.
    listed: list[str] = []
    if not README.exists():
        errors.append("index: docs/adr/README.md is missing")
    else:
        for line in README.read_text(encoding="utf-8").splitlines():
            if line.lstrip().startswith("|"):
                listed.extend(ADR_ID.findall(line))
    disk = [path.name[:4] for path in files]
    for adr in disk:
        count = listed.count(adr)
        if count == 0:
            errors.append(f"index: ADR-{adr} is not listed in docs/adr/README.md")
        elif count > 1:
            errors.append(f"index: ADR-{adr} is listed {count} times")
    for adr in sorted(set(listed) - set(disk)):
        errors.append(f"index: ADR-{adr} is listed but no such file exists")

    # 3. No measurement claims (heuristic, see module docstring).
    claim_hits = 0
    for path in files:
        for number, line in scannable_lines(path.read_text(encoding="utf-8")):
            line = ADR_REFERENCE.sub("", line)
            if (
                CLAIM_WORD.search(line)
                and DIGIT.search(line)
                and not QUALIFIER.search(line)
            ):
                claim_hits += 1
                errors.append(
                    f"{path.name}:{number}: possible measurement claim: {line.strip()}"
                )

    if errors:
        print("check_adr_index: FAIL")
        for error in errors:
            print(f"  {error}")
        for warning in warnings:
            print(f"  warning: {warning}")
        return 1

    print("check_adr_index: OK")
    print(f"  {len(files)} ADRs; D1-D9 each exactly once; §0.1-§0.5 each exactly once")
    print(f"  index complete; {claim_hits} measurement-claim hits")
    for warning in warnings:
        print(f"  warning: {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
