#!/usr/bin/env python3
"""Check numerical macros in the report against the archived run JSON/NPZ files."""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/tmp/tmt3_swarm_wt/s5-data")
TEX = ROOT / "docs/paper/tmt3_phase35_5_report.tex"
TOL = 1e-3


def source_files() -> dict[str, Path]:
    return {p.name: p for p in DATA.rglob("*.json")}


def get_path(value, dotted: str):
    for key in dotted.split("."):
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            raise KeyError(f"missing JSON path {dotted!r} at {key!r}")
    return value


def slot_delta(path: Path, slot: int) -> np.ndarray:
    z = np.load(path)
    pieces = []
    for akey in z.files:
        if not akey.endswith("_A"):
            continue
        bkey = akey[:-2] + "_B"
        if bkey not in z.files:
            continue
        a, b = z[akey], z[bkey]
        if a.ndim == 3 and b.ndim == 3 and slot < a.shape[0] and slot < b.shape[0]:
            pieces.append((b[slot].astype(np.float64) @ a[slot].astype(np.float64)).ravel())
    if not pieces:
        raise ValueError(f"no compatible LoRA factors for slot {slot} in {path}")
    return np.concatenate(pieces)


def main() -> int:
    text = TEX.read_text()
    files = source_files()
    checks, failures = 0, []
    for match in re.finditer(r"\\vnum\{([^}]+)\}\{([^}]+)\}\{([^}]+)\}", text):
        filename, dotted, raw = match.groups()
        checks += 1
        try:
            if filename not in files:
                raise FileNotFoundError(f"no source JSON named {filename}")
            observed = float(get_path(json.loads(files[filename].read_text()), dotted))
            claimed = float(raw.replace(",", ""))
            if not math.isfinite(observed) or abs(observed - claimed) > TOL:
                failures.append(f"{filename}:{dotted}: report={claimed}, source={observed}, tolerance={TOL}")
        except Exception as exc:
            failures.append(f"{filename}:{dotted}: {exc}")

    pair = [
        DATA / "adr0006_gap_to_joint/adapters/CL_frozen_s0/adapter.npz",
        DATA / "phase5_o1_reserve_het/CL_rsv_s0/adapter.npz",
    ]
    for match in re.finditer(r"\\vcos\{([0-3])\}\{([^}]+)\}", text):
        slot, raw = int(match.group(1)), match.group(2)
        checks += 1
        try:
            x, y = slot_delta(pair[0], slot), slot_delta(pair[1], slot)
            if x.shape != y.shape:
                raise ValueError(f"shape mismatch: frozen={x.shape}, reserve={y.shape}")
            observed = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))
            claimed = float(raw)
            if abs(observed - claimed) > TOL:
                failures.append(f"slot {slot} ΔW cosine: report={claimed}, source={observed}, tolerance={TOL}")
        except Exception as exc:
            failures.append(f"slot {slot} ΔW cosine: {exc}")

    if failures:
        print(f"FAIL: {checks - len(failures)}/{checks} checks passed; {len(failures)} failed")
        for failure in failures:
            print(f"  MISMATCH: {failure}")
        return 1
    print(f"PASS: {checks}/{checks} numerical checks passed (tolerance {TOL:g})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
