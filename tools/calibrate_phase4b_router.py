#!/usr/bin/env python
"""Step 1 calibration for the Phase 4b v2 L8 proto router.

Runs on the frozen Phase 3 base (no adapters, no optimizer): keys are the
mean-pooled hidden state entering ``norms[8]`` (early exit after layer 7), with
a one-shot parity assertion against the full-stack pre-hook.

Outputs (``results/phase4b/router_calibration.json`` by default):

* single-window cosine percentiles within-domain vs between-domain for
  T1/T2/T3/fw_replay/synth;
* a sequential stream simulation (T1 -> T2 -> T3, 65% task / 25% fw_replay /
  10% synth, 4,800 windows/stage) over the candidate claim/centroid policies:
  legacy EMA, cumulative running-mean + lock-after-N, slow EMA, and
  block-smoothed claim rules;
* slots consumed in T1, T1_eval slot stability through T3, and placement of
  fw_replay / synth / eval / eval_shift.

The script is deterministic and resumable: an optional key cache (``--cache``)
stores each unique window key once, keyed by blake2b of the window bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (REPO_ROOT / "src",):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import numpy as np  # noqa: E402

from tmt3.cl import data as cl_data  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.cl import upload as cl_upload  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

SCHEMA = "tmt3.phase4b.router_calibration.v1"
DEFAULT_OUT = REPO_ROOT / "results" / "phase4b" / "router_calibration.json"
DEFAULT_CACHE = REPO_ROOT / "runs" / "phase4b_calibration" / "router_calibration_keys.npz"
DEFAULT_BASE_DIR = REPO_ROOT / "runs" / "phase4b_calibration" / "base"
DEFAULT_RUN_DIR = REPO_ROOT / "runs" / "phase4b_calibration" / "run"
SOURCES = ("T1", "T2", "T3", "fw_replay", "synth")
STREAM_SOURCES = ("task", "fw_replay", "synth")
EVAL_SETS = (
    "T1_eval", "T2_eval", "T3_eval", "fw_retain_eval",
    "probes_eval", "probes_eval_shift",
)
PROBE_MANIFEST_NAME = "manifest.json"


def _percentiles(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        f"p{q}": float(np.percentile(arr, q)) for q in (5, 25, 50, 75, 95)
    }


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def _digest(layer: int, row: bytes) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(int(layer).to_bytes(4, "little", signed=False))
    h.update(row)
    return h.hexdigest()


class _KeyRunner:
    """Frozen-base early-exit L8 key extraction with parity assertion."""

    def __init__(self, model, cfg, device, *, layer: int = 8) -> None:
        self.model = model
        self.cfg = cfg
        self.device = device
        self.layer = int(layer)
        self.torch = pretrain.torch
        self.parity_max_abs: float | None = None

    def early_keys(self, ids):
        torch = self.torch
        model = self.model
        n_blocks = min(self.layer, len(model.blocks))
        with torch.no_grad():
            x = model.frontend.embed(ids)
            for index in range(n_blocks):
                x = x + model.blocks[index](model.norms[index](x))
                x = x + model.mlps[index](model.mlp_norms[index](x))
            return x.mean(dim=1).detach()

    def full_hook_keys(self, ids):
        torch = self.torch
        model = self.model
        n_layers = len(model.norms)
        target = model.norms[self.layer] if self.layer < n_layers else model.final_norm
        captured: dict[str, Any] = {}

        def hook(_module, inputs):
            captured["hidden"] = inputs[0]

        handle = target.register_forward_pre_hook(hook)
        was_training = bool(model.training)
        model.eval()
        try:
            with torch.no_grad():
                model(ids)
        finally:
            handle.remove()
            if was_training:
                model.train()
        return captured["hidden"].mean(dim=1).detach()

    def check_parity(self, ids) -> float:
        early = self.early_keys(ids)
        full = self.full_hook_keys(ids)
        diff = float((early - full).abs().max().cpu().item())
        self.parity_max_abs = diff
        if not diff <= 1e-6:
            raise RuntimeError(f"early-exit parity {diff:.3e} > 1e-6")
        return diff

    def keys_for_rows(self, rows: np.ndarray, *, batch_size: int = 8) -> np.ndarray:
        torch = self.torch
        out = []
        for start in range(0, int(rows.shape[0]), int(batch_size)):
            chunk = rows[start:start + int(batch_size)]
            ids = torch.from_numpy(chunk.astype(np.int64, copy=False)).to(self.device)
            out.append(self.early_keys(ids).float().cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)


def _probe_blobs(path: Path, max_eval_bytes: int) -> dict[str, bytes]:
    path = Path(path)
    if path.is_file():
        return {path.name: path.read_bytes()[:max_eval_bytes]}
    files = sorted(
        (
            child
            for child in path.rglob("*")
            if child.is_file() and child.name != PROBE_MANIFEST_NAME
        ),
        key=lambda child: child.relative_to(path).as_posix(),
    )
    return {
        child.relative_to(path).as_posix(): child.read_bytes()[:max_eval_bytes]
        for child in files
    }


def _eval_windows(data: bytes, seq_len: int) -> np.ndarray:
    raw = np.frombuffer(bytes(data), dtype=np.uint8)
    if raw.size == 0:
        # Empty probe: _proto_eval_policy skips it, so produce no rows.
        return np.zeros((0, int(seq_len)), dtype=np.uint8)
    if raw.size >= seq_len:
        n = min(8, max(1, int(raw.size) // seq_len))
        return raw[: n * seq_len].reshape(n, seq_len).copy()
    # Short probe: ONE un-tiled sequence, exactly like _proto_eval_policy in
    # tools/run_phase4b_moe.py (never periodically tile to seq_len).
    return raw.reshape(1, -1).copy()


def _load_key_cache(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        return {}
    try:
        with np.load(path, allow_pickle=False) as data:
            # _save_key_cache stores digests as fixed-width bytes (dtype="S32"),
            # so .tolist() yields bytes: decode them back to the hex str keys
            # instead of str(v), which would give the repr "b'...'".
            digests = [
                v.decode("ascii")
                if isinstance(v, (bytes, bytearray, np.bytes_))
                else str(v)
                for v in np.atleast_1d(data["digests"]).tolist()
            ]
            keys = np.asarray(data["keys"], dtype=np.float32)
        if keys.ndim != 2 or len(digests) != int(keys.shape[0]):
            return {}
        return {digest: keys[index] for index, digest in enumerate(digests)}
    except Exception:  # noqa: BLE001 - corrupt/partial cache is rebuilt
        return {}


def _save_key_cache(path: Path, cache: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    digests = sorted(cache)
    keys = (
        np.stack([cache[d] for d in digests], axis=0).astype(np.float32)
        if digests else np.zeros((0, 0), dtype=np.float32)
    )
    with open(tmp, "wb") as handle:
        np.savez(handle, digests=np.asarray(digests, dtype="S32"), keys=keys)
    tmp.replace(path)


def _window_rows_for_source(data: bytes, offsets: np.ndarray, seq_len: int) -> np.ndarray:
    return np.stack(
        [
            np.frombuffer(
                cl_data.read_window(data, int(off), seq_len + 1), dtype=np.uint8
            )[:seq_len].copy()
            for off in offsets
        ],
        axis=0,
    )


def _stream_plan(corpus, *, seed: int, steps: int, batch_size: int, seq_len: int):
    stages = []
    for stage_index, stage in enumerate(cl_data.TASK_NAMES):
        stream = cl_data.StageStream(
            corpus,
            stage_index=stage_index,
            steps=steps,
            batch_size=batch_size,
            grad_accum=1,
            seq_len=seq_len,
            seed=seed,
            replay_ratio=0.25,
            prior_replay_ratio=0.0,
            synth_ratio=0.10,
        )
        stage_slots = []
        for slot in range(int(stream.total_slots)):
            choice = int(stream.choices[slot])
            source = cl_data.SOURCE_ORDER[choice]
            if source == "prior":
                raise RuntimeError("unexpected prior-replay slot in v2 calibration stream")
            window = stream.window_for_slot(slot)[:seq_len]
            stage_slots.append((source, window.astype(np.uint8)))
        stages.append(
            {
                "stage": stage,
                "stage_index": stage_index,
                "source_counts": dict(stream.source_counts),
                "slots": stage_slots,
            }
        )
    return stages


def _collect_windows(corpus, stages, *, seed: int, seq_len: int, windows_per_domain: int):
    """Every unique window needed by the stats and the stream simulation."""
    unique: dict[str, bytes] = {}

    def add_row(row: bytes) -> str:
        digest = _digest(8, row)
        unique.setdefault(digest, row)
        return digest

    # Single-window stats: deterministic offsets per domain.
    rng = np.random.default_rng([int(seed), 0x57A7])
    stats_digests: dict[str, list[str]] = {}
    sources = {
        "T1": corpus.tasks["T1"].train_bytes,
        "T2": corpus.tasks["T2"].train_bytes,
        "T3": corpus.tasks["T3"].train_bytes,
        "fw_replay": corpus.fw_replay_bytes,
        "synth": corpus.synth_train_stream,
    }
    for name in SOURCES:
        data = sources[name]
        max_start = max(1, len(data) - (seq_len + 1) + 1)
        offsets = rng.integers(0, max_start, size=int(windows_per_domain), dtype=np.int64)
        rows = _window_rows_for_source(data, offsets, seq_len)
        stats_digests[name] = [add_row(bytes(row.tobytes())) for row in rows]

    # Stream windows.
    stage_digests: list[list[tuple[str, str]]] = []
    for stage in stages:
        entries = []
        for source, window in stage["slots"]:
            entries.append((source, add_row(bytes(window.tobytes()))))
        stage_digests.append(entries)

    # Eval/probe windows (the exact first-8-slice policy used by the runner).
    probes_dir = Path(corpus.data_dir)  # only used to keep the signature honest
    del probes_dir
    eval_digests: dict[str, list[str]] = {}
    return unique, stats_digests, stage_digests, eval_digests, add_row


def _collect_eval_rows(corpus, *, eval_dir: Path, eval_shift_dir: Path,
                       seq_len: int, add_row) -> dict[str, list[str]]:
    eval_blobs = {
        "T1_eval": corpus.task_eval_bytes("T1"),
        "T2_eval": corpus.task_eval_bytes("T2"),
        "T3_eval": corpus.task_eval_bytes("T3"),
        "fw_retain_eval": corpus.fw_retain_bytes,
        "probes_eval": b"".join(
            _probe_blobs(eval_dir, 120_000).values()
        ),
        "probes_eval_shift": b"".join(
            _probe_blobs(eval_shift_dir, 120_000).values()
        ),
    }
    out: dict[str, list[str]] = {}
    for name, blob in eval_blobs.items():
        rows = _eval_windows(blob, seq_len)
        out[name] = [add_row(bytes(row.tobytes())) for row in rows]
    return out


# ---------------------------------------------------------------------------
# proto-bank simulation
# ---------------------------------------------------------------------------
class ProtoBank:
    """Numpy mirror of the host-side proto centroid bank policies."""

    def __init__(self, n_experts: int, d_model: int, policy: Mapping[str, Any]) -> None:
        self.k = int(n_experts)
        self.d = int(d_model)
        self.policy = dict(policy)
        self.centroids = np.zeros((self.k, self.d), dtype=np.float32)
        self.filled = np.zeros(self.k, dtype=bool)
        self.counts = np.zeros(self.k, dtype=np.int64)
        self.locked = np.zeros(self.k, dtype=bool)
        self.claims: list[dict[str, Any]] = []
        self.streak = 0
        self.pending: list[np.ndarray] = []
        self.recent: list[np.ndarray] = []

    def copy(self) -> "ProtoBank":
        other = ProtoBank(self.k, self.d, self.policy)
        other.centroids = self.centroids.copy()
        other.filled = self.filled.copy()
        other.counts = self.counts.copy()
        other.locked = self.locked.copy()
        other.claims = [dict(c) for c in self.claims]
        other.streak = self.streak
        other.pending = [v.copy() for v in self.pending]
        other.recent = [v.copy() for v in self.recent]
        return other

    @property
    def threshold(self) -> float:
        return float(self.policy.get("sim_threshold", 0.8125))

    @property
    def claim_block(self) -> int:
        return int(self.policy.get("claim_block", 1))

    @property
    def lock_after(self) -> int:
        return int(self.policy.get("lock_after_updates", 0))

    def _next_free(self) -> int | None:
        for slot in range(self.k):
            if not self.filled[slot]:
                return slot
        return None

    def _nearest(self, x: np.ndarray) -> tuple[int, float]:
        filled = np.flatnonzero(self.filled)
        if filled.size == 0:
            return 0, -1.0
        sims = self.centroids[filled] @ x
        pos = int(np.argmax(sims))
        return int(filled[pos]), float(sims[pos])

    def _claim(self, slot: int, seed: np.ndarray, *, stage: str, doc_index: int,
               source: str, block_size: int = 1) -> None:
        self.centroids[slot] = seed
        self.filled[slot] = True
        self.counts[slot] = int(block_size)
        self.locked[slot] = False
        self.claims.append(
            {
                "slot": int(slot),
                "stage": stage,
                "stage_doc_index": int(doc_index),
                "source": source,
                "block_size": int(block_size),
            }
        )
        if self.lock_after > 0 and self.counts[slot] >= self.lock_after:
            self.locked[slot] = True

    def _update(self, slot: int, x: np.ndarray) -> None:
        if self.locked[slot] or self.policy.get("centroid_update") == "frozen":
            self.counts[slot] += 1
            return
        beta = float(self.policy.get("ema_beta", 0.9))
        if self.policy.get("centroid_update") == "running_mean":
            count = max(1, int(self.counts[slot]))
            blended = (float(count) * self.centroids[slot] + x) / float(count + 1)
            self.centroids[slot] = blended / max(float(np.linalg.norm(blended)), 1e-12)
        else:  # ema
            if self.policy.get("ema_mode") == "standard":
                blended = beta * self.centroids[slot] + (1.0 - beta) * x
            else:  # legacy Phase 4b: new weight is beta
                blended = (1.0 - beta) * self.centroids[slot] + beta * x
            self.centroids[slot] = blended / max(float(np.linalg.norm(blended)), 1e-12)
        self.counts[slot] += 1
        if self.lock_after > 0 and not self.locked[slot] and self.counts[slot] >= self.lock_after:
            self.locked[slot] = True

    def observe(self, x: np.ndarray, *, stage: str, doc_index: int, source: str) -> int:
        if not self.filled.any():
            slot = self._next_free()
            if slot is None:
                raise RuntimeError("proto bank has no free slot")
            self._claim(slot, x, stage=stage, doc_index=doc_index, source=source)
            return slot
        best_slot, best_sim = self._nearest(x)
        free = self._next_free()
        threshold = self.threshold
        block = max(1, self.claim_block)
        mode = str(self.policy.get("claim_block_mode", "consecutive"))
        below = bool(best_sim < threshold)

        if free is not None and block > 1 and mode == "mean":
            self.recent.append(x)
            if len(self.recent) > block:
                self.recent.pop(0)
            if len(self.recent) == block:
                block_mean = np.mean(np.stack(self.recent, axis=0), axis=0)
                block_mean = block_mean / max(float(np.linalg.norm(block_mean)), 1e-12)
                _slot, block_sim = self._nearest(block_mean)
                if float(block_sim) < threshold:
                    self._claim(
                        free, block_mean.astype(np.float32), stage=stage,
                        doc_index=doc_index, source=source, block_size=block,
                    )
                    self.recent.clear()
                    return free
            self._update(best_slot, x)
            return best_slot

        if free is not None and below:
            if block <= 1:
                self._claim(
                    free, x, stage=stage, doc_index=doc_index, source=source
                )
                return free
            # consecutive-below-block: smooth the claim seed over K windows.
            self.pending.append(x)
            if len(self.pending) > block:
                self.pending.pop(0)
            self.streak += 1
            if self.streak >= block:
                seed = np.mean(np.stack(self.pending[-block:], axis=0), axis=0)
                seed = seed / max(float(np.linalg.norm(seed)), 1e-12)
                self._claim(
                    free, seed.astype(np.float32), stage=stage,
                    doc_index=doc_index, source=source, block_size=block,
                )
                self.streak = 0
                self.pending.clear()
                return free
            self._update(best_slot, x)
            return best_slot

        if not below:
            self.streak = 0
            self.pending.clear()
            self.recent.clear()
        self._update(best_slot, x)
        return best_slot

    def end_stage(self, stage: str) -> None:
        if bool(self.policy.get("lock_at_stage_end", False)):
            self.locked[self.filled] = True
        self.streak = 0
        self.pending.clear()
        self.recent.clear()

    def route_readonly(self, keys: np.ndarray) -> list[int]:
        """Nearest filled slot for each key; never claims or updates."""
        if not self.filled.any():
            return [0] * int(keys.shape[0])
        filled = np.flatnonzero(self.filled)
        sims = keys @ self.centroids[filled].T
        return [int(filled[int(pos)]) for pos in np.argmax(sims, axis=1)]

    def report(self) -> dict[str, Any]:
        return {
            "filled_slots": int(self.filled.sum()),
            "filled_mask": [bool(v) for v in self.filled],
            "locked_mask": [bool(v) for v in self.locked],
            "counts": [int(v) for v in self.counts],
            "claims": [dict(c) for c in self.claims],
        }


def _eval_policy_slot(bank: ProtoBank, keys: np.ndarray) -> int:
    slots = bank.route_readonly(keys)
    counts = np.bincount(np.asarray(slots, dtype=np.int64), minlength=bank.k)
    return int(np.argmax(counts))


def _simulate_policy(
    policy: Mapping[str, Any],
    keys_by_stage: Sequence[Sequence[tuple[str, np.ndarray]]],
    eval_keys: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    bank = ProtoBank(4, next(iter(eval_keys.values())).shape[-1], policy)
    stage_counts: dict[str, dict[str, list[int]]] = {}
    stage_totals: dict[str, dict[str, int]] = {}
    eval_placement: dict[str, dict[str, Any]] = {}
    stage_reports: dict[str, Any] = {}
    # Calibration-validation set: T1 task windows from the TRAIN stream (never
    # a held-out T*_eval / probes set).  Policy selection scores only this.
    calibration_rows = [x for source, x in keys_by_stage[0] if source == "task"]
    calibration_keys = (
        np.stack(calibration_rows, axis=0)
        if calibration_rows
        else np.zeros((0, next(iter(eval_keys.values())).shape[-1]), dtype=np.float32)
    )
    for stage_name, slots in zip(cl_data.TASK_NAMES, keys_by_stage):
        stage_counts[stage_name] = {s: [0, 0, 0, 0] for s in STREAM_SOURCES}
        stage_totals[stage_name] = {s: 0 for s in STREAM_SOURCES}
        for doc_index, (source, x) in enumerate(slots):
            slot = bank.observe(x, stage=stage_name, doc_index=doc_index, source=source)
            stage_counts[stage_name][source][slot] += 1
            stage_totals[stage_name][source] += 1
        bank.end_stage(stage_name)
        snapshot = bank.copy()
        point: dict[str, Any] = {}
        for name in EVAL_SETS:
            if name not in eval_keys:
                continue
            per_key = snapshot.route_readonly(eval_keys[name])
            point[name] = {
                "slot": _eval_policy_slot(snapshot, eval_keys[name]),
                "window_slots": per_key,
            }
        # Diagnostic-only eval placement (never feeds _score_policy).
        eval_placement[f"after_{stage_name}"] = point
        # Train-side calibration-validation placement (the scored signal).
        calibration_placement = snapshot.route_readonly(calibration_keys)
        point["calibration_validation"] = {
            "slot": _eval_policy_slot(snapshot, calibration_keys),
            "window_slots": calibration_placement,
        }
        stage_reports[stage_name] = {
            "bank": bank.report(),
            "source_counts": stage_counts[stage_name],
            "source_totals": stage_totals[stage_name],
        }

    final_bank = bank.report()
    t1_slots = eval_placement["after_T1"]["T1_eval"]["slot"]
    t2_slots = eval_placement["after_T2"]["T1_eval"]["slot"]
    t3_slots = eval_placement["after_T3"]["T1_eval"]["slot"]
    t1_stable = bool(t1_slots == t2_slots == t3_slots)
    t1_window_slots = eval_placement["after_T1"]["T1_eval"]["window_slots"]
    t1_windows_stable = bool(
        eval_placement["after_T2"]["T1_eval"]["window_slots"] == t1_window_slots
        and eval_placement["after_T3"]["T1_eval"]["window_slots"] == t1_window_slots
    )
    # Train-side calibration-validation stability through T3.
    val_slots = [
        eval_placement[f"after_{stage}"]["calibration_validation"]["slot"]
        for stage in cl_data.TASK_NAMES
    ]
    val_windows = [
        eval_placement[f"after_{stage}"]["calibration_validation"]["window_slots"]
        for stage in cl_data.TASK_NAMES
    ]
    t1_validation_stable = bool(val_slots[0] == val_slots[1] == val_slots[2])
    t1_validation_windows_stable = bool(
        val_windows[0] == val_windows[1] == val_windows[2]
    )
    # Dominant task slot per stage and its purity.
    task_dominant: dict[str, int] = {}
    task_purity: dict[str, float] = {}
    for stage_name in cl_data.TASK_NAMES:
        counts = stage_reports[stage_name]["source_counts"]["task"]
        slot = int(np.argmax(counts))
        task_dominant[stage_name] = slot
        total = max(1, sum(counts))
        task_purity[stage_name] = float(counts[slot]) / float(total)
    source_placement = {}
    for stage_name in cl_data.TASK_NAMES:
        entry = {}
        for source in STREAM_SOURCES:
            counts = stage_reports[stage_name]["source_counts"][source]
            total = max(1, stage_reports[stage_name]["source_totals"][source])
            entry[source] = {
                "counts": counts,
                "fractions": [float(c) / float(total) for c in counts],
                "dominant_slot": int(np.argmax(counts)),
            }
        source_placement[stage_name] = entry
    slots_consumed_t1 = sum(
        1 for c in stage_reports["T1"]["bank"]["claims"] if c["stage"] == "T1"
    )
    return {
        "policy": dict(policy),
        "calibration_validation_source": (
            "T1 task windows from the train stream (no held-out eval split)"
        ),
        "held_out_eval_is_diagnostic_only": True,
        "slots_consumed_T1": int(slots_consumed_t1),
        "slots_filled_after_T1": int(stage_reports["T1"]["bank"]["filled_slots"]),
        "slots_filled_after_T2": int(stage_reports["T2"]["bank"]["filled_slots"]),
        "slots_filled_after_T3": int(stage_reports["T3"]["bank"]["filled_slots"]),
        "t1_not_exhausted": bool(stage_reports["T1"]["bank"]["filled_slots"] < 4),
        "t1_eval_slot": {"after_T1": t1_slots, "after_T2": t2_slots, "after_T3": t3_slots},
        "t1_eval_stable_through_T3": t1_stable,
        "t1_eval_windows_stable_through_T3": t1_windows_stable,
        # Scored train-side calibration-validation stability (never eval).
        "t1_validation_slot": {
            stage: slot for stage, slot in zip(cl_data.TASK_NAMES, val_slots)
        },
        "t1_validation_stable_through_T3": t1_validation_stable,
        "t1_validation_windows_stable_through_T3": t1_validation_windows_stable,
        "selection_uses_held_out_eval": False,
        "task_dominant_slots": task_dominant,
        "task_dominant_distinct": len(set(task_dominant.values())),
        "task_purity": task_purity,
        "task_purity_mean": float(np.mean(list(task_purity.values()))),
        "eval_placement": eval_placement,
        "source_placement": source_placement,
        "stages": stage_reports,
        "final_bank": final_bank,
    }


def _policy_candidates() -> list[dict[str, Any]]:
    """Candidate policy grid anchored on the three Step 1 families."""
    out: list[dict[str, Any]] = []
    thresholds = (0.65, 0.70, 0.75, 0.80, 0.8125, 0.85, 0.90)
    # Legacy reference (exact B2_proto policy) at its legacy threshold.
    out.append(
        {
            "name": "legacy_ema_new_weight_b0.9_thr0.8125",
            "family": "legacy",
            "centroid_update": "ema",
            "ema_mode": "new_weight",
            "ema_beta": 0.9,
            "sim_threshold": 0.8125,
            "claim_block": 1,
            "claim_block_mode": "consecutive",
            "lock_after_updates": 0,
            "lock_at_stage_end": False,
        }
    )
    # (a) cumulative running mean + lock-after-N (per-slot updates or stage end).
    for lock_after in (64, 256):
        for thr in thresholds:
            out.append(
                {
                    "name": f"running_mean_lock{lock_after}_thr{thr:g}",
                    "family": "a_running_mean_lock",
                    "centroid_update": "running_mean",
                    "ema_mode": "standard",
                    "ema_beta": 0.9,
                    "sim_threshold": float(thr),
                    "claim_block": 1,
                    "claim_block_mode": "consecutive",
                    "lock_after_updates": int(lock_after),
                    "lock_at_stage_end": False,
                }
            )
    for thr in thresholds:
        out.append(
            {
                "name": f"running_mean_lock_stage_end_thr{thr:g}",
                "family": "a_running_mean_lock",
                "centroid_update": "running_mean",
                "ema_mode": "standard",
                "ema_beta": 0.9,
                "sim_threshold": float(thr),
                "claim_block": 1,
                "claim_block_mode": "consecutive",
                "lock_after_updates": 0,
                "lock_at_stage_end": True,
            }
        )
    # (b) slow EMA (standard semantics: centroid <- beta*centroid + (1-beta)*x).
    for beta in (0.995, 0.999):
        for thr in thresholds:
            out.append(
                {
                    "name": f"slow_ema_b{beta:g}_thr{thr:g}",
                    "family": "b_slow_ema",
                    "centroid_update": "ema",
                    "ema_mode": "standard",
                    "ema_beta": float(beta),
                    "sim_threshold": float(thr),
                    "claim_block": 1,
                    "claim_block_mode": "consecutive",
                    "lock_after_updates": 0,
                    "lock_at_stage_end": False,
                }
            )
    # (c) block-smoothed claim rules K=4/5 (consecutive-below and block-mean),
    # with cumulative running-mean updates; also pair with slow EMA for coverage.
    for block in (4, 5):
        for mode in ("consecutive", "mean"):
            for family, update, ema_mode, beta in (
                ("c_block_claim_running_mean", "running_mean", "standard", 0.9),
                ("c_block_claim_slow_ema", "ema", "standard", 0.995),
            ):
                for thr in thresholds:
                    out.append(
                        {
                            "name": (
                                f"{family}_K{block}_{mode}_thr{thr:g}"
                            ),
                            "family": family,
                            "centroid_update": update,
                            "ema_mode": ema_mode,
                            "ema_beta": float(beta),
                            "sim_threshold": float(thr),
                            "claim_block": int(block),
                            "claim_block_mode": mode,
                            "lock_after_updates": 0,
                            "lock_at_stage_end": False,
                        }
                    )
    # A few combined block-claim + stage-end-lock candidates.
    for block in (4, 5):
        for mode in ("consecutive", "mean"):
            for thr in (0.75, 0.80, 0.8125, 0.85):
                out.append(
                    {
                        "name": f"block_claim_lockstage_K{block}_{mode}_thr{thr:g}",
                        "family": "c_block_claim_stage_lock",
                        "centroid_update": "running_mean",
                        "ema_mode": "standard",
                        "ema_beta": 0.9,
                        "sim_threshold": float(thr),
                        "claim_block": int(block),
                        "claim_block_mode": mode,
                        "lock_after_updates": 0,
                        "lock_at_stage_end": True,
                    }
                )
    return out


def _score_policy(result: Mapping[str, Any]) -> tuple:
    # Hard requirement: T1 must not exhaust all four slots.
    feasible = bool(result["t1_not_exhausted"])
    return (
        1 if feasible else 0,
        # Train-side calibration-validation stability ONLY.  Held-out
        # T*_eval / probes placement is diagnostic and never scored here.
        1 if result["t1_validation_stable_through_T3"] else 0,
        int(result["task_dominant_distinct"]),
        round(float(result["task_purity_mean"]), 6),
        # Prefer keeping more free slots after T1 only after the above.
        -int(result["slots_filled_after_T1"]),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-checkpoint", default=cl_upload.BASE_TAG)
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "phase4a"))
    parser.add_argument("--eval-dir", default=str(REPO_ROOT / "data" / "probes" / "eval"))
    parser.add_argument("--eval-shift-dir", default=str(REPO_ROOT / "data" / "probes" / "eval_shift"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--windows-per-domain", type=int, default=64)
    parser.add_argument("--steps-per-stage", type=int, default=600)
    parser.add_argument("--stream-batch-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--stats-only", action="store_true")
    parser.add_argument("--max-new-keys", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=512)
    args = parser.parse_args(argv)

    torch = pretrain.torch
    if torch is None:
        raise SystemExit("torch is not importable; set TMT_TORCH_SITE")
    import subprocess

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but unavailable")
    corpus = cl_data.load_corpus(Path(args.data_dir), verify_disjoint=True)
    seq_len = int(cl_train.BASE_SUBSTRATE["seq_len"])
    base_ref = str(args.base_checkpoint)
    if Path(base_ref).is_file():
        base_path = Path(base_ref)
    else:
        resolved = cl_upload.resolve_base_checkpoint(
            base_ref,
            dest_dir=DEFAULT_BASE_DIR,
            expected_sha256=cl_upload.BASE_SHA256,
        )
        base_path = Path(resolved["path"])
    base_sha = hashlib.sha256(base_path.read_bytes()).hexdigest()
    if base_sha != cl_upload.BASE_SHA256:
        raise SystemExit(f"base sha mismatch: {base_sha} != {cl_upload.BASE_SHA256}")

    pretrain_cfg = cl_train.build_pretrain_config(
        substrate=cl_train.BASE_SUBSTRATE,
        seq_len=seq_len,
        batch_size=int(args.batch_size),
        precision="fp32",
        seed=int(args.seed),
        out_dir=str(DEFAULT_RUN_DIR),
    )
    model = cl_train.build_model(pretrain_cfg, device=device)
    cl_train.load_base_weights(
        model, str(base_path), expected_sha256=cl_upload.BASE_SHA256, verify_sha=True
    )
    model.eval()
    runner = _KeyRunner(model, pretrain_cfg, device, layer=8)

    stages = _stream_plan(
        corpus,
        seed=int(args.seed),
        steps=int(args.steps_per_stage),
        batch_size=int(args.stream_batch_size),
        seq_len=seq_len,
    )
    unique, stats_digests, stage_digests, _unused, add_row = _collect_windows(
        corpus, stages, seed=int(args.seed), seq_len=seq_len,
        windows_per_domain=int(args.windows_per_domain),
    )
    eval_digests = _collect_eval_rows(
        corpus, eval_dir=Path(args.eval_dir), eval_shift_dir=Path(args.eval_shift_dir),
        seq_len=seq_len, add_row=add_row,
    )

    cache_path = Path(args.cache)
    cache = _load_key_cache(cache_path)
    missing = [digest for digest in unique if digest not in cache]
    print(
        f"[calib] unique windows={len(unique)} cached={len(cache)} missing={len(missing)}",
        flush=True,
    )
    parity_ids = None
    if missing:
        parity_ids = np.stack(
            [np.frombuffer(unique[missing[0]], dtype=np.uint8)], axis=0
        )
        parity = runner.check_parity(
            torch.from_numpy(parity_ids.astype(np.int64, copy=False)).to(device)
        )
        print(f"[calib] early-exit parity max_abs={parity:.3e}", flush=True)
    to_compute = missing if not args.max_new_keys else missing[: int(args.max_new_keys)]
    started = time.perf_counter()
    done = 0
    for start in range(0, len(to_compute), int(args.batch_size)):
        batch_digests = to_compute[start:start + int(args.batch_size)]
        # Rows may have different lengths (short probes are un-tiled), so
        # batch only equal-length rows together before stacking.
        by_length: dict[int, list[str]] = {}
        for digest in batch_digests:
            by_length.setdefault(len(unique[digest]), []).append(digest)
        computed: dict[str, np.ndarray] = {}
        for digests in by_length.values():
            rows = np.stack(
                [np.frombuffer(unique[d], dtype=np.uint8) for d in digests], axis=0
            )
            keys = runner.keys_for_rows(rows, batch_size=int(args.batch_size))
            computed.update({d: key for d, key in zip(digests, keys)})
        for digest in batch_digests:
            cache[digest] = computed[digest]
            unique.pop(digest, None)
        done += len(batch_digests)
        if done % max(1, int(args.save_every)) < int(args.batch_size):
            _save_key_cache(cache_path, cache)
            elapsed = time.perf_counter() - started
            rate = float(done) / max(elapsed, 1e-9)
            remaining = len(to_compute) - done
            print(
                f"[calib] keys {done}/{len(to_compute)} "
                f"elapsed={elapsed:.1f}s rate={rate:.2f} win/s "
                f"eta={remaining / max(rate, 1e-9):.0f}s",
                flush=True,
            )
    if to_compute:
        _save_key_cache(cache_path, cache)
    missing_after = [d for d in stats_digests_all(stats_digests, stage_digests, eval_digests) if d not in cache]
    if missing_after:
        print(
            f"[calib] waiting on {len(missing_after)} uncached windows "
            f"(--max-new-keys truncation); writing partial summary",
            flush=True,
        )
        partial_out = Path(args.out)
        partial_out.parent.mkdir(parents=True, exist_ok=True)
        partial_summary = {
            "schema": SCHEMA,
            "status": "PARTIAL",
            "reason": "max_new_keys_truncation",
            "missing_windows": len(missing_after),
            "cached_windows": len(cache),
            "key_cache_path": str(cache_path),
            "generated_utc": __import__("datetime").datetime.now(
                __import__("datetime").timezone.utc
            ).isoformat(),
            "base_checkpoint": {
                "path": str(base_path),
                "sha256": base_sha,
            },
        }
        import os
        import tempfile

        payload = json.dumps(partial_summary, indent=2, sort_keys=True) + "\n"
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(partial_out.parent),
                prefix=f".{partial_out.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, partial_out)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        print(f"[calib] wrote partial summary {partial_out}", flush=True)
        return 0
    keys = {d: np.asarray(cache[d], dtype=np.float32) for d in cache}
    if any(d not in keys for d in stats_digests_all(stats_digests, stage_digests, eval_digests)):
        return 0

    # -- single-window cosine stats ---------------------------------------
    norm_keys = {d: _normalize_rows(v[None, :])[0] for d, v in keys.items()}
    within: dict[str, Any] = {}
    between: dict[str, Any] = {}
    by_name = {
        name: np.stack([norm_keys[d] for d in ds], axis=0)
        for name, ds in stats_digests.items()
    }
    for name in SOURCES:
        mat = by_name[name]
        sims = mat @ mat.T
        idx = np.triu_indices(mat.shape[0], 1)
        within[name] = _percentiles(sims[idx])
    all_within: list[np.ndarray] = []
    for i, left in enumerate(SOURCES):
        a = by_name[left]
        all_within.append((a @ a.T)[np.triu_indices(a.shape[0], 1)])
        for right in SOURCES[i + 1:]:
            b = by_name[right]
            mat = (a @ b.T).ravel()
            between[f"{left}-{right}"] = _percentiles(mat)
    all_between = np.concatenate(
        [
            (by_name[left] @ by_name[right].T).ravel()
            for i, left in enumerate(SOURCES)
            for right in SOURCES[i + 1:]
        ]
    )
    stats_block = {
        "layer": 8,
        "windows_per_domain": int(args.windows_per_domain),
        "parity_max_abs": runner.parity_max_abs,
        "within": within,
        "between": between,
        "all_within": _percentiles(np.concatenate(all_within)),
        "all_between": _percentiles(all_between),
    }
    print("[calib] within/between stats computed", flush=True)
    for name in SOURCES:
        print(f"  within {name}: {within[name]}", flush=True)
    print(f"  all_within: {stats_block['all_within']}", flush=True)
    print(f"  all_between: {stats_block['all_between']}", flush=True)
    for name, pct in between.items():
        print(f"  between {name}: {pct}", flush=True)

    if args.stats_only:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "schema": SCHEMA,
                    "base_checkpoint": {
                        "path": str(base_path), "sha256": base_sha,
                    },
                    "stats": stats_block,
                },
                indent=2, sort_keys=True,
            ) + "\n",
            encoding="utf-8",
        )
        return 0

    # -- sequential stream simulation -------------------------------------
    keys_by_stage: list[list[tuple[str, np.ndarray]]] = []
    for entries in stage_digests:
        keys_by_stage.append(
            [(source, norm_keys[digest]) for source, digest in entries]
        )
    eval_keys = {
        name: np.stack([norm_keys[d] for d in ds], axis=0)
        for name, ds in eval_digests.items()
    }
    candidates = _policy_candidates()
    print(f"[calib] simulating {len(candidates)} policy candidates", flush=True)
    results: dict[str, Any] = {}
    for index, policy in enumerate(candidates):
        name = str(policy["name"])
        results[name] = _simulate_policy(policy, keys_by_stage, eval_keys)
        if (index + 1) % 25 == 0:
            print(f"[calib] simulated {index + 1}/{len(candidates)}", flush=True)
    ranked = sorted(results.items(), key=lambda item: _score_policy(item[1]), reverse=True)
    winner_name, winner = ranked[0]
    print(
        f"[calib] winner {winner_name}: slots_T1={winner['slots_consumed_T1']} "
        f"t1_validation_stable={winner['t1_validation_stable_through_T3']} "
        f"t1_eval_stable={winner['t1_eval_stable_through_T3']} "
        f"distinct={winner['task_dominant_distinct']} "
        f"purity={winner['task_purity_mean']:.4f}",
        flush=True,
    )
    output = {
        "schema": SCHEMA,
        "generated_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        "base_checkpoint": {
            "path": str(base_path),
            "sha256": base_sha,
            "tag": cl_upload.BASE_TAG,
        },
        "layer": 8,
        "stats": stats_block,
        "stream": {
            "seed": int(args.seed),
            "steps_per_stage": int(args.steps_per_stage),
            "batch_size": int(args.stream_batch_size),
            "grad_accum": 1,
            "seq_len": seq_len,
            "windows_per_stage": int(args.steps_per_stage) * int(args.stream_batch_size),
            "mix": {"task": 0.65, "fw_replay": 0.25, "synth": 0.10},
            "sources": list(STREAM_SOURCES),
            "eval_sets": list(EVAL_SETS),
            "calibration_validation": (
                "T1 task windows from the train stream; held-out T*_eval / "
                "probes sets are post-hoc diagnostics only"
            ),
            "unique_windows": len(keys),
        },
        "candidates": results,
        "ranking": [
            {
                "name": name,
                "score": list(_score_policy(result)),
                "slots_consumed_T1": result["slots_consumed_T1"],
                "t1_eval_stable_through_T3": result["t1_eval_stable_through_T3"],
                "t1_validation_stable_through_T3": result[
                    "t1_validation_stable_through_T3"
                ],
                "task_dominant_distinct": result["task_dominant_distinct"],
                "task_purity_mean": result["task_purity_mean"],
            }
            for name, result in ranked
        ],
        "winning_policy": {"name": winner_name, **dict(winner["policy"])},
        "winning_result": winner,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp")
    tmp.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    print(f"[calib] wrote {out_path}", flush=True)
    return 0


def stats_digests_all(stats_digests, stage_digests, eval_digests):
    out: list[str] = []
    seen: set[str] = set()
    for group in stats_digests.values():
        for d in group:
            if d not in seen:
                out.append(d); seen.add(d)
    for stage in stage_digests:
        for _source, d in stage:
            if d not in seen:
                out.append(d); seen.add(d)
    for group in eval_digests.values():
        for d in group:
            if d not in seen:
                out.append(d); seen.add(d)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
