#!/usr/bin/env python
"""Leak-free L6 centering mean, real data centroids, and MX150 calibration gate.

Strictly zero-leakage:
  - ``compute_phase35_l6_mean_and_centroids`` reads ONLY the 5 Phase 3.5
    corpus files (``coding.txt``, ``chess.txt``, ``stories.txt``, ``math.txt``,
    ``fw_replay.txt``).  It NEVER opens any ``*_eval*`` file or ``data/probes/``.
  - ``load_phase4a_train_only`` loads ONLY train slices of ``t1.txt``, ``t2.txt``,
    ``t3.txt`` (first positional 90% via ``cl_data.split_documents``), plus
    ``fw_replay.txt`` and ``synth_train.txt``.  It NEVER opens
    ``fw_retain_eval.txt``, ``synth_fact_eval.txt``, or ``data/probes/``.
  - Leak-free temporal stability validation uses the held-out last 15% tail of
    each ``train_bytes`` split, with the first 85% feeding the simulated 3-stage
    ``StageStream``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
for _entry in (REPO_ROOT / "src", TOOLS_DIR):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from tmt3.cl import data as cl_data  # noqa: E402
from tmt3.cl.prefix_routing import slice_prefix_ids  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.moe import router as moe_router  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

PHASE35_TOPICS = ("coding", "chess", "stories", "math", "fw_replay")
PHASE35_FILES = tuple(f"{t}.txt" for t in PHASE35_TOPICS)
TASK_NAMES = ("T1", "T2", "T3")
CL_TRAIN_BALANCED_SOURCES = ("T1", "T2", "T3", "fw_replay")

# Candidate 4-slot centroid constructions (used for empirical comparison).
PRETRAIN_CENTROID_MODES = (
    "routing_aligned",
    "topic_4",
    "topic_fw_coding_stories_math",
    "topic_fw_stories_code_chess",
)


def _assert_not_eval_path(path: Path) -> None:
    low = path.name.lower()
    if "eval" in low or "shift" in low or "probe" in str(path).lower():
        raise ValueError(f"zero-leakage violation: refusing to open {path}")


def _assert_safe_cl_train_path(path: Path) -> None:
    """Reject any path component containing eval/probe/shift."""
    for part in Path(path).parts:
        low = part.lower()
        if any(tok in low for tok in ("eval", "probe", "shift")):
            raise ValueError(f"zero-leakage violation: refusing to open {path}")


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()


def _unit_normalize_np(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError(f"cannot normalize vector with norm={norm}")
    return (v / norm).astype(np.float32)


def extract_pooled_layer(
    model,
    ids,
    layer: int,
    *,
    batch_size: int = 8,
    progress_label: str | None = None,
) -> np.ndarray:
    """Exact frozen-base pooled hidden state entering ``model.norms[layer]``.

    Matches ``ExpertStack.extract_keys(..., layer=layer)``: if a MoE stack is
    attached, temporarily disables adapter hooks so the extracted vector is
    always the pure base trunk representation.
    """
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("torch required; set TMT_TORCH_SITE")
    was_training = bool(model.training)
    model.eval()
    stack = getattr(model, "moe", None)
    prev_enabled = getattr(stack, "_adapters_enabled", None)
    if stack is not None:
        stack._adapters_enabled = False
    n_blocks = min(int(layer), len(model.blocks))
    device = next(model.parameters()).device
    chunks: list[np.ndarray] = []
    t_start = time.perf_counter()
    try:
        with torch.no_grad():
            arr = np.asarray(ids, dtype=np.int64)
            if arr.ndim == 1:
                arr = arr[None, :]
            total = int(arr.shape[0])
            step_bs = int(batch_size)
            report_every = max(step_bs, ((total // 4) // step_bs) * step_bs) if total > 0 else step_bs
            for lo in range(0, total, step_bs):
                t_ids = torch.from_numpy(arr[lo : lo + step_bs]).to(device)
                x = model.frontend.embed(t_ids)
                for index in range(n_blocks):
                    x = x + model.blocks[index](model.norms[index](x))
                    x = x + model.mlps[index](model.mlp_norms[index](x))
                pooled = x.mean(dim=1).float().detach().cpu().numpy()
                chunks.append(pooled)
                done = min(total, lo + step_bs)
                if progress_label and (done == total or (done % report_every == 0)):
                    el = max(1e-6, time.perf_counter() - t_start)
                    print(
                        f"  [{progress_label}] {done}/{total} win ({done/el:.2f} win/s, {el:.1f}s)",
                        flush=True,
                    )
    finally:
        if stack is not None and prev_enabled is not None:
            stack._adapters_enabled = prev_enabled
        if was_training:
            model.train()
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 0), dtype=np.float32)


def sample_windows(raw: bytes, n_windows: int, seq_len: int, seed: int) -> np.ndarray:
    """Deterministic uniform window sampler over raw byte arrays."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    if arr.size < seq_len:
        raise ValueError(f"corpus slice too small ({arr.size} B < seq_len={seq_len})")
    rng = np.random.default_rng(int(seed))
    max_start = arr.size - seq_len
    if max_start <= 0:
        return np.repeat(arr[None, :seq_len], int(n_windows), axis=0)
    starts = rng.integers(0, max_start + 1, size=int(n_windows), dtype=np.int64)
    return np.stack([arr[int(s) : int(s) + seq_len] for s in starts], axis=0)


def extract_phase35_hidden_states(
    model,
    phase35_data_dir: Path,
    *,
    layer: int = 6,
    n_windows_per_file: int = 256,
    seq_len: int = 1024,
    seed: int = 0,
    batch_size: int = 8,
    files: Sequence[str] = PHASE35_FILES,
    prefix_len: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Extract frozen-base pooled hidden states from the 5 Phase 3.5 corpus files."""
    data_dir = Path(phase35_data_dir)
    feats: dict[str, np.ndarray] = {}
    file_identity: dict[str, dict[str, Any]] = {}
    for idx, fname in enumerate(files):
        path = data_dir / fname
        _assert_not_eval_path(path)
        if not path.is_file():
            raise FileNotFoundError(f"missing Phase 3.5 corpus file: {path}")
        raw = path.read_bytes()
        file_identity[fname] = {
            "bytes": int(len(raw)),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        windows = sample_windows(raw, n_windows_per_file, seq_len, int(seed) + 1009 * idx)
        feats[Path(fname).stem] = extract_pooled_layer(
            model, slice_prefix_ids(windows, prefix_len), layer, batch_size=batch_size,
            progress_label=f"p35:{Path(fname).stem}",
        )
    return feats, file_identity


def _load_pkg_router(pkg_path: Path) -> dict[str, Any]:
    with np.load(pkg_path, allow_pickle=False) as z:
        meta = json.loads(bytes(z["meta_json"].tobytes()).decode("utf-8"))
        w = np.asarray(z["proto_centroids"], dtype=np.float32)
        w_norms = np.linalg.norm(w, axis=1, keepdims=True)
        w = w / np.maximum(w_norms, 1e-12)
        bias = (
            np.asarray(z["cosine_bias"], dtype=np.float32)
            if "cosine_bias" in z.files
            else np.zeros(w.shape[0], dtype=np.float32)
        )
        return {
            "meta": meta,
            "w": w,
            "cosine_bias": bias,
            "cosine_scale": float(meta.get("cosine_scale", 16.0)),
            "k_pre": int(meta.get("k_pre", w.shape[0])),
        }


def build_centroids_from_features(
    feats_by_topic: Mapping[str, np.ndarray],
    *,
    mode: str = "topic_4",
    pkg_path: Path | None = None,
    min_docs: int = 8,
    k_pre: int = 4,
    include_bias_in_routing: bool = True,
) -> dict[str, Any]:
    """Compute global mean ``mu`` and unit-norm centered centroids from Phase 3.5 feats."""
    all_rows = np.concatenate(
        [np.asarray(feats_by_topic[t], dtype=np.float32) for t in sorted(feats_by_topic)],
        axis=0,
    )
    mu = all_rows.mean(axis=0).astype(np.float32)
    d_model = int(mu.shape[0])

    centroids = np.zeros((int(k_pre), d_model), dtype=np.float32)
    valid_mask = np.ones(int(k_pre), dtype=bool)
    counts = [0] * int(k_pre)
    slot_descriptions: list[str] = []
    expert_topic_counts: dict[str, list[int]] | None = None

    if mode in ("topic_4", "topic_fw_coding_stories_math", "topic_fw_stories_code_chess"):
        if int(k_pre) != 4:
            raise ValueError(
                f"topic mode {mode!r} requires k_pre == 4, got k_pre={int(k_pre)}"
            )

    if mode == "unseeded" or int(k_pre) == 0:
        centroids = np.zeros((0, d_model), dtype=np.float32)
        valid_mask = np.zeros(0, dtype=bool)
        counts = []
        slot_descriptions = []
        pair_cos = []
        return {
            "mode": "unseeded",
            "proto_mean": mu,
            "proto_mean_norm": float(np.linalg.norm(mu)),
            "proto_mean_sha256": _sha256_array(mu),
            "centroids": centroids,
            "centroids_sha256": _sha256_array(centroids),
            "valid_mask": valid_mask,
            "counts": counts,
            "slot_descriptions": slot_descriptions,
            "sparse_slots": [],
            "expert_topic_counts": None,
            "centroid_pairwise_cos": pair_cos,
            "n_windows_total": int(all_rows.shape[0]),
        }

    if mode == "routing_aligned":
        if pkg_path is None:
            raise ValueError("pkg_path is required for mode='routing_aligned'")
        rp = _load_pkg_router(Path(pkg_path))
        if rp["k_pre"] != int(k_pre):
            raise ValueError(f"package k_pre={rp['k_pre']} != requested k_pre={k_pre}")
        w = rp["w"]
        bias = rp["cosine_bias"] if include_bias_in_routing else np.zeros_like(rp["cosine_bias"])
        scale = float(rp["cosine_scale"])
        expert_topic_counts = {}
        assigned_feats: list[list[np.ndarray]] = [[] for _ in range(int(k_pre))]
        for topic in sorted(feats_by_topic):
            h = np.asarray(feats_by_topic[topic], dtype=np.float32)
            hn = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
            logits = scale * (hn @ w.T) + bias[None, :]
            preds = np.argmax(logits, axis=1)
            t_counts = [int((preds == k).sum()) for k in range(int(k_pre))]
            expert_topic_counts[topic] = t_counts
            for k in range(int(k_pre)):
                sel = h[preds == k]
                if len(sel) > 0:
                    assigned_feats[k].append(sel)
        for k in range(int(k_pre)):
            if assigned_feats[k]:
                cat = np.concatenate(assigned_feats[k], axis=0)
                counts[k] = int(cat.shape[0])
                if counts[k] >= int(min_docs):
                    centroids[k] = _unit_normalize_np(cat.mean(axis=0) - mu)
                    valid_mask[k] = True
                else:
                    valid_mask[k] = False
            else:
                counts[k] = 0
                valid_mask[k] = False
            slot_descriptions.append(f"routed_e{k}")
    elif mode == "topic_4":
        groups = [
            ("coding", ("coding",)),
            ("chess", ("chess",)),
            ("stories", ("stories",)),
            ("math", ("math",)),
        ]
        for k, (label, names) in enumerate(groups):
            cat = np.concatenate([feats_by_topic[n] for n in names], axis=0)
            counts[k] = int(cat.shape[0])
            centroids[k] = _unit_normalize_np(cat.mean(axis=0) - mu)
            slot_descriptions.append(label)
    elif mode == "topic_fw_coding_stories_math":
        groups = [
            ("fw_replay", ("fw_replay",)),
            ("coding", ("coding",)),
            ("stories", ("stories",)),
            ("math", ("math",)),
        ]
        for k, (label, names) in enumerate(groups):
            cat = np.concatenate([feats_by_topic[n] for n in names], axis=0)
            counts[k] = int(cat.shape[0])
            centroids[k] = _unit_normalize_np(cat.mean(axis=0) - mu)
            slot_descriptions.append(label)
    elif mode == "topic_fw_stories_code_chess":
        groups = [
            ("fw_replay", ("fw_replay",)),
            ("stories", ("stories",)),
            ("coding+math", ("coding", "math")),
            ("chess", ("chess",)),
        ]
        for k, (label, names) in enumerate(groups):
            cat = np.concatenate([feats_by_topic[n] for n in names], axis=0)
            counts[k] = int(cat.shape[0])
            centroids[k] = _unit_normalize_np(cat.mean(axis=0) - mu)
            slot_descriptions.append(label)
    else:
        raise ValueError(
            f"unsupported pretrain_centroid_mode {mode!r}; choose {PRETRAIN_CENTROID_MODES}"
        )

    # Pairwise cosines among valid centroids
    pair_cos = (centroids @ centroids.T).tolist()
    return {
        "mode": mode,
        "proto_mean": mu,
        "proto_mean_norm": float(np.linalg.norm(mu)),
        "proto_mean_sha256": _sha256_array(mu),
        "centroids": centroids,
        "centroids_sha256": _sha256_array(centroids),
        "valid_mask": valid_mask,
        "counts": counts,
        "slot_descriptions": slot_descriptions,
        "sparse_slots": [k for k in range(int(k_pre)) if not bool(valid_mask[k])],
        "expert_topic_counts": expert_topic_counts,
        "centroid_pairwise_cos": pair_cos,
        "n_windows_total": int(all_rows.shape[0]),
    }


def compute_phase35_l6_mean(
    model,
    phase35_data_dir: Path,
    *,
    layer: int = 6,
    n_windows_per_file: int = 256,
    seq_len: int = 1024,
    seed: int = 0,
    batch_size: int = 8,
    files: Sequence[str] = PHASE35_FILES,
    prefix_len: int | None = None,
) -> dict[str, Any]:
    """Compute leak-free global L_split mean ``mu`` from the 5 Phase 3.5 corpus files.

    Strictly zero-leakage: reads ONLY ``coding.txt``, ``chess.txt``,
    ``stories.txt``, ``math.txt``, and ``fw_replay.txt`` with equal-weighted
    deterministic windows.  NEVER accesses any ``*_eval*`` or ``probes/`` file.
    """
    feats, file_identity = extract_phase35_hidden_states(
        model,
        phase35_data_dir,
        layer=layer,
        n_windows_per_file=n_windows_per_file,
        seq_len=seq_len,
        seed=seed,
        batch_size=batch_size,
        prefix_len=prefix_len,
        files=files,
    )
    all_rows = np.concatenate(
        [np.asarray(feats[t], dtype=np.float32) for t in sorted(feats)],
        axis=0,
    )
    mu = all_rows.mean(axis=0).astype(np.float32)
    return {
        "proto_mean": mu,
        "proto_mean_norm": float(np.linalg.norm(mu)),
        "proto_mean_sha256": _sha256_array(mu),
        "layer": int(layer),
        "n_windows_per_file": int(n_windows_per_file),
        "seq_len": int(seq_len),
        "seed": int(seed),
        "n_windows_total": int(all_rows.shape[0]),
        "per_file_windows": {k: int(v.shape[0]) for k, v in sorted(feats.items())},
        "phase35_data_identity": {
            "files": file_identity,
            "n_windows_per_file": int(n_windows_per_file),
            "seq_len": int(seq_len),
            "seed": int(seed),
        },
    }


def compute_cl_train_l6_mean(
    model,
    cl_data_dir: Path,
    *,
    layer: int = 6,
    windows_per_source: int = 256,
    seed: int = 0,
    seq_len: int = 1024,
    batch_size: int = 8,
    device: Any = None,
    precision: str = "fp32",
    prefix_len: int | None = None,
) -> dict[str, Any]:
    """Compute leak-free global L_split mean mu from the 4 balanced Phase 4a train streams.

    Uses ONLY train-only streams ``T1``, ``T2``, ``T3`` and ``fw_replay`` (first-85%
    train documents) with equal weighted deterministic windows. Never opens any
    eval/probe/shift path, ``synth_fact_eval``, or ``fw_retain_eval``.
    """
    data_dir = Path(cl_data_dir)
    _assert_safe_cl_train_path(data_dir)
    corpus = load_phase4a_train_only(data_dir)
    raw_by_source = {
        "T1": corpus.tasks["T1"].train_bytes,
        "T2": corpus.tasks["T2"].train_bytes,
        "T3": corpus.tasks["T3"].train_bytes,
        "fw_replay": corpus.fw_replay_bytes,
    }
    feats: dict[str, np.ndarray] = {}
    source_identity: dict[str, dict[str, Any]] = {}
    for idx, source in enumerate(CL_TRAIN_BALANCED_SOURCES):
        raw = raw_by_source[source]
        source_identity[source] = {
            "bytes": int(len(raw)),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        windows = sample_windows(
            raw, int(windows_per_source), int(seq_len), int(seed) + 1009 * idx
        )
        feats[source] = extract_pooled_layer(
            model,
            slice_prefix_ids(windows, prefix_len),
            layer,
            batch_size=batch_size,
            progress_label=f"cl_train:{source}",
        )
    all_rows = np.concatenate(
        [np.asarray(feats[s], dtype=np.float32) for s in CL_TRAIN_BALANCED_SOURCES],
        axis=0,
    )
    mu = all_rows.mean(axis=0).astype(np.float32)
    return {
        "proto_mean": mu,
        "proto_mean_source": "cl_train",
        "proto_mean_norm": float(np.linalg.norm(mu)),
        "proto_mean_sha256": _sha256_array(mu),
        "layer": int(layer),
        "windows_per_source": int(windows_per_source),
        "n_windows_total": int(all_rows.shape[0]),
        "per_source_windows": {
            s: int(feats[s].shape[0]) for s in CL_TRAIN_BALANCED_SOURCES
        },
        "source_identity": source_identity,
        "cl_train_data_identity": {
            "files": source_identity,
            "sources": list(CL_TRAIN_BALANCED_SOURCES),
            "windows_per_source": int(windows_per_source),
            "seq_len": int(seq_len),
            "seed": int(seed),
        },
        "seq_len": int(seq_len),
        "seed": int(seed),
        "device": None if device is None else str(device),
        "precision": str(precision),
    }


def compute_phase35_l6_mean_and_centroids(
    model,
    phase35_data_dir: Path,
    *,
    layer: int = 6,
    mode: str = "topic_4",
    pkg_path: Path | None = None,
    n_windows_per_file: int = 256,
    seq_len: int = 1024,
    seed: int = 0,
    batch_size: int = 8,
    min_docs: int = 8,
    k_pre: int = 4,
    files: Sequence[str] = PHASE35_FILES,
) -> dict[str, Any]:
    """End-to-end leak-free helper importable by ``run_phase35_upcycle.py``."""
    feats, file_identity = extract_phase35_hidden_states(
        model,
        phase35_data_dir,
        layer=layer,
        n_windows_per_file=n_windows_per_file,
        seq_len=seq_len,
        seed=seed,
        batch_size=batch_size,
        files=files,
    )
    out = build_centroids_from_features(
        feats, mode=mode, pkg_path=pkg_path, min_docs=min_docs, k_pre=k_pre
    )
    out["layer"] = int(layer)
    out["n_windows_per_file"] = int(n_windows_per_file)
    out["seq_len"] = int(seq_len)
    out["seed"] = int(seed)
    out["phase35_data_identity"] = {
        "files": file_identity,
        "n_windows_per_file": int(n_windows_per_file),
        "seq_len": int(seq_len),
        "seed": int(seed),
    }
    return out


# ---------------------------------------------------------------------------
# Strictly train-only Phase 4a loader (NEVER touches *_eval* or probes/)
# ---------------------------------------------------------------------------
@dataclass
class _TrainOnlyCorpus:
    tasks: dict[str, Any]
    fw_replay_bytes: bytes
    synth_train_stream: bytes
    file_info: dict[str, dict[str, Any]]


@dataclass
class _TrainOnlySplit:
    train_bytes: bytes


def load_phase4a_train_only(cl_data_dir: Path) -> _TrainOnlyCorpus:
    """Load ONLY train splits of Phase 4a; NEVER opens any ``*_eval*`` file."""
    data_dir = Path(cl_data_dir)
    tasks: dict[str, _TrainOnlySplit] = {}
    file_info: dict[str, dict[str, Any]] = {}
    for task_name in TASK_NAMES:
        fname = cl_data.TASK_FILES[task_name]
        path = data_dir / fname
        _assert_not_eval_path(path)
        raw = path.read_bytes()
        file_info[fname] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        train_docs, _eval_docs_discarded = cl_data.split_documents(raw)
        del _eval_docs_discarded
        tasks[task_name] = _TrainOnlySplit(train_bytes=cl_data.join_documents(train_docs))

    fw_path = data_dir / "fw_replay.txt"
    _assert_not_eval_path(fw_path)
    fw_raw = fw_path.read_bytes()
    file_info["fw_replay.txt"] = {"bytes": len(fw_raw), "sha256": hashlib.sha256(fw_raw).hexdigest()}
    fw_bytes = cl_data.join_documents(cl_data.parse_documents(fw_raw))

    synth_path = data_dir / "synth_train.txt"
    _assert_not_eval_path(synth_path)
    synth_raw = synth_path.read_bytes()
    file_info["synth_train.txt"] = {"bytes": len(synth_raw), "sha256": hashlib.sha256(synth_raw).hexdigest()}
    synth_cards = cl_data.parse_synth_train(synth_raw)
    synth_stream = (
        b"\n".join(c.text.encode("utf-8") for c in synth_cards) + b"\n"
        if synth_cards
        else b""
    )
    return _TrainOnlyCorpus(
        tasks=tasks,
        fw_replay_bytes=fw_bytes,
        synth_train_stream=synth_stream,
        file_info=file_info,
    )


def split_train_and_val_tail(
    corpus: _TrainOnlyCorpus, *, val_frac: float = 0.15
) -> tuple[_TrainOnlyCorpus, dict[str, bytes]]:
    """Disjoint split of each ``train_bytes`` into (first 85% sim, last 15% val tail)."""
    sim_tasks: dict[str, _TrainOnlySplit] = {}
    val_blobs: dict[str, bytes] = {}
    for t in TASK_NAMES:
        raw = corpus.tasks[t].train_bytes
        cut = int(len(raw) * (1.0 - float(val_frac)))
        sim_tasks[t] = _TrainOnlySplit(train_bytes=raw[:cut])
        val_blobs[f"{t}_val"] = raw[cut:]
    fw_cut = int(len(corpus.fw_replay_bytes) * (1.0 - float(val_frac)))
    sim_corpus = _TrainOnlyCorpus(
        tasks=sim_tasks,
        fw_replay_bytes=corpus.fw_replay_bytes[:fw_cut],
        synth_train_stream=corpus.synth_train_stream,
        file_info=corpus.file_info,
    )
    val_blobs["fw_replay_val"] = corpus.fw_replay_bytes[fw_cut:]
    return sim_corpus, val_blobs


def preextract_stream_features(
    model,
    sim_corpus: _TrainOnlyCorpus,
    val_blobs: Mapping[str, bytes],
    *,
    layer: int = 6,
    steps_per_task: int = 600,
    batch_size: int = 8,
    grad_accum: int = 1,
    seq_len: int = 1024,
    seed: int = 0,
    val_windows: int = 64,
    extract_batch_size: int = 8,
    pool_windows_per_source: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Pre-extract frozen-base L6 vectors for exact 3-stage StageStream + val tails.

    If ``pool_windows_per_source > 0``, extracts that many distinct windows per
    train source (T1/T2/T3/fw_replay/synth) once and assigns them in order to
    the exact 600-step ``StageStream`` source-mix schedule (deterministic shuffle
    per stage/source).  If ``0``, extracts every unique window referenced by
    ``StageStream``.
    """
    stage_data: list[dict[str, Any]] = []
    if int(pool_windows_per_source) > 0:
        n_pool = int(pool_windows_per_source)
        pool_specs = [
            ("T1", sim_corpus.tasks["T1"].train_bytes),
            ("T2", sim_corpus.tasks["T2"].train_bytes),
            ("T3", sim_corpus.tasks["T3"].train_bytes),
            ("fw_replay", sim_corpus.fw_replay_bytes),
            ("synth", sim_corpus.synth_train_stream),
        ]
        pool_feats: dict[str, np.ndarray] = {}
        for idx, (pname, raw) in enumerate(pool_specs):
            # Handle synth_train_stream shorter than seq_len via periodic tiling.
            arr = np.frombuffer(raw, dtype=np.uint8)
            if arr.size < seq_len:
                rep = (seq_len + arr.size - 1) // arr.size
                raw = np.tile(arr, rep)[:seq_len].tobytes()
            wins = sample_windows(raw, n_pool, seq_len, int(seed) + 4001 + 53 * idx)
            pool_feats[pname] = extract_pooled_layer(
                model, wins, layer, batch_size=extract_batch_size,
                progress_label=f"pool:{pname}",
            )
        for stage_index, stage_name in enumerate(TASK_NAMES):
            stream = cl_data.StageStream(
                sim_corpus,  # type: ignore[arg-type]
                stage_index=stage_index,
                steps=steps_per_task,
                batch_size=batch_size,
                grad_accum=grad_accum,
                seq_len=seq_len,
                seed=seed,
                replay_ratio=0.25,
                prior_replay_ratio=0.0,
                synth_ratio=cl_data.SYNTH_TRAIN_MIX,
            )
            total = steps_per_task * grad_accum * batch_size
            rng_s = np.random.default_rng(int(seed) + 7001 + 97 * stage_index)
            all_sources = [cl_data.SOURCE_ORDER[int(c)] for c in stream.choices[:total]]
            d_model = int(pool_feats["T1"].shape[1])
            stage_feats = np.empty((total, d_model), dtype=np.float32)
            for sname in cl_data.SOURCE_ORDER:
                positions = [i for i, s in enumerate(all_sources) if s == sname]
                if not positions:
                    continue
                src_key = stage_name if sname == "task" else sname
                pf = pool_feats[src_key]
                picks = rng_s.integers(0, pf.shape[0], size=len(positions))
                stage_feats[positions] = pf[picks]
            stage_data.append(
                {
                    "stage_name": stage_name,
                    "stage_index": stage_index,
                    "feats": stage_feats,
                    "sources": all_sources,
                    "batch_size": batch_size,
                    "unique_windows": int(n_pool),
                    "total_windows": total,
                }
            )
    else:
        for stage_index, stage_name in enumerate(TASK_NAMES):
            stream = cl_data.StageStream(
                sim_corpus,  # type: ignore[arg-type]
                stage_index=stage_index,
                steps=steps_per_task,
                batch_size=batch_size,
                grad_accum=grad_accum,
                seq_len=seq_len,
                seed=seed,
                replay_ratio=0.25,
                prior_replay_ratio=0.0,
                synth_ratio=cl_data.SYNTH_TRAIN_MIX,
            )
            all_inputs = np.empty(
                (steps_per_task * grad_accum * batch_size, seq_len), dtype=np.uint8
            )
            all_sources: list[str] = []
            pos = 0
            for local_step in range(steps_per_task):
                inputs, _targets = stream.batch_for_step(local_step)
                n = int(inputs.shape[0])
                all_inputs[pos : pos + n] = np.asarray(inputs, dtype=np.uint8)
                slot_base = local_step * batch_size * grad_accum
                all_sources.extend(
                    cl_data.SOURCE_ORDER[int(c)]
                    for c in stream.choices[slot_base : slot_base + n]
                )
                pos += n
            digest_to_idx: dict[bytes, int] = {}
            unique_rows: list[np.ndarray] = []
            row_map = np.empty(pos, dtype=np.int64)
            for i in range(pos):
                d = hashlib.blake2b(all_inputs[i].tobytes(), digest_size=16).digest()
                idx = digest_to_idx.get(d)
                if idx is None:
                    idx = len(unique_rows)
                    digest_to_idx[d] = idx
                    unique_rows.append(all_inputs[i])
                row_map[i] = idx
            unique_arr = np.stack(unique_rows, axis=0)
            unique_feats = extract_pooled_layer(
                model, unique_arr, layer, batch_size=extract_batch_size,
                progress_label=f"stage:{stage_name}",
            )
            stage_feats = unique_feats[row_map]
            stage_data.append(
                {
                    "stage_name": stage_name,
                    "stage_index": stage_index,
                    "feats": stage_feats,
                    "sources": all_sources,
                    "batch_size": batch_size,
                    "unique_windows": len(unique_rows),
                    "total_windows": pos,
                }
            )

    val_feats: dict[str, np.ndarray] = {}
    for idx, (label, raw) in enumerate(sorted(val_blobs.items())):
        wins = sample_windows(raw, val_windows, seq_len, int(seed) + 9001 + 31 * idx)
        val_feats[label] = extract_pooled_layer(
            model, wins, layer, batch_size=extract_batch_size,
            progress_label=f"val:{label}",
        )
    return stage_data, val_feats


def compute_pairwise_centered_cosine(
    mu: np.ndarray,
    pretrain_centroids: np.ndarray,
    slot_descriptions: Sequence[str],
    phase35_feats: Mapping[str, np.ndarray],
    val_feats: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Full pairwise centered cosine matrix between pretrain/topic centroids & T1..T3."""
    def centered_unit(arr: np.ndarray) -> np.ndarray:
        return _unit_normalize_np(arr.mean(axis=0) - mu)

    rows: dict[str, np.ndarray] = {}
    for k, desc in enumerate(slot_descriptions):
        norm = float(np.linalg.norm(pretrain_centroids[k]))
        if norm > 1e-6:
            rows[f"c{k}_{desc}"] = pretrain_centroids[k] / norm
    for topic in sorted(phase35_feats):
        rows[topic] = centered_unit(phase35_feats[topic])

    cols: dict[str, np.ndarray] = {}
    for key in sorted(val_feats):
        cols[key] = centered_unit(val_feats[key])

    row_keys = list(rows.keys())
    col_keys = list(cols.keys())
    matrix: dict[str, dict[str, float]] = {}
    for rk in row_keys:
        matrix[rk] = {ck: round(float(np.dot(rows[rk], cols[ck])), 4) for ck in col_keys}
    # Also within-group distribution of max cosine to pretrain centroids
    max_cos_dist: dict[str, dict[str, float]] = {}
    if pretrain_centroids.size > 0:
        valid_c = pretrain_centroids[np.linalg.norm(pretrain_centroids, axis=1) > 1e-6]
    else:
        valid_c = pretrain_centroids
    if valid_c.shape[0] > 0:
        for label, arr in sorted(list(phase35_feats.items()) + list(val_feats.items())):
            xc = arr - mu[None, :]
            xn = xc / np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-12)
            sims = xn @ valid_c.T
            mx = sims.max(axis=1)
            max_cos_dist[label] = {
                "mean": round(float(mx.mean()), 4),
                "p10": round(float(np.percentile(mx, 10)), 4),
                "p50": round(float(np.percentile(mx, 50)), 4),
                "p90": round(float(np.percentile(mx, 90)), 4),
            }
    return {
        "row_labels": row_keys,
        "col_labels": col_keys,
        "matrix": matrix,
        "max_cos_to_pretrain": max_cos_dist,
    }


def simulate_cl_routing(
    stage_data: Sequence[Mapping[str, Any]],
    val_feats: Mapping[str, np.ndarray],
    centroid_bundle: Mapping[str, Any],
    *,
    sim_threshold: float,
    k_pre: int = 4,
    k_cl_free: int = 4,
    claim_block: int = 4,
    claim_block_mode: str = "consecutive",
    lock_at_stage_end: bool = True,
    layer: int = 6,
) -> dict[str, Any]:
    """Run exact MoERouter proto dynamics over cached 3-stage StageStream L6 states."""
    torch = pretrain.torch
    mu = np.asarray(centroid_bundle["proto_mean"], dtype=np.float32)
    centroids = np.asarray(centroid_bundle["centroids"], dtype=np.float32)
    valid_mask = [bool(v) for v in centroid_bundle["valid_mask"]]
    d_model = int(mu.shape[0])
    n_experts = int(k_pre) + int(k_cl_free)

    rcfg = moe_router.RouterConfig(
        n_experts=n_experts,
        top_k=1,
        mode="proto",
        proto_layer=int(layer),
        sim_threshold=float(sim_threshold),
        centroid_update="running_mean",
        ema_mode="standard",
        claim_block=int(claim_block),
        claim_block_mode=str(claim_block_mode),
        lock_at_stage_end=bool(lock_at_stage_end),
    )
    router = moe_router.MoERouter(d_model, rcfg)
    router.set_proto_mean(mu)
    with torch.no_grad():
        for k in range(int(k_pre)):
            if valid_mask[k]:
                router.proto_centroids[k].copy_(torch.from_numpy(centroids[k]))
                router.proto_counts[k] = 1
                router.proto_filled[k] = True
                router.proto_locked[k] = True
                router.active_mask[k] = True
            else:
                router.proto_centroids[k].zero_()
                router.proto_counts[k] = 0
                router.proto_filled[k] = False
                router.proto_locked[k] = True
                router.active_mask[k] = False

    stage_reports: dict[str, Any] = {}
    val_history: dict[str, dict[str, Any]] = {}

    for stage in stage_data:
        sname = str(stage["stage_name"])
        feats = torch.from_numpy(np.asarray(stage["feats"], dtype=np.float32))
        sources = list(stage["sources"])
        bs = int(stage["batch_size"])
        counts = [0] * n_experts
        src_routing: dict[str, list[int]] = {s: [0] * n_experts for s in cl_data.SOURCE_ORDER}
        for lo in range(0, len(sources), bs):
            hi = lo + bs
            idx = router.proto_assign(
                feats[lo:hi],
                update=True,
                stage=sname,
                step=lo // bs,
                source=sources[lo:hi],
            ).reshape(-1).tolist()
            for j, e in enumerate(idx):
                ei = int(e)
                counts[ei] += 1
                src_routing[sources[lo + j]][ei] += 1
        router.end_stage(sname)
        stage_reports[sname] = {
            "assignment_counts": counts,
            "source_routing": src_routing,
            "claims_so_far": len(router.proto_claim_log),
            "filled_mask": [bool(v) for v in router.proto_filled.tolist()],
        }

        eval_point = f"after_{sname}"
        ep_map: dict[str, Any] = {}
        for vlabel, varr in sorted(val_feats.items()):
            vt = torch.from_numpy(np.asarray(varr, dtype=np.float32))
            vidx = router.proto_assign(vt, update=False).reshape(-1).tolist()
            vc = [0] * n_experts
            for e in vidx:
                vc[int(e)] += 1
            dom = int(np.argmax(vc))
            ep_map[vlabel] = {
                "counts": vc,
                "dominant_slot": dom,
                "purity": round(float(vc[dom]) / max(1, len(vidx)), 4),
            }
        val_history[eval_point] = ep_map

    # Check Hard Step 2 Gate
    t_slots: dict[str, int] = {}
    t_train_purity: dict[str, float] = {}
    t_val_purity_final: dict[str, float] = {}
    for tname in TASK_NAMES:
        task_counts = stage_reports[tname]["source_routing"]["task"]
        dom = int(np.argmax(task_counts))
        t_slots[tname] = dom
        t_train_purity[tname] = round(float(task_counts[dom]) / max(1, sum(task_counts)), 4)
        v_final = val_history["after_T3"][f"{tname}_val"]
        t_val_purity_final[tname] = float(v_final["purity"])

    distinct_cl_slots = (
        len(set(t_slots.values())) == 3
        and all(slot >= int(k_pre) for slot in t_slots.values())
    )
    fw_after_t3 = val_history["after_T3"]["fw_replay_val"]
    fw_pretrain_frac_final = (
        float(sum(fw_after_t3["counts"][: int(k_pre)])) / max(1, sum(fw_after_t3["counts"]))
        if int(k_pre) > 0
        else 0.0
    )
    fw_stage_pretrain_frac = {}
    for tname in TASK_NAMES:
        fc = stage_reports[tname]["source_routing"]["fw_replay"]
        fw_stage_pretrain_frac[tname] = (
            round(float(sum(fc[: int(k_pre)])) / max(1, sum(fc)), 4)
            if int(k_pre) > 0
            else 0.0
        )
    all_val_match_train_slot = all(
        val_history["after_T3"][f"{t}_val"]["dominant_slot"] == t_slots[t]
        and t_slots[t] >= int(k_pre)
        for t in TASK_NAMES
    )
    no_swallow = (
        (all_val_match_train_slot and fw_pretrain_frac_final > 0.5)
        if int(k_pre) > 0
        else all_val_match_train_slot
    )
    t1_doms = [val_history[ep]["T1_val"]["dominant_slot"] for ep in ("after_T1", "after_T2", "after_T3")]
    t2_doms = [val_history[ep]["T2_val"]["dominant_slot"] for ep in ("after_T2", "after_T3")]
    t3_dom_final = val_history["after_T3"]["T3_val"]["dominant_slot"]
    temporal_stable = (
        t1_doms[0] == t1_doms[1] == t1_doms[2] == t_slots["T1"]
        and t2_doms[0] == t2_doms[1] == t_slots["T2"]
        and t3_dom_final == t_slots["T3"]
    )
    min_train_purity = min(t_train_purity.values())
    min_val_purity = min(t_val_purity_final.values())
    gate_pass = bool(distinct_cl_slots and no_swallow and temporal_stable)
    gate_high_purity = bool(gate_pass and min_train_purity >= 0.80 and min_val_purity >= 0.80)
    val_purity_after_t3_all = {
        k: float(val_history["after_T3"][k]["purity"])
        for k in sorted(val_history["after_T3"].keys())
    }
    fw_after_t3_dom = int(fw_after_t3["dominant_slot"])

    return {
        "sim_threshold": float(sim_threshold),
        "k_pre": int(k_pre),
        "k_cl_free": int(k_cl_free),
        "task_cl_slots": t_slots,
        "task_dominant_slots": t_slots,
        "task_train_purity": t_train_purity,
        "train_purity": t_train_purity,
        "task_val_purity_after_T3": t_val_purity_final,
        "val_purity_after_T3": val_purity_after_t3_all,
        "min_train_purity": float(min_train_purity),
        "min_val_purity_after_T3": float(min_val_purity),
        "fw_replay_pretrain_frac_by_stage": fw_stage_pretrain_frac,
        "fw_replay_pretrain_frac_val_after_T3": round(fw_pretrain_frac_final, 4),
        "fw_replay_val_counts_after_T3": list(fw_after_t3["counts"]),
        "fw_replay_val_dominant_after_T3": fw_after_t3_dom,
        "fw_replay_has_own_slot": bool(fw_after_t3_dom not in set(t_slots.values())),
        "t1_val_dominant_across_stages": t1_doms,
        "t1_val_slots_by_stage": {
            "after_T1": t1_doms[0], "after_T2": t1_doms[1], "after_T3": t1_doms[2],
        },
        "t2_val_dominant_across_stages": t2_doms,
        "t2_val_slots_by_stage": {
            "after_T2": t2_doms[0], "after_T3": t2_doms[1],
        },
        "t3_val_dominant_after_T3": t3_dom_final,
        "t3_val_slot_after_T3": t3_dom_final,
        "criteria": {
            "distinct_cl_slots": bool(distinct_cl_slots),
            "no_pretrain_swallow": bool(no_swallow),
            "temporal_stability": bool(temporal_stable),
            "min_purity_ge_80pct": bool(min_train_purity >= 0.80 and min_val_purity >= 0.80),
        },
        "gate_pass": gate_pass,
        "gate_high_purity": gate_high_purity,
        "claims": [dict(c) for c in router.proto_claim_log],
        "claim_log": [dict(c) for c in router.proto_claim_log],
        "stages": stage_reports,
        "val_history": val_history,
        "filled_slots_final": int(router.proto_filled.sum().item()),
        "active_slots_final": int(router.active_mask.sum().item()),
    }


def _score_sweep_entry(entry: Mapping[str, Any]) -> tuple:
    return (
        1 if entry["gate_high_purity"] else 0,
        1 if entry["gate_pass"] else 0,
        round(min(entry["min_train_purity"], entry["min_val_purity_after_T3"]), 4),
        round(entry["fw_replay_pretrain_frac_val_after_T3"], 4),
        -abs(entry["filled_slots_final"] - 7),
    )


def _file_fingerprint_identity(path: Path) -> dict[str, Any]:
    """Return a deterministic content/stat identity for cache fingerprinting."""
    p = Path(path)
    if not p.is_file():
        return {"path": str(p), "resolved_path": str(p.resolve()), "exists": False}
    stat = p.stat()
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(p),
        "resolved_path": str(p.resolve()),
        "exists": True,
        "bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": digest.hexdigest(),
    }


def _feature_cache_fingerprint(
    *,
    label: str,
    ckpt_path: Path,
    phase35_data_dir: Path,
    cl_data_dir: Path,
    layer: int,
    n_windows_per_file: int,
    pool_windows_per_source: int,
    steps_per_task: int,
    val_windows: int,
    seq_len: int,
    batch_size: int,
    grad_accum: int,
    val_frac: float,
    seed: int,
) -> str:
    """Hash checkpoint, data files, and extraction config into a cache fingerprint."""
    p35_dir = Path(phase35_data_dir)
    cl_dir = Path(cl_data_dir)
    cl_fnames = [cl_data.TASK_FILES[t] for t in TASK_NAMES] + [
        "fw_replay.txt",
        "synth_train.txt",
    ]
    payload = {
        "label": str(label),
        "checkpoint": _file_fingerprint_identity(Path(ckpt_path)),
        "phase35_data_dir": {
            "path": str(p35_dir),
            "resolved_path": str(p35_dir.resolve()),
            "files": {
                fname: _file_fingerprint_identity(p35_dir / fname)
                for fname in PHASE35_FILES
            },
        },
        "cl_data_dir": {
            "path": str(cl_dir),
            "resolved_path": str(cl_dir.resolve()),
            "files": {
                fname: _file_fingerprint_identity(cl_dir / fname)
                for fname in cl_fnames
            },
        },
        "layer": int(layer),
        "n_windows_per_file": int(n_windows_per_file),
        "pool_windows_per_source": int(pool_windows_per_source),
        "steps_per_task": int(steps_per_task),
        "val_windows": int(val_windows),
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "grad_accum": int(grad_accum),
        "val_frac": repr(float(val_frac)),
        "seed": int(seed),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def evaluate_checkpoint(
    *,
    label: str,
    ckpt_path: Path,
    pkg_path: Path | None,
    phase35_data_dir: Path,
    cl_data_dir: Path,
    modes: Sequence[str],
    thresholds: Sequence[float],
    k_pre: int = 4,
    k_cl_free: int = 4,
    layer: int = 6,
    n_windows_per_file: int = 256,
    seq_len: int = 1024,
    steps_per_task: int = 600,
    batch_size: int = 8,
    grad_accum: int = 1,
    val_frac: float = 0.15,
    val_windows: int = 64,
    pool_windows_per_source: int = 0,
    cache_dir: Path | None = None,
    seed: int = 0,
    device_name: str = "cuda",
) -> dict[str, Any]:
    torch = pretrain.torch
    t0 = time.perf_counter()
    cache_file = None
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cache_file = (
            Path(cache_dir)
            / f"{label}_L{layer}_n{n_windows_per_file}_p{pool_windows_per_source}_s{steps_per_task}_val{val_windows}_seed{seed}.npz"
        )

    train_corpus = load_phase4a_train_only(cl_data_dir)
    cache_fingerprint = _feature_cache_fingerprint(
        label=label,
        ckpt_path=ckpt_path,
        phase35_data_dir=phase35_data_dir,
        cl_data_dir=cl_data_dir,
        layer=layer,
        n_windows_per_file=n_windows_per_file,
        pool_windows_per_source=pool_windows_per_source,
        steps_per_task=steps_per_task,
        val_windows=val_windows,
        seq_len=seq_len,
        batch_size=batch_size,
        grad_accum=grad_accum,
        val_frac=val_frac,
        seed=seed,
    )
    cache_loaded = False
    if cache_file is not None and cache_file.is_file():
        with np.load(cache_file, allow_pickle=False) as z:
            cached_meta = json.loads(bytes(z["meta_json"].tobytes()).decode("utf-8"))
            cached_fingerprint = cached_meta.get("cache_fingerprint")
            if cached_fingerprint != cache_fingerprint:
                print(
                    f"[calib:{label}] ignoring stale feature cache {cache_file} "
                    f"(fingerprint {'missing' if cached_fingerprint is None else 'mismatch'})",
                    flush=True,
                )
            else:
                print(f"[calib:{label}] loading cached L{layer} features from {cache_file}", flush=True)
                meta = cached_meta
                base_info = meta["base_info"]
                p35_id = meta["p35_id"]
                p35_feats = {t: z[f"p35.{t}"].copy() for t in meta["p35_keys"]}
                val_feats = {k: z[f"val.{k}"].copy() for k in meta["val_keys"]}
                stage_data = []
                for s in meta["stages"]:
                    sn = s["stage_name"]
                    stage_data.append(
                        {
                            "stage_name": sn,
                            "stage_index": int(s["stage_index"]),
                            "feats": z[f"stage.{sn}.feats"].copy(),
                            "sources": list(s["sources"]),
                            "batch_size": int(s["batch_size"]),
                            "unique_windows": int(s["unique_windows"]),
                            "total_windows": int(s["total_windows"]),
                        }
                    )
                cache_loaded = True
    if not cache_loaded:
        device = torch.device(
            "cuda" if (device_name == "auto" and torch.cuda.is_available()) or device_name == "cuda" else "cpu"
        )
        cfg = cl_train.build_pretrain_config(
            substrate=cl_train.BASE_SUBSTRATE,
            seq_len=seq_len,
            batch_size=batch_size,
            precision="fp32",
            seed=seed,
        )
        model = cl_train.build_model(cfg, device=device)
        base_info = cl_train.load_base_weights(model, str(ckpt_path), verify_sha=False)
        model.eval()
        model.to(device)

        print(f"[calib:{label}] extracting Phase 3.5 L{layer} features ({n_windows_per_file}/file)...", flush=True)
        p35_feats, p35_id = extract_phase35_hidden_states(
            model, phase35_data_dir, layer=layer, n_windows_per_file=n_windows_per_file,
            seq_len=seq_len, seed=seed, batch_size=batch_size,
        )
        print(f"[calib:{label}] loading train-only Phase 4a corpus (ZERO eval/probe access)...", flush=True)
        sim_corpus, val_blobs = split_train_and_val_tail(train_corpus, val_frac=val_frac)
        print(
            f"[calib:{label}] extracting 3-stage StageStream L{layer} features (pool={pool_windows_per_source})...",
            flush=True,
        )
        stage_data, val_feats = preextract_stream_features(
            model, sim_corpus, val_blobs, layer=layer,
            steps_per_task=steps_per_task, batch_size=batch_size, grad_accum=grad_accum,
            seq_len=seq_len, seed=seed, val_windows=val_windows, extract_batch_size=batch_size,
            pool_windows_per_source=pool_windows_per_source,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if cache_file is not None:
            arrays: dict[str, np.ndarray] = {}
            for k, v in p35_feats.items():
                arrays[f"p35.{k}"] = v
            for k, v in val_feats.items():
                arrays[f"val.{k}"] = v
            stage_meta = []
            for s in stage_data:
                sn = s["stage_name"]
                arrays[f"stage.{sn}.feats"] = s["feats"]
                stage_meta.append({k: v for k, v in s.items() if k != "feats"})
            meta = {
                "base_info": base_info,
                "p35_id": p35_id,
                "p35_keys": sorted(p35_feats.keys()),
                "val_keys": sorted(val_feats.keys()),
                "stages": stage_meta,
                "cache_fingerprint": cache_fingerprint,
            }
            arrays["meta_json"] = np.frombuffer(
                json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8
            )
            np.savez(cache_file, **arrays)
            print(f"[calib:{label}] cached L{layer} features -> {cache_file}", flush=True)

    mode_results: dict[str, Any] = {}
    for mode in modes:
        if mode == "routing_aligned" and pkg_path is None:
            continue
        bundle = build_centroids_from_features(
            p35_feats, mode=mode, pkg_path=pkg_path, min_docs=8, k_pre=int(k_pre)
        )
        pairwise = compute_pairwise_centered_cosine(
            bundle["proto_mean"],
            bundle["centroids"],
            bundle["slot_descriptions"],
            p35_feats,
            val_feats,
        )
        sweep = [
            simulate_cl_routing(
                stage_data,
                val_feats,
                bundle,
                sim_threshold=float(th),
                k_pre=int(k_pre),
                k_cl_free=int(k_cl_free),
                layer=layer,
            )
            for th in thresholds
        ]
        best = max(sweep, key=_score_sweep_entry)
        mode_results[mode] = {
            "k_pre": int(k_pre),
            "k_cl_free": int(k_cl_free),
            "proto_mean_norm": bundle["proto_mean_norm"],
            "proto_mean_sha256": bundle["proto_mean_sha256"],
            "centroids_sha256": bundle["centroids_sha256"],
            "slot_descriptions": bundle["slot_descriptions"],
            "counts": bundle["counts"],
            "valid_mask": [bool(v) for v in bundle["valid_mask"]],
            "sparse_slots": bundle["sparse_slots"],
            "expert_topic_counts": bundle["expert_topic_counts"],
            "centroid_pairwise_cos": [[round(float(x), 4) for x in r] for r in bundle["centroid_pairwise_cos"]],
            "pairwise_centered_cos": pairwise,
            "best": best,
            "sweep_details": [
                {
                    "sim_threshold": e["sim_threshold"],
                    "gate_pass": e["gate_pass"],
                    "gate_high_purity": e["gate_high_purity"],
                    "task_dominant_slots": e["task_dominant_slots"],
                    "train_purity": e["train_purity"],
                    "val_purity_after_T3": e["val_purity_after_T3"],
                    "t1_val_slots_by_stage": e["t1_val_slots_by_stage"],
                    "t2_val_slots_by_stage": e["t2_val_slots_by_stage"],
                    "t3_val_slot_after_T3": e["t3_val_slot_after_T3"],
                    "fw_replay_val_counts_after_T3": e["fw_replay_val_counts_after_T3"],
                    "fw_replay_val_dominant_after_T3": e["fw_replay_val_dominant_after_T3"],
                    "fw_replay_has_own_slot": e["fw_replay_has_own_slot"],
                    "claims": e["claims"],
                    "stages": {
                        sn: {
                            "assignment_counts": sr["assignment_counts"],
                            "source_routing": sr["source_routing"],
                            "claims_so_far": sr["claims_so_far"],
                            "filled_mask": sr["filled_mask"],
                        }
                        for sn, sr in e["stages"].items()
                    },
                    "filled_slots_final": e["filled_slots_final"],
                    "active_slots_final": e["active_slots_final"],
                }
                for e in sweep
            ],
            "sweep_summary": [
                {
                    "sim_threshold": e["sim_threshold"],
                    "gate_pass": e["gate_pass"],
                    "gate_high_purity": e["gate_high_purity"],
                    "task_cl_slots": e["task_cl_slots"],
                    "task_dominant_slots": e["task_dominant_slots"],
                    "train_purity": e["train_purity"],
                    "val_purity_after_T3": e["val_purity_after_T3"],
                    "min_train_purity": e["min_train_purity"],
                    "min_val_purity_after_T3": e["min_val_purity_after_T3"],
                    "fw_val_pretrain_frac": e["fw_replay_pretrain_frac_val_after_T3"],
                    "fw_replay_val_dominant_after_T3": e["fw_replay_val_dominant_after_T3"],
                    "fw_replay_val_counts_after_T3": e["fw_replay_val_counts_after_T3"],
                    "fw_replay_has_own_slot": e["fw_replay_has_own_slot"],
                    "t1_doms": e["t1_val_dominant_across_stages"],
                    "t2_doms": e["t2_val_dominant_across_stages"],
                    "t3_dom": e["t3_val_dominant_after_T3"],
                    "filled_slots_final": e["filled_slots_final"],
                }
                for e in sweep
            ],
        }
        print(
            f"[calib:{label}:{mode}] best th={best['sim_threshold']:.2f} "
            f"gate_pass={best['gate_pass']} high_purity={best['gate_high_purity']} "
            f"slots={best['task_cl_slots']} "
            f"tr_pur={best['task_train_purity']} val_pur={best['task_val_purity_after_T3']} "
            f"fw_pre={best['fw_replay_pretrain_frac_val_after_T3']} "
            f"t1={best['t1_val_dominant_across_stages']} t2={best['t2_val_dominant_across_stages']} "
            f"t3={best['t3_val_dominant_after_T3']}",
            flush=True,
        )

    return {
        "label": label,
        "checkpoint": base_info,
        "package_path": None if pkg_path is None else str(pkg_path),
        "phase35_data_files": p35_id,
        "phase4a_train_only_files": train_corpus.file_info,
        "stream_unique_windows": {
            s["stage_name"]: int(s["unique_windows"]) for s in stage_data
        },
        "pool_windows_per_source": int(pool_windows_per_source),
        "modes": mode_results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--core-v2-ckpt", required=True)
    p.add_argument("--core-v2-package", default=None)
    p.add_argument("--core-v1-cpt-ckpt", required=True)
    p.add_argument("--raw-base-ckpt", default=None)
    p.add_argument("--phase35-data-dir", required=True)
    p.add_argument("--cl-data-dir", required=True)
    p.add_argument("--layer", type=int, default=6)
    p.add_argument("--k-pre", type=int, default=4)
    p.add_argument("--k-cl-free", type=int, default=4)
    p.add_argument("--windows-per-file", type=int, default=256)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--steps-per-task", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--val-windows", type=int, default=64)
    p.add_argument("--pool-windows-per-source", type=int, default=0)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda", "auto"))
    p.add_argument("--th-min", type=float, default=0.10)
    p.add_argument("--th-max", type=float, default=0.80)
    p.add_argument("--th-step", type=float, default=0.05)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    if int(args.k_pre) > 0 and not args.core_v2_package:
        raise ValueError("--core-v2-package is required when --k-pre > 0")

    thresholds = [
        round(float(x), 4)
        for x in np.arange(args.th_min, args.th_max + 1e-9, args.th_step)
    ]
    p35_dir = Path(args.phase35_data_dir)
    cl_dir = Path(args.cl_data_dir)

    core_v2_modes = ("unseeded",) if int(args.k_pre) == 0 else PRETRAIN_CENTROID_MODES
    other_modes = (
        ("unseeded",)
        if int(args.k_pre) == 0
        else ("topic_4", "topic_fw_coding_stories_math", "topic_fw_stories_code_chess")
    )

    results: dict[str, Any] = {}
    results["core_v2"] = evaluate_checkpoint(
        label="core_v2",
        ckpt_path=Path(args.core_v2_ckpt),
        pkg_path=Path(args.core_v2_package) if args.core_v2_package else None,
        phase35_data_dir=p35_dir,
        cl_data_dir=cl_dir,
        modes=core_v2_modes,
        thresholds=thresholds,
        k_pre=int(args.k_pre),
        k_cl_free=int(args.k_cl_free),
        layer=args.layer,
        n_windows_per_file=args.windows_per_file,
        seq_len=args.seq_len,
        steps_per_task=args.steps_per_task,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        val_frac=args.val_frac,
        val_windows=args.val_windows,
        pool_windows_per_source=args.pool_windows_per_source,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        seed=args.seed,
        device_name=args.device,
    )
    results["core_v1_cpt"] = evaluate_checkpoint(
        label="core_v1_cpt",
        ckpt_path=Path(args.core_v1_cpt_ckpt),
        pkg_path=None,
        phase35_data_dir=p35_dir,
        cl_data_dir=cl_dir,
        modes=other_modes,
        thresholds=thresholds,
        k_pre=int(args.k_pre),
        k_cl_free=int(args.k_cl_free),
        layer=args.layer,
        n_windows_per_file=args.windows_per_file,
        seq_len=args.seq_len,
        steps_per_task=args.steps_per_task,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        val_frac=args.val_frac,
        val_windows=args.val_windows,
        pool_windows_per_source=args.pool_windows_per_source,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        seed=args.seed,
        device_name=args.device,
    )
    if args.raw_base_ckpt and Path(args.raw_base_ckpt).is_file():
        results["raw_base"] = evaluate_checkpoint(
            label="raw_base",
            ckpt_path=Path(args.raw_base_ckpt),
            pkg_path=None,
            phase35_data_dir=p35_dir,
            cl_data_dir=cl_dir,
            modes=other_modes,
            thresholds=thresholds,
            k_pre=int(args.k_pre),
            k_cl_free=int(args.k_cl_free),
            layer=args.layer,
            n_windows_per_file=args.windows_per_file,
            seq_len=args.seq_len,
            steps_per_task=args.steps_per_task,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            val_frac=args.val_frac,
            val_windows=args.val_windows,
            pool_windows_per_source=args.pool_windows_per_source,
            cache_dir=Path(args.cache_dir) if args.cache_dir else None,
            seed=args.seed,
            device_name=args.device,
        )

    # Check if any single (centroid_mode, sim_threshold) passes on ALL tested checkpoints
    common_modes = sorted(set.intersection(*(set(r["modes"].keys()) for r in results.values())))
    joint_summary = []
    for mode in common_modes:
        for i, th in enumerate(thresholds):
            entries = {lbl: r["modes"][mode]["sweep_summary"][i] for lbl, r in results.items()}
            all_pass = all(e["gate_pass"] for e in entries.values())
            all_hp = all(e["gate_high_purity"] for e in entries.values())
            min_p = min(
                min(e["min_train_purity"], e["min_val_purity_after_T3"])
                for e in entries.values()
            )
            min_fw = min(e["fw_val_pretrain_frac"] for e in entries.values())
            joint_summary.append(
                {
                    "mode": mode,
                    "sim_threshold": th,
                    "all_gate_pass": all_pass,
                    "all_gate_high_purity": all_hp,
                    "min_purity_across_models": round(float(min_p), 4),
                    "min_fw_val_pretrain_frac": round(float(min_fw), 4),
                }
            )
    joint_passing = [j for j in joint_summary if j["all_gate_pass"]]
    best_joint = max(
        joint_summary,
        key=lambda j: (
            1 if j["all_gate_high_purity"] else 0,
            1 if j["all_gate_pass"] else 0,
            j["min_purity_across_models"],
            j["min_fw_val_pretrain_frac"],
        ),
    ) if joint_summary else None

    report = {
        "schema": "tmt3.phase35.l6_centered_calib.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "zero_leakage_note": (
            "Calibration used ONLY Phase 3.5 corpus files (coding/chess/stories/math/fw_replay) "
            "and Phase 4a train slices (first 85% of train_bytes for sim, last 15% of train_bytes "
            "for temporal validation). NEVER opened *_eval*, fw_retain_eval.txt, synth_fact_eval.txt, "
            "or data/probes/."
        ),
        "raw_base_status": "evaluated" if "raw_base" in results else "unavailable_on_rima_no_huggingface_hub",
        "layer": int(args.layer),
        "k_pre": int(args.k_pre),
        "k_cl_free": int(args.k_cl_free),
        "windows_per_file": int(args.windows_per_file),
        "seq_len": int(args.seq_len),
        "steps_per_task": int(args.steps_per_task),
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "val_frac": float(args.val_frac),
        "val_windows": int(args.val_windows),
        "seed": int(args.seed),
        "thresholds": thresholds,
        "checkpoints": results,
        "best_joint_common_mode": best_joint,
        "joint_passing_count": len(joint_passing),
        "hard_gate_pass": bool(best_joint and best_joint["all_gate_pass"]),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[calib] saved {out_path} | hard_gate_pass={report['hard_gate_pass']} "
        f"| best_joint={best_joint}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
