"""Opt-in local T0 snapshots. Set TMT_T0_CACHE_DIR to a trusted private directory.

One immutable entry per key. A different evaluation contract in the same
directory is a miss, never permission to replace an existing measurement.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tmt3.eval import ce_ruler
from tmt3.eval.ngram import MAX_ORDER, R


class Key(NamedTuple):
    anchor_hash: str
    eval_max_bytes: int
    slice_mode: str
    prefix_len: int
    code_hash: str


def _encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def code_hash(root):
    files = sorted((root / "src/tmt3").rglob("*.py")) + sorted((root / "tools").glob("*.py"))
    return _sha(_encode([(str(p.relative_to(root)), _sha(p.read_bytes())) for p in files]))


def _tensor(t):
    a = t.detach().cpu().contiguous().numpy()
    return [str(a.dtype), a.shape, _sha(a.tobytes())]


def _sdpa_settings(torch):
    # These switches also select kernels on CPU. Missing required readers
    # raise into evaluate's cache bypass, even on a CPU-only build.
    cuda = torch.backends.cuda
    settings = {
        "flash": cuda.flash_sdp_enabled(),
        "math": cuda.math_sdp_enabled(),
        "mem_efficient": cuda.mem_efficient_sdp_enabled(),
        "cudnn": cuda.cudnn_sdp_enabled(),
        "reduction": cuda.fp16_bf16_reduction_math_sdp_allowed(),
    }
    # Some versions expose additional switches only via torch._C. Never
    # silently ignore a mutable setting if its getter is unavailable.
    for name, getter, setter in (
        ("overrideable", "_get_overrideable_sdp_enabled", "_set_sdp_use_overrideable"),
        ("fa3", "_get_fa3_sdp_enabled", "_set_sdp_use_fa3"),
        ("priority", "_get_sdp_priority_order", "_set_sdp_priority_order"),
    ):
        if hasattr(torch._C, getter) or hasattr(torch._C, setter):
            settings[name] = getattr(torch._C, getter)()
    return settings


def fingerprint(*, torch, model, stack, device, cfg, corpus, train, ngram,
                load_probes, ruler_version, n_slices, substrate, arm, anchor_sha):
    """Validate inputs outside the five-field lookup key, including ordering."""
    probes = []
    for path in (cfg.eval_dir_path, cfg.eval_shift_dir_path):
        blobs = load_probes(path, cfg.max_eval_bytes) if path.exists() else {}
        probes.append([path.name, [(k, _sha(v)) for k, v in blobs.items()]])
    runtime = [
        sys.version, platform.machine(), np.__version__, torch.__version__, _sdpa_settings(torch),
        torch.__config__.show(), torch.backends.cpu.get_cpu_capability(),
        torch.get_num_threads(), torch.get_float32_matmul_precision(),
        torch.are_deterministic_algorithms_enabled(), str(device), cfg.precision, cfg.compile,
    ]
    if device.type == "cuda":
        runtime.extend([torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device),
                        torch.version.cuda, torch.backends.cuda.matmul.allow_tf32,
                        torch.backends.cudnn.allow_tf32, torch.backends.cudnn.version()])
    return _sha(_encode([
        anchor_sha, arm, substrate, cfg.arm, cfg.seq_len, cfg.generation_recall,
        cfg.repetition_penalty, ruler_version, n_slices, runtime, model.training,
        asdict(stack.config), asdict(stack.router.config),
        [(k, _tensor(v)) for k, v in stack.named_parameters()],
        [(k, str(v.dtype)) for k, v in model.named_parameters()],
        [(k, _tensor(v)) for k, v in model.named_buffers() if not k.startswith("moe.")],
        [(k, _tensor(v)) for k, v in stack.named_buffers()],
        _sha(train), _sha(ngram), probes,
        [_sha(corpus.task_eval_bytes(t)) for t in ("T1", "T2", "T3")],
        _sha(corpus.fw_retain_bytes), _sha(corpus.synth_eval_file_bytes),
        [(k, asdict(v)) for k, v in corpus.synth_eval_cards.items()],
        [asdict(q) for q in corpus.synth_eval_queries],
    ]))


def read(path, key, guard):
    try:
        digest, payload = path.read_bytes().split(b"\n", 1)
        if digest != _sha(payload).encode():
            return None
        entry = json.loads(payload)
        if entry["key"] == list(key) and entry["guard"] == guard:
            return entry["snapshot"]
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        pass
    return None


def publish(path, key, guard, snapshot):
    """Publish atomically without clobbering a concurrent writer."""
    payload = _encode(dict(key=key, guard=guard, snapshot=snapshot))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(_sha(payload).encode() + b"\n" + payload)
        f.flush()
        os.link(f.name, path)


def _complete(point):
    required = {"T1_eval", "T2_eval", "T3_eval", "fw_retain_eval",
                "probes_eval", "probes_eval_shift", "synth_fact_eval"}
    groups = [point]
    if "proto_eval_timing_ms" in point:
        groups.append(point.get("unpinned_per_query", {}))
        if not required.issubset(point.get("eval_routing", {})):
            return False
    return all(required.issubset(group) and
               all(v.get("status", "MEASURED") == "MEASURED" for v in group.values())
               for group in groups)


def _snapshot(point, stack, *, ngram=None, code_hash_value=None):
    # A later training batch can share a routing window with T0. Preserve
    # the original batched key values exactly, without pickle or raw inputs.
    keys = [(layer, digest.hex(), v.numpy().tobytes().hex())
            for (layer, digest), v in stack._key_cache.items()]
    snap = dict(point=point, keys=keys, stats=stack.key_cache_stats())
    if ngram is not None and code_hash_value is not None:
        ngram_bytes = bytes(ngram)
        snap["ngram_cache"] = {
            "ngram_sha256": _sha(ngram_bytes),
            "ngram_len": len(ngram_bytes),
            "order": MAX_ORDER,
            "r": float(R),
            "code_hash": code_hash_value,
            "entries": ce_ruler.export_ngram_cache(ngram_bytes),
        }
    return snap


def _restore(snapshot, stack, model, torch, device, *, ngram=None, code_hash_value=None):
    point = snapshot["point"]
    keys = {(layer, bytes.fromhex(digest)): torch.from_numpy(
        np.frombuffer(bytes.fromhex(data), dtype=np.float32).copy())
        for layer, digest, data in snapshot["keys"]}
    stats = snapshot["stats"]
    if not _complete(point) or any(v.shape != (stack.d_model,) for v in keys.values()):
        raise ValueError("invalid T0 snapshot")
    ngram_cache = snapshot.get("ngram_cache")
    if (
        isinstance(ngram_cache, dict)
        and ngram is not None
        and code_hash_value is not None
    ):
        ngram_bytes = bytes(ngram)
        expected_sha = _sha(ngram_bytes)
        expected_len = len(ngram_bytes)
        ngram_len = ngram_cache.get("ngram_len")
        order = ngram_cache.get("order")
        r_val = ngram_cache.get("r")
        entries = ngram_cache.get("entries")
        if (
            ngram_cache.get("ngram_sha256") == expected_sha
            and type(ngram_len) is int
            and ngram_len == expected_len
            and type(order) is int
            and order == MAX_ORDER
            and isinstance(r_val, (int, float))
            and not isinstance(r_val, bool)
            and float(r_val) == float(R)
            and ngram_cache.get("code_hash") == code_hash_value
            and isinstance(entries, list)
        ):
            ce_ruler.import_ngram_cache(
                entries,
                train_bytes=ngram_bytes,
                max_order=order,
                r=float(r_val),
            )
    if stack.router.is_proto:
        slot = point["fw_retain_eval"]["routed_expert"]
        stack.router._proto_idx = torch.tensor([[slot]], dtype=torch.long, device=device)
        point["proto_eval_timing_ms"] = dict(key_extract_ms=0.0, proto_assign_ms=0.0)
    stack.set_label_policy(-1)
    stack._key_cache_model_id = id(model)
    stack._key_cache = keys
    stack._key_cache_stats = stats
    return point


def evaluate(compute, *, root, anchor_hash, slice_mode, prefix_len, **inputs):
    directory = os.environ.get("TMT_T0_CACHE_DIR")
    if not directory:
        return compute()
    stack = inputs["stack"]
    try:
        key = Key(anchor_hash, inputs["cfg"].max_eval_bytes, slice_mode, prefix_len,
                  code_hash(root))
        path = Path(directory) / (_sha(_encode(key)) + ".json")
        guard = fingerprint(**inputs)
        snapshot = read(path, key, guard)
        if snapshot is not None:
            return _restore(
                snapshot,
                stack,
                inputs["model"],
                inputs["torch"],
                inputs["device"],
                ngram=inputs.get("ngram"),
                code_hash_value=key.code_hash,
            )
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        return compute()

    point = compute()
    try:
        if _complete(point) and guard == fingerprint(**inputs):
            publish(
                path,
                key,
                guard,
                _snapshot(
                    point,
                    stack,
                    ngram=inputs.get("ngram"),
                    code_hash_value=key.code_hash,
                ),
            )
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError):
        pass  # Cache failure must never suppress a measured result.
    return point
