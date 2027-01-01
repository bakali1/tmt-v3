"""Opt-in local T0 snapshots. Set TMT_T0_CACHE_DIR to a trusted private directory.

One immutable entry per key. A different evaluation contract in the same
directory is a miss, never permission to replace an existing measurement.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import tempfile
from collections.abc import Mapping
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
    # Explicit 1024 and legacy seq_len=1024 differ for long synth prompts.
    route_prefix_len: int | None = None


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
    """Validate inputs outside the lookup key, including ordering."""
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
        [_sha(corpus.task_eval_bytes(t)) for t in getattr(corpus, "tasks", ("T1", "T2", "T3"))],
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
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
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


def _complete(point, tasks=("T1", "T2", "T3")):
    required = {*(f"{t}_eval" for t in tasks), "fw_retain_eval",
                "probes_eval", "probes_eval_shift", "synth_fact_eval"}
    groups = [point]
    if "proto_eval_timing_ms" in point:
        groups.append(point.get("unpinned_per_query", {}))
        if not required.issubset(point.get("eval_routing", {})):
            return False
    return all(required.issubset(group) and
               all(v.get("status", "MEASURED") == "MEASURED" for v in group.values())
               for group in groups)


def _safe_finite_float(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        fval = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(fval):
        return None
    return fval


def _recorded_ngram_bpb_by_domain(point):
    recorded: dict[str, list[float]] = {}
    if not isinstance(point, Mapping):
        return recorded
    for key_name, val in point.items():
        if not isinstance(val, Mapping):
            continue
        nb = val.get("ngram_baseline_bpb")
        if isinstance(nb, Mapping):
            for dom, bpb in nb.items():
                fval = _safe_finite_float(bpb)
                if fval is not None:
                    recorded.setdefault(str(dom), []).append(fval)
        elif key_name.endswith("_eval"):
            fval = _safe_finite_float(nb)
            if fval is not None:
                recorded.setdefault(key_name[:-5], []).append(fval)
    return recorded


def _recorded_ngram_bpb_by_set_domain(point):
    recorded: dict[tuple[str, str], float] = {}
    if not isinstance(point, Mapping):
        return recorded
    for set_name in (
        *(key for key in point if key.startswith("T") and key.endswith("_eval")),
        "fw_retain_eval",
        "probes_eval",
        "probes_eval_shift",
    ):
        val = point.get(set_name)
        if not isinstance(val, Mapping):
            continue
        nb = val.get("ngram_baseline_bpb")
        if isinstance(nb, Mapping):
            for dom, bpb in nb.items():
                fval = _safe_finite_float(bpb)
                if fval is not None:
                    recorded[(set_name, str(dom))] = fval
        elif set_name.endswith("_eval"):
            fval = _safe_finite_float(nb)
            if fval is not None:
                recorded[(set_name, set_name[:-5])] = fval
    return recorded


def _expected_set_slices(
    cfg,
    corpus,
    load_probes,
    *,
    slice_mode,
    ruler_version,
    n_slices,
):
    if cfg is None or corpus is None or load_probes is None:
        return None
    from tmt3.cl import eval as cl_eval

    try:
        r_ver, count = ce_ruler.validate_ruler_config(n_slices, ruler_version)
        mode = ce_ruler._validate_slice_mode(slice_mode)
        if (
            r_ver == ce_ruler.PHASE5_RULER_VERSION
            and mode != ce_ruler.SLICE_MODE_DISJOINT
        ):
            return {}
        set_blobs: list[tuple[str, Mapping[str, bytes]]] = []
        for set_name, path_val in (
            ("probes_eval", cfg.eval_dir_path),
            ("probes_eval_shift", cfg.eval_shift_dir_path),
        ):
            path = Path(path_val)
            if not path.exists():
                continue
            blobs = load_probes(path, cfg.max_eval_bytes)
            if blobs:
                set_blobs.append((set_name, blobs))
        for task in getattr(corpus, "tasks", ("T1", "T2", "T3")):
            set_blobs.append((f"{task}_eval", {task: corpus.task_eval_bytes(task)}))
        set_blobs.append(("fw_retain_eval", {"fw_retain_eval": corpus.fw_retain_bytes}))

        expected: dict[tuple[str, str], list[tuple[str, int]]] = {}
        for set_name, blobs in set_blobs:
            bounded = {
                str(dom): cl_eval.bounded_blob(raw, cfg.max_eval_bytes)
                for dom, raw in blobs.items()
            }
            for sl in ce_ruler._expand_slices(
                bounded,
                n_slices=count,
                slice_bytes=ce_ruler.DEFAULT_SLICE_BYTES,
                slice_mode=mode,
            ):
                data = bytes(sl.data)
                expected.setdefault((set_name, str(sl.domain)), []).append(
                    (_sha(data), len(data))
                )
        return expected
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return {}


def _per_slice_nll_hash(entries):
    canonical = sorted(
        (e["slice_sha256"], e["slice_len"], float(e["nll"])) for e in entries
    )
    return _sha(_encode(canonical))


def _ngram_entries_match_point(
    entries,
    domain_slices,
    point,
    *,
    expected_sha,
    expected_len,
    expected_set_slices=None,
    expected_per_slice_nll_sha256=None,
):
    if not isinstance(entries, list) or not entries or expected_len > sys.maxsize:
        return False

    by_slice: dict[tuple[str, int], float] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            return False
        if frozenset(entry.keys()) != ce_ruler._NGRAM_CACHE_ENTRY_KEYS:
            return False
        s_sha = entry["slice_sha256"]
        s_len = entry["slice_len"]
        t_sha = entry["train_sha256"]
        t_len = entry["train_len"]
        order = entry["order"]
        r_val = _safe_finite_float(entry["r"])
        nll = _safe_finite_float(entry["nll"])
        if (
            not ce_ruler._is_sha256_hex(s_sha)
            or type(s_len) is not int
            or not (2 <= s_len <= sys.maxsize)
            or t_sha != expected_sha
            or type(t_len) is not int
            or t_len != expected_len
            or t_len > sys.maxsize
            or type(order) is not int
            or order != MAX_ORDER
            or r_val is None
            or not (0.0 < r_val < 1.0)
            or r_val != float(R)
            or nll is None
            or not (0.0 <= nll <= 700.0)
        ):
            return False
        ident = (s_sha, s_len)
        if ident in by_slice:
            return False
        by_slice[ident] = nll

    # Fail-closed corruption/stale-cache guard only: deliberate local-file
    # tampering with a recomputed digest is out of scope for this single-user
    # local cache.
    if (
        not isinstance(expected_per_slice_nll_sha256, str)
        or len(expected_per_slice_nll_sha256) != 64
        or not all(c in "0123456789abcdef" for c in expected_per_slice_nll_sha256)
    ):
        return False
    if (
        _per_slice_nll_hash(
            [
                {
                    "slice_sha256": s_sha,
                    "slice_len": s_len,
                    "nll": nll_val,
                }
                for (s_sha, s_len), nll_val in by_slice.items()
            ]
        )
        != expected_per_slice_nll_sha256
    ):
        return False

    log2 = math.log(2.0)
    if expected_set_slices is not None:
        if not isinstance(expected_set_slices, Mapping) or not expected_set_slices:
            return False
        recorded_by_set = _recorded_ngram_bpb_by_set_domain(point)
        if set(recorded_by_set.keys()) != set(expected_set_slices.keys()):
            return False
        covered: set[tuple[str, int]] = set()
        for key, refs in expected_set_slices.items():
            target = recorded_by_set.get(key)
            if target is None or not isinstance(refs, list) or not refs:
                return False
            nlls = []
            for ident in refs:
                nll = by_slice.get(ident)
                if nll is None:
                    return False
                covered.add(ident)
                nlls.append(nll)
            mean_bpb = (sum(nlls) / len(nlls)) / log2
            if abs(mean_bpb - target) > 1e-9:
                return False
        return covered == set(by_slice.keys())

    recorded = _recorded_ngram_bpb_by_domain(point)
    if not recorded:
        return False
    if not isinstance(domain_slices, Mapping) or not domain_slices:
        return False

    covered = set()
    for dom, groups in domain_slices.items():
        targets = recorded.get(str(dom))
        if not targets or not isinstance(groups, list) or not groups:
            return False
        remaining = list(targets)
        for group in groups:
            if not isinstance(group, list) or not group:
                return False
            nlls = []
            for ref in group:
                if (
                    not isinstance(ref, list)
                    or len(ref) != 2
                    or not isinstance(ref[0], str)
                    or type(ref[1]) is not int
                    or not (2 <= ref[1] <= sys.maxsize)
                ):
                    return False
                ident = (ref[0], ref[1])
                nll = by_slice.get(ident)
                if nll is None:
                    return False
                covered.add(ident)
                nlls.append(nll)
            mean_bpb = (sum(nlls) / len(nlls)) / log2
            match_idx = next(
                (idx for idx, target in enumerate(remaining) if abs(mean_bpb - target) <= 1e-9),
                None,
            )
            if match_idx is None:
                return False
            remaining.pop(match_idx)

    return covered == set(by_slice.keys())


def _snapshot(point, stack, *, ngram=None, code_hash_value=None):
    # A later training batch can share a routing window with T0. Preserve
    # the original batched key values exactly, without pickle or raw inputs.
    keys = [(layer, digest.hex(), v.numpy().tobytes().hex())
            for (layer, digest), v in stack._key_cache.items()]
    snap = dict(point=point, keys=keys, stats=stack.key_cache_stats())
    if ngram is not None and code_hash_value is not None:
        ngram_bytes = bytes(ngram)
        entries = ce_ruler.export_ngram_cache(ngram_bytes)
        snap["ngram_cache"] = {
            "ngram_sha256": _sha(ngram_bytes),
            "ngram_len": len(ngram_bytes),
            "order": MAX_ORDER,
            "r": float(R),
            "code_hash": code_hash_value,
            "entries": entries,
            "domain_slices": ce_ruler.export_ngram_domains(ngram_bytes),
            "per_slice_nll_sha256": _per_slice_nll_hash(entries),
        }
    return snap


def _restore(
    snapshot,
    stack,
    model,
    torch,
    device,
    *,
    ngram=None,
    code_hash_value=None,
    expected_set_slices=None,
    tasks=("T1", "T2", "T3"),
):
    point = snapshot["point"]
    keys = {(layer, bytes.fromhex(digest)): torch.from_numpy(
        np.frombuffer(bytes.fromhex(data), dtype=np.float32).copy())
        for layer, digest, data in snapshot["keys"]}
    stats = snapshot["stats"]
    if not _complete(point, tasks) or any(v.shape != (stack.d_model,) for v in keys.values()):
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
        r_val = _safe_finite_float(ngram_cache.get("r"))
        entries = ngram_cache.get("entries")
        domain_slices = ngram_cache.get("domain_slices")
        contract_ok = (
            expected_len <= sys.maxsize
            and ngram_cache.get("ngram_sha256") == expected_sha
            and type(ngram_len) is int
            and 0 <= ngram_len <= sys.maxsize
            and ngram_len == expected_len
            and type(order) is int
            and order == MAX_ORDER
            and r_val is not None
            and 0.0 < r_val < 1.0
            and r_val == float(R)
            and ngram_cache.get("code_hash") == code_hash_value
            and isinstance(entries, list)
        )
        if contract_ok and _ngram_entries_match_point(
            entries,
            domain_slices,
            point,
            expected_sha=expected_sha,
            expected_len=expected_len,
            expected_set_slices=expected_set_slices,
            expected_per_slice_nll_sha256=ngram_cache.get("per_slice_nll_sha256"),
        ):
            ce_ruler.import_ngram_cache(
                entries,
                train_bytes=ngram_bytes,
                max_order=order,
                r=r_val,
                strict=True,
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
    # Clear any snapshot-imported scalars (and promoted entries) before checking
    # or recomputing so a previous contract can never bleed into a miss/recompute.
    ce_ruler._clear_imported_ngram_cache()
    directory = os.environ.get("TMT_T0_CACHE_DIR")
    if not directory:
        return compute()
    stack = inputs["stack"]
    try:
        key = Key(anchor_hash, inputs["cfg"].max_eval_bytes, slice_mode, prefix_len,
                  code_hash(root), getattr(inputs["cfg"], "route_prefix_len", None))
        path = Path(directory) / (_sha(_encode(key)) + ".json")
        guard = fingerprint(**inputs)
        snapshot = read(path, key, guard)
        if snapshot is not None:
            expected_set_slices = _expected_set_slices(
                inputs.get("cfg"),
                inputs.get("corpus"),
                inputs.get("load_probes"),
                slice_mode=slice_mode,
                ruler_version=inputs.get("ruler_version", 2),
                n_slices=inputs.get("n_slices", ce_ruler.DEFAULT_SLICES),
            )
            return _restore(
                snapshot,
                stack,
                inputs["model"],
                inputs["torch"],
                inputs["device"],
                ngram=inputs.get("ngram"),
                code_hash_value=key.code_hash,
                expected_set_slices=expected_set_slices,
                tasks=getattr(inputs["corpus"], "tasks", ("T1", "T2", "T3")),
            )
    except (OSError, ValueError, TypeError, KeyError, OverflowError, AttributeError, RuntimeError):
        ce_ruler._clear_ngram_cache()
        return compute()

    ce_ruler._clear_ngram_cache()
    point = compute()
    try:
        if _complete(point, getattr(inputs["corpus"], "tasks", ("T1", "T2", "T3"))) and guard == fingerprint(**inputs):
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
    except (OSError, ValueError, TypeError, OverflowError, AttributeError, RuntimeError):
        pass  # Cache failure must never suppress a measured result.
    return point
