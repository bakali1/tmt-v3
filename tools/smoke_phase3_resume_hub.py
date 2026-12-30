#!/usr/bin/env python
"""B2 smoke on a T4: checkpoint -> HF push -> pull -> exact resume.

Runs the REAL trainer (``pretrain.train_arm``) twice on a tiny synthetic byte
corpus (``ids_cache``, no corpus transfer) with a small but real window arm:

    Run A  unbroken ``--steps`` (6) steps -> final weights/optimizer/loss.
    Run B  ``--split`` (3) steps -> the promotion checkpoint is enqueued and
           pushed to the HuggingFace mirror, then pulled back into a FRESH
           local hub dir, and the run resumes to ``--steps`` with the GradScaler
           and CUDA RNG restored from the checkpoint. The final weights,
           optimizer moments, GradScaler scale, loss and bpb must match Run A
           (max abs diff reported; tolerance 1e-5 for same-device determinism).

Every promotion is re-tagged into the throwaway ``phase3-smoke-*`` namespace
(never ``phase3-window-*``), so the real Phase 3 refs can never collide with a
smoke run. ``refs/latest.json`` on the mirror is never moved: the remote is
wrapped so ``set_latest`` is a recorded no-op, and the smoke tags are reported.

Exit codes: 0 pass, 1 mismatch/error, 2 skipped (no CUDA or no HF token).

Usage::

    TMT_HUB_REMOTE=hf PYTHONPATH=src python tools/smoke_phase3_resume_hub.py --mode b8
    TMT_HUB_REMOTE=hf PYTHONPATH=src python tools/smoke_phase3_resume_hub.py --mode b8c --keep-local
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

from tmt3 import checkpoint_hub as hub  # noqa: E402
from tmt3.train import pretrain, sync_hook  # noqa: E402

#: Throwaway namespace for every smoke promotion (the Phase 3 runner uses
#: ``phase3-window-`` and filters resume-from-hub on it).
SMOKE_PREFIX = "phase3-smoke-"
#: The private mirror the Phase 3 run uses (never printed with a token).
EXPECTED_REPO = hub.DEFAULT_HF_REPO
#: Same-device resume should be bit-identical; the epsilon only absorbs
#: non-deterministic GPU reductions, it is not a loosened correctness bar.
RESUME_TOL = 1e-5

#: Tiny synthetic byte corpus: the byte front-end is the identity, so the ids
#: are just bytes. 4096 bytes -> 63 packed windows at seq_len 64.
CORPUS = np.random.default_rng(0).integers(0, 256, size=4096, dtype=np.uint8)


class SmokeSkip(RuntimeError):
    """The smoke cannot run here (no CUDA / no HF token): reported, exit 2."""


class SmokeError(RuntimeError):
    """The smoke ran and failed (mismatch, bad repo, push/pull failure)."""


def smoke_config(*, mode: str, out_dir: Path, steps: int, seq_len: int = 64):
    """Tiny real window arm: fast on a T4, same checkpoint code path as Phase 3."""
    return pretrain.PretrainConfig(
        arm="window",
        d_model=64,
        n_layers=2,
        d_ff=128,
        window=32,
        chunk=16,
        vocab="byte",
        seq_len=int(seq_len),
        batch_size=8,
        lr=3e-4,
        wd=0.1,
        steps=int(steps),
        seed=0,
        precision="fp16-amp",
        sync=False,
        out_dir=str(out_dir),
        extras={
            "n_heads": 8,
            "grad_clip": 1.0,
            "promote_every": 0,
            "torch_compile": mode == "b8c",
        },
    )


class _NoLatestRemote:
    """Delegate to the real remote but never move ``refs/latest.json``.

    A smoke promotion is a throwaway checkpoint: pointing the global latest ref
    at it would make a later resume follow smoke bytes. ``set_latest`` is
    therefore a counted no-op; everything else (upload/verify/download/list) is
    forwarded unchanged.
    """

    def __init__(self, inner) -> None:
        self._inner = inner
        self.suppressed = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def set_latest(self, manifest) -> None:
        self.suppressed += 1  # deliberately a no-op


class _SmokeHook:
    """Retag promotions into ``phase3-smoke-*`` and time the final drain."""

    def __init__(self, inner, prefix: str) -> None:
        self.inner = inner
        self.prefix = prefix
        self.manifests: list[hub.Manifest] = []
        self.drain_s: float | None = None
        self.drain_report = None

    def enqueue(self, manifest, **decision):
        retagged = replace(manifest, tag=self.prefix + manifest.tag)
        self.manifests.append(retagged)
        return self.inner.enqueue(retagged, **decision)

    def drain_at_exit(self, *args, **kwargs):
        started = time.perf_counter()
        self.drain_report = self.inner.drain_at_exit(*args, **kwargs)
        self.drain_s = time.perf_counter() - started
        return self.drain_report


def _open_hook(run_dir: Path, remote, prefix: str) -> _SmokeHook:
    inner = sync_hook.open_sync_hook(run_dir, remote=remote)
    return _SmokeHook(inner, prefix)


def _segment(*, run_dir: Path, steps: int, mode: str, remote, tag: str, resume_from=None):
    """One resume-chained trainer segment; returns (metrics, hook, wall_s)."""
    cfg = smoke_config(mode=mode, out_dir=run_dir, steps=steps)
    cfg.sync = True  # the smoke hook below is the sync path under test
    cfg.resume_from = None if resume_from is None else str(resume_from)
    hook = _open_hook(run_dir, remote, f"{SMOKE_PREFIX}{mode}-{tag}-")
    started = time.perf_counter()
    metrics = pretrain.train_arm(cfg, None, ids_cache=CORPUS, sync_hook=hook)
    return metrics, hook, time.perf_counter() - started


def _checkpoint(run_dir: Path, metrics: dict):
    tag = metrics["checkpoints"][-1]
    return hub.load_checkpoint(Path(run_dir) / "checkpoints" / f"{tag}.npz")


def _max_abs_diff(first: dict, second: dict, what: str) -> float:
    """Worst absolute element difference over two same-keyed state mappings."""
    if set(first) != set(second):
        missing = sorted(set(first) - set(second))[:5]
        extra = sorted(set(second) - set(first))[:5]
        raise SmokeError(f"{what} keys differ: missing {missing}, extra {extra}")
    worst = 0.0
    for name in first:
        left = np.asarray(first[name], dtype=np.float64)
        right = np.asarray(second[name], dtype=np.float64)
        if left.shape != right.shape:
            raise SmokeError(f"{what} {name!r}: {left.shape} != {right.shape}")
        if left.size:
            worst = max(worst, float(np.max(np.abs(left - right))))
    return worst


def _scaler_scale(checkpoint) -> float | None:
    state = checkpoint.extra_state.get("grad_scaler") or {}
    value = state.get("scale")
    return None if value is None else float(value)


def _cuda_rng_equal(first, second) -> bool | None:
    left = first.extra_state.get("torch_rng_cuda_0")
    right = second.extra_state.get("torch_rng_cuda_0")
    if left is None or right is None:
        return None
    return bool(np.array_equal(np.asarray(left), np.asarray(right)))


def run_smoke(args) -> dict:
    """Run the B2 smoke; returns the JSON summary (raises SmokeSkip/SmokeError)."""
    started = time.perf_counter()
    if pretrain.torch is None:
        raise SmokeSkip("torch is not importable (set TMT_TORCH_SITE)")
    torch = pretrain.torch
    if not torch.cuda.is_available():
        raise SmokeSkip("CUDA is not available: the B2 smoke runs on a T4")
    if int(args.steps) < 2 or not 0 < int(args.split) < int(args.steps):
        raise SmokeError("--split must be in (0, --steps) with --steps >= 2")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ[hub.HUB_DIR_ENV] = str(out_dir / "checkpoint_hub")
    os.environ[hub.REMOTE_ENV] = "hf"
    if args.repo:
        os.environ[hub.HF_REPO_ENV] = str(args.repo)
    repo_id = hub.hf_repo_id()
    if args.repo is None and repo_id != EXPECTED_REPO:
        raise SmokeError(
            f"HF repo resolves to {repo_id!r}, expected {EXPECTED_REPO!r} "
            f"(pass --repo to override deliberately)"
        )
    if hub.hf_token() is None:
        raise SmokeSkip(
            f"no HuggingFace token: set ${hub.HF_TOKEN_ENV} or run `hf auth login`"
        )

    remote = hub.open_remote()
    if remote is None:
        raise SmokeError("TMT_HUB_REMOTE=hf did not open a remote")
    guarded = _NoLatestRemote(remote)

    mode = args.mode
    run_a = out_dir / "run-a"
    run_b1 = out_dir / "run-b-step1"
    run_b2 = out_dir / "run-b-resume"

    # -- Run A: unbroken ----------------------------------------------------
    metrics_a, hook_a, wall_a = _segment(
        run_dir=run_a, steps=int(args.steps), mode=mode, remote=guarded, tag="a"
    )
    final_a = _checkpoint(run_a, metrics_a)

    # -- Run B: split at --split, push, pull back, resume --------------------
    metrics_b1, hook_b1, wall_b1 = _segment(
        run_dir=run_b1, steps=int(args.split), mode=mode, remote=guarded, tag="b1"
    )
    if not hook_b1.manifests:
        raise SmokeError("Run B wrote no promotion manifest")
    pushed = hook_b1.manifests[-1]
    upload_s = hook_b1.drain_s
    if upload_s is None:
        raise SmokeError("Run B's sync hook never drained")
    if hook_b1.drain_report is not None and not hook_b1.drain_report.ok:
        raise SmokeError(
            f"Run B upload failed: {hook_b1.drain_report.latest_error or 'unknown'}"
        )
    if not remote.verify(pushed):
        raise SmokeError(f"remote does not hold the pushed checkpoint {pushed.tag!r}")

    fresh_hub = out_dir / "pulled-hub"
    download_started = time.perf_counter()
    downloaded = remote.download_manifest(pushed.sha256)
    remote.download_blob(pushed.sha256, hub_dir=fresh_hub)
    pulled_path = hub.pull(downloaded, hub_dir=fresh_hub)
    download_s = time.perf_counter() - download_started
    if not hub.verify(pulled_path, pushed):
        raise SmokeError("the pulled checkpoint does not verify against its manifest")

    metrics_b2, hook_b2, wall_b2 = _segment(
        run_dir=run_b2,
        steps=int(args.steps),
        mode=mode,
        remote=guarded,
        tag="b2",
        resume_from=pulled_path,
    )
    final_b = _checkpoint(run_b2, metrics_b2)

    # -- comparisons --------------------------------------------------------
    max_param = _max_abs_diff(final_a.params, final_b.params, "parameter")
    max_optimizer = _max_abs_diff(final_a.optimizer, final_b.optimizer, "optimizer")
    scale_a, scale_b = _scaler_scale(final_a), _scaler_scale(final_b)
    loss_a, loss_b = float(metrics_a["loss_tail"][-1]), float(metrics_b2["loss_tail"][-1])
    bpb_a, bpb_b = float(metrics_a["bpb"]), float(metrics_b2["bpb"])
    cuda_rng = _cuda_rng_equal(final_a, final_b)

    # The checkpoint must carry unwrapped names for either mode: compare with a
    # fresh eager model's parameter names and forbid the compile prefix.
    fresh = pretrain.ArmModel(smoke_config(mode=mode, out_dir=out_dir, steps=1))
    expected_names = set(dict(fresh.named_parameters()))
    orig_mod_keys_a = sorted(
        name for name in final_a.params if name.startswith("_orig_mod.")
    )
    orig_mod_keys_b = sorted(
        name for name in final_b.params if name.startswith("_orig_mod.")
    )
    names_match = set(final_a.params) == expected_names
    compiled = bool(metrics_a["torch_compile"])
    if mode == "b8c" and not compiled:
        raise SmokeError("mode b8c did not enable torch.compile in the trainer")

    checks = {
        "checkpoint_params_match_model": names_match,
        "no_orig_mod_prefix": not orig_mod_keys_a and not orig_mod_keys_b,
        "resume_notes_empty": metrics_b2["resume_notes"] == [],
        "resume_step_matches_split": metrics_b2["resume_step"] == int(args.split),
        "final_step": final_a.step == final_b.step == int(args.steps),
        "stream_pos": final_a.stream_pos == final_b.stream_pos,
        "params": max_param <= RESUME_TOL,
        "optimizer": max_optimizer <= RESUME_TOL,
        "grad_scaler": scale_a is not None and scale_a == scale_b,
        "cuda_rng": cuda_rng is not False,
        "loss": abs(loss_a - loss_b) <= RESUME_TOL,
        "bpb": abs(bpb_a - bpb_b) <= RESUME_TOL,
    }
    return {
        "tool": "smoke_phase3_resume_hub",
        "mode": mode,
        "status": "pass" if all(checks.values()) else "mismatch",
        "checks": checks,
        "steps": int(args.steps),
        "split": int(args.split),
        "repo_id": repo_id,
        "tags": [manifest.tag for manifest in hook_a.manifests + hook_b1.manifests + hook_b2.manifests],
        "upload_s": upload_s,
        "upload_mb": pushed.size_bytes / (1024 ** 2),
        "download_s": download_s,
        "download_mb": downloaded.size_bytes / (1024 ** 2),
        "max_param_abs_diff": max_param,
        "max_optimizer_abs_diff": max_optimizer,
        "grad_scaler_scale_a": scale_a,
        "grad_scaler_scale_b": scale_b,
        "loss_a": loss_a,
        "loss_b": loss_b,
        "bpb_a": bpb_a,
        "bpb_b": bpb_b,
        "compiled": compiled,
        "compile_backend": metrics_a.get("torch_compile_backend"),
        "orig_mod_keys": orig_mod_keys_a + orig_mod_keys_b,
        "latest_ref": "untouched (set_latest suppressed)",
        "set_latest_suppressed": guarded.suppressed,
        "wall_s": {"run_a": wall_a, "run_b_split": wall_b1, "run_b_resume": wall_b2},
        "out_dir": str(out_dir),
        "kept_local": bool(args.keep_local),
        "elapsed_s": time.perf_counter() - started,
    }


def format_human(summary: dict) -> str:
    if summary["status"] == "skipped":
        return f"smoke phase3 resume via HF hub: SKIPPED - {summary.get('message')}"
    if summary["status"] == "error":
        return f"smoke phase3 resume via HF hub: ERROR - {summary.get('message')}"
    lines = [
        f"smoke phase3 resume via HF hub: {summary['status'].upper()}",
        f"  mode {summary['mode']} (compile {summary['compiled']}, "
        f"backend {summary['compile_backend']}), {summary['steps']} steps split at "
        f"{summary['split']}",
        f"  repo {summary['repo_id']}",
        f"  tags {', '.join(summary['tags'])}",
        f"  upload {summary['upload_mb']:.2f} MB in {summary['upload_s']:.2f} s; "
        f"download {summary['download_mb']:.2f} MB in {summary['download_s']:.2f} s",
        f"  max |diff| param {summary['max_param_abs_diff']:.3g}, "
        f"optimizer {summary['max_optimizer_abs_diff']:.3g}, "
        f"GradScaler {summary['grad_scaler_scale_a']} -> {summary['grad_scaler_scale_b']}",
        f"  loss {summary['loss_a']:.6g} vs {summary['loss_b']:.6g}, "
        f"bpb {summary['bpb_a']:.6g} vs {summary['bpb_b']:.6g}",
        f"  compile wrapper keys stripped: {summary['orig_mod_keys'] == []}; "
        f"{summary['latest_ref']}",
        f"  local dir {'kept' if summary['kept_local'] else 'removed'}: {summary['out_dir']}",
    ]
    failed = [name for name, ok in summary["checks"].items() if not ok]
    if failed:
        lines.append(f"  FAILED checks: {', '.join(failed)}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--mode", choices=("b8", "b8c"), default="b8",
                        help="b8 = eager, b8c = b8 + torch.compile")
    parser.add_argument("--steps", type=int, default=6, help="total steps (default 6)")
    parser.add_argument("--split", type=int, default=3,
                        help="step where Run B checkpoints and resumes (default 3)")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/phase3-smoke"),
                        help="scratch + local hub dir (default /tmp/phase3-smoke)")
    parser.add_argument("--repo", default=None,
                        help=f"HF repo override (default {EXPECTED_REPO})")
    parser.add_argument("--keep-local", action="store_true",
                        help="keep --out-dir after the run (default: remove it)")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    created_out_dir = False
    try:
        try:
            out_dir.mkdir(parents=True, exist_ok=False)
            created_out_dir = True
        except FileExistsError:
            created_out_dir = False
        summary = run_smoke(args)
    except SmokeSkip as exc:
        summary = {"tool": "smoke_phase3_resume_hub", "mode": args.mode,
                   "status": "skipped", "message": str(exc)}
    except Exception as exc:  # noqa: BLE001 - one JSON line, then the exit code
        summary = {"tool": "smoke_phase3_resume_hub", "mode": args.mode,
                   "status": "error", "message": f"{type(exc).__name__}: {exc}"}
    finally:
        if not args.keep_local and created_out_dir and out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)
    print(json.dumps(summary, sort_keys=True, default=float))
    print(format_human(summary))
    if summary["status"] == "pass":
        return 0
    return 2 if summary["status"] == "skipped" else 1


if __name__ == "__main__":
    raise SystemExit(main())
