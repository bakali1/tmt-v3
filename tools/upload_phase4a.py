#!/usr/bin/env python3
"""Stage the Phase 4a dataset on the private HF dataset staging repo.

Uploads ONLY the ``phase4a/`` prefix of ``bakali1/tmt3-phase3-staging``:

    phase4a/t1.txt
    phase4a/t2.txt
    phase4a/t3.txt
    phase4a/fw_replay.txt
    phase4a/fw_retain_eval.txt
    phase4a/synth_train.txt
    phase4a/synth_fact_eval.txt
    phase4a/phase4a_manifest.json

``corpus/``, ``probes.tgz`` and ``manifest.json`` are never touched; the tool
snapshots them before and after the commit and fails if anything changed.

Verification: after the commit, every uploaded file is downloaded back from the
repo and its sha256 is compared with the local file (remote bytes == local
bytes).  The token is read from ``$HF_TOKEN`` or ``~/.cache/huggingface/token``
by ``huggingface_hub`` and is never printed.

Usage::

    .venv/bin/python tools/upload_phase4a.py
    .venv/bin/python tools/upload_phase4a.py --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

UPLOAD_FILES = (
    "t1.txt",
    "t2.txt",
    "t3.txt",
    "fw_replay.txt",
    "fw_retain_eval.txt",
    "synth_train.txt",
    "synth_fact_eval.txt",
    "phase4a_manifest.json",
)
PROTECTED = ("corpus/", "probes.tgz", "manifest.json")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _protected_snapshot(api, repo: str) -> dict[str, Any]:
    info = api.dataset_info(repo, files_metadata=True)
    out = {}
    for s in info.siblings:
        name = s.rfilename
        if any(name == p or name.startswith(p) for p in PROTECTED):
            out[name] = {"size": s.size, "blob_id": getattr(s, "blob_id", None)}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=str(ROOT / "data/phase4a"))
    parser.add_argument("--repo", default="bakali1/tmt3-phase3-staging")
    parser.add_argument("--prefix", default="phase4a")
    parser.add_argument("--out", default=str(ROOT / "results/phase4a/hf_upload.json"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "20")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    data = Path(args.data)
    local: dict[str, Path] = {}
    for name in UPLOAD_FILES:
        p = data / name
        if not p.is_file():
            print(f"error: missing {p}", file=sys.stderr)
            return 2
        local[name] = p

    # Local manifest must agree with the files on disk before uploading.
    manifest = json.loads((data / "phase4a_manifest.json").read_text(encoding="utf-8"))
    for fname, info in manifest["files"].items():
        p = data / fname
        if not p.is_file():
            print(f"error: manifest lists missing file {fname}", file=sys.stderr)
            return 2
        if p.stat().st_size != info["bytes"] or _sha256(p) != info["sha256"]:
            print(f"error: {fname} does not match manifest", file=sys.stderr)
            return 2

    local_hashes = {name: _sha256(p) for name, p in local.items()}
    api = HfApi()
    before = _protected_snapshot(api, args.repo)
    pre_existing = {
        s.rfilename: {"size": s.size, "blob_id": getattr(s, "blob_id", None)}
        for s in api.dataset_info(args.repo, files_metadata=True).siblings
        if not s.rfilename.startswith(args.prefix.rstrip("/") + "/")
    }
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "repo": args.repo,
                    "prefix": args.prefix,
                    "files": {n: {"bytes": local[n].stat().st_size, "sha256": local_hashes[n]} for n in UPLOAD_FILES},
                    "protected": before,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    operations = [
        CommitOperationAdd(
            path_in_repo=f"{args.prefix}/{name}", path_or_fileobj=str(local[name])
        )
        for name in UPLOAD_FILES
    ]
    commit = api.create_commit(
        repo_id=args.repo,
        repo_type="dataset",
        operations=operations,
        commit_message="phase4a: stage Phase 4a CL dataset (T1/T2/T3, fw replay/retain, synth, manifest)",
    )
    revision = commit.oid

    after = _protected_snapshot(api, args.repo)
    protected_ok = before == after and all(
        after.get(name) for name in before
    )

    verified: dict[str, Any] = {}
    all_ok = protected_ok
    with tempfile.TemporaryDirectory() as tmp:
        for name in UPLOAD_FILES:
            remote = hf_hub_download(
                repo_id=args.repo,
                repo_type="dataset",
                filename=f"{args.prefix}/{name}",
                revision=revision,
                local_dir=tmp,
            )
            remote_sha = _sha256(Path(remote))
            ok = remote_sha == local_hashes[name]
            all_ok = all_ok and ok
            verified[name] = {
                "local_sha256": local_hashes[name],
                "remote_sha256": remote_sha,
                "bytes": local[name].stat().st_size,
                "match": ok,
            }

    post_files = {
        s.rfilename: {"size": s.size, "blob_id": getattr(s, "blob_id", None)}
        for s in api.dataset_info(args.repo, files_metadata=True).siblings
    }
    untouched = {k: post_files.get(k) == v for k, v in pre_existing.items()}
    all_ok = all_ok and all(untouched.values())

    result = {
        "repo": args.repo,
        "repo_type": "dataset",
        "prefix": args.prefix,
        "commit_sha": revision,
        "uploaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protected_before": before,
        "protected_after": after,
        "protected_unchanged": protected_ok,
        "pre_existing_unchanged": untouched,
        "files": verified,
        "verdict": "PASS" if all_ok else "FAIL",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("verdict", "commit_sha", "protected_unchanged")}, indent=2))
    for name, v in verified.items():
        print(f"  {name}: {'OK' if v['match'] else 'MISMATCH'} {v['bytes']} B {v['remote_sha256'][:16]}...")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
