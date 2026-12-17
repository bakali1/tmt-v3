#!/usr/bin/env python3
"""One-time HuggingFace setup for the TMT checkpoint mirror.

Checks the token, reports (or creates) the private checkpoint repo, and prints
the exact Colab-Secrets instruction.  Safe to re-run: nothing is overwritten.

Usage::

    .venv/bin/python tools/hf_bootstrap.py              # ensure repo, print how-to
    .venv/bin/python tools/hf_bootstrap.py --check      # read-only status check
    .venv/bin/python tools/hf_bootstrap.py --check --apply
                                                       # create if missing
    .venv/bin/python tools/hf_bootstrap.py --probe-write

``--check`` is a dry run: it only reads (token, ``whoami``, ``repo_exists``)
unless ``--apply`` is given.  Without a token or without network it reports
the problem and exits non-zero - never a traceback.

The token is read from ``$HF_TOKEN`` or ``~/.cache/huggingface/token`` and is
never printed - not in success output, not in errors.

``--probe-write`` proves write access by uploading and then deleting a tiny
probe file; without it, write access to an existing repo is only assumed
(a fine-grained token can be read-only per repo).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tmt3.checkpoint_hub import (  # noqa: E402
    HF_TOKEN_ENV,
    hf_repo_id,
    hf_token,
    redact,
)

COLAB_INSTRUCTION = """\
Colab Secrets (one-time):
  1. Create a fine-grained token with write access to the private repo
     {repo} (huggingface.co/settings/tokens).
  2. In Colab: key icon (Secrets) -> add HF_TOKEN -> paste the token ->
     enable "Notebook access".
  3. Nothing else: every run reads HF_TOKEN automatically."""


def _bound_network_timeout() -> None:
    """Short HF timeouts so a dead network fails fast instead of hanging."""
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "15")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "15")


def _probe_write(api, repo: str, print_) -> None:
    from huggingface_hub import CommitOperationDelete

    api.upload_file(
        path_or_fileobj=b"tmt3 bootstrap write probe\n",
        path_in_repo="refs/.bootstrap_probe",
        repo_id=repo,
    )
    api.create_commit(
        repo_id=repo,
        operations=[CommitOperationDelete(path_in_repo="refs/.bootstrap_probe")],
        commit_message="tmt3 bootstrap: remove write probe",
    )
    print_("write access proven (probe uploaded and deleted)")


def _check(repo, token, *, apply, probe_write, api, print_) -> int:
    """Read-only status check (creates only with ``apply``).  Never a traceback."""
    print_(f"check: token present (${HF_TOKEN_ENV} or ~/.cache/huggingface/token)")
    try:
        if api is None:
            _bound_network_timeout()
            import huggingface_hub

            api = huggingface_hub.HfApi(token=token)
        who = api.whoami()
        print_(f"check: token ok ({who.get('type', 'unknown')} {who.get('name', '?')})")
        if api.repo_exists(repo):
            print_(f"check: repo {repo} reachable")
        elif apply:
            api.create_repo(repo, private=True, exist_ok=True)
            print_(f"check: created private repo {repo}")
        else:
            print_(
                f"check: repo {repo} is missing - re-run with --check --apply to create it"
            )
            print_(COLAB_INSTRUCTION.format(repo=repo))
            return 1
        if probe_write:
            if apply:
                _probe_write(api, repo, print_)
            else:
                print_("check: write probe skipped (dry run; add --apply)")
    except Exception as exc:
        print_(redact(f"check failed: {type(exc).__name__}: {exc}", token))
        print_(COLAB_INSTRUCTION.format(repo=repo))
        return 1
    print_(COLAB_INSTRUCTION.format(repo=repo))
    return 0


def main(argv: list[str] | None = None, *, api=None, print_=print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--repo-id",
        default=None,
        help="checkpoint repo (default: $TMT_HF_REPO or bakali1/tmt3-check-points)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="read-only status check: token present, repo reachable (dry run)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="with --check: create the repo if it is missing",
    )
    parser.add_argument(
        "--probe-write",
        action="store_true",
        help="upload and delete a tiny probe file to prove write access",
    )
    args = parser.parse_args(argv)
    if args.apply and not args.check:
        parser.error("--apply only makes sense with --check")
    repo = hf_repo_id(args.repo_id)
    token = hf_token()
    if not token:
        print_(
            f"no HuggingFace token: set ${HF_TOKEN_ENV} or run `hf auth login` "
            "(writes ~/.cache/huggingface/token)"
        )
        print_(COLAB_INSTRUCTION.format(repo=repo))
        return 1
    if args.check:
        return _check(
            repo,
            token,
            apply=args.apply,
            probe_write=args.probe_write,
            api=api,
            print_=print_,
        )
    try:
        if api is None:
            _bound_network_timeout()
            import huggingface_hub

            api = huggingface_hub.HfApi(token=token)
        who = api.whoami()
        print_(f"token ok: {who.get('type', 'unknown')} {who.get('name', '?')}")
        if api.repo_exists(repo):
            print_(f"repo exists: {repo}")
        else:
            api.create_repo(repo, private=True, exist_ok=True)
            print_(f"created private repo {repo}")
        if args.probe_write:
            _probe_write(api, repo, print_)
    except Exception as exc:
        print_(redact(f"bootstrap failed: {type(exc).__name__}: {exc}", token))
        return 1
    print_(COLAB_INSTRUCTION.format(repo=repo))
    return 0


if __name__ == "__main__":
    sys.exit(main())
