#!/usr/bin/env python3
"""One-time HuggingFace setup for the TMT checkpoint mirror.

Creates the private checkpoint repo if it does not exist, checks the token,
and prints the exact Colab-Secrets instruction.  Safe to re-run: an existing
repo is reused and nothing is overwritten.

Usage::

    .venv/bin/python tools/hf_bootstrap.py [--repo-id bakali1/tmt3-check-points]
                                          [--probe-write]

The token is read from ``$HF_TOKEN`` or ``~/.cache/huggingface/token`` and is
never printed - not in success output, not in errors.

``--probe-write`` proves write access by uploading and then deleting a tiny
probe file; without it, write access to an existing repo is only assumed
(a fine-grained token can be read-only per repo).
"""

from __future__ import annotations

import argparse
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


def main(argv: list[str] | None = None, *, api=None, print_=print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--repo-id",
        default=None,
        help="checkpoint repo (default: $TMT_HF_REPO or bakali1/tmt3-check-points)",
    )
    parser.add_argument(
        "--probe-write",
        action="store_true",
        help="upload and delete a tiny probe file to prove write access",
    )
    args = parser.parse_args(argv)
    repo = hf_repo_id(args.repo_id)
    token = hf_token()
    if not token:
        print_(
            f"no HuggingFace token: set ${HF_TOKEN_ENV} or run `hf auth login` "
            "(writes ~/.cache/huggingface/token)"
        )
        print_(COLAB_INSTRUCTION.format(repo=repo))
        return 1
    try:
        if api is None:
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
    except Exception as exc:
        print_(redact(f"bootstrap failed: {type(exc).__name__}: {exc}", token))
        return 1
    print_(COLAB_INSTRUCTION.format(repo=repo))
    return 0


if __name__ == "__main__":
    sys.exit(main())
