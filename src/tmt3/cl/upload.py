"""Phase 4a checkpoint construction, upload guard and base-checkpoint resolution.

The immutable Phase 3 base checkpoint is never modified or retagged:

    tag      phase3-window-final-step061035
    alias    phase3-base-window-61035
    repo     bakali1/tmt3-check-points
    sha256   3003b015c73cc62e341d6933c1570c504f31b6ffa05cf34b19a9f2675e09dd7f
    size     595,332,396 B

Phase 4a artifacts may only be pushed under tags matching
``phase4a-{arm}-s{seed}``.  :func:`guarded_upload` hard-refuses the base tag,
any tag not starting with ``phase4a-``, any request touching the latest ref,
and never calls ``remote.set_latest``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from tmt3 import checkpoint_hub as hub

BASE_TAG = "phase3-window-final-step061035"
BASE_ALIASES = (BASE_TAG, "phase3-base-window-61035")
BASE_REPO = "bakali1/tmt3-check-points"
BASE_SHA256 = "3003b015c73cc62e341d6933c1570c504f31b6ffa05cf34b19a9f2675e09dd7f"
BASE_SIZE_BYTES = 595_332_396
PHASE4A_PREFIX = "phase4a-"
FORBIDDEN_TAGS = frozenset(BASE_ALIASES)
LATEST_REF = "refs/latest.json"

_TAG_RE = re.compile(r"^phase4a-(a[0-4])-s([0-9]+)$")


class UploadGuardError(ValueError):
    """A Phase 4a upload violated the namespace / latest-ref guard."""


def expected_phase4a_tag(arm: str, seed: int) -> str:
    """Canonical Phase 4a checkpoint tag: ``phase4a-{arm}-s{seed}`` (lowercase)."""
    arm_norm = str(arm).strip().lower()
    if arm_norm not in ("a0", "a1", "a2", "a3", "a4"):
        raise UploadGuardError(f"invalid Phase 4a arm {arm!r}; expected A0..A4")
    if isinstance(seed, bool) or int(seed) < 0:
        raise UploadGuardError(f"seed must be a non-negative int, got {seed!r}")
    return f"{PHASE4A_PREFIX}{arm_norm}-s{int(seed)}"


def validate_tag(tag: str, *, arm: str | None = None, seed: int | None = None) -> str:
    """Validate a Phase 4a tag; raise UploadGuardError before any remote call."""
    if not isinstance(tag, str) or not tag:
        raise UploadGuardError(f"tag must be a non-empty string, got {tag!r}")
    if tag in FORBIDDEN_TAGS or tag == BASE_TAG:
        raise UploadGuardError(
            f"refusing to touch the immutable Phase 3 base tag {tag!r}"
        )
    if "latest" in tag.lower() or tag == LATEST_REF or tag.endswith("latest.json"):
        raise UploadGuardError(
            f"refusing to touch the latest ref ({tag!r}); Phase 4a uploads "
            "never modify refs/latest.json"
        )
    if "/" in tag or "\\" in tag or "\x00" in tag:
        raise UploadGuardError(f"tag must be a plain tag, not a path: {tag!r}")
    if not tag.startswith(PHASE4A_PREFIX):
        raise UploadGuardError(
            f"refusing Phase 4a upload under tag {tag!r}: tags must start with "
            f"{PHASE4A_PREFIX!r}"
        )
    match = _TAG_RE.match(tag)
    if match is None:
        raise UploadGuardError(
            f"refusing Phase 4a tag {tag!r}: expected phase4a-{{arm}}-s{{seed}}"
        )
    if arm is not None or seed is not None:
        if arm is None or seed is None:
            raise UploadGuardError("pass both arm and seed, or neither")
        expected = expected_phase4a_tag(arm, seed)
        if tag != expected:
            raise UploadGuardError(
                f"tag {tag!r} does not match arm/seed expected {expected!r}"
            )
    return tag


def refuse_latest_ref(path_in_repo: str | None) -> None:
    """Raise if a requested remote path is the latest ref."""
    if path_in_repo is None:
        return
    text = str(path_in_repo)
    if text == LATEST_REF or text.endswith("/" + LATEST_REF) or "latest" in text.lower():
        raise UploadGuardError(
            f"refusing to touch latest ref path {text!r}; Phase 4a never "
            "updates refs/latest.json"
        )


def guard_checkpoint_meta(
    checkpoint_path: str | Path,
    *,
    kind: str,
) -> dict[str, Any]:
    """Validate the checkpoint format before it can be uploaded.

    ``kind`` is ``"weights"`` (A1/A2 full weights) or ``"adapter"`` (A3 LoRA
    adapters only).  Requires the standard ``checkpoint_hub`` metadata record
    with non-empty ``param/`` and ``opt/`` arrays, plus Phase 4a provenance.
    """
    path = Path(checkpoint_path)
    meta = hub._checkpoint_meta(path, strict=True)
    if meta is None:
        raise UploadGuardError(f"{path}: not a tmt3 checkpoint")
    if meta.get("format") != hub.CHECKPOINT_FORMAT or meta.get("version") != hub.CHECKPOINT_VERSION:
        raise UploadGuardError(f"{path}: unexpected checkpoint format/version")
    extra = meta.get("extra_state") or {}
    if not isinstance(extra, Mapping):
        raise UploadGuardError(f"{path}: checkpoint extra_state is not a mapping")
    if extra.get("phase") != "phase4a":
        raise UploadGuardError(f"{path}: checkpoint is not a Phase 4a artifact")
    recorded_kind = extra.get("checkpoint_kind")
    if recorded_kind != kind:
        raise UploadGuardError(
            f"{path}: checkpoint kind {recorded_kind!r} != requested {kind!r}"
        )
    if kind == "adapter":
        base_info = extra.get("base_checkpoint") or {}
        if not isinstance(base_info, Mapping) or not base_info.get("sha256"):
            raise UploadGuardError(
                f"{path}: A3 adapter checkpoint lacks base checkpoint sha metadata"
            )
        lora = extra.get("lora") or {}
        if not isinstance(lora, Mapping) or "rank" not in lora:
            raise UploadGuardError(f"{path}: A3 adapter checkpoint lacks LoRA config")
    return meta


def save_phase4a_checkpoint(
    path: str | Path,
    *,
    arm: str,
    seed: int,
    checkpoint_kind: str,
    params: Mapping[str, np.ndarray],
    optimizer: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    stream_pos: int,
    step: int,
    base_checkpoint: Mapping[str, Any] | None = None,
    lora_config: Mapping[str, Any] | None = None,
    extra_state: Mapping[str, Any] | None = None,
) -> Path:
    """Save a Phase 4a checkpoint with format-valid metadata.

    A1/A2 pass full weights (``checkpoint_kind="weights"``); A3 passes only
    the LoRA A/B tensors (``checkpoint_kind="adapter"``) plus the base sha and
    LoRA config metadata.
    """
    arm_norm = str(arm).strip().upper()
    if arm_norm not in ("A1", "A2", "A3"):
        raise UploadGuardError(
            f"Phase 4a uploads exist only for trained arms A1/A2/A3; got {arm!r}"
        )
    if checkpoint_kind not in ("weights", "adapter"):
        raise ValueError(f"unknown checkpoint_kind {checkpoint_kind!r}")
    if checkpoint_kind == "adapter" and arm_norm != "A3":
        raise UploadGuardError("adapter-only checkpoints belong to A3")
    if checkpoint_kind == "weights" and arm_norm == "A3":
        raise UploadGuardError("A3 checkpoints must be adapter-only")
    params = {str(k): np.asarray(v) for k, v in params.items()}
    optimizer = {str(k): np.asarray(v) for k, v in optimizer.items()}
    if not params:
        raise UploadGuardError("checkpoint carries no parameter arrays")
    if not optimizer:
        raise UploadGuardError(
            "checkpoint must carry optimizer arrays (checkpoint_hub contract)"
        )
    if checkpoint_kind == "adapter":
        bad = [k for k in params if not k.startswith("lora.")]
        if bad:
            raise UploadGuardError(
                "A3 adapter checkpoint must contain only lora.* parameters; "
                f"got {bad[:5]}"
            )
        bad_opt = [
            k for k in optimizer
            if not (k.startswith("lora.") or k.startswith("lora__"))
        ]
        if bad_opt:
            raise UploadGuardError(
                "A3 adapter checkpoint optimizer must cover adapters only; "
                f"got {bad_opt[:5]}"
            )
        if not base_checkpoint or not base_checkpoint.get("sha256"):
            raise UploadGuardError("A3 adapter checkpoint needs base_checkpoint.sha256")
        if not lora_config or "rank" not in lora_config:
            raise UploadGuardError("A3 adapter checkpoint needs the LoRA config")
    base_info = dict(
        base_checkpoint
        or {
            "tag": BASE_TAG,
            "sha256": BASE_SHA256,
            "size_bytes": BASE_SIZE_BYTES,
            "repo": BASE_REPO,
        }
    )
    extra: dict[str, Any] = dict(extra_state or {})
    extra.update(
        {
            "phase": "phase4a",
            "arm": arm_norm,
            "seed": int(seed),
            "checkpoint_kind": checkpoint_kind,
            "base_checkpoint": base_info,
            "lora": dict(lora_config) if lora_config is not None else None,
            "tag": expected_phase4a_tag(arm_norm, seed),
        }
    )
    hub.save_checkpoint(
        path,
        params=params,
        optimizer=optimizer,
        rng=rng,
        stream_pos=int(stream_pos),
        step=int(step),
        extra_state=extra,
    )
    guard_checkpoint_meta(path, kind=checkpoint_kind)
    return Path(path)


def guarded_upload(
    remote: Any,
    checkpoint_path: str | Path,
    *,
    tag: str,
    arm: str | None = None,
    seed: int | None = None,
    kind: str | None = None,
    manifest: hub.Manifest | None = None,
    hub_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Push one Phase 4a checkpoint to ``remote`` under a guarded tag.

    Enforces the namespace rules, verifies the local bytes against the hub
    manifest, and calls ONLY ``remote.upload(manifest, blob)``.  It never
    calls ``remote.set_latest`` and refuses any latest-ref path.
    """
    validate_tag(tag, arm=arm, seed=seed)
    if remote is None:
        raise UploadGuardError("no remote backend configured for Phase 4a upload")
    repo_id = getattr(remote, "repo_id", None)
    if repo_id is not None and str(repo_id) != BASE_REPO:
        raise UploadGuardError(
            f"refusing Phase 4a upload to repo {repo_id!r}; only {BASE_REPO!r} is allowed"
        )
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"no such checkpoint: {path}")
    meta = hub._checkpoint_meta(path, strict=True)
    if meta is None:
        raise UploadGuardError(f"{path}: not a tmt3 checkpoint")
    extra = meta.get("extra_state") or {}
    if not isinstance(extra, Mapping) or extra.get("phase") != "phase4a":
        raise UploadGuardError(f"{path}: not a Phase 4a checkpoint")
    tag_match = _TAG_RE.match(tag)
    if tag_match is not None:
        tag_arm = tag_match.group(1).upper()
        tag_seed = int(tag_match.group(2))
        recorded_arm = str(extra.get("arm", "")).upper()
        if recorded_arm and recorded_arm != tag_arm:
            raise UploadGuardError(
                f"{path}: checkpoint arm {recorded_arm!r} does not match tag arm "
                f"{tag_arm!r} ({tag!r})"
            )
        if recorded_arm not in ("A1", "A2", "A3"):
            raise UploadGuardError(
                f"{path}: Phase 4a uploads exist only for A1/A2/A3; got {recorded_arm!r}"
            )
        if extra.get("seed") is not None and int(extra.get("seed")) != tag_seed:
            raise UploadGuardError(
                f"{path}: checkpoint seed {extra.get('seed')!r} does not match tag "
                f"seed {tag_seed} ({tag!r})"
            )
        expected_kind = "adapter" if tag_arm == "A3" else "weights"
        if kind is not None and str(kind) != expected_kind:
            raise UploadGuardError(
                f"tag {tag!r} (arm {tag_arm}) requires checkpoint kind "
                f"{expected_kind!r}, got {kind!r}"
            )
        kind = expected_kind
    if kind is not None:
        guard_checkpoint_meta(path, kind=kind)
    if manifest is None:
        manifest = hub.push(path, hub_dir=hub_dir, tag=tag)
    else:
        if manifest.tag != tag:
            raise UploadGuardError(
                f"manifest tag {manifest.tag!r} != requested tag {tag!r}"
            )
    if not hub.verify(path, manifest):
        raise UploadGuardError(
            f"{path}: checkpoint bytes do not verify against manifest "
            f"{manifest.sha256[:12]}"
        )
    blob_key = f"blobs/{manifest.sha256}"
    manifest_key = f"manifests/{manifest.sha256}.json"
    refuse_latest_ref(blob_key)
    refuse_latest_ref(manifest_key)
    # The single remote mutation: content-addressed blob + manifest record.
    # Deliberately NO remote.set_latest call here (base/latest stay untouched).
    revision = remote.upload(manifest, path)
    return {
        "uploaded": True,
        "tag": tag,
        "sha256": manifest.sha256,
        "size_bytes": manifest.size_bytes,
        "manifest": manifest.to_dict(),
        "revision": revision,
        "set_latest_called": False,
    }


# ---------------------------------------------------------------------------
# base checkpoint resolution (read-only; never modifies/retags the base)
# ---------------------------------------------------------------------------
def _find_remote_manifest(remote: Any, aliases: tuple[str, ...]) -> hub.Manifest:
    manifests = []
    for digest in remote.list_manifests():
        try:
            manifests.append(remote.download_manifest(digest))
        except Exception:  # noqa: BLE001 - unreadable records are skipped
            continue
    for alias in aliases:
        for manifest in manifests:
            if manifest.tag == alias:
                return manifest
    raise hub.ManifestNotFoundError(
        f"no remote manifest for aliases {aliases!r}"
    )


def resolve_base_checkpoint(
    base: str | Path | None = None,
    *,
    hub_dir: str | Path | None = None,
    remote: Any | None = None,
    dest_dir: str | Path | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Resolve the Phase 4 base checkpoint from a local path or hub tag.

    Read-only with respect to the base: local hub manifests are pulled into
    ``dest_dir`` (or default checkout), remote blobs are downloaded and
    re-hashed; the base tag/manifest is never rewritten.
    """
    value = BASE_TAG if base is None else str(base)
    candidate = Path(value)
    if candidate.is_file():
        digest = hub.sha256_file(candidate)
        if expected_sha256 is not None and digest != expected_sha256:
            raise hub.HubCorruptionError(
                f"base checkpoint {candidate} sha256 {digest[:12]} != pinned "
                f"{expected_sha256[:12]}"
            )
        return {
            "path": str(candidate),
            "sha256": digest,
            "size_bytes": candidate.stat().st_size,
            "tag": None,
            "source": "local_path",
        }

    aliases = BASE_ALIASES if value in BASE_ALIASES else (value,)
    # 1) local hub manifest by tag / alias
    for alias in aliases:
        try:
            manifest = hub.load_manifest(alias, hub_dir=hub_dir)
        except hub.ManifestNotFoundError:
            continue
        dest = None
        if dest_dir is not None:
            dest = Path(dest_dir) / alias / "checkpoint.npz"
        out = hub.pull(manifest, hub_dir=hub_dir, dest=dest)
        digest = hub.sha256_file(out)
        if expected_sha256 is not None and digest != expected_sha256:
            raise hub.HubCorruptionError(
                f"base checkpoint sha256 {digest[:12]} != pinned {expected_sha256[:12]}"
            )
        if not hub.verify(out, manifest):
            raise hub.HubCorruptionError("pulled base checkpoint failed verification")
        return {
            "path": str(out),
            "sha256": digest,
            "size_bytes": out.stat().st_size,
            "tag": manifest.tag,
            "manifest": manifest.to_dict(),
            "source": "local_hub",
        }

    # 2) remote backend (HF mirror): download by tag/manifest, re-hash
    if remote is None:
        remote = hub.open_remote()
    if remote is None:
        raise FileNotFoundError(
            f"base checkpoint {value!r} is not a local file or local-hub tag and "
            "no HF remote is configured (set TMT_HUB_REMOTE=hf)"
        )
    manifest = _find_remote_manifest(remote, aliases)
    downloaded = remote.download_blob(manifest.sha256, hub_dir=hub_dir)
    if not hub.verify(downloaded, manifest):
        raise hub.HubCorruptionError("remote base checkpoint failed verification")
    digest = hub.sha256_file(downloaded)
    if expected_sha256 is not None and digest != expected_sha256:
        raise hub.HubCorruptionError(
            f"remote base sha256 {digest[:12]} != pinned {expected_sha256[:12]}"
        )
    out = downloaded
    if dest_dir is not None:
        dest = Path(dest_dir) / manifest.tag / "checkpoint.npz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        out = Path(hub.pull(manifest, hub_dir=hub_dir, dest=dest))
    return {
        "path": str(out),
        "sha256": digest,
        "size_bytes": out.stat().st_size,
        "tag": manifest.tag,
        "manifest": manifest.to_dict(),
        "source": "hf_remote",
    }


__all__ = [
    "BASE_ALIASES",
    "BASE_REPO",
    "BASE_SHA256",
    "BASE_SIZE_BYTES",
    "BASE_TAG",
    "FORBIDDEN_TAGS",
    "LATEST_REF",
    "PHASE4A_PREFIX",
    "UploadGuardError",
    "expected_phase4a_tag",
    "guard_checkpoint_meta",
    "guarded_upload",
    "refuse_latest_ref",
    "resolve_base_checkpoint",
    "save_phase4a_checkpoint",
    "validate_tag",
]
