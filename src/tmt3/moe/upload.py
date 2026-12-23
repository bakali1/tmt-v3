"""Guarded adapter-only upload for Phase 4b.

The immutable Phase 3 base is never touched::

    tag      phase3-window-final-step061035
    alias    phase3-base-window-61035
    latest   refs/latest.json

Phase 4b artifacts may only be pushed under ``phase4b-{b0..b3}-s{seed}`` tags.
The guard hard-refuses the base tag/alias, the latest ref, and every
``phase4a-*`` ref (the Phase 4a namespace is frozen), requires an
adapter-only Phase 4b package, and never calls ``remote.set_latest``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from tmt3 import checkpoint_hub as hub
from tmt3.cl import upload as cl_upload
from tmt3.moe import package as package_mod

PHASE4B_PREFIX = "phase4b-"
LATEST_REF = cl_upload.LATEST_REF
FORBIDDEN_TAGS = frozenset(cl_upload.FORBIDDEN_TAGS)
_TAG_RE = re.compile(
    r"^phase4b-(b[0-3](?:protov2|proto|r64|fix|v2|asym)?)-s([0-9]+)$"
)
#: Arm -> tag component.  Legacy B0-B3 keep their plain ``bN`` tags; the
#: post-audit arms get guarded prefixes ``b0r64`` / ``b2proto`` / ``b3fix``
#: and the v2 pass adds ``b2protov2`` / ``b3v2`` / ``b0asym``.
_TAG_ARMS = {
    "b0": "b0",
    "b1": "b1",
    "b2": "b2",
    "b3": "b3",
    "b0_r64": "b0r64",
    "b2_proto": "b2proto",
    "b3_fixed": "b3fix",
    "b2_proto_v2": "b2protov2",
    "b3_v2": "b3v2",
    "b0_asym": "b0asym",
}
#: Exact reverse lookup (never prefix matching: ``b0`` != ``b0r64``).
_PREFIX_TO_ARM = {prefix: arm for arm, prefix in _TAG_ARMS.items()}
#: Adapter tensor prefixes a Phase 4b package may carry (never base weights).
ADAPTER_KEY_PREFIXES = ("moe.expert", "moe.router", "lora.")


class Phase4bUploadGuardError(ValueError):
    """A Phase 4b upload violated the namespace / latest-ref / adapter guard."""


def expected_phase4b_tag(arm: str, seed: int) -> str:
    arm_norm = str(arm).strip().lower()
    if arm_norm not in _TAG_ARMS:
        raise Phase4bUploadGuardError(
            f"invalid Phase 4b arm {arm!r}; expected one of {sorted(_TAG_ARMS)}"
        )
    if isinstance(seed, bool) or int(seed) < 0:
        raise Phase4bUploadGuardError(f"seed must be a non-negative int, got {seed!r}")
    return f"{PHASE4B_PREFIX}{_TAG_ARMS[arm_norm]}-s{int(seed)}"


def validate_phase4b_tag(tag: str, *, arm: str | None = None, seed: int | None = None) -> str:
    """Validate a Phase 4b tag; raise before any remote call."""
    if not isinstance(tag, str) or not tag:
        raise Phase4bUploadGuardError(f"tag must be a non-empty string, got {tag!r}")
    if tag in FORBIDDEN_TAGS or tag == cl_upload.BASE_TAG:
        raise Phase4bUploadGuardError(
            f"refusing to touch the immutable Phase 3 base tag {tag!r}"
        )
    if tag.startswith(cl_upload.PHASE4A_PREFIX):
        raise Phase4bUploadGuardError(
            f"refusing Phase 4b upload under the frozen Phase 4a namespace ({tag!r})"
        )
    if "latest" in tag.lower() or tag == LATEST_REF or tag.endswith("latest.json"):
        raise Phase4bUploadGuardError(
            f"refusing to touch the latest ref ({tag!r}); Phase 4b uploads never "
            "modify refs/latest.json"
        )
    if "/" in tag or "\\" in tag or "\x00" in tag:
        raise Phase4bUploadGuardError(f"tag must be a plain tag, not a path: {tag!r}")
    if not tag.startswith(PHASE4B_PREFIX):
        raise Phase4bUploadGuardError(
            f"refusing Phase 4b upload under tag {tag!r}: tags must start with "
            f"{PHASE4B_PREFIX!r}"
        )
    match = _TAG_RE.match(tag)
    if match is None:
        raise Phase4bUploadGuardError(
            f"refusing Phase 4b tag {tag!r}: expected phase4b-{{arm}}-s{{seed}}"
        )
    # Exact reverse lookup of the tag arm component: reject any prefix that
    # is not registered, and never allow a prefix match (b0 vs b0r64).
    if match.group(1) not in _PREFIX_TO_ARM:
        raise Phase4bUploadGuardError(
            f"refusing Phase 4b tag {tag!r}: unknown arm prefix {match.group(1)!r}"
        )
    if arm is not None or seed is not None:
        if arm is None or seed is None:
            raise Phase4bUploadGuardError("pass both arm and seed, or neither")
        expected = expected_phase4b_tag(arm, seed)
        if tag != expected:
            raise Phase4bUploadGuardError(
                f"tag {tag!r} does not match arm/seed expected {expected!r}"
            )
    return tag


def refuse_phase4b_path(path_in_repo: str | None) -> None:
    """Raise if a requested remote path is the latest ref."""
    if path_in_repo is None:
        return
    text = str(path_in_repo)
    if text == LATEST_REF or text.endswith("/" + LATEST_REF) or "latest" in text.lower():
        raise Phase4bUploadGuardError(
            f"refusing to touch latest ref path {text!r}; Phase 4b never updates "
            "refs/latest.json"
        )


def guard_adapter_package_meta(path: str | Path) -> dict[str, Any]:
    """Validate a Phase 4b adapter package before it can be uploaded."""
    path = Path(path)
    meta = hub._checkpoint_meta(path, strict=True)
    if meta is None:
        raise Phase4bUploadGuardError(f"{path}: not a tmt3 checkpoint")
    if meta.get("format") != hub.CHECKPOINT_FORMAT or meta.get("version") != hub.CHECKPOINT_VERSION:
        raise Phase4bUploadGuardError(f"{path}: unexpected checkpoint format/version")
    extra = meta.get("extra_state") or {}
    if not isinstance(extra, Mapping):
        raise Phase4bUploadGuardError(f"{path}: extra_state is not a mapping")
    if extra.get("phase") != "phase4b":
        raise Phase4bUploadGuardError(f"{path}: not a Phase 4b artifact")
    schema = extra.get("package_schema")
    if schema not in package_mod.PACKAGE_SCHEMAS:
        raise Phase4bUploadGuardError(
            f"{path}: unsupported package schema {schema!r}"
        )
    if extra.get("checkpoint_kind") != "adapter":
        raise Phase4bUploadGuardError(
            f"{path}: Phase 4b uploads are adapter-only, got "
            f"{extra.get('checkpoint_kind')!r}"
        )
    if not extra.get("experts"):
        raise Phase4bUploadGuardError(f"{path}: package records no experts")
    base = extra.get("base_checkpoint") or {}
    if not isinstance(base, Mapping) or not base.get("sha256"):
        raise Phase4bUploadGuardError(
            f"{path}: adapter package lacks base checkpoint sha metadata"
        )
    with np.load(path, allow_pickle=False) as data:
        param_keys = [
            key[len(hub.PARAM_PREFIX):]
            for key in data.files
            if key.startswith(hub.PARAM_PREFIX)
        ]
        router_arrays = {
            key[len(hub.PARAM_PREFIX):]: np.array(data[key])
            for key in data.files
            if key.startswith(hub.PARAM_PREFIX)
            and key[len(hub.PARAM_PREFIX):].startswith("moe.router.")
        }
    if not param_keys:
        raise Phase4bUploadGuardError(f"{path}: package carries no parameter arrays")
    bad = [
        key for key in param_keys
        if not key.startswith(ADAPTER_KEY_PREFIXES)
    ]
    if bad:
        raise Phase4bUploadGuardError(
            f"{path}: adapter-only upload, refusing non-adapter tensors {bad[:5]}"
        )
    recorded_router = extra.get("router_sha256")
    if recorded_router is None:
        if schema == package_mod.PACKAGE_SCHEMA:
            raise Phase4bUploadGuardError(
                f"{path}: v2 package records no router integrity digest"
            )
    else:
        if not router_arrays:
            raise Phase4bUploadGuardError(f"{path}: package carries no router tensors")
        digest = package_mod.router_sha256(router_arrays)
        if digest != str(recorded_router):
            raise Phase4bUploadGuardError(
                f"{path}: router integrity digest {digest[:12]} != recorded "
                f"{str(recorded_router)[:12]}"
            )
    return meta


def guarded_upload_phase4b(
    remote: Any,
    package_path: str | Path,
    *,
    tag: str,
    arm: str | None = None,
    seed: int | None = None,
    manifest: hub.Manifest | None = None,
    hub_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Push one Phase 4b adapter package under a guarded tag.

    Calls ONLY ``remote.upload(manifest, blob)``; ``remote.set_latest`` is
    never touched.
    """
    validate_phase4b_tag(tag, arm=arm, seed=seed)
    if remote is None:
        raise Phase4bUploadGuardError("no remote backend configured for Phase 4b upload")
    repo_id = getattr(remote, "repo_id", None)
    if repo_id is not None and str(repo_id) != cl_upload.BASE_REPO:
        raise Phase4bUploadGuardError(
            f"refusing Phase 4b upload to repo {repo_id!r}; only "
            f"{cl_upload.BASE_REPO!r} is allowed"
        )
    path = Path(package_path)
    if not path.is_file():
        raise FileNotFoundError(f"no such adapter package: {path}")
    meta = guard_adapter_package_meta(path)
    extra = meta.get("extra_state") or {}
    match = _TAG_RE.match(tag)
    if match is not None:
        tag_arm = _PREFIX_TO_ARM[match.group(1)].upper()
        tag_seed = int(match.group(2))
        recorded_arm = str(extra.get("arm", "")).upper()
        if recorded_arm and recorded_arm != tag_arm:
            raise Phase4bUploadGuardError(
                f"{path}: package arm {recorded_arm!r} does not match tag arm "
                f"{tag_arm!r} ({tag!r})"
            )
        if extra.get("seed") is not None and int(extra["seed"]) != tag_seed:
            raise Phase4bUploadGuardError(
                f"{path}: package seed {extra.get('seed')!r} does not match tag "
                f"seed {tag_seed} ({tag!r})"
            )
    if manifest is None:
        manifest = hub.push(path, hub_dir=hub_dir, tag=tag)
    elif manifest.tag != tag:
        raise Phase4bUploadGuardError(
            f"manifest tag {manifest.tag!r} != requested tag {tag!r}"
        )
    if not hub.verify(path, manifest):
        raise Phase4bUploadGuardError(
            f"{path}: package bytes do not verify against manifest "
            f"{manifest.sha256[:12]}"
        )
    blob_key = f"blobs/{manifest.sha256}"
    manifest_key = f"manifests/{manifest.sha256}.json"
    refuse_phase4b_path(blob_key)
    refuse_phase4b_path(manifest_key)
    revision = remote.upload(manifest, path)
    return {
        "uploaded": True,
        "tag": tag,
        "sha256": manifest.sha256,
        "size_bytes": manifest.size_bytes,
        "manifest": manifest.to_dict(),
        "revision": revision,
        "set_latest_called": False,
        "adapter_only": True,
    }


__all__ = [
    "ADAPTER_KEY_PREFIXES",
    "FORBIDDEN_TAGS",
    "LATEST_REF",
    "PHASE4B_PREFIX",
    "Phase4bUploadGuardError",
    "expected_phase4b_tag",
    "guard_adapter_package_meta",
    "guarded_upload_phase4b",
    "refuse_phase4b_path",
    "validate_phase4b_tag",
]
