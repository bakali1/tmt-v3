"""Checkpoint hub: local content-addressed push/pull with hash verification.

Ported-and-trimmed from the fork's ``checkpoint_hub.py`` (426 lines).

Kept from the fork:

* Content verification on every transfer - a checkpoint is stored under the
  SHA-256 of its bytes and re-hashed before a pull hands it back, so a
  mislabeled or truncated file can never become the loaded truth.
* Atomic writes (temporary file + ``os.replace``): a half-written blob is
  never visible under its final name.
* Resume state is part of the checkpoint: optimizer state, RNG state and
  stream position, plus (for promotion manifests) the store high-water mark
  ``store_hwm`` (max slot_id), ``tombstone_log_hash`` and
  ``archive_manifest_hash`` so a rollback restores weights *and* store
  visibility together (unified plan §6.2 step 6). Trainer-specific extras
  (torch RNG, GradScaler, data order, ...) ride along through the optional
  ``extra_state`` argument of :func:`save_checkpoint` - array values as
  ``state/<name>`` npz entries, JSON values in the metadata - so the format
  stays backward compatible.

Trimmed (documented, not hidden):

* The HuggingFace transport is an **optional remote backend** now
  (:class:`HfRemote`, selected by the ``remote: hf | local`` config switch),
  not part of ``push``/``pull``: the local hub stays the source of truth and
  the gate stays network-free. ``huggingface_hub`` is imported lazily, only
  when a remote is opened. The hub is a local directory - ``$TMT_HUB_DIR``,
  default ``runs/checkpoint_hub``::

      blobs/<sha256>              checkpoint bytes (content-addressed)
      manifests/<sha256>.json     manifest for that content
      refs/<tag>                  tag -> sha256
      checkouts/<sha256>/<tag>    pulled copies

* No implicit "newest" selection. The fork's ``pull()`` guessed at the
  max-step remote file; here a pull is explicit - hand it a Manifest, e.g.
  from :func:`load_manifest`.
* The fork's npz-specific step checks (``t``/``m``/``v``) become the generic
  :func:`save_checkpoint` / :func:`load_checkpoint` format.

Frozen interface (do not rename): ``Manifest``, ``push``, ``pull``, ``verify``.
``push`` and ``pull`` accept optional keyword-only extensions; called with one
argument they behave exactly as the frozen stub declares.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

#: Environment variable holding the hub root (the frozen signatures take no
#: hub path, so configuration goes through the environment).
HUB_DIR_ENV = "TMT_HUB_DIR"
DEFAULT_HUB_DIR = "runs/checkpoint_hub"

CHECKPOINT_FORMAT = "tmt3-checkpoint"
CHECKPOINT_VERSION = 1
META_KEY = "__meta__"
PARAM_PREFIX = "param/"
OPT_PREFIX = "opt/"
#: npz prefix for array-valued extra resume state (see :func:`save_checkpoint`).
EXTRA_PREFIX = "state/"

#: Manifest fields pinned by promotion manifests and cross-checked against the
#: checkpoint's own metadata on pull/verify.
PINNED_FIELDS = ("store_hwm", "tombstone_log_hash", "archive_manifest_hash")

_SHA_RE = re.compile(r"[0-9a-f]{64}")

_BIT_GENERATORS = {
    cls.__name__: cls
    for cls in (np.random.PCG64, np.random.Philox, np.random.SFC64, np.random.MT19937)
}


class HubError(RuntimeError):
    """Base class for checkpoint-hub failures."""


class CheckpointError(HubError):
    """The checkpoint file itself is unreadable or malformed."""


class ManifestNotFoundError(HubError):
    """The hub holds no blob/manifest for the requested content."""


class HubCorruptionError(HubError):
    """Stored or pulled bytes do not match their manifest."""


class HubStateMismatchError(HubError):
    """A manifest's pinned store state disagrees with the checkpoint."""


class HfTokenMissingError(HubError):
    """No HuggingFace token was found (checked at use time, never at import)."""


@dataclass(frozen=True)
class Manifest:
    """Content-addressed checkpoint manifest.

    ``store_hwm``, ``tombstone_log_hash`` and ``archive_manifest_hash`` are
    pinned by promotion manifests so a rollback can restore weights *and*
    store visibility together (unified plan §6.2 step 6). ``None`` means the
    field is not asserted; a non-``None`` value must match the checkpoint's
    recorded metadata exactly.
    """

    tag: str
    sha256: str
    size_bytes: int
    store_hwm: int | None = None
    tombstone_log_hash: str | None = None
    archive_manifest_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Manifest:
        return cls(
            tag=str(raw["tag"]),
            sha256=str(raw["sha256"]),
            size_bytes=int(raw["size_bytes"]),
            store_hwm=_optional_int(raw.get("store_hwm")),
            tombstone_log_hash=raw.get("tombstone_log_hash"),
            archive_manifest_hash=raw.get("archive_manifest_hash"),
        )


@dataclass
class Checkpoint:
    """Loaded checkpoint: weights, optimizer state, RNG state, stream position.

    ``extra_state`` carries resume state beyond the four core fields (e.g. a
    trainer's torch RNG, GradScaler and data-order state): array values saved
    through :func:`save_checkpoint`'s ``extra_state`` come back as numpy
    arrays, JSON values as plain Python objects.  Older checkpoints load with
    an empty ``extra_state`` (the field is optional and the format unchanged).
    """

    params: dict[str, np.ndarray]
    optimizer: dict[str, np.ndarray]
    rng_state: dict[str, Any]
    stream_pos: int
    step: int
    store_hwm: int | None = None
    tombstone_log_hash: str | None = None
    archive_manifest_hash: str | None = None
    extra_state: dict[str, Any] = field(default_factory=dict)

    def rng(self) -> np.random.Generator:
        """Rebuild the exact RNG the checkpoint was saved with."""
        return rng_from_state(self.rng_state)


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------


def hub_root(hub_dir: str | Path | None = None) -> Path:
    """Hub root: explicit argument, else ``$TMT_HUB_DIR``, else the default."""
    if hub_dir is not None:
        return Path(hub_dir)
    return Path(os.environ.get(HUB_DIR_ENV, DEFAULT_HUB_DIR))


def blob_path(sha256: str, hub_dir: str | Path | None = None) -> Path:
    """Content-addressed location of a checkpoint blob."""
    _check_sha(sha256)
    return hub_root(hub_dir) / "blobs" / sha256


def _check_sha(sha256: str) -> str:
    if not isinstance(sha256, str) or not _SHA_RE.fullmatch(sha256):
        raise HubError(f"invalid sha256 digest: {sha256!r}")
    return sha256


def _safe_tag(tag: str) -> str:
    tag = str(tag)
    if not tag or tag in (".", "..") or "/" in tag or "\\" in tag or "\x00" in tag:
        raise HubError(f"unsafe manifest tag: {tag!r}")
    return tag


# ---------------------------------------------------------------------------
# hashing / atomic writes
# ---------------------------------------------------------------------------


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_write_bytes(dst: Path, payload: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _write_json(dst: Path, obj: Any) -> None:
    _atomic_write_bytes(dst, (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode())


# ---------------------------------------------------------------------------
# checkpoint payload: weights + optimizer + RNG + stream position
# ---------------------------------------------------------------------------


def rng_state(rng: np.random.Generator) -> dict[str, Any]:
    """JSON-serializable state of a numpy Generator."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"expected numpy.random.Generator, got {type(rng).__name__}")
    return rng.bit_generator.state


def rng_from_state(state: Mapping[str, Any]) -> np.random.Generator:
    """Rebuild a numpy Generator from :func:`rng_state` output."""
    name = state.get("bit_generator") if isinstance(state, Mapping) else None
    cls = _BIT_GENERATORS.get(name)
    if cls is None:
        raise CheckpointError(f"unsupported RNG bit generator: {name!r}")
    rng = np.random.Generator(cls())
    rng.bit_generator.state = dict(state)
    return rng


def save_checkpoint(
    path: str | Path,
    *,
    params: Mapping[str, np.ndarray],
    optimizer: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    stream_pos: int,
    step: int,
    store_hwm: int | None = None,
    tombstone_log_hash: str | None = None,
    archive_manifest_hash: str | None = None,
    extra_state: Mapping[str, Any] | None = None,
) -> Path:
    """Write one resumable checkpoint (npz) atomically and return its path.

    Every checkpoint carries weights, optimizer state, RNG state and stream
    position - the four things a resume needs to reproduce the next step.

    ``extra_state`` extends that with trainer-specific resume state (torch RNG,
    GradScaler, data-order buffer, ...).  Each value is either:

    * a numpy array (or numeric array-like) - stored as an npz entry under
      ``state/<name>`` and returned as a numpy array by
      :func:`load_checkpoint`; or
    * a JSON-serializable value (dict/list/str/int/float/bool/None) - stored in
      the checkpoint metadata and returned unchanged.

    The keys are optional: a checkpoint without ``extra_state`` is byte-format
    compatible with older readers, and older checkpoints load with an empty
    ``Checkpoint.extra_state``.
    """
    path = Path(path)
    if not params:
        raise CheckpointError("a checkpoint must carry at least one parameter array")
    if not optimizer:
        raise CheckpointError("a checkpoint must carry optimizer state (resumability contract)")
    extra_json: dict[str, Any] = {}
    extra_arrays: dict[str, np.ndarray] = {}
    for name, value in (extra_state or {}).items():
        key = _entry_name(name)
        if isinstance(value, np.ndarray):
            extra_arrays[key] = _as_array(value, f"extra state {name!r}")
            continue
        try:
            # NaN/Inf are allowed here (Python's json round-trips them): this
            # metadata is internal resume state, not the strict metrics artefact.
            json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise CheckpointError(
                f"extra state {name!r} must be a numpy array or JSON-serializable "
                f"({type(value).__name__}: {exc})"
            ) from None
        extra_json[key] = value
    overlap = set(extra_json) & set(extra_arrays)
    if overlap:  # pragma: no cover - one value per name by construction
        raise CheckpointError(f"extra state names collide: {sorted(overlap)}")
    meta = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "step": int(step),
        "stream_pos": int(stream_pos),
        "rng_state": rng_state(rng),
        "store_hwm": _optional_int(store_hwm),
        "tombstone_log_hash": tombstone_log_hash,
        "archive_manifest_hash": archive_manifest_hash,
        "extra_state": extra_json,
    }
    arrays: dict[str, np.ndarray] = {META_KEY: np.array(json.dumps(meta, sort_keys=True))}
    for name, value in params.items():
        arrays[PARAM_PREFIX + _entry_name(name)] = _as_array(value, f"parameter {name!r}")
    for name, value in optimizer.items():
        arrays[OPT_PREFIX + _entry_name(name)] = _as_array(value, f"optimizer entry {name!r}")
    for name, value in extra_arrays.items():
        arrays[EXTRA_PREFIX + name] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_checkpoint(path: str | Path) -> Checkpoint:
    """Read a checkpoint written by :func:`save_checkpoint`."""
    path = Path(path)
    meta = _checkpoint_meta(path)
    if meta is None:
        raise CheckpointError(f"{path}: not a tmt3 checkpoint (no {META_KEY!r})")
    try:
        with np.load(path, allow_pickle=False) as data:
            params = {
                key[len(PARAM_PREFIX):]: np.array(data[key])
                for key in data.files
                if key.startswith(PARAM_PREFIX)
            }
            optimizer = {
                key[len(OPT_PREFIX):]: np.array(data[key])
                for key in data.files
                if key.startswith(OPT_PREFIX)
            }
            extra_state: dict[str, Any] = {
                key[len(EXTRA_PREFIX):]: np.array(data[key])
                for key in data.files
                if key.startswith(EXTRA_PREFIX)
            }
    except Exception as exc:  # corrupt array payload, not just headers
        raise CheckpointError(
            f"{path}: unreadable checkpoint ({type(exc).__name__}: {exc})"
        ) from exc
    recorded = meta.get("extra_state") or {}
    if not isinstance(recorded, Mapping):
        raise CheckpointError(f"{path}: checkpoint metadata 'extra_state' is not a mapping")
    extra_state.update(recorded)
    return Checkpoint(
        params=params,
        optimizer=optimizer,
        rng_state=meta["rng_state"],
        stream_pos=int(meta["stream_pos"]),
        step=int(meta["step"]),
        store_hwm=_optional_int(meta.get("store_hwm")),
        tombstone_log_hash=meta.get("tombstone_log_hash"),
        archive_manifest_hash=meta.get("archive_manifest_hash"),
        extra_state=extra_state,
    )


def _entry_name(name: str) -> str:
    name = str(name)
    if not name or "\x00" in name:
        raise CheckpointError(f"invalid checkpoint entry name: {name!r}")
    return name


def _as_array(value: Any, what: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype == object:
        raise CheckpointError(f"{what} is an object array; checkpoints must be numeric")
    return arr


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _checkpoint_meta(path: Path, *, strict: bool = False) -> dict[str, Any] | None:
    """Metadata of a tmt3 checkpoint, or None for an opaque payload.

    With ``strict`` an unreadable file is an error (a checkpoint being pushed
    must be a valid npz); without it, unreadable bytes are simply an opaque
    payload - hub blobs are stored by digest, so they carry no file suffix.

    Raises :class:`CheckpointError` when the file carries a malformed tmt3
    metadata record. Validates the resumability contract: step, stream
    position, RNG state, parameters and optimizer state must all be present.
    """
    path = Path(path)
    try:
        data = np.load(path, allow_pickle=False)
    except HubError:
        raise
    except Exception as exc:
        if strict:
            raise CheckpointError(
                f"{path}: unreadable checkpoint ({type(exc).__name__}: {exc})"
            ) from exc
        return None
    try:
        with data:
            files = list(data.files)
            if META_KEY not in files:
                return None
            meta = json.loads(data[META_KEY].item())
            if not isinstance(meta, dict) or meta.get("format") != CHECKPOINT_FORMAT:
                raise CheckpointError(
                    f"{path}: {META_KEY} is not a {CHECKPOINT_FORMAT!r} record"
                )
            if meta.get("version") != CHECKPOINT_VERSION:
                raise CheckpointError(
                    f"{path}: unsupported checkpoint version {meta.get('version')!r}"
                )
            for field in ("step", "stream_pos", "rng_state"):
                if field not in meta:
                    raise CheckpointError(f"{path}: checkpoint metadata lacks {field!r}")
            if not any(key.startswith(PARAM_PREFIX) for key in files):
                raise CheckpointError(f"{path}: checkpoint holds no parameter arrays")
            if not any(key.startswith(OPT_PREFIX) for key in files):
                raise CheckpointError(f"{path}: checkpoint holds no optimizer state")
    except HubError:
        raise
    except Exception as exc:
        raise CheckpointError(
            f"{path}: unreadable checkpoint ({type(exc).__name__}: {exc})"
        ) from exc
    return meta


# ---------------------------------------------------------------------------
# manifest <-> checkpoint cross-checks
# ---------------------------------------------------------------------------


def _pinned_mismatch(manifest: Manifest, meta: Mapping[str, Any] | None) -> str | None:
    """First pinned-field disagreement between manifest and checkpoint, if any.

    A pinned field (non-``None``) must be recorded in the checkpoint with the
    same value; a missing record counts as a mismatch (UNMEASURED != PASS).
    """
    for field in PINNED_FIELDS:
        want = getattr(manifest, field)
        if want is None:
            continue
        have = (meta or {}).get(field)
        if have != want:
            return f"{field}: manifest pins {want!r} but checkpoint records {have!r}"
    return None


def _validate_manifest(manifest: Manifest) -> None:
    if not isinstance(manifest, Manifest):
        raise TypeError(f"expected Manifest, got {type(manifest).__name__}")
    _check_sha(manifest.sha256)
    if int(manifest.size_bytes) < 0:
        raise HubError(f"manifest has a negative size: {manifest.size_bytes!r}")
    _safe_tag(manifest.tag)


# ---------------------------------------------------------------------------
# frozen interface: push / pull / verify
# ---------------------------------------------------------------------------


def push(
    path: str | Path,
    *,
    hub_dir: str | Path | None = None,
    tag: str | None = None,
) -> Manifest:
    """Store a checkpoint in the hub and return its content-addressed manifest.

    Pinned store fields are read from the checkpoint's own metadata, so a
    promotion push produces a complete rollback manifest automatically.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no such checkpoint: {path}")
    meta = _checkpoint_meta(path, strict=path.suffix == ".npz")
    digest = sha256_file(path)
    size = path.stat().st_size
    root = hub_root(hub_dir)
    blob = blob_path(digest, root)
    if not (blob.is_file() and sha256_file(blob) == digest):
        _atomic_copy(path, blob)
        if sha256_file(blob) != digest:
            raise HubCorruptionError(f"{path}: copy into the hub did not round-trip")
    manifest = Manifest(
        tag=_safe_tag(tag if tag is not None else path.name),
        sha256=digest,
        size_bytes=size,
        store_hwm=_optional_int((meta or {}).get("store_hwm")),
        tombstone_log_hash=(meta or {}).get("tombstone_log_hash"),
        archive_manifest_hash=(meta or {}).get("archive_manifest_hash"),
    )
    _write_json(root / "manifests" / f"{digest}.json", manifest.to_dict())
    _atomic_write_bytes(root / "refs" / manifest.tag, f"{digest}\n".encode())
    return manifest


def pull(
    manifest: Manifest,
    *,
    hub_dir: str | Path | None = None,
    dest: str | Path | None = None,
) -> Path:
    """Materialise a manifest's checkpoint locally and return its path.

    The blob is re-hashed and its pinned store fields are cross-checked before
    anything is written. Raises :class:`ManifestNotFoundError`,
    :class:`HubCorruptionError` or :class:`HubStateMismatchError`.
    """
    _validate_manifest(manifest)
    root = hub_root(hub_dir)
    blob = blob_path(manifest.sha256, root)
    if not blob.is_file():
        raise ManifestNotFoundError(
            f"hub has no blob for {manifest.tag!r} ({manifest.sha256[:12]}) under {root}"
        )
    if blob.stat().st_size != manifest.size_bytes or sha256_file(blob) != manifest.sha256:
        raise HubCorruptionError(
            f"{manifest.tag}: hub blob {manifest.sha256[:12]} does not match its manifest"
        )
    mismatch = _pinned_mismatch(manifest, _checkpoint_meta(blob))
    if mismatch is not None:
        raise HubStateMismatchError(f"{manifest.tag}: {mismatch}")
    out = (
        Path(dest)
        if dest is not None
        else root / "checkouts" / manifest.sha256[:16] / manifest.tag
    )
    _atomic_copy(blob, out)
    if sha256_file(out) != manifest.sha256:
        raise HubCorruptionError(f"{manifest.tag}: checkout at {out} did not round-trip")
    return out


def verify(path: str | Path, manifest: Manifest) -> bool:
    """True iff ``path`` matches ``manifest`` (hash, size, pinned store fields)."""
    path = Path(path)
    if not path.is_file():
        return False
    try:
        if path.stat().st_size != manifest.size_bytes:
            return False
        if sha256_file(path) != manifest.sha256:
            return False
        if all(getattr(manifest, field) is None for field in PINNED_FIELDS):
            return True
        meta = _checkpoint_meta(path)
    except (OSError, HubError):
        return False
    return _pinned_mismatch(manifest, meta) is None


def load_manifest(tag: str, *, hub_dir: str | Path | None = None) -> Manifest:
    """Load the manifest last pushed under ``tag``."""
    root = hub_root(hub_dir)
    ref = root / "refs" / _safe_tag(tag)
    if not ref.is_file():
        raise ManifestNotFoundError(f"no manifest tagged {tag!r} under {root}")
    digest = ref.read_text().strip()
    _check_sha(digest)
    manifest_file = root / "manifests" / f"{digest}.json"
    try:
        raw = json.loads(manifest_file.read_text())
    except OSError as exc:
        raise ManifestNotFoundError(
            f"tag {tag!r} points at {digest[:12]} but its manifest is missing"
        ) from exc
    return Manifest.from_dict(raw)


# ---------------------------------------------------------------------------
# optional remote backend: the HuggingFace mirror
# ---------------------------------------------------------------------------
#
# The local hub above stays the source of truth.  The remote is the same
# content-addressed store, off the machine, so a recycled Colab runtime loses
# nothing that was verified:
#
#     manifests/<sha256>.json   the Manifest record
#     blobs/<sha256>            the checkpoint bytes
#     refs/latest.json          the newest promoted manifest
#
# The token is a credential: it is handed to huggingface_hub and nothing else.
# It is never part of a Manifest, a run card, a checkpoint, or a log line, and
# every error string that leaves this module is redacted.

#: Config switch: ``local`` (default) or ``hf``.
REMOTE_ENV = "TMT_HUB_REMOTE"
#: HuggingFace repo id override (default :data:`DEFAULT_HF_REPO`).
HF_REPO_ENV = "TMT_HF_REPO"
#: HuggingFace token environment variable (also read by the ``hf`` CLI).
HF_TOKEN_ENV = "HF_TOKEN"
#: The private checkpoint mirror.
DEFAULT_HF_REPO = "bakali1/tmt3-check-points"
REMOTE_KINDS = ("local", "hf")

_TOKEN_FILE = Path(".cache") / "huggingface" / "token"
_REDACTED = "***"
_MANIFEST_PREFIX = "manifests/"
_BLOB_PREFIX = "blobs/"
_LATEST_REF = "refs/latest.json"


def remote_kind(remote: str | None = None) -> str:
    """The configured remote backend: argument, else ``$TMT_HUB_REMOTE``, else local."""
    kind = str(remote if remote is not None else os.environ.get(REMOTE_ENV, "local"))
    if kind not in REMOTE_KINDS:
        raise HubError(f"unknown remote backend {kind!r}; expected one of {REMOTE_KINDS}")
    return kind


def hf_repo_id(repo_id: str | None = None) -> str:
    """Remote repo id: argument, else ``$TMT_HF_REPO``, else :data:`DEFAULT_HF_REPO`."""
    return str(repo_id or os.environ.get(HF_REPO_ENV) or DEFAULT_HF_REPO)


def hf_token() -> str | None:
    """The HuggingFace token: ``$HF_TOKEN`` first, then the CLI cache file.

    ``~/.cache/huggingface/token`` is where ``hf auth login`` stores it.  The
    value is a credential: callers hand it to huggingface_hub and never record
    or print it.
    """
    token = os.environ.get(HF_TOKEN_ENV, "").strip()
    if token:
        return token
    try:
        token = (Path.home() / _TOKEN_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return token or None


def redact(text: Any, token: str | None = None) -> str:
    """``text`` with the token (when known) replaced by ``***``."""
    text = str(text)
    if token:
        text = text.replace(token, _REDACTED)
    return text


def _huggingface_hub():
    """Import the optional dependency lazily (tests monkeypatch this seam)."""
    import huggingface_hub

    return huggingface_hub


def _manifest_key(sha256: str) -> str:
    return f"{_MANIFEST_PREFIX}{_check_sha(sha256)}.json"


def _blob_key(sha256: str) -> str:
    return f"{_BLOB_PREFIX}{_check_sha(sha256)}"


def _manifest_payload(manifest: Manifest) -> bytes:
    return (json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n").encode()


def _checked_manifest_payload(
    manifest_json: str | Path | bytes, manifest: Manifest
) -> bytes:
    """Bytes of ``manifest_json`` after checking they describe ``manifest``."""
    try:
        payload = (
            bytes(manifest_json)
            if isinstance(manifest_json, (bytes, bytearray))
            else Path(manifest_json).read_bytes()
        )
    except OSError as exc:
        raise HubError(
            f"{manifest.tag}: cannot read the manifest record ({type(exc).__name__})"
        ) from None
    try:
        parsed = Manifest.from_dict(json.loads(payload))
    except (KeyError, TypeError, ValueError) as exc:
        raise HubError(f"{manifest.tag}: manifest record is invalid: {exc}") from None
    if parsed.sha256 != manifest.sha256:
        raise HubCorruptionError(
            f"{manifest.tag}: manifest record describes {parsed.sha256[:12]}, "
            f"not {manifest.sha256[:12]}"
        )
    return payload


@runtime_checkable
class RemoteBackend(Protocol):
    """What the sync queue needs from a remote mirror."""

    repo_id: str

    def upload(
        self,
        manifest: Manifest,
        blob: str | Path,
        manifest_json: str | Path | bytes | None = None,
    ) -> str: ...

    def verify(self, manifest: Manifest) -> bool: ...

    def download_blob(
        self, sha256: str, *, hub_dir: str | Path | None = None
    ) -> Path: ...

    def download_manifest(self, sha256: str) -> Manifest: ...

    def download_latest(self, dest: str | Path) -> Manifest | None: ...

    def latest(self) -> Manifest | None: ...

    def set_latest(self, manifest: Manifest) -> None: ...

    def remote_sha256(self, tag: str) -> str | None: ...

    def list_tags(self) -> list[str]: ...


class HfRemote:
    """Thin ``huggingface_hub`` adapter for the content-addressed mirror.

    Implements :class:`RemoteBackend` over the same sha256 manifest as the
    local hub: a blob is stored under the hash of its bytes, so an identical
    re-upload commits nothing and a partial upload is safely retried.
    ``upload_file`` (not ``upload_folder``) is deliberate: the store is
    content-addressed, so only the new blob, its manifest and the latest ref
    ever need to move - a folder upload would rescan and re-commit the whole
    mirror on every promotion.

    ``hf`` is a test seam: pass a stand-in module to avoid the network.  When
    it is omitted the real ``huggingface_hub`` is imported lazily.
    """

    def __init__(
        self,
        repo_id: str | None = None,
        *,
        token: str | None = None,
        revision: str | None = None,
        hf: Any = None,
    ) -> None:
        self.repo_id = hf_repo_id(repo_id)
        self.revision = revision
        self._token = hf_token() if token is None else token
        self._hf = hf
        self._api_obj: Any = None
        self._manifests_cache: list[Manifest] | None = None

    def __repr__(self) -> str:  # never the token
        return f"HfRemote(repo_id={self.repo_id!r})"

    # -- plumbing -----------------------------------------------------

    def _module(self):
        return self._hf if self._hf is not None else _huggingface_hub()

    def _api(self):
        if self._api_obj is None:
            self._api_obj = self._module().HfApi(token=self._token)
        return self._api_obj

    def _require_token(self) -> None:
        if not self._token:
            raise HfTokenMissingError(
                f"no HuggingFace token: set ${HF_TOKEN_ENV} or run `hf auth login` "
                "(writes ~/.cache/huggingface/token)"
            )

    def _call(self, what: str, fn, *args, **kwargs):
        """Call huggingface_hub, turning every failure into a redacted HubError."""
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            message = redact(f"{what} failed: {type(exc).__name__}: {exc}", self._token)
            raise HubError(message) from None

    def _download(self, path_in_repo: str, scratch: Path) -> Path:
        self._require_token()
        got = self._call(
            f"download {path_in_repo}",
            self._module().hf_hub_download,
            repo_id=self.repo_id,
            filename=path_in_repo,
            revision=self.revision,
            local_dir=str(scratch),
            token=self._token,
        )
        return Path(got)

    def _exists(self, path_in_repo: str) -> bool:
        self._require_token()
        return bool(
            self._call(
                f"check {path_in_repo}",
                self._module().file_exists,
                self.repo_id,
                path_in_repo,
                revision=self.revision,
                token=self._token,
            )
        )

    # -- RemoteBackend ------------------------------------------------

    def upload(
        self,
        manifest: Manifest,
        blob: str | Path,
        manifest_json: str | Path | bytes | None = None,
    ) -> str:
        """Upload one checkpoint (blob + manifest record); idempotent per bytes.

        ``manifest_json`` overrides the serialized manifest record (a path or
        the raw bytes); it must describe the same content as ``manifest``.
        Returns the revision/commit id reported by the manifest upload (``""``
        when the backend reports none) - the blob is addressed by its sha256,
        so the revision is informational, never the lookup key.
        """
        _validate_manifest(manifest)
        blob = Path(blob)
        if not blob.is_file():
            raise ManifestNotFoundError(f"{manifest.tag}: no checkpoint at {blob}")
        if sha256_file(blob) != manifest.sha256:
            raise HubCorruptionError(
                f"{manifest.tag}: {blob} does not match the manifest sha256"
            )
        payload = _manifest_payload(manifest)
        if manifest_json is not None:
            payload = _checked_manifest_payload(manifest_json, manifest)
        self._require_token()
        self._call(
            "upload blob",
            self._module().upload_file,
            path_or_fileobj=str(blob),
            path_in_repo=_blob_key(manifest.sha256),
            repo_id=self.repo_id,
            revision=self.revision,
            token=self._token,
        )
        info = self._call(
            "upload manifest",
            self._module().upload_file,
            path_or_fileobj=payload,
            path_in_repo=_manifest_key(manifest.sha256),
            repo_id=self.repo_id,
            revision=self.revision,
            token=self._token,
        )
        self._manifests_cache = None
        return str(getattr(info, "oid", "") or "")

    def set_latest(self, manifest: Manifest) -> None:
        """Point ``refs/latest.json`` at the newest promoted manifest."""
        _validate_manifest(manifest)
        self._require_token()
        self._call(
            "upload latest ref",
            self._module().upload_file,
            path_or_fileobj=_manifest_payload(manifest),
            path_in_repo=_LATEST_REF,
            repo_id=self.repo_id,
            revision=self.revision,
            token=self._token,
        )

    def latest(self) -> Manifest | None:
        """The manifest behind ``refs/latest.json``, or None when no ref exists.

        Only a pointer: callers must still pull, re-hash and cross-check the
        pinned store fields before resuming (see ``sync.resume_manifest``).
        """
        if not self._exists(_LATEST_REF):
            return None
        with tempfile.TemporaryDirectory(prefix="tmt3-hf-") as scratch:
            path = self._download(_LATEST_REF, Path(scratch))
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise HubError(
                    f"remote {_LATEST_REF} is unreadable: {type(exc).__name__}"
                ) from None
        try:
            return Manifest.from_dict(raw)
        except (KeyError, TypeError, ValueError) as exc:
            raise HubError(f"remote {_LATEST_REF} is not a manifest: {exc}") from None

    def remote_sha256(self, tag: str) -> str | None:
        """Content sha256 the remote stores for ``tag``, or None if absent.

        ``tag`` is a manifest tag (``Manifest.tag``) and resolves by scanning
        the mirrored manifest records; a remote path (``blobs/...``,
        ``manifests/...``, ``refs/...``) keeps the low-level meaning: the
        server-side sha256 of that stored file when the hub reports one (LFS).
        """
        tag = str(tag)
        if tag.startswith((_MANIFEST_PREFIX, _BLOB_PREFIX, "refs/")):
            return self._path_sha256(tag)
        for manifest in self._remote_manifests():
            if manifest.tag == tag:
                return manifest.sha256
        return None

    def _path_sha256(self, path_in_repo: str) -> str | None:
        self._require_token()
        infos = self._call(
            f"inspect {path_in_repo}",
            self._api().get_paths_info,
            repo_id=self.repo_id,
            paths=[path_in_repo],
            revision=self.revision,
        )
        for info in infos or []:
            lfs = getattr(info, "lfs", None)
            digest = getattr(lfs, "sha256", None) if lfs is not None else None
            if digest:
                return str(digest)
        return None

    def _remote_manifests(self) -> list[Manifest]:
        """Every readable manifest record on the remote (cached per instance)."""
        if self._manifests_cache is None:
            manifests = []
            for digest in self.list_manifests():
                try:
                    manifests.append(self.download_manifest(digest))
                except HubError:
                    continue  # unreadable record: not a tag we can trust
            self._manifests_cache = manifests
        return self._manifests_cache

    def list_tags(self) -> list[str]:
        """Manifest tags present on the remote, sorted (one per checkpoint)."""
        return sorted({manifest.tag for manifest in self._remote_manifests()})

    def download_latest(self, dest: str | Path) -> Manifest | None:
        """Pull the checkpoint behind ``refs/latest.json`` into ``dest``.

        The ref is only a pointer: the blob is downloaded, re-hashed against
        the manifest's sha256 and cross-checked (size + pinned store fields)
        before ``dest`` is handed back.  Returns None when the remote has no
        latest ref.  Raises :class:`HubCorruptionError` on a hash mismatch -
        never a silent resume from unverified bytes.
        """
        manifest = self.latest()
        if manifest is None:
            return None
        verified = self.download_blob(manifest.sha256)
        dest = Path(dest)
        _atomic_copy(verified, dest)
        if not verify(dest, manifest):
            raise HubCorruptionError(
                f"{manifest.tag}: downloaded checkpoint at {dest} does not match "
                "its manifest"
            )
        return manifest

    def verify(self, manifest: Manifest) -> bool:
        """True iff the remote bytes hash to ``manifest.sha256``.

        Prefers the server-reported LFS sha256; when the hub reports none the
        blob is downloaded and hashed locally, so missing metadata can only
        make the check stricter, never weaker.
        """
        _validate_manifest(manifest)
        try:
            remote = self.remote_sha256(_blob_key(manifest.sha256))
        except HubError:
            remote = None
        if remote is not None:
            return remote == manifest.sha256
        with tempfile.TemporaryDirectory(prefix="tmt3-hf-") as scratch:
            path = self._download(_blob_key(manifest.sha256), Path(scratch))
            return (
                path.stat().st_size == manifest.size_bytes
                and sha256_file(path) == manifest.sha256
            )

    def download_blob(
        self, sha256: str, *, hub_dir: str | Path | None = None
    ) -> Path:
        """Fetch one blob and place it, hash-verified, in the local hub."""
        _check_sha(sha256)
        with tempfile.TemporaryDirectory(prefix="tmt3-hf-") as scratch:
            got = self._download(_blob_key(sha256), Path(scratch))
            digest = sha256_file(got)
            if digest != sha256:
                raise HubCorruptionError(
                    f"remote blob {sha256[:12]} hashes to {digest[:12]}"
                )
            dest = blob_path(sha256, hub_dir)
            _atomic_copy(got, dest)
            return dest

    def download_manifest(self, sha256: str) -> Manifest:
        """Fetch one manifest record by content digest and check it is self-consistent."""
        _check_sha(sha256)
        with tempfile.TemporaryDirectory(prefix="tmt3-hf-") as scratch:
            path = self._download(_manifest_key(sha256), Path(scratch))
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise HubError(
                    f"remote manifest {sha256[:12]} is unreadable: {type(exc).__name__}"
                ) from None
        manifest = Manifest.from_dict(raw)
        if manifest.sha256 != sha256:
            raise HubCorruptionError(
                f"remote manifest {sha256[:12]} describes {manifest.sha256[:12]}"
            )
        return manifest

    def list_manifests(self) -> list[str]:
        """Every manifest digest stored on the remote."""
        self._require_token()
        files = self._call(
            "list repo files",
            self._module().list_repo_files,
            self.repo_id,
            revision=self.revision,
            token=self._token,
        )
        return sorted(
            name[len(_MANIFEST_PREFIX):-len(".json")]
            for name in files
            if name.startswith(_MANIFEST_PREFIX) and name.endswith(".json")
        )


def open_remote(
    remote: str | None = None,
    *,
    repo_id: str | None = None,
    token: str | None = None,
    revision: str | None = None,
    hf: Any = None,
) -> HfRemote | None:
    """The configured remote backend: None for ``local``, an HfRemote for ``hf``."""
    if remote_kind(remote) == "local":
        return None
    return HfRemote(repo_id, token=token, revision=revision, hf=hf)
