"""Deterministic, contamination-guarded corpus sample + manifest.

Reference: unified plan §8 Phase 2/3 - the full corpus pin happens before Phase 3;
Phase 2 uses a deterministic sample with a manifest, checked by the Phase 0
contamination guard against every probe/test domain.

Source text is whatever the local pipeline already exposes: this module never
fetches.  ``DEFAULT_SOURCE_DIRS`` (or ``$TMT_CORPUS_SOURCES``, ``os.pathsep``-
separated) names the local text roots; the sample is written under ``out_dir``
only, which must be a gitignored location (``data/``) inside this repo.

Phase 2 scope: this sample feeds the substrate bake-off.  The *full* gestation
corpus pin (FineWeb-Edu subset + TinyStories slice, hash-pinned and
decontaminated against every Phase-4/6 probe) happens before Phase 3 starts -
see ADR-0016/0021 and ``tools/make_corpus_sample.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from tmt3.data.contamination import check_overlap

#: Name of the manifest file written next to the sample.
MANIFEST_NAME = "manifest.json"
#: Environment variable holding ``os.pathsep``-separated local source text roots.
SOURCE_ENV = "TMT_CORPUS_SOURCES"

_REPO_ROOT = Path(__file__).resolve().parents[3]

#: Local text roots sampled by default.  ``$TMT_CORPUS_SOURCES`` wins; then the
#: repo's gitignored ``data/`` and the sibling ``test-model-thing/data``
#: checkout.  Missing roots are skipped - nothing is ever downloaded.
DEFAULT_SOURCE_DIRS: tuple[str, ...] = tuple(
    p for p in os.environ.get(SOURCE_ENV, "").split(os.pathsep) if p
) or (
    str(_REPO_ROOT / "data"),
    str(_REPO_ROOT.parent / "test-model-thing" / "data"),
)


class CorpusError(RuntimeError):
    """Base class for corpus sampling failures."""


class CorpusSourceError(CorpusError):
    """No source text was found under the configured source roots."""


class CorpusContaminationError(CorpusError):
    """A probe domain overlaps the drawn sample; nothing was written."""


@dataclass
class SampleManifest:
    name: str
    files: dict[str, str] = field(default_factory=dict)  # path -> sha256
    total_bytes: int = 0
    decontaminated_against: list[str] = field(default_factory=list)
    seed: int = 0


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _guard_out_dir(out: Path) -> None:
    """Samples are data, never code: inside this repo only ``data/`` is allowed."""
    if out.exists() and not out.is_dir():
        raise ValueError(f"out_dir is not a directory: {out}")
    if not _is_under(out, _REPO_ROOT):
        return
    rel = out.resolve().relative_to(_REPO_ROOT.resolve())
    if not rel.parts or rel.parts[0] != "data":
        raise ValueError(
            f"corpus samples may only be written under data/ (gitignored); got {out}"
        )


def _collect_sources(roots: tuple[str, ...] | None = None) -> dict[str, Path]:
    """Map output-relative name -> source file for every local text file."""
    roots = DEFAULT_SOURCE_DIRS if roots is None else roots
    files: dict[str, Path] = {}
    for root in roots:
        root_path = Path(root)
        if root_path.is_dir():
            candidates = [
                (p.relative_to(root_path).as_posix(), p)
                for p in sorted(root_path.rglob("*"))
                if p.is_file() and p.name != MANIFEST_NAME
            ]
            label = root_path.name
        elif root_path.is_file():
            candidates = [(root_path.name, root_path)]
            label = root_path.name
        else:
            continue
        for rel, path in candidates:
            key = rel
            n = 1
            while key in files:  # two roots exposing the same relative path
                key = f"{label}-{n}/{rel}"
                n += 1
            files[key] = path
    return files


def _draw(files: dict[str, Path], max_bytes: int, seed: int) -> dict[str, bytes]:
    """Seeded byte slices, independent of source enumeration order.

    Files are sorted by name first, then allocated in ``sha256(seed:name)``
    order so the budget split does not depend on filesystem order.  Each file
    takes a contiguous slice at a seeded offset; a different seed rotates both
    the allocation order and the offsets.
    """
    names = sorted(files)
    order = sorted(
        names, key=lambda name: hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()
    )
    remaining = max_bytes
    sample: dict[str, bytes] = {}
    for i, name in enumerate(order):
        data = files[name].read_bytes()
        if not data:
            continue
        share = remaining // (len(order) - i)
        take = min(len(data), share)
        if take <= 0:
            continue
        if take == len(data):
            offset = 0
        else:
            digest = hashlib.sha256(f"{seed}:{name}:offset".encode()).digest()
            offset = int.from_bytes(digest[:8], "big") % (len(data) - take + 1)
        sample[name] = data[offset : offset + take]
        remaining -= take
    return sample


def _check_contamination(
    out: Path, sample: dict[str, bytes], probes: list[Path]
) -> list[str]:
    """Run the overlap guard on the drawn bytes before any sample file is written."""
    if not probes:
        return []
    out.mkdir(parents=True, exist_ok=True)
    staging = out / ".contamination-check"
    staging.write_bytes(b"".join(sample[name] for name in sorted(sample)))
    try:
        report = check_overlap(staging, probes)
    finally:
        staging.unlink(missing_ok=True)
    if report.flagged:
        flagged = sorted(
            name for name, stats in report.per_probe.items() if stats["flagged"]
        )
        raise CorpusContaminationError(
            "refusing contaminated sample: probe domain(s) overlap the sample: "
            + ", ".join(flagged)
        )
    return [str(p) for p in probes]


def _resolve_contained_path(root: Path, rel: str) -> Path:
    """Resolve ``rel`` under ``root``; reject absolute paths, ``..``, and symlink escapes."""
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise ValueError(f"manifest path escapes out_dir: {rel!r}")
    root_resolved = root.resolve()
    candidate = root / rel_path
    if candidate.is_symlink():
        raise ValueError(f"manifest path must not be a symlink: {rel!r}")
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"manifest path escapes out_dir: {rel!r}") from exc
    return candidate


def _write_sample(out: Path, sample: dict[str, bytes], manifest: SampleManifest) -> None:
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / MANIFEST_NAME
    if any(out.iterdir()) and not manifest_path.exists():
        raise ValueError(f"out_dir is not empty and has no {MANIFEST_NAME}: {out}")
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        targets = [
            _resolve_contained_path(out, str(rel))
            for rel in previous.get("files", {})
        ]
        for target in targets:
            target.unlink(missing_ok=True)
        manifest_path.unlink()
    for rel, data in sorted(sample.items()):
        target = _resolve_contained_path(out, str(rel))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    payload = asdict(manifest)
    payload["files"] = dict(sorted(payload["files"].items()))
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def build_sample(
    out_dir,
    max_bytes: int = 50_000_000,
    seed: int = 0,
    probe_paths: tuple = (),
) -> SampleManifest:
    """Write a deterministic sample under ``out_dir`` and return its manifest.

    * **Sources** - every file under ``DEFAULT_SOURCE_DIRS`` (a root may be a
      file or a directory; missing roots are skipped).  Local text only: this
      function never fetches.  Files already inside ``out_dir`` are excluded so
      a rebuild never samples its own output.
    * **Determinism** - the sample depends on the seed, the source contents and
      their relative names, never on filesystem enumeration order.  Same seed +
      same sources -> byte-identical sample; a different seed rotates the
      allocation order and slice offsets.
    * **Budget** - ``total_bytes <= max_bytes``; the budget is distributed over
      the sources and each file contributes a contiguous byte slice.
    * **Contamination** - every probe path (file or directory) is checked with
      :func:`tmt3.data.contamination.check_overlap` against the drawn bytes
      *before* anything is written.  A flagged probe raises
      :class:`CorpusContaminationError` and leaves no sample files behind.
      ``decontaminated_against`` records the probe paths that were checked
      (empty means the guard did not run).
    * **Location** - everything is written under ``out_dir``; inside this repo
      that must be a ``data/`` path (gitignored, zero committed corpus lines).
      ``manifest.json`` is written last so a partial build is detectable.
    """
    max_bytes = int(max_bytes)
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    out = Path(out_dir)
    _guard_out_dir(out)
    files = {
        name: path for name, path in _collect_sources().items() if not _is_under(path, out)
    }
    if not files:
        raise CorpusSourceError(
            "no source text found: point DEFAULT_SOURCE_DIRS (or "
            f"${SOURCE_ENV}) at local text roots - this module never downloads"
        )
    probes = [Path(p) for p in probe_paths]
    for probe in probes:
        if not probe.exists():
            raise FileNotFoundError(f"probe path does not exist: {probe}")
    sample = _draw(files, max_bytes=max_bytes, seed=seed)
    decontaminated_against = _check_contamination(out, sample, probes)
    manifest = SampleManifest(
        name="corpus-sample",
        files={name: _sha256_bytes(data) for name, data in sorted(sample.items())},
        total_bytes=sum(len(data) for data in sample.values()),
        decontaminated_against=decontaminated_against,
        seed=seed,
    )
    _write_sample(out, sample, manifest)
    return manifest
