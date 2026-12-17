"""Deterministic, contamination-guarded corpus sample + manifest (frozen interface).

Reference: unified plan §8 Phase 2/3 - the full corpus pin happens before Phase 3;
Phase 2 uses a deterministic sample with a manifest, checked by the Phase 0
contamination guard against every probe/test domain.
Filled in Phase 2 Wave 1 (W-C6).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SampleManifest:
    name: str
    files: dict[str, str] = field(default_factory=dict)  # path -> sha256
    total_bytes: int = 0
    decontaminated_against: list[str] = field(default_factory=list)
    seed: int = 0


def build_sample(out_dir, max_bytes: int = 50_000_000, seed: int = 0,
                 probe_paths: tuple = ()) -> SampleManifest:
    """Write a deterministic sample under ``out_dir`` and return its manifest."""
    raise NotImplementedError
