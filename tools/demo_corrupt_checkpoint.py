#!/usr/bin/env python
"""End-to-end demo: a valid checkpoint loads, one flipped byte is rejected by name.

Phase 0 exit gate: "rulers reject a deliberately corrupted checkpoint"
(TMT-UNIFIED-PLAN.md §8; swarm plan §7). This script is the reproducible
transcript - it is a demo, not a gate (the gates live in tests/):

  1. CE ruler checkpoint format (``tmt3.eval.ce_ruler``)
       write a valid table checkpoint -> load it -> score it with the ruler
       -> flip ONE byte inside the serialized logprob table -> the load and
       the ruler both raise the named CheckpointError (sha256 mismatch)
       -> flip the byte back -> it loads again.
  2. Checkpoint hub (``tmt3.checkpoint_hub``)
       save a resumable checkpoint -> push it -> verify it -> pull it
       -> a manifest pinning the wrong store_hwm is rejected by name
       -> flip ONE byte in the hub blob -> pull is rejected by name and
       verify() returns False.

Nothing is written outside a temporary directory; the fixed RNG seed makes
the transcript reproducible.

Usage: python tools/demo_corrupt_checkpoint.py
"""

from __future__ import annotations

import dataclasses
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tmt3 import checkpoint_hub  # noqa: E402
from tmt3.eval import ce_ruler  # noqa: E402


def _rule(title):
    print(f"\n=== {title} ===")


def _flip_one_byte(path, needle):
    """Flip one byte of ``path`` inside the first occurrence of ``needle``.

    Returns the offset, so the caller can flip it back. Fails loudly if the
    needle is absent or ambiguous - the demo must corrupt a known place.
    """
    data = bytearray(path.read_bytes())
    hits = [i for i in range(len(data)) if data.startswith(needle, i)]
    if len(hits) != 1:
        raise RuntimeError(f"expected exactly one occurrence of {needle!r}; found {len(hits)}")
    offset = hits[0] + len(needle) // 2
    data[offset] ^= 0xFF
    path.write_bytes(bytes(data))
    return offset


def demo_ce_ruler(tmp):
    _rule("1. CE ruler checkpoint validation (eval.ce_ruler)")
    rng = np.random.default_rng(0)
    contexts = np.array(
        [0,
         int.from_bytes(b"a".ljust(8, b"\0"), "big"),
         int.from_bytes(b"ab".ljust(8, b"\0"), "big")],
        dtype=np.uint64)
    logits = rng.normal(size=(3, ce_ruler.VOCAB))
    logprobs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    path = tmp / "ce_ckpt.npz"
    digest = ce_ruler.write_checkpoint(path, contexts, logprobs)
    print(f"wrote valid checkpoint {path.name}: sha256={digest[:16]}...")

    model = ce_ruler.load_checkpoint(path)
    print(f"load_checkpoint(valid): OK ({len(model.contexts)} context rows)")

    data = rng.integers(0, 256, size=ce_ruler.min_disjoint_bytes(ce_ruler.DEFAULT_SLICES, ce_ruler.DEFAULT_SLICE_BYTES), dtype=np.uint8).tobytes()
    result = ce_ruler.evaluate_ce(path, {"demo": data})
    print(f"evaluate_ce(valid): {result.nats_per_byte:.4f} +/- {result.se:.4f} nats/byte "
          f"({result.n_slices} slices, {result.n_bytes} bytes)")

    # One byte inside the serialized float64 logprob table.
    offset = _flip_one_byte(path, np.float64(logprobs[1, 65]).tobytes())
    print(f"flipped ONE byte at offset {offset} (inside the logprob table)")

    for label, fn in (
        ("load_checkpoint(corrupt)", lambda: ce_ruler.load_checkpoint(path)),
        ("evaluate_ce(corrupt)", lambda: ce_ruler.evaluate_ce(path, {"demo": data})),
    ):
        try:
            fn()
        except ce_ruler.CheckpointError as exc:
            print(f"{label}: REJECTED by name -> CheckpointError: {exc}")
        else:
            raise SystemExit(f"{label}: corrupted checkpoint was NOT rejected")

    with open(path, "r+b") as f:  # flip the byte back
        f.seek(offset)
        byte = f.read(1)
        f.seek(offset)
        f.write(bytes([byte[0] ^ 0xFF]))
    ce_ruler.load_checkpoint(path)
    print("flipped the byte back: load_checkpoint: OK again")

    # A raw byte flip is caught by the npz CRC first; a tampered table
    # re-serialized with a valid zip reaches the ruler's own content hash.
    tampered = tmp / "ce_ckpt_resaved.npz"
    bad = logprobs.copy()
    bad[0, 0] = np.nextafter(bad[0, 0], np.inf)
    np.savez(tampered, format=np.array(ce_ruler.CHECKPOINT_FORMAT),
             contexts=contexts, logprobs=bad, sha256=np.array(digest))
    try:
        ce_ruler.load_checkpoint(tampered)
    except ce_ruler.CheckpointError as exc:
        print(f"load_checkpoint(tampered table, stale hash): REJECTED by name -> "
              f"CheckpointError: {exc}")
    else:
        raise SystemExit("tampered table was NOT rejected")


def demo_checkpoint_hub(tmp):
    _rule("2. Checkpoint hub (checkpoint_hub.push/verify/pull)")
    rng = np.random.default_rng(7)
    ckpt = tmp / "step3.npz"
    checkpoint_hub.save_checkpoint(
        ckpt,
        params={"w": rng.standard_normal((4, 3)), "b": np.zeros(3)},
        optimizer={"w.m": np.zeros((4, 3)), "b.m": np.zeros(3)},
        rng=np.random.default_rng(11),
        stream_pos=128,
        step=3,
        store_hwm=41,
        tombstone_log_hash="0" * 64,
        archive_manifest_hash="1" * 64,
    )
    hub = tmp / "hub"
    manifest = checkpoint_hub.push(ckpt, hub_dir=hub, tag="step3")
    print(f"push: tag={manifest.tag} sha256={manifest.sha256[:16]}... "
          f"size={manifest.size_bytes}B store_hwm={manifest.store_hwm}")
    print(f"verify(valid): {checkpoint_hub.verify(ckpt, manifest)}")
    checkout = checkpoint_hub.pull(manifest, hub_dir=hub)
    print(f"pull(valid): OK -> {checkout.relative_to(tmp)}")

    wrong_hwm = dataclasses.replace(manifest, store_hwm=42)
    try:
        checkpoint_hub.pull(wrong_hwm, hub_dir=hub)
    except checkpoint_hub.HubStateMismatchError as exc:
        print(f"pull(manifest pinning store_hwm=42): REJECTED by name -> "
              f"HubStateMismatchError: {exc}")
    else:
        raise SystemExit("mismatched store_hwm was NOT rejected")

    blob = checkpoint_hub.blob_path(manifest.sha256, hub)
    offset = _flip_one_byte(blob, ckpt.read_bytes()[:32])
    print(f"flipped ONE byte at offset {offset} in the hub blob {blob.name[:12]}...")
    print(f"verify(corrupt blob): {checkpoint_hub.verify(blob, manifest)}")
    try:
        checkpoint_hub.pull(manifest, hub_dir=hub)
    except checkpoint_hub.HubCorruptionError as exc:
        print(f"pull(corrupt blob): REJECTED by name -> HubCorruptionError: {exc}")
    else:
        raise SystemExit("corrupted hub blob was NOT rejected")


def main():
    base = Path("/tmp/opencode") if Path("/tmp/opencode").is_dir() else None
    with tempfile.TemporaryDirectory(prefix="tmt3-demo-", dir=base) as name:
        tmp = Path(name)
        print(f"scratch dir: {tmp} (removed on exit)")
        demo_ce_ruler(tmp)
        demo_checkpoint_hub(tmp)
    print("\nALL CORRUPTED-CHECKPOINT REJECTIONS NAMED AND DEMONSTRATED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
