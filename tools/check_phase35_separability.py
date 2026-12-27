#!/usr/bin/env python
"""Step 3.1: Frozen-base nearest-centroid separability check at L6 vs L8.

Measures leave-one-out / split-half nearest-centroid classification accuracy
over pooled hidden states extracted at layer 6 vs layer 8 (input to norms[L])
from an immutable Phase 3 checkpoint (`phase3-window-final-step061035`).

Decision rule (locked Phase 3.5 spec):
  - If L6 separability >= 90.0%: select split_layer = 6 (L0..L5 shared trunk,
    L6 cosine-linear router, experts on L6..L11).
  - Otherwise: fall back to split_layer = 8 (L0..L7 shared trunk, L8 router,
    experts on L8..L11).

Usage:
  TMT_TORCH_SITE=... PYTHONPATH=src python tools/check_phase35_separability.py \
      --base-checkpoint runs/phase35/base/phase3-window-final-step061035.npz \
      --data-dir /path/to/topics \
      --device cuda \
      --out runs/phase35/separability_l6_vs_l8.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.train import pretrain  # noqa: E402


def _extract_pooled_layer(model, ids, layer: int):
    """Exact pooled hidden state entering ``model.norms[layer]`` (no adapters)."""
    torch = pretrain.torch
    n_blocks = min(int(layer), len(model.blocks))
    with torch.no_grad():
        x = model.frontend.embed(ids)
        for index in range(n_blocks):
            x = x + model.blocks[index](model.norms[index](x))
            x = x + model.mlps[index](model.mlp_norms[index](x))
        return x.mean(dim=1).float().detach()


def _sample_windows(data: bytes, n_windows: int, seq_len: int, seed: int) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    n_windows = int(n_windows)
    seq_len = int(seq_len)
    if n_windows < 1:
        raise ValueError(f"n_windows must be >= 1, got {n_windows}")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if arr.size < seq_len:
        raise ValueError(f"topic file too small ({arr.size} B < seq_len={seq_len})")
    n_possible = arr.size // seq_len
    if n_possible < n_windows:
        raise ValueError(
            f"topic file too small for {n_windows} non-overlapping windows of "
            f"seq_len={seq_len} (need >= {n_windows * seq_len} B, got {arr.size} B)"
        )
    rng = np.random.default_rng(seed)
    # Sample disjoint block indices without replacement and keep them sorted
    # so split-half evaluation partitions strictly separated byte spans.
    block_indices = np.sort(rng.choice(n_possible, size=n_windows, replace=False))
    starts = block_indices * seq_len
    return np.stack([arr[s : s + seq_len] for s in starts], axis=0)


def evaluate_layer_separability(
    model,
    topic_windows: dict[str, np.ndarray],
    *,
    layer: int,
    device,
    batch_size: int = 8,
    train_frac: float = 0.5,
) -> dict[str, Any]:
    torch = pretrain.torch
    topics = sorted(topic_windows.keys())
    feats_by_topic: dict[str, np.ndarray] = {}
    for topic in topics:
        arr = topic_windows[topic]
        chunks = []
        for lo in range(0, len(arr), batch_size):
            ids = torch.from_numpy(arr[lo : lo + batch_size].astype(np.int64)).to(device)
            h = _extract_pooled_layer(model, ids, layer)
            h = torch.nn.functional.normalize(h, dim=-1)
            chunks.append(h.cpu().numpy())
        feats_by_topic[topic] = np.concatenate(chunks, axis=0)

    # Split-half nearest-centroid accuracy + LOO accuracy
    centroids = {}
    train_feats = {}
    test_feats = {}
    for topic in topics:
        f = feats_by_topic[topic]
        split = max(1, int(len(f) * train_frac))
        train_feats[topic] = f[:split]
        test_feats[topic] = f[split:]
        c = f[:split].mean(axis=0)
        centroids[topic] = c / max(np.linalg.norm(c), 1e-12)

    c_mat = np.stack([centroids[t] for t in topics], axis=0)  # (K, D)
    correct = 0
    total = 0
    confusion: dict[str, dict[str, int]] = {t: {u: 0 for u in topics} for t in topics}
    for ti, topic in enumerate(topics):
        sims = test_feats[topic] @ c_mat.T
        preds = np.argmax(sims, axis=1)
        for p in preds:
            confusion[topic][topics[int(p)]] += 1
            if int(p) == ti:
                correct += 1
            total += 1
    split_half_acc = float(correct) / max(1, total)

    # Leave-one-out nearest-centroid accuracy over all windows
    all_c = {}
    all_sums = {}
    all_counts = {}
    for topic in topics:
        f = feats_by_topic[topic]
        all_sums[topic] = f.sum(axis=0)
        all_counts[topic] = len(f)
        c = all_sums[topic] / max(len(f), 1)
        all_c[topic] = c / max(np.linalg.norm(c), 1e-12)
    loo_correct = 0
    loo_total = 0
    for ti, topic in enumerate(topics):
        f = feats_by_topic[topic]
        for i in range(len(f)):
            x = f[i]
            best_t = -1
            best_s = -2.0
            for ui, u in enumerate(topics):
                if ui == ti and all_counts[u] > 1:
                    c = (all_sums[u] - x) / float(all_counts[u] - 1)
                    c = c / max(np.linalg.norm(c), 1e-12)
                else:
                    c = all_c[u]
                s = float(np.dot(x, c))
                if s > best_s:
                    best_s = s
                    best_t = ui
            if best_t == ti:
                loo_correct += 1
            loo_total += 1
    loo_acc = float(loo_correct) / max(1, loo_total)

    # Cosine similarity matrix between full topic centroids
    full_c_mat = np.stack([all_c[t] for t in topics], axis=0)
    cos_matrix = (full_c_mat @ full_c_mat.T).tolist()
    off_diag = [
        cos_matrix[i][j]
        for i in range(len(topics))
        for j in range(len(topics))
        if i != j
    ]
    # Within-topic mean cosine to centroid
    within_sim = {}
    for topic in topics:
        within_sim[topic] = float((feats_by_topic[topic] @ all_c[topic]).mean())

    return {
        "layer": int(layer),
        "topics": topics,
        "split_half_accuracy": split_half_acc,
        "split_half_correct": int(correct),
        "split_half_total": int(total),
        "loo_accuracy": loo_acc,
        "loo_correct": int(loo_correct),
        "loo_total": int(loo_total),
        "centroid_cosine_matrix": cos_matrix,
        "max_offdiag_centroid_cosine": float(max(off_diag)) if off_diag else 0.0,
        "mean_offdiag_centroid_cosine": float(np.mean(off_diag)) if off_diag else 0.0,
        "within_topic_mean_cosine": within_sim,
        "confusion": confusion,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-checkpoint", required=True)
    p.add_argument("--data-dir", required=True, help="dir with *.txt topic files")
    p.add_argument("--files", nargs="*", default=None, help="explicit filenames inside --data-dir")
    p.add_argument("--layers", nargs="+", type=int, default=[6, 8])
    p.add_argument("--windows-per-topic", type=int, default=48)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.90)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda", "auto"))
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("torch required; set TMT_TORCH_SITE")
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu"
    )

    data_dir = Path(args.data_dir)
    if args.files:
        paths = [data_dir / f for f in args.files]
    else:
        paths = sorted(p for p in data_dir.glob("*.txt") if p.is_file())
    if len(paths) < 2:
        raise ValueError(f"need at least 2 topic .txt files in {data_dir}, found {len(paths)}")

    topic_windows: dict[str, np.ndarray] = {}
    for idx, path in enumerate(paths):
        topic_windows[path.stem] = _sample_windows(
            path.read_bytes(), args.windows_per_topic, args.seq_len, args.seed + 17 * idx
        )

    t0 = time.perf_counter()
    cfg = cl_train.build_pretrain_config(
        substrate=cl_train.BASE_SUBSTRATE,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        precision="fp32",
        seed=args.seed,
    )
    model = cl_train.build_model(cfg, device=device)
    base_info = cl_train.load_base_weights(model, args.base_checkpoint, verify_sha=True)
    model.eval()

    results = {}
    for layer in args.layers:
        results[f"L{layer}"] = evaluate_layer_separability(
            model,
            topic_windows,
            layer=int(layer),
            device=device,
            batch_size=args.batch_size,
        )

    l6_acc = results.get("L6", {}).get("split_half_accuracy")
    l6_loo = results.get("L6", {}).get("loo_accuracy")
    if l6_acc is not None and l6_acc >= args.threshold:
        selected_layer = 6
        reason = f"L6 split-half accuracy {l6_acc:.4f} >= threshold {args.threshold:.4f}"
    elif l6_loo is not None and l6_acc is not None and l6_acc < args.threshold:
        selected_layer = 8
        reason = f"L6 split-half accuracy {l6_acc:.4f} < threshold {args.threshold:.4f}; fallback to L8"
    else:
        selected_layer = int(args.layers[0])
        reason = f"selected first requested layer L{selected_layer}"

    report = {
        "schema": "tmt3.phase35.separability.v1",
        "base_checkpoint": base_info,
        "data_dir": str(data_dir),
        "topics": sorted(topic_windows.keys()),
        "windows_per_topic": int(args.windows_per_topic),
        "seq_len": int(args.seq_len),
        "seed": int(args.seed),
        "threshold": float(args.threshold),
        "selected_split_layer": int(selected_layer),
        "selection_reason": reason,
        "layers": results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
