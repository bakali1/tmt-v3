#!/usr/bin/env python3
"""Read-only ADR-0006 diagnostics (0.00 CU): E49 isotropy + leakage-free causal router anatomy.

Strictly read-only with respect to HF repos and model weights.
NEVER fits thresholds, centroids, or rules on probes_eval / probes_eval_shift.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

import torch  # noqa: E402

from tmt3.cl import data as cl_data  # noqa: E402
from tmt3.cl import eval as cl_eval  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.eval import ce_ruler  # noqa: E402
from tmt3.moe import experts as moe_experts  # noqa: E402
from tmt3.moe import router as moe_router  # noqa: E402
from tmt3.train import pretrain  # noqa: E402
import run_phase35_upcycle as p35  # noqa: E402


def _bpb(nats: float) -> float:
    return float(nats / math.log(2.0))


def _load_base_model(ckpt_path: Path, device: torch.device):
    substrate = dict(cl_train.BASE_SUBSTRATE)
    cfg = cl_train.build_pretrain_config(
        substrate=substrate,
        seq_len=int(substrate["seq_len"]),
        batch_size=1,
        precision="fp32",
        seed=0,
        out_dir="/tmp/adr0006_diag_unused",
    )
    model = cl_train.build_model(cfg, device=device)
    base_info = cl_train.load_base_weights(
        model,
        str(ckpt_path),
        expected_sha256="3003b015c73cc62e341d6933c1570c504f31b6ffa05cf34b19a9f2675e09dd7f",
        verify_sha=True,
    )
    model.to(device)
    model.eval()
    ckpt = np.load(ckpt_path, allow_pickle=False)
    return model, ckpt, base_info, substrate


def _e49_isotropy(ckpt, out_path: Path) -> dict[str, Any]:
    # Locate byte embedding matrix
    emb_key = None
    for k in ckpt.files:
        if "embed" in k.lower() or "tok_emb" in k.lower() or "wte" in k.lower():
            arr = ckpt[k]
            if arr.ndim == 2 and arr.shape[0] in (256, 257, 265, 512):
                emb_key = k
                break
    if emb_key is None:
        raise KeyError(f"Could not find embedding key in checkpoint; sample keys: {ckpt.files[:20]}")

    E = ckpt[emb_key].astype(np.float64)
    n, d = E.shape

    def stats(M: np.ndarray) -> dict[str, Any]:
        norms = np.linalg.norm(M, axis=1)
        Mn = M / np.maximum(norms[:, None], 1e-12)
        C = Mn @ Mn.T
        iu = np.triu_indices(n, k=1)
        off = C[iu]
        _, s, _ = np.linalg.svd(M, full_matrices=False)
        p1 = s / np.maximum(s.sum(), 1e-12)
        p2 = (s ** 2) / np.maximum((s ** 2).sum(), 1e-12)
        eff_rank_s = float(np.exp(-np.sum(p1 * np.log(np.maximum(p1, 1e-30)))))
        eff_rank_s2 = float(np.exp(-np.sum(p2 * np.log(np.maximum(p2, 1e-30)))))
        return {
            "n_tokens": int(n),
            "d_model": int(d),
            "norm_mean": float(norms.mean()),
            "norm_std": float(norms.std()),
            "norm_min": float(norms.min()),
            "norm_max": float(norms.max()),
            "cos_mean": float(off.mean()),
            "cos_median": float(np.median(off)),
            "cos_std": float(off.std()),
            "cos_min": float(off.min()),
            "cos_p95": float(np.percentile(off, 95)),
            "cos_p99": float(np.percentile(off, 99)),
            "cos_max": float(off.max()),
            "n_pairs_total": int(off.size),
            "pairs_gt_0.5": int((off > 0.5).sum()),
            "pairs_gt_0.8": int((off > 0.8).sum()),
            "pairs_gt_0.9": int((off > 0.9).sum()),
            "pairs_gt_0.95": int((off > 0.95).sum()),
            "effective_rank_singular": eff_rank_s,
            "effective_rank_energy": eff_rank_s2,
            "sv_top1_energy_frac": float(p2[0]),
            "sv_top5_energy_frac": float(p2[:5].sum()),
            "sv_top10_energy_frac": float(p2[:10].sum()),
            "sv_top32_energy_frac": float(p2[:32].sum()),
            "sv_condition_number": float(s[0] / np.maximum(s[-1], 1e-12)),
        }

    result = {
        "embedding_key": emb_key,
        "raw": stats(E),
        "mean_centered": stats(E - E.mean(axis=0, keepdims=True)),
        "first_256_raw": stats(E[:256]) if n >= 256 else None,
        "first_256_centered": stats(E[:256] - E[:256].mean(axis=0, keepdims=True)) if n >= 256 else None,
    }
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def _sample_windows(blob: bytes, length: int, n_windows: int, seed: int) -> list[bytes]:
    if len(blob) <= length:
        return [blob] if blob else []
    rng = np.random.default_rng(seed)
    max_start = len(blob) - length
    starts = rng.integers(0, max_start + 1, size=n_windows)
    return [blob[int(s) : int(s) + length] for s in starts]


def _nonoverlap_slices(blob: bytes, slice_len: int = 4096, max_slices: int = 32) -> list[bytes]:
    if len(blob) < slice_len:
        return [blob] if blob else []
    n = min(max_slices, len(blob) // slice_len)
    return [blob[i * slice_len : (i + 1) * slice_len] for i in range(n)]


def _extract_raw_l6_mean(model, blobs: list[bytes], device: torch.device, batch_size: int = 8) -> np.ndarray:
    """Mean-pooled hidden state entering norms[6] (output of block 5), matching MoEStack."""
    keys: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(blobs), batch_size):
            batch = blobs[i : i + batch_size]
            arr = np.stack([np.frombuffer(b, dtype=np.uint8) for b in batch], axis=0)
            ids = torch.from_numpy(arr.astype(np.int64, copy=False)).to(device)
            x = model.frontend.embed(ids)
            for li in range(6):
                x = x + model.blocks[li](model.norms[li](x))
                x = x + model.mlps[li](model.mlp_norms[li](x))
            pooled = x.mean(dim=1).detach().cpu().numpy().astype(np.float32)
            keys.append(pooled)
    return np.concatenate(keys, axis=0) if keys else np.zeros((0, 0), dtype=np.float32)


def _extract_raw_l6_single(model, blobs: list[bytes], device: torch.device) -> np.ndarray:
    # Fast path if all equal length
    if not blobs:
        return np.zeros((0, 0), dtype=np.float32)
    lens = {len(b) for b in blobs}
    if len(lens) == 1:
        return _extract_raw_l6_mean(model, blobs, device, batch_size=8)
    out = []
    for b in blobs:
        out.append(_extract_raw_l6_mean(model, [b], device, batch_size=1)[0])
    return np.stack(out, axis=0)


def _cos_and_margin(keys_raw: np.ndarray, mean: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centered = keys_raw - mean[None, :]
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    kn = centered / np.maximum(norms, 1e-12)
    cn = centroids / np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
    sims = kn @ cn.T  # (N, 4)
    part = np.sort(sims, axis=1)
    top1 = part[:, -1]
    top2 = part[:, -2]
    margin = top1 - top2
    pred = np.argmax(sims, axis=1)
    return sims, margin, pred


def _build_and_load_stack(model, adapter_npz_path: Path, device: torch.device):
    z = np.load(adapter_npz_path, allow_pickle=False)
    n_experts = int(z["moe.router.proto_centroids"].shape[0])
    rank = int(z["moe.blocks.0.qkv_q_A"].shape[1])
    cfg = moe_experts.MoEConfig(
        n_experts=n_experts,
        top_k=1,
        rank=rank,
        alpha=32.0,
        dropout=0.0,
        proto_layer=6,
        sim_threshold=0.2,
    )
    stack = moe_experts.MoEStack(
        d_model=int(model.cfg.d_model),
        d_ff=int(model.cfg.d_ff),
        n_layers=int(model.cfg.n_layers),
        config=cfg,
    ).to(device)
    with torch.no_grad():
        for name, param in stack.named_parameters():
            k = f"moe.{name}"
            if k in z.files:
                param.copy_(torch.from_numpy(z[k]).to(device=device, dtype=param.dtype))
        for name, buf in stack.named_buffers():
            k = f"moe.{name}"
            if k in z.files:
                buf.copy_(torch.from_numpy(z[k]).to(device=device, dtype=buf.dtype))
    return stack, z


def _score_blob_with_slot(model, stack, blob: bytes, slot: int, device: torch.device, window_len: int = 1024) -> float:
    """Compute exact CE (nats/byte) on a single blob with pinned slot."""
    stack.router._proto_idx = torch.tensor([[int(slot)]], dtype=torch.long, device=device)
    arr = np.frombuffer(blob, dtype=np.uint8)
    total_nll = 0.0
    total_bytes = 0
    step = window_len
    with torch.no_grad():
        for start in range(0, len(arr) - 1, step):
            end = min(len(arr), start + step + 1)
            if end - start < 2:
                break
            chunk = torch.from_numpy(arr[start:end].astype(np.int64, copy=False))[None, :].to(device)
            logits = model(chunk[:, :-1])
            targets = chunk[:, 1:]
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                reduction="sum",
            )
            total_nll += float(loss.item())
            total_bytes += int(targets.numel())
    return total_nll / max(total_bytes, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/tmp/adr0006_data/phase3-window-final-step061035.npz")
    ap.add_argument("--data-dir", default="/tmp/adr0006_data/extracted")
    ap.add_argument("--adapters-dir", default="/tmp/adr0006_adapters/adr0006_gap_to_joint/adapters")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip-rescore", action="store_true")
    ap.add_argument("--out-dir", default="docs/diagnostics")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"Using device: {device}")

    model, ckpt, base_info, _ = _load_base_model(Path(args.ckpt), device)
    print(f"Loaded base checkpoint: sha256={base_info.get('base_sha256', '')[:16]}... step={base_info.get('step')}")

    # 1. Task 4b: E49 isotropy
    e49 = _e49_isotropy(ckpt, out_dir / "adr0006_e49_isotropy.json")
    print(
        f"E49 isotropy ({e49['embedding_key']}, {e49['raw']['n_tokens']}x{e49['raw']['d_model']}): "
        f"raw mean={e49['raw']['cos_mean']:.4f} med={e49['raw']['cos_median']:.4f} p95={e49['raw']['cos_p95']:.4f} "
        f">0.9={e49['raw']['pairs_gt_0.9']} eff_rank_s={e49['raw']['effective_rank_singular']:.2f} "
        f"eff_rank_e={e49['raw']['effective_rank_energy']:.2f}"
    )

    # 2. Load corpus & probe blobs
    data_dir = Path(args.data_dir)
    corpus = cl_data.load_corpus(data_dir, verify_disjoint=True)

    probe_eval_blobs = {
        p.stem: p.read_bytes() for p in sorted((data_dir / "eval").glob("*.txt"))
    }
    probe_shift_blobs = {
        p.stem: p.read_bytes() for p in sorted((data_dir / "eval_shift").glob("*.txt"))
    }

    # Check exact parity with MoEStack.extract_keys (should match block-5 output mean)
    test_blob = corpus.tasks["T1"].eval_bytes[:1024]
    raw_ref = _extract_raw_l6_mean(model, [test_blob], device)[0]
    print(f"Raw L6 mean norm sanity check: {float(np.linalg.norm(raw_ref)):.4f}")

    # Build datasets:
    # - train_sets: ONLY used for threshold calibration (strictly leakage-free)
    train_sets = {
        "T1_train": _sample_windows(corpus.tasks["T1"].train_bytes, 1024, 64, seed=101),
        "T2_train": _sample_windows(corpus.tasks["T2"].train_bytes, 1024, 64, seed=102),
        "T3_train": _sample_windows(corpus.tasks["T3"].train_bytes, 1024, 64, seed=103),
        "fw_replay": _sample_windows(corpus.fw_replay_bytes, 1024, 64, seed=104),
        "synth_train": _sample_windows(corpus.synth_train_stream, 1024, 64, seed=105),
    }
    # - eval_sets_std: exact 3 x 20,001 B interleaved CE-ruler slices (as in ADR-0006)
    eval_sets_std = {
        "T1_eval": cl_data._scored_eval_slices(corpus.tasks["T1"].eval_bytes),
        "T2_eval": cl_data._scored_eval_slices(corpus.tasks["T2"].eval_bytes),
        "T3_eval": cl_data._scored_eval_slices(corpus.tasks["T3"].eval_bytes),
        "fw_retain_eval": cl_data._scored_eval_slices(corpus.fw_retain_bytes),
    }
    probes_std = {
        "probes_eval": [s for b in probe_eval_blobs.values() for s in cl_data._scored_eval_slices(b)],
        "probes_eval_shift": [s for b in probe_shift_blobs.values() for s in cl_data._scored_eval_slices(b)],
    }
    # - eval_sets_many: up to 32 non-overlapping 4,096 B slices per domain (broader check!)
    eval_sets_many = {
        "T1_eval": _nonoverlap_slices(corpus.tasks["T1"].eval_bytes, 4096, 32),
        "T2_eval": _nonoverlap_slices(corpus.tasks["T2"].eval_bytes, 4096, 32),
        "T3_eval": _nonoverlap_slices(corpus.tasks["T3"].eval_bytes, 4096, 32),
        "fw_retain_eval": _nonoverlap_slices(corpus.fw_retain_bytes, 4096, 32),
    }
    probes_many = {
        "probes_eval": [s for b in probe_eval_blobs.values() for s in _nonoverlap_slices(b, 4096, 16)],
        "probes_eval_shift": [s for b in probe_shift_blobs.values() for s in _nonoverlap_slices(b, 4096, 32)],
    }
    # synth_fact_eval prompts (read-only)
    synth_eval_prompts = [q.prompt.encode("utf-8") + b" " for q in corpus.synth_eval_queries[:64]]

    expected_slot_map = {
        "T1_train": 0, "T1_eval": 0,
        "fw_replay": 1, "fw_retain_eval": 1, "synth_train": 1,
        "T2_train": 2, "T2_eval": 2,
        "T3_train": 3, "T3_eval": 3,
    }

    prefix_lens = [64, 128, 256, 512, 1024]
    all_raw_keys: dict[tuple[str, int], np.ndarray] = {}

    # Pre-extract raw L6 keys once (shared across s0 and s1 since base is frozen!)
    for plen in prefix_lens:
        for grp in (train_sets, eval_sets_std, probes_std, eval_sets_many, probes_many):
            prefix_tag = "tr" if grp is train_sets else ("std" if grp in (eval_sets_std, probes_std) else "many")
            for name, blobs in grp.items():
                key = (f"{prefix_tag}:{name}", plen)
                sliced = [b[:plen] for b in blobs]
                all_raw_keys[key] = _extract_raw_l6_mean(model, sliced, device, batch_size=16)
    all_raw_keys[("std:synth_fact_eval", 256)] = _extract_raw_l6_single(model, synth_eval_prompts, device)
    print(f"Extracted raw L6 keys for {len(all_raw_keys)} (set, prefix_len) pairs in {time.time() - t0:.1f}s")

    report: dict[str, Any] = {
        "prefix_lens": prefix_lens,
        "expected_slot_map": expected_slot_map,
        "arms": {},
    }

    adapters_dir = Path(args.adapters_dir)
    for arm in ("CL_frozen_s0", "CL_frozen_s1"):
        z = np.load(adapters_dir / arm / "adapter.npz", allow_pickle=False)
        centroids = z["moe.router.proto_centroids"].astype(np.float32)
        proto_mean = z["moe.router.proto_mean"].astype(np.float32)
        arm_out: dict[str, Any] = {"by_prefix_len": {}, "train_calibrated_fallback": {}, "recentering": {}}

        # (a) Sweep prefix_len 64..1024
        for plen in prefix_lens:
            pl_out: dict[str, Any] = {}
            for tag_name in (
                "tr:T1_train", "tr:T2_train", "tr:T3_train", "tr:fw_replay", "tr:synth_train",
                "std:T1_eval", "std:T2_eval", "std:T3_eval", "std:fw_retain_eval",
                "std:probes_eval", "std:probes_eval_shift",
                "many:T1_eval", "many:T2_eval", "many:T3_eval", "many:fw_retain_eval",
                "many:probes_eval", "many:probes_eval_shift",
            ):
                keys_raw = all_raw_keys[(tag_name, plen)]
                sims, margin, pred = _cos_and_margin(keys_raw, proto_mean, centroids)
                counts = [int((pred == s).sum()) for s in range(4)]
                top1 = sims.max(axis=1)
                base_name = tag_name.split(":", 1)[1]
                exp = expected_slot_map.get(base_name)
                acc = float((pred == exp).mean()) if exp is not None else None
                pl_out[tag_name] = {
                    "n": int(len(pred)),
                    "slot_counts": counts,
                    "mean_cos_by_slot": [round(float(x), 4) for x in sims.mean(axis=0)],
                    "top1_mean": round(float(top1.mean()), 4),
                    "top1_p10": round(float(np.percentile(top1, 10)), 4),
                    "margin_mean": round(float(margin.mean()), 4),
                    "margin_p10": round(float(np.percentile(margin, 10)), 4),
                    "accuracy": round(acc, 4) if acc is not None else None,
                    "frac_s1": round(float((pred == 1).mean()), 4),
                    "frac_s3": round(float((pred == 3).mean()), 4),
                }
            arm_out["by_prefix_len"][str(plen)] = pl_out

        # (b) Train-calibrated top-1 cosine / margin fallback to fw slot (s1) at plen=256 and plen=1024
        for plen in (256, 1024):
            tr_names = ("tr:T1_train", "tr:T2_train", "tr:T3_train", "tr:fw_replay")
            tr_top1 = []
            tr_margin = []
            for tn in tr_names:
                sims, margin, pred = _cos_and_margin(all_raw_keys[(tn, plen)], proto_mean, centroids)
                tr_top1.append(sims.max(axis=1))
                tr_margin.append(margin)
            tr_top1 = np.concatenate(tr_top1)
            tr_margin = np.concatenate(tr_margin)

            rules = {}
            for q in (1, 5, 10, 20):
                t_cos = float(np.percentile(tr_top1, q))
                t_mar = float(np.percentile(tr_margin, q))
                for rule_name, thresh, mode in (
                    (f"cos_p{q:02d}", t_cos, "cos"),
                    (f"margin_p{q:02d}", t_mar, "margin"),
                ):
                    res = {"threshold": round(thresh, 4)}
                    for tag_name in (
                        "many:T1_eval", "many:T2_eval", "many:T3_eval", "many:fw_retain_eval",
                        "std:probes_eval", "std:probes_eval_shift",
                        "many:probes_eval", "many:probes_eval_shift",
                    ):
                        sims, margin, pred = _cos_and_margin(all_raw_keys[(tag_name, plen)], proto_mean, centroids)
                        val = sims.max(axis=1) if mode == "cos" else margin
                        routed = np.where(val < thresh, 1, pred)
                        base_name = tag_name.split(":", 1)[1]
                        exp = expected_slot_map.get(base_name)
                        res[tag_name] = {
                            "counts": [int((routed == s).sum()) for s in range(4)],
                            "acc": round(float((routed == exp).mean()), 4) if exp is not None else None,
                            "frac_s1": round(float((routed == 1).mean()), 4),
                            "fallback_rate": round(float((val < thresh).mean()), 4),
                        }
                    rules[rule_name] = res
            arm_out["train_calibrated_fallback"][str(plen)] = rules

        # (c) Train-only re-centering: compare saved proto_mean vs balanced 4-source train mean
        # AND fw_replay-vs-T3 normalized difference projection (zero probe peeking!)
        plen = 256
        tr_4 = np.concatenate([all_raw_keys[(tn, plen)] for tn in ("tr:T1_train", "tr:T2_train", "tr:T3_train", "tr:fw_replay")], axis=0)
        bal_mean = tr_4.mean(axis=0)
        # Recompute centroids from train windows under bal_mean
        c_bal = []
        for tn in ("tr:T1_train", "tr:fw_replay", "tr:T2_train", "tr:T3_train"):
            k = all_raw_keys[(tn, plen)] - bal_mean[None, :]
            k = k / np.maximum(np.linalg.norm(k, axis=1, keepdims=True), 1e-12)
            v = k.mean(axis=0)
            c_bal.append(v / max(float(np.linalg.norm(v)), 1e-12))
        c_bal = np.stack(c_bal, axis=0)

        # Also test train-only fw_replay+T3 midpoint re-centering of s1/s3:
        rec_out = {}
        for rec_name, m_use, c_use in (
            ("saved_proto_mean_and_centroids", proto_mean, centroids),
            ("train_p256_balanced_mean_and_centroids", bal_mean, c_bal),
        ):
            sub = {}
            for tag_name in (
                "many:T1_eval", "many:T2_eval", "many:T3_eval", "many:fw_retain_eval",
                "std:probes_eval", "std:probes_eval_shift",
                "many:probes_eval", "many:probes_eval_shift",
            ):
                sims, margin, pred = _cos_and_margin(all_raw_keys[(tag_name, plen)], m_use, c_use)
                base_name = tag_name.split(":", 1)[1]
                exp = expected_slot_map.get(base_name)
                sub[tag_name] = {
                    "counts": [int((pred == s).sum()) for s in range(4)],
                    "acc": round(float((pred == exp).mean()), 4) if exp is not None else None,
                    "frac_s1": round(float((pred == 1).mean()), 4),
                    "frac_s3": round(float((pred == 3).mean()), 4),
                }
            rec_out[rec_name] = sub
        arm_out["recentering"] = rec_out

        # synth_fact_eval read-only check
        sf_sims, sf_mar, sf_pred = _cos_and_margin(all_raw_keys[("std:synth_fact_eval", 256)], proto_mean, centroids)
        arm_out["synth_fact_eval_readonly"] = {
            "n": int(len(sf_pred)),
            "counts": [int((sf_pred == s).sum()) for s in range(4)],
            "mean_cos_by_slot": [round(float(x), 4) for x in sf_sims.mean(axis=0)],
            "margin_mean": round(float(sf_mar.mean()), 4),
        }

        report["arms"][arm] = arm_out

    # Save router anatomy JSON immediately before optional rescore
    (out_dir / "adr0006_router_anatomy.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {out_dir / 'adr0006_router_anatomy.json'} ({time.time() - t0:.1f}s)")

    # Print concise summary table for stdout
    print("\n=== PREFIX_LEN SWEEP (CL_frozen_s0, many=32x4KB eval / std probes) ===")
    s0 = report["arms"]["CL_frozen_s0"]["by_prefix_len"]
    for plen in prefix_lens:
        p = s0[str(plen)]
        print(
            f"  plen={plen:4d} | T1={p['many:T1_eval']['accuracy']:.3f} T2={p['many:T2_eval']['accuracy']:.3f} "
            f"T3={p['many:T3_eval']['accuracy']:.3f} FW={p['many:fw_retain_eval']['accuracy']:.3f} | "
            f"probes(std) s1={p['std:probes_eval']['frac_s1']:.2f}/s3={p['std:probes_eval']['frac_s3']:.2f} "
            f"shift(std) s1={p['std:probes_eval_shift']['frac_s1']:.2f}/s3={p['std:probes_eval_shift']['frac_s3']:.2f} | "
            f"probes(many) s1={p['many:probes_eval']['frac_s1']:.2f}/s3={p['many:probes_eval']['frac_s3']:.2f} "
            f"shift(many) s1={p['many:probes_eval_shift']['frac_s1']:.2f}/s3={p['many:probes_eval_shift']['frac_s3']:.2f}"
        )


if __name__ == "__main__":
    main()
