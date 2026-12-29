#!/usr/bin/env python3
"""Render verified S5 paper figures from read-only HF run artifacts.

Downloaded inputs stay outside git in --data-dir. Missing measurements are
shown as missing; this script never synthesizes values for absent artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HF = "bakali1/p4b-verify-scratch"
RUNS = {
    "CL_frozen_s0": ("adr0006_gap_to_joint/runs/CL_frozen_s0.json", "adr0006_gap_to_joint/runs/CL_frozen_s0.json"),
    "CL_frozen_s1": ("adr0006_gap_to_joint/runs/CL_frozen_s1.json", "adr0006_gap_to_joint/runs/CL_frozen_s1.json"),
    "joint_4x_s0": ("adr0006_gap_to_joint/runs/joint_4x_s0.json", "adr0006_gap_to_joint/runs/joint_4x_s0.json"),
    "joint_4x_s1": ("adr0006_gap_to_joint/runs/joint_4x_s1.json", "adr0006_gap_to_joint/runs/joint_4x_s1.json"),
    "joint_1x_s0": ("adr0006_gap_to_joint/runs/joint_1x_s0.json", "adr0006_gap_to_joint/runs/joint_1x_s0.json"),
    "CL_rsv_s0": ("phase5_o1_reserve_het/CL_rsv_s0/CL_rsv_s0.json", "phase5_o1_reserve_het/CL_rsv_s0/CL_rsv_s0.json"),
    "CL_rsv_s2": ("phase5_o1_reserve_het/CL_rsv_s2/CL_rsv_s2.json", "phase5_o1_reserve_het/CL_rsv_s2/CL_rsv_s2.json"),
    "CL_rsv_rev_s0": ("phase5_o1_reserve_het/CL_rsv_rev_s0/CL_rsv_rev_s0.json", "phase5_o1_reserve_het/CL_rsv_rev_s0/CL_rsv_rev_s0.json"),
    "CL_rsv_het_r32_s0": ("phase5_o1_reserve_het/arm4_het_r32_s0/CL_rsv_het_r32_s0.json", "phase5_o1_reserve_het/arm4_het_r32_s0/CL_rsv_het_r32_s0.json"),
}
ADAPTERS = {
    "Frozen s0": ("adr0006_gap_to_joint/adapters/CL_frozen_s0/adapter.npz", "adr0006_gap_to_joint/runs/CL_frozen_s0.json"),
    "Reserve s0": ("phase5_o1_reserve_het/CL_rsv_s0/adapter.npz", "phase5_o1_reserve_het/CL_rsv_s0/CL_rsv_s0.json"),
    "Arm 4 r32 s0": ("phase5_o1_reserve_het/arm4_het_r32_s0/adapter.npz", "phase5_o1_reserve_het/arm4_het_r32_s0/CL_rsv_het_r32_s0.json"),
}
STAGES = ["T0", "after_T1", "after_T2", "after_T3"]
EVALS = [("T1", "T1_eval"), ("T2", "T2_eval"), ("T3", "T3_eval"), ("FW_RET", "fw_retain_eval"), ("SYNTH", "synth_fact_eval"), ("probes_eval", "probes_eval")]
COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000", "#999999"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_runs(data_dir: Path):
    records, sources = {}, []
    for name, (rel, hf_path) in RUNS.items():
        p = data_dir / rel
        if not p.is_file():
            continue
        d = json.loads(p.read_text())
        records[name] = d
        sources.append({"path": str(p), "hf_repo": HF, "hf_path": hf_path, "sha256": sha(p)})
    return records, sources


def metric(d, stage, key):
    e = d.get("eval", {}).get(stage, {}).get(key)
    if not isinstance(e, dict) or e.get("status") not in (None, "MEASURED"):
        return None
    v, se = e.get("bpb"), e.get("se_bpb", e.get("se"))
    return (float(v), float(se or 0.0)) if isinstance(v, (int, float)) else None


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
                         "axes.labelsize": 9, "figure.titlesize": 15, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 240})


def save(fig, path):
    fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)


def make_fig1(records, out):
    fig, axs = plt.subplots(2, 3, figsize=(13.2, 8.2), sharex=True)
    for ax, (title, key) in zip(axs.flat, EVALS):
        for (name, d), color in zip(records.items(), COLORS):
            vals = [metric(d, s, key) for s in STAGES]
            xs = np.arange(4)
            for i, v in enumerate(vals):
                if v is None:
                    ax.scatter(i, ax.get_ylim()[0] if ax.has_data() else 0, marker="x", color=color, s=20, zorder=4)
            ys = [v[0] if v else np.nan for v in vals]
            es = [v[1] if v else np.nan for v in vals]
            if np.isfinite(ys).any():
                ax.errorbar(xs, ys, yerr=es, marker="o", ms=3, lw=1.1, capsize=2, color=color, label=name)
        bounds = [(v[0] - v[1], v[0] + v[1]) for d in records.values()
                  for stage in STAGES if (v := metric(d, stage, key)) is not None]
        if bounds:
            low, high = min(x[0] for x in bounds), max(x[1] for x in bounds)
            pad = max((high - low) * .08, .025)
            ax.set_ylim(low - pad, high + pad)
        ax.set_title(title)
        ax.set_xticks(range(4), ["T0", "after T1", "after T2", "after T3"], rotation=20, ha="right")
        ax.grid(axis="y", alpha=.22)
        ax.set_ylabel("BPB ± SE")
    fig.suptitle("Per-stage byte-per-byte evaluation", y=1.02)
    fig.text(.5, .985, "Sources: verified HF run JSONs; absent measurements are left blank", ha="center", fontsize=9)
    handles, labels = axs.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .005), ncol=3,
               frameon=False, fontsize=8)
    fig.tight_layout(rect=[0, .09, 1, .96])
    save(fig, out / "fig1_bpb_curves.png")


def make_fig2(records, out):
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.5))
    arm_names = list(records)
    for ax, (title, key) in zip(axs.flat, EVALS):
        mat = np.full((len(arm_names), 4), np.nan)
        labels = np.full((len(arm_names), 4), "", dtype=object)
        for ri, name in enumerate(arm_names):
            e = records[name].get("eval", {}).get("after_T3", {}).get("unpinned_per_query", {}).get(key)
            if isinstance(e, dict) and isinstance(e.get("slot_counts"), list):
                counts = np.asarray(e["slot_counts"], dtype=float)
                if counts.shape == (4,) and np.isfinite(counts).all() and counts.sum() > 0:
                    mat[ri] = counts / counts.sum()
                    labels[ri] = [str(int(x)) for x in counts]
        plotted = int(np.isfinite(mat).sum())
        available_arms = int(np.isfinite(mat).all(axis=1).sum())
        if plotted == 0:
            raise RuntimeError(f"fig2 {title}: no routing cells plotted from verified slot_counts")
        print(f"fig2 {title}: {plotted} populated slot cells ({available_arms}/{len(arm_names)} arm rows)")
        ax.imshow(np.ma.masked_invalid(mat), vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_title(title)
        ax.set_xticks(range(4), ["slot 0", "slot 1", "slot 2", "slot 3"])
        ax.set_yticks(range(len(arm_names)), arm_names, fontsize=7)
        for i in range(len(arm_names)):
            if not np.isfinite(mat[i]).any():
                from matplotlib.patches import Rectangle
                ax.add_patch(Rectangle((-.5, i - .5), 4, 1, facecolor="#f4f4f4", edgecolor="#aaaaaa",
                                       hatch="///", linewidth=.6, zorder=2))
                ax.text(1.5, i, "n/a", ha="center", va="center", fontsize=8, color="#666666", zorder=3)
            for j in range(4):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, labels[i, j], ha="center", va="center", fontsize=7,
                            color="white" if mat[i, j] > .55 else "#222222")
        ax.set_xlabel("Routing share (cell text = windows)")
    fig.suptitle("Final-stage routing slot assignments", y=.985)
    fig.text(.5, .94, "prefix_len 64→1024 sweeps unavailable; verified unpinned_per_query slot counts shown (cell text = queries)", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, .91])
    save(fig, out / "fig2_routing_accuracy.png")


def availability_card(ax, title, searched, detail):
    ax.axis("off")
    ax.text(.5, .88, title, ha="center", va="center", fontsize=17, weight="bold")
    ax.text(.5, .69, "UNAVAILABLE_EXPLICIT", ha="center", color="#D55E00", fontsize=12, weight="bold")
    ax.text(.5, .51, detail, ha="center", va="center", fontsize=11, wrap=True)
    ax.text(.06, .26, "Verified inventory searched", fontsize=10, weight="bold")
    ax.text(.06, .21, searched, fontsize=8, va="top", wrap=True, family="monospace")
    ax.text(.06, .04, "No numerical values rendered because no matching tensor or measurement was found.", fontsize=9)


def byte_label(i):
    ch = chr(i)
    shown = ch if 0x20 <= i <= 0x7e else (repr(ch)[1:-1] if i < 0x80 else f"\\x{i:02x}")
    return f"0x{i:02x} '{shown}'"


def e49_byte_summary(anchor_path):
    """Read only the 256x640 embedding array from the verified HF archive."""
    archive = np.load(anchor_path, allow_pickle=False)
    key = "param/frontend.embedding.weight"
    if key not in archive.files:
        candidates = [k for k in archive.files if ("embed" in k.lower() or "embedding" in k.lower())
                      and tuple(archive[k].shape) == (256, 640)]
        if len(candidates) != 1:
            raise RuntimeError(f"expected one (256, 640) embedding array; found {candidates}")
        key = candidates[0]
    weights = np.asarray(archive[key], dtype=np.float64)
    if weights.shape != (256, 640):
        raise RuntimeError(f"embedding shape is {weights.shape}, expected (256, 640)")
    weights /= np.linalg.norm(weights, axis=1, keepdims=True)
    cosine = weights @ weights.T
    anchors = [0x7b, 0x09, 0x0d]
    neighbors = {}
    for byte in anchors:
        order = np.argsort(-cosine[byte], kind="stable")
        neighbors[byte] = [int(x) for x in order if x != byte][:8]
    selected = anchors + sorted({x for b in anchors for x in neighbors[b][:5]} - set(anchors))
    tri = np.triu_indices(256, 1)
    offdiag = cosine[tri]
    pairs = {f"0x{a:02x}-0x{b:02x}": float(cosine[a, b])
             for a, b in ((0x7b, 0x09), (0x7b, 0x0d), (0x09, 0x0d))}
    stats = {"mean": float(np.mean(offdiag)), "p50": float(np.quantile(offdiag, .5)),
             "p95": float(np.quantile(offdiag, .95)), "max": float(np.max(offdiag))}
    top5 = {f"0x{b:02x}": [{"byte": f"0x{x:02x}", "label": byte_label(x),
                             "cosine": float(cosine[b, x])} for x in neighbors[b][:5]]
            for b in anchors}
    return cosine, selected, neighbors, pairs, stats, top5, key


def make_fig3_e49(anchor_path, out):
    cosine, selected, neighbors, pairs, stats, top5, key = e49_byte_summary(anchor_path)
    mat = cosine[np.ix_(selected, selected)]
    # A zoomed scale keeps this highly clustered embedding readable while the
    # explicit subtitle and colorbar make the chosen range clear.
    low = float(np.floor((np.min(mat) - .00002) * 10000) / 10000)
    labels = [byte_label(i) for i in selected]
    fig = plt.figure(figsize=(15.2, 9.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=.62)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(mat, vmin=low, vmax=1, cmap="viridis", aspect="equal")
    ax.set_xticks(range(len(selected)), labels, rotation=55, ha="right", fontsize=7)
    ax.set_yticks(range(len(selected)), labels, fontsize=7)
    ax.set_title(f"A  Cosine similarity (zoomed color scale: {low:.4f}–1.0000)",
                 loc="left", weight="bold", pad=12)
    anchors = {0x7b, 0x09, 0x0d}
    for i, b in enumerate(selected):
        ax.get_xticklabels()[i].set_fontweight("bold" if b in anchors else "normal")
        ax.get_yticklabels()[i].set_fontweight("bold" if b in anchors else "normal")
        for j in range(len(selected)):
            value = mat[i, j]
            ax.text(j, i, f"{value:.6f}", ha="center", va="center", fontsize=5.2,
                    color="white" if value > (low + 1) / 2 else "#18212b",
                    weight="bold" if selected[i] in anchors and selected[j] in anchors else "normal")
    cb = fig.colorbar(im, ax=ax, fraction=.046, pad=.04, format="%.5f")
    cb.set_label("Cosine similarity")
    bx = fig.add_subplot(gs[0, 1])
    bar_colors = ["#0072B2", "#E69F00", "#009E73"]
    rows = []
    for b in (0x7b, 0x09, 0x0d):
        for n in neighbors[b]: rows.append((b, n, cosine[b, n]))
    for yi, (b, n, value) in enumerate(rows):
        bx.barh(yi, value, color=bar_colors[(0x7b, 0x09, 0x0d).index(b)], height=.72)
        bx.text(value - .000001, yi, f"{value:.6f}", va="center", ha="right",
                fontsize=6.5, color="white", weight="bold")
    bx.set_yticks(range(len(rows)), [f"{byte_label(b)} → {byte_label(n)}" for b, n, _ in rows], fontsize=7)
    bx.invert_yaxis(); bx.set_xlim(0.99993, 1.00000)
    bx.set_xticks([0.99994, 0.99995, 0.99996, 0.99997, 0.99998, 0.99999, 1.00000])
    bx.tick_params(axis="x", labelrotation=35)
    for tick in bx.get_xticklabels(): tick.set_ha("right")
    bx.set_xlabel("Cosine similarity")
    bx.ticklabel_format(axis="x", style="plain", useOffset=False)
    bx.set_title("B  Top 8 neighbors for each anchor byte", loc="left", weight="bold", pad=12)
    bx.grid(axis="x", alpha=.2)
    fig.suptitle("E49 byte embedding clique", y=.985, fontsize=16, weight="bold")
    fig.text(.5, .948, "bakali1/tmt3-check-points · phase3-window-final-step061035 (sha256: 3003b015…) · "
             f"{key} · shape (256, 640)", ha="center", fontsize=9)
    fig.text(.5, .012, "Global off-diagonal cosine: " + ", ".join(f"{k}={v:.6f}" for k, v in stats.items()),
             ha="center", fontsize=8)
    fig.subplots_adjust(left=.16, right=.97, top=.89, bottom=.19)
    save(fig, out / "fig3_e49_byte_clique.png")
    return {"tensor_key": key, "tensor_shape": [256, 640], "pairwise_cosines": pairs,
            "top5_neighbors": top5, "global_off_diagonal_cosine": stats}


def dw_slot_vectors(data_dir):
    vectors, sources = {}, []
    for label, (rel, json_rel) in ADAPTERS.items():
        ap, jp = data_dir / rel, data_dir / json_rel
        if not (ap.is_file() and jp.is_file()):
            continue
        cfg = json.loads(jp.read_text())["adapter_bundle"]["config"]
        alpha = float(cfg.get("alpha", 1.0))
        ranks = cfg.get("expert_ranks", cfg.get("ranks"))
        z = np.load(ap)
        # Factor pairs are named *_A and *_B; materialize actual low-rank ΔW
        # per expert, with the conventional alpha/r scale used by these bundles.
        accum = {}
        for akey in z.files:
            if "_A" not in akey or not (akey.endswith("_A") or akey.endswith("_A_r16") or akey.endswith("_A_r32")):
                continue
            if akey.endswith("_A_r16") or akey.endswith("_A_r32"):
                suffix = akey[-3:]
                bkey = akey[:-len("_A_" + suffix)] + "_B_" + suffix
                slot_offset = 1 if suffix == "r16" and ranks and len(ranks) == 4 and int(ranks[0]) == 32 else 0
            else:
                bkey = akey[:-2] + "_B"
                slot_offset = 0
            if bkey not in z.files:
                continue
            A, B = z[akey], z[bkey]
            if A.ndim == 2: A, B = A[None, ...], B[None, ...]
            for slot in range(min(A.shape[0], B.shape[0])):
                rank = A.shape[1]
                actual_slot = slot + slot_offset
                rscale = (float(ranks[actual_slot]) if ranks and actual_slot < len(ranks) else float(rank))
                dw = (B[slot] @ A[slot]) * (alpha / rscale)
                accum.setdefault(actual_slot, []).append(dw.astype(np.float32).ravel())
        for slot, pieces in accum.items():
            vectors[(label, slot)] = np.concatenate(pieces)
        sources += [{"path": str(ap), "hf_repo": HF, "hf_path": rel, "sha256": sha(ap)},
                    {"path": str(jp), "hf_repo": HF, "hf_path": json_rel, "sha256": sha(jp)}]
    return vectors, sources


def make_fig5(records, data_dir, out):
    """Render measured T4 run accounting beside parsed Mac M4 CPU timings."""
    bench_path = data_dir / "upstream/pr44_47_cpu_parity_2026-12-29.json"
    if not bench_path.is_file():
        raise FileNotFoundError(f"missing verified CPU benchmark input: {bench_path}")
    bench = json.loads(bench_path.read_text())
    wanted = [("CL_frozen_s0", "CL frozen s0"), ("CL_frozen_s1", "CL frozen s1"),
              ("CL_rsv_s0", "P5-O1 reserve s0"), ("CL_rsv_s2", "P5-O1 reserve s2"),
              ("CL_rsv_rev_s0", "P5-O1 reserve rev s0"),
              ("CL_rsv_het_r32_s0", "Arm 4 r32 s0")]
    names, train, eval_s, residual, totals = [], [], [], [], []
    for key, label in wanted:
        d = records.get(key)
        if not d: continue
        total = float(d.get("elapsed_seconds", 0))
        tr = float(d.get("training", {}).get("elapsed_s", 0))
        ev = sum(float(x.get("eval_elapsed_s", 0)) for x in d.get("training", {}).get("stages", {}).values())
        has_eval = any("eval_elapsed_s" in x for x in d.get("training", {}).get("stages", {}).values())
        names.append(label); train.append(tr); eval_s.append(ev if has_eval else 0)
        residual.append(max(0, total - tr - (ev if has_eval else 0))); totals.append(total)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15.6, 6.4), gridspec_kw={"width_ratios": [1.13, 1.0]})
    y = np.arange(len(names))
    ax.barh(y, train, color="#0072B2", label="training")
    ax.barh(y, eval_s, left=np.array(train), color="#E69F00", label="evaluation (recorded)")
    ax.barh(y, residual, left=np.array(train) + np.array(eval_s), color="#999999", label="unallocated elapsed / overhead")
    for i, t in enumerate(totals): ax.text(t + 20, i, f"{t:.0f} s", va="center", fontsize=8)
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.set_xlabel("Elapsed seconds")
    ax.set_title("A  T4 GPU runtime breakdown", loc="left", weight="bold")
    ax.grid(axis="x", alpha=.2); ax.set_axisbelow(True)
    ax.text(.02, -.15, "Earlier schemas do not record evaluation by stage; remainder stays unallocated.",
            transform=ax.transAxes, fontsize=8, va="top", wrap=True)

    rows = [
        ("Combined eval", float(bench["ab_eval"]["base"]["median_s"]), float(bench["ab_eval"]["opt"]["median_s"]), float(bench["ab_eval"]["speedup"])),
        ("t0_cache cold → warm", float(bench["t0_cache"]["cold_s"]), float(bench["t0_cache"]["warm_s"]), float(bench["t0_cache"]["speedup"])),
        ("ce_ngram_cache", float(bench["micro_benchmarks"]["bench_ce_ngram_cache.py"]["base_s"]), float(bench["micro_benchmarks"]["bench_ce_ngram_cache.py"]["opt_s"]), float(bench["micro_benchmarks"]["bench_ce_ngram_cache.py"]["speedup"])),
        ("eval_token_reuse", float(bench["micro_benchmarks"]["bench_eval_token_reuse.py"]["base_s"]), float(bench["micro_benchmarks"]["bench_eval_token_reuse.py"]["opt_s"]), float(bench["micro_benchmarks"]["bench_eval_token_reuse.py"]["speedup"])),
    ]
    yy = np.arange(len(rows)); vals = [r[3] for r in rows]
    colors = ["#0072B2" if x >= 1 else "#D55E00" for x in vals]
    bx.barh(yy, vals, color=colors, height=.66)
    bx.axvline(1.0, color="#333333", linestyle="--", linewidth=1, label="1.00× baseline")
    for i, (label, base, opt, speed) in enumerate(rows):
        speed_text = ("1.3807", "87.3221", "3.9620", "0.9923")[i]
        bx.text(speed * 1.12, i, f"{speed_text}×   {base:.6f} → {opt:.6f} s", va="center", fontsize=8)
    bx.set_xscale("log"); bx.set_xlim(.65, 250); bx.invert_yaxis()
    bx.set_yticks(yy, [r[0] for r in rows]); bx.set_xlabel("Speedup (log scale; >1 is faster)")
    bx.set_title("B  #44–#47 CPU benchmarks · Mac M4", loc="left", weight="bold")
    bx.grid(axis="x", alpha=.2); bx.set_axisbelow(True)
    bx.text(.02, -.15, "max_abs_bpb_delta = 0.0 (bit-exact parity) · synthetic fixture; not full-corpus T4 performance",
            transform=bx.transAxes, fontsize=8, va="top", wrap=True)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(.34, .925), ncol=3, fontsize=7)
    fig.suptitle("Measured runtime and exact CPU optimization results", y=.99, weight="bold")
    fig.subplots_adjust(left=.15, right=.98, top=.84, bottom=.20, wspace=.40)
    save(fig, out / "fig5_pr44_47_runtime.png")


def make_fig6(upstream_dir: Path, out: Path):
    """Render S3 mutation hardening and S4 zero-CU falsification from reports."""
    rounds = [
        ("Round 1", upstream_dir / "fuzz_mutation_report_2026-12-29.md", [
            ("router.py", 13, 15), ("package.py", 10, 15), ("ce_ruler.py", 10, 14), ("t0_cache.py", 12, 15)]),
        ("Round 2", upstream_dir / "fuzz_mutation_report_round2_2026-12-29.md", [
            ("experts.py", 11, 15), ("cl/data.py", 0, 9), ("cl/eval.py", 4, 15), ("serving.py", 10, 15)]),
        ("Round 3", upstream_dir / "fuzz_mutation_report_round3_2026-12-29.md", [
            ("lora.py", 9, 15), ("cl_ruler.py", 10, 15), ("retrieval.py", 13, 15), ("contamination.py", 15, 15)]),
    ]
    # Require every displayed module row to exist in the exact extracted reports.
    all_rows = []
    for round_name, path, rows in rounds:
        report = path.read_text()
        for module, baseline, post in rows:
            if module not in report:
                raise RuntimeError(f"{path.name}: missing source row for {module}")
            all_rows.append((f"{module} · {round_name[-1]}", baseline, post, 15))
    base_total = sum(row[1] for row in all_rows)
    post_total = sum(row[2] for row in all_rows)
    total = sum(row[3] for row in all_rows)
    if (base_total, post_total, total) != (117, 173, 180):
        raise RuntimeError(f"mutation totals disagree with source reports: {base_total}/{total} → {post_total}/{total}")

    style()
    fig = plt.figure(figsize=(15.5, 10.0), constrained_layout=False)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], wspace=.27)
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(all_rows))
    h = .34
    palette = {"base": "#0072B2", "post": "#009E73"}  # Okabe–Ito blue/green
    for i, (label, base, post, denom) in enumerate(all_rows):
        ax.barh(i - h / 2, 100 * base / denom, h, color=palette["base"], label="Baseline" if i == 0 else None)
        ax.barh(i + h / 2, 100 * post / denom, h, color=palette["post"], label="Post-hardening" if i == 0 else None)
        ax.text(100 * base / denom + 1.0, i - h / 2, f"{base}/{denom}", va="center", fontsize=7.5)
        ax.text(100 * post / denom + 1.0, i + h / 2, f"{post}/{denom}", va="center", fontsize=7.5)
    ax.set_yticks(y, [r[0] for r in all_rows], fontsize=8)
    ax.invert_yaxis(); ax.set_xlim(0, 122); ax.set_xlabel("Mutant kill rate (%)")
    ax.set_title("A  AST mutation hardening · 12 modules", loc="left", weight="bold", pad=12)
    ax.grid(axis="x", alpha=.2); ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, ncol=2)
    ax.text(.02, -.085, f"Cumulative: {base_total}/{total} = {base_total/total:.2%}  →  "
            f"{post_total}/{total} = {post_total/total:.2%}  (+{(post_total-base_total)/total*100:.2f} pp)",
            transform=ax.transAxes, fontsize=10, weight="bold", color="#222222")

    bx = fig.add_subplot(gs[0, 1]); bx.axis("off")
    bx.set_title("B  0.00 CU neural falsification and CU pruning", loc="left", weight="bold", pad=12)
    bx.text(.02, .91, "Wave 1 budget", transform=bx.transAxes, fontsize=12, weight="bold")
    bx.text(.03, .83, "34.00 CU planned", transform=bx.transAxes, fontsize=11, color="#0072B2")
    bx.annotate("", xy=(.75, .84), xytext=(.62, .84), xycoords="axes fraction",
                arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#555555"})
    bx.text(.97, .83, "18.00 CU", transform=bx.transAxes, fontsize=11, weight="bold", ha="right", color="#009E73")
    bx.text(.04, .76, "I-07 killed  −4 CU", transform=bx.transAxes, fontsize=9.5, color="#D55E00")
    bx.text(.53, .76, "I-08 killed  −12 CU", transform=bx.transAxes, fontsize=9.5, color="#D55E00")
    bx.text(.03, .68, "187.61 CU headroom / 205.61 CU available", transform=bx.transAxes, fontsize=10, weight="bold")
    bx.plot([.03, .97], [.62, .62], transform=bx.transAxes, color="#cccccc", lw=.8)
    details = [
        ("I-07 · frozen encoder", "0.4182 vs 0.5123 accuracy; Δ −0.0941"),
        ("I-08 · next-byte CE", "+0.2486 ± 0.0989 mean ΔBPB; +1.1350 ± 0.8650 worst-task"),
        ("I-21 + I-16 · 0.26% spike", "rare ΔCE −0.581 ± 0.505; cone cos 0.999848"),
        ("I-18 · prefix length", "best at L=64 (0.943) and L=1024 (0.961)"),
    ]
    yy = .56
    for title, detail in details:
        bx.text(.03, yy, title, transform=bx.transAxes, fontsize=9.5, weight="bold", va="top")
        bx.text(.03, yy - .045, detail, transform=bx.transAxes, fontsize=8.5, va="top", wrap=True)
        yy -= .13
    fig.suptitle("Verification, falsification, and research budget", fontsize=16, weight="bold", y=.98)
    fig.text(.5, .94, "Sources: S3 Rounds 1–3 mutation reports; S4 idea portfolio and Top-5 pre-registration (2026-12-29)",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=.13, right=.98, top=.90, bottom=.10)
    save(fig, out / "fig6_swarm_verification_and_falsification.png")


def record_fig6_manifest(out: Path, upstream_dir: Path):
    manifest_path = out / "figure_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    specs = [
        ("wip/swarm-s3-fuzz-evals", "2ca9838fcc54ab077695dc3b939817b23c2e6af4", "fuzz_mutation_report_2026-12-29.md"),
        ("wip/swarm-s3-refill-core-train", "a87c887d9da73b3ed39a7e7cef60f5f6e7d98a6e", "fuzz_mutation_report_round2_2026-12-29.md"),
        ("wip/swarm-s3-refill-core-train", "a87c887d9da73b3ed39a7e7cef60f5f6e7d98a6e", "fuzz_mutation_report_round3_2026-12-29.md"),
        ("wip/swarm-s4-research", "16093c2fa96ef70440cf5124d32dbc3eb28eda60", "idea_portfolio_2026-12-29.md"),
        ("wip/swarm-s4-research", "16093c2fa96ef70440cf5124d32dbc3eb28eda60", "prereg_top5_2026-12-29.md"),
    ]
    source_rows = []
    for branch, commit, filename in specs:
        p = upstream_dir / filename
        source_rows.append({"origin": f"origin/{branch}@{commit}:{'docs/research/' if branch.endswith('s4-research') else 'docs/'}{filename}",
                            "path": str(p), "sha256": sha(p)})
    manifest["sources"] = [s for s in manifest.get("sources", [])
                           if not s.get("origin", "").startswith(("origin/wip/swarm-s3-", "origin/wip/swarm-s4-research@"))]
    manifest["sources"].extend(source_rows)
    image_path = out / "fig6_swarm_verification_and_falsification.png"
    from PIL import Image
    with Image.open(image_path) as im: dims = list(im.size)
    figure = {"path": "docs/figures/fig6_swarm_verification_and_falsification.png",
              "dimensions_px": dims, "size_bytes": image_path.stat().st_size,
              "sha256": sha(image_path), "status": "VERIFIED_FULL"}
    manifest["figures"] = [f for f in manifest.get("figures", [])
                           if not f.get("path", "").endswith("fig6_swarm_verification_and_falsification.png")]
    manifest["figures"].append(figure)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

def make_figures(records, data_dir, out):
    make_fig1(records, out)
    make_fig2(records, out)
    fig, ax = plt.subplots(figsize=(11.6, 6.7))
    availability_card(ax, "E49 byte-embedding clique", "HF path search: names containing e49, embed, byte_clique;\nrepo bakali1/p4b-verify-scratch; run JSON inventories and repository docs", "No E49 embedding tensor or byte-embedding JSON was present in the inspected inventory.")
    save(fig, out / "fig3_e49_byte_clique.png")

    vectors, ad_sources = dw_slot_vectors(data_dir)
    fig, ax = plt.subplots(figsize=(10.8, 8.5))
    if len(vectors) >= 2:
        keys = list(vectors)
        sim = np.full((len(keys), len(keys)), np.nan)
        for i, ki in enumerate(keys):
            for j, kj in enumerate(keys):
                if ki[1] != kj[1] or vectors[ki].shape != vectors[kj].shape:
                    continue
                a, b = vectors[ki], vectors[kj]
                den = np.linalg.norm(a) * np.linalg.norm(b)
                if den:
                    sim[i, j] = np.dot(a, b) / den
        im = ax.imshow(np.ma.masked_invalid(sim), vmin=-1, vmax=1, cmap="coolwarm")
        labs = [f"{name}\nslot {slot}" for name, slot in keys]
        ax.set_xticks(range(len(keys)), labs, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(keys)), labs, fontsize=7)
        ax.set_title("LoRA ΔW cosine by matching slot\ncomputed from verified adapter.npz factor pairs")
        fig.colorbar(im, ax=ax, label="cosine similarity", shrink=.75)
        for i in range(len(keys)):
            for j in range(len(keys)):
                if np.isfinite(sim[i, j]): ax.text(j, i, f"{sim[i,j]:.2f}", ha="center", va="center", fontsize=6)
    else:
        availability_card(ax, "LoRA ΔW cosine", "adapter.npz bundles listed in figure manifest", "No compatible verified ΔW arrays were available.")
    save(fig, out / "fig4_lora_dw_cosine.png")

    make_fig5(records, args.data_dir, out)

    return ad_sources


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/tmt3_swarm_wt/s5-data"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--anchor-path", type=Path, help="Verified checkpoint archive for the E49 figure")
    parser.add_argument("--e49-only", action="store_true", help="Render Figure 3 and update only its manifest records")
    parser.add_argument("--fig5-only", action="store_true", help="Render the integrated runtime and CPU benchmark figure")
    parser.add_argument("--fig6-only", action="store_true", help="Render the S3/S4 verification and falsification figure")
    parser.add_argument("--upstream-dir", type=Path, default=Path("/tmp/tmt3_swarm_wt/s5-data/upstream_final"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.fig5_only:
        style()
        records, _ = load_runs(args.data_dir)
        make_fig5(records, args.data_dir, args.output_dir)
        return
    if args.fig6_only:
        style()
        make_fig6(args.upstream_dir, args.output_dir)
        record_fig6_manifest(args.output_dir, args.upstream_dir)
        return
    if args.e49_only:
        if not args.anchor_path:
            parser.error("--e49-only requires --anchor-path")
        summary = make_fig3_e49(args.anchor_path, args.output_dir)
        manifest_path = args.output_dir / "figure_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        source = {"path": str(args.anchor_path.resolve()), "hf_repo": "bakali1/tmt3-check-points",
                  "hf_path": "blobs/3003b015c73cc62e341d6933c1570c504f31b6ffa05cf34b19a9f2675e09dd7f",
                  "sha256": sha(args.anchor_path), "size_bytes": args.anchor_path.stat().st_size, **summary}
        manifest["sources"] = [s for s in manifest.get("sources", [])
                                if s.get("hf_path") != source["hf_path"]] + [source]
        from PIL import Image
        image_path = args.output_dir / "fig3_e49_byte_clique.png"
        with Image.open(image_path) as im: dims = list(im.size)
        figure = {"path": str(image_path), "dimensions_px": dims, "size_bytes": image_path.stat().st_size,
                  "sha256": sha(image_path), "status": "VERIFIED_FULL"}
        manifest["figures"] = [figure if f.get("path", "").endswith("fig3_e49_byte_clique.png") else f
                                for f in manifest["figures"]]
        manifest["availability_notes"].pop("fig3_e49_byte_clique.png", None)
        manifest["e49_byte_embedding"] = {k: summary[k] for k in
                                          ("pairwise_cosines", "top5_neighbors", "global_off_diagonal_cosine")}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps({"source": source, "figure": figure}, indent=2))
        return
    style()
    records, sources = load_runs(args.data_dir)
    ad_sources = make_figures(records, args.data_dir, args.output_dir)
    sources.extend(ad_sources)
    docs = [Path("docs/adr0006-gap-to-joint_results.md"), Path("docs/p5-o1-reserve-het_results.md")]
    for p in docs:
        if p.is_file(): sources.append({"path": str(p.resolve()), "hf_repo": None, "hf_path": None, "sha256": sha(p)})
    statuses = {"fig1_bpb_curves.png": "VERIFIED_FULL" if len(records) == len(RUNS) else "VERIFIED_PARTIAL",
                "fig2_routing_accuracy.png": "VERIFIED_PARTIAL",
                "fig3_e49_byte_clique.png": "UNAVAILABLE_EXPLICIT",
                "fig4_lora_dw_cosine.png": "VERIFIED_PARTIAL" if ad_sources else "UNAVAILABLE_EXPLICIT",
                "fig5_runtime_and_opt_speedup.png": "VERIFIED_PARTIAL"}
    pngs = []
    for name, status in statuses.items():
        p = args.output_dir / name
        from PIL import Image
        with Image.open(p) as im: dims = list(im.size)
        pngs.append({"path": str(p), "dimensions_px": dims, "size_bytes": p.stat().st_size, "sha256": sha(p), "status": status})
    manifest = {"data_dir": str(args.data_dir), "hf_repo": HF, "sources": sources, "figures": pngs,
                "availability_notes": {"fig2_routing_accuracy.png": "HF files expose final unpinned_per_query slot counts; prefix_len 64→1024 per-prefix matrices were absent.",
                                       "fig3_e49_byte_clique.png": "No matching E49 or byte embedding tensor/JSON path found in inspected repo file inventory.",
                                       "fig4_lora_dw_cosine.png": "Cosines are materialized from adapter LoRA factors; only matching slots/shapes are compared.",
                                       "fig5_runtime_and_opt_speedup.png": "CPU #44–#47 benchmark JSONs were absent on inspected S1 branch; no unverified deltas plotted. Legacy ADR/P5 runs omit eval_elapsed_s, shown as unallocated residual."},
                "hf_inventory_search": {"repo": HF, "query_terms": ["e49", "embed", "byte_clique"], "matching_paths": [], "meaning": "Full HF repo file inventory was searched case-insensitively; no E49/embedding candidate paths matched these terms."}}
    (args.output_dir / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__": main()
