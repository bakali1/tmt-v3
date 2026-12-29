#!/usr/bin/env python3
"""S4-11: Real src/tmt3/ MoERouter.proto_assign() MX150 CUDA probe for I-18 & Original I-07.

Part A (I-18):
  Instantiates real frozen tiny tmt3 byte model (FrontEnd + WindowAttn/RoPE)
  and real src/tmt3/moe/router.py MoERouter(mode="proto"). Centers pooled
  hidden states with the training-split mean (zero leakage!), claims slots via
  real host-side `router.proto_assign(..., update=True)` sequentially per domain,
  then evaluates unlabeled `router.proto_assign(..., update=False)` across
  prefix_len in {16, 32, 64, 128, 256, 512, 1024} (3 seeds, cuda:0).
  Reports non-trivial cluster-mapped OOD routing accuracy, collision rate,
  load ratio, dead experts, filled_slots, and cuda:0 latency speedup vs L=1024.

Part B (Original I-07 — upward sim_threshold schedule with reserve_replay_slot=1):
  Tests ideas_draft_nemotron.md:87-93 on real MoERouter.proto_assign() across
  a 3-stage synthetic drift trace (clean -> moderate drift + fw_replay ->
  heavy OOD drift + synth replay; 3 seeds, n_experts=8, reserve_replay_slot=1).
  Compares fixed sim_threshold=0.8125 vs upward schedule (0.75 -> 0.8125 -> 0.88).
  Measures filled_slots (proliferation), non-replay collisions with slot 1,
  replay recall on slot 1, held-out routing purity, and load ratio.

Saves JSON to tools/toy_sims/results/rima_tmt3_i18_i07_probe.json.
Zero edits to src/; zero *.pt/*.npz/*.jsonl blobs; peak VRAM < 512 MiB.
"""
from __future__ import annotations

import json
import platform
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from tmt3.cl import train as cl_train
from tmt3.moe.router import MoERouter, RouterConfig

SEEDS = (0, 1, 2)
D_MODEL = 64
D_FF = 128
N_LAYERS = 2
N_HEADS = 4
WINDOW = 32
PREFIX_LENS = (16, 32, 64, 128, 256, 512, 1024)
DOMAINS = ("prose", "code", "rst_docs", "structured_json")
DOMAIN_PALETTES: list[bytes] = [
    b"The quick brown fox jumps over the lazy dog. Plain English prose reads smoothly.\n",
    b"def compute(x):\n\treturn {k: v * 2 for k, v in x.items()}\n",
    b".. note::\n   This directive documents module behavior.\n   :param x: input value\n",
    b'{"id": 42, "status": "ok", "items": [1, 2, 3], "meta": {"v": 1}}\r\n',
]
CONFOUND_PREFIX = (
    b".. code-block:: json\r\n"
    b"\t{\t\"header\": \"shared\", \"rst\": \".. note::\"\t}\r\n"
)

OUT_PATH = Path(__file__).resolve().parent / "results" / "rima_tmt3_i18_i07_probe.json"


def _build_tiny_tmt3(seed: int, device: torch.device, seq_len: int = 1024):
    sub = dict(
        cl_train.TINY_SUBSTRATE,
        d_model=D_MODEL,
        d_ff=D_FF,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        window=WINDOW,
        seq_len=seq_len,
    )
    cfg = cl_train.build_pretrain_config(substrate=sub, seq_len=seq_len, batch_size=8, precision="fp32", seed=seed)
    return cl_train.build_model(cfg, device=device)


@torch.no_grad()
def _extract_hidden(model, ids: torch.Tensor) -> torch.Tensor:
    h = model.frontend(ids)
    for blk in model.blocks:
        out = blk(h)
        h = out[0] if isinstance(out, tuple) else out
    if hasattr(model, "norm") and model.norm is not None:
        h = model.norm(h)
    return h


def _sample_domain_seq(domain: int, length: int, gen: torch.Generator, confound: bool) -> torch.Tensor:
    palette = DOMAIN_PALETTES[domain]
    plen = len(palette)
    start = int(torch.randint(0, plen, (1,), generator=gen).item())
    buf = bytearray()
    while len(buf) < length:
        buf.extend(palette[start:])
        start = int(torch.randint(0, plen, (1,), generator=gen).item())
    seq = torch.tensor(list(buf[:length]), dtype=torch.long)
    noise_mask = torch.rand(length, generator=gen) < 0.08
    seq = torch.where(noise_mask, torch.randint(32, 126, (length,), generator=gen), seq)
    if confound:
        c_len = min(max(8, int(length * 0.40)), 96)
        cbuf = bytearray()
        while len(cbuf) < c_len:
            cbuf.extend(CONFOUND_PREFIX)
        seq[:c_len] = torch.tensor(list(cbuf[:c_len]), dtype=torch.long)
    return seq


def _agg(rows: list[dict], keys: tuple[str, ...]) -> dict:
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in rows]
        out[k] = {"mean": round(statistics.fmean(vals), 6), "std": round(statistics.pstdev(vals), 6) if len(vals) > 1 else 0.0}
    return out


def run_part_a_i18(device: torch.device) -> dict:
    """Part A: real frozen tiny tmt3 + real MoERouter.proto_assign() across L=16..1024."""
    all_rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = _build_tiny_tmt3(seed, device, seq_len=1024)
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()

        tr_gen = torch.Generator().manual_seed(seed * 1009 + 7)
        tr_seqs, tr_labels = [], []
        for d in range(len(DOMAINS)):
            for _ in range(24):
                tr_seqs.append(_sample_domain_seq(d, 128, tr_gen, confound=False))
                tr_labels.append(d)
        tr_x = torch.stack(tr_seqs).to(device)
        tr_y = tr_labels

        with torch.no_grad():
            h_tr = _extract_hidden(model, tr_x).mean(dim=1)  # [N, D]
            mu = h_tr.mean(dim=0, keepdim=True)
            c_tr = h_tr - mu

        # Use real MoERouter(mode="proto") with host-side proto_assign() per domain.
        router = MoERouter(
            D_MODEL,
            RouterConfig(n_experts=len(DOMAINS), top_k=1, mode="proto", sim_threshold=0.50, ema_beta=0.9),
        ).to(device)
        slot_label_votes: dict[int, Counter] = {i: Counter() for i in range(len(DOMAINS))}
        for d in range(len(DOMAINS)):
            idxs = [i for i, lbl in enumerate(tr_y) if lbl == d]
            sub_h = c_tr[idxs]
            assigned = router.proto_assign(sub_h, update=True, stage=0, step=d).squeeze(-1).cpu().tolist()
            for s in assigned:
                slot_label_votes[int(s)][d] += 1

        # Majority-domain mapping learned strictly from training split (zero eval leakage).
        slot_to_domain = {
            s: (cnt.most_common(1)[0][0] if cnt else s)
            for s, cnt in slot_label_votes.items()
        }
        filled_slots = int(router.proto_filled.sum().item())

        for plen in PREFIX_LENS:
            ev_gen = torch.Generator().manual_seed(seed * 4099 + plen * 13 + 3)
            ev_seqs, ev_labels = [], []
            for d in range(len(DOMAINS)):
                for _ in range(24):
                    ev_seqs.append(_sample_domain_seq(d, plen, ev_gen, confound=True))
                    ev_labels.append(d)
            ev_x = torch.stack(ev_seqs).to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                h_ev = _extract_hidden(model, ev_x).mean(dim=1) - mu
                raw_slots = router.proto_assign(h_ev, update=False, stage=1, step=1).squeeze(-1).cpu().tolist()
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_ms = 1000.0 * (time.perf_counter() - t0) / len(ev_labels)

            mapped = [slot_to_domain[int(s)] for s in raw_slots]
            n = len(ev_labels)
            correct = sum(1 for p, y in zip(mapped, ev_labels) if p == y)
            counts = [raw_slots.count(i) for i in range(len(DOMAINS))]
            load_ratio = max(counts) / (n / len(DOMAINS))
            dead = sum(1 for c in counts if c < 0.005 * n) / len(DOMAINS)
            acc = correct / max(1, n)
            all_rows.append({
                "seed": seed,
                "prefix_len": plen,
                "filled_slots": filled_slots,
                "ood_accuracy": round(acc, 6),
                "collision_rate": round(1.0 - acc, 6),
                "load_ratio": round(load_ratio, 6),
                "dead_expert_fraction": round(dead, 6),
                "latency_ms_per_query": round(lat_ms, 5),
                "slot_counts": counts,
            })

    summary = []
    keys = ("filled_slots", "ood_accuracy", "collision_rate", "load_ratio", "dead_expert_fraction", "latency_ms_per_query")
    for plen in PREFIX_LENS:
        sub = [r for r in all_rows if r["prefix_len"] == plen]
        summary.append({"prefix_len": plen, "n_seeds": len(SEEDS), **_agg(sub, keys)})
    lat_1024 = next(r["latency_ms_per_query"]["mean"] for r in summary if r["prefix_len"] == 1024)
    for r in summary:
        r["speedup_vs_1024"] = round(lat_1024 / max(r["latency_ms_per_query"]["mean"], 1e-9), 3)
    return {"summary": summary, "runs": all_rows}


def run_part_b_original_i07(device: torch.device) -> dict:
    """Part B: Original I-07 upward sim_threshold annealing (reserve_replay_slot=1) on real MoERouter.proto_assign()."""
    schedules = {
        "fixed_08125": (0.8125, 0.8125, 0.8125),
        "upward_075_08125_088": (0.75, 0.8125, 0.88),
    }
    raw_runs = []
    n_experts = 8
    replay_slot = 1

    for sched_name, thrs in schedules.items():
        for seed in SEEDS:
            gen = torch.Generator().manual_seed(seed * 2029 + 11)
            # 6 distinct base domain directions on unit sphere.
            base_dirs = F.normalize(torch.randn(6, D_MODEL, generator=gen), dim=-1).to(device)
            router = MoERouter(
                D_MODEL,
                RouterConfig(
                    n_experts=n_experts,
                    top_k=1,
                    mode="proto",
                    sim_threshold=thrs[0],
                    ema_beta=0.9,
                    reserve_replay_slot=replay_slot,
                    replay_sources=("fw_replay", "synth"),
                ),
            ).to(device)

            non_replay_collisions = 0
            non_replay_total = 0
            replay_hits = 0
            replay_total = 0
            slot_votes: dict[int, Counter] = {i: Counter() for i in range(n_experts)}
            slot_counts = [0] * n_experts
            eval_keys, eval_labels = [], []

            # 3-stage drift trace: clean -> moderate drift + fw_replay -> heavy OOD drift + synth.
            for stage_idx, thr in enumerate(thrs):
                from dataclasses import replace as _dc_replace
                router.config = _dc_replace(router.config, sim_threshold=float(thr))
                noise_scale = (0.18, 0.34, 0.52)[stage_idx]
                active_domains = (3, 5, 6)[stage_idx]
                replay_src = ("none", "fw_replay", "synth")[stage_idx]

                for step in range(40):
                    if stage_idx > 0 and step % 5 == 0:
                        # Replay document -> must land in reserved replay_slot=1.
                        d = int(step % 3)
                        k = F.normalize(base_dirs[d] + torch.randn(D_MODEL, generator=gen).to(device) * 0.15, dim=-1).unsqueeze(0)
                        s = int(router.proto_assign(k, update=True, stage=stage_idx, step=step, source=replay_src).item())
                        replay_total += 1
                        if s == replay_slot:
                            replay_hits += 1
                        slot_counts[s] += 1
                    else:
                        d = int(torch.randint(0, active_domains, (1,), generator=gen).item())
                        k = F.normalize(base_dirs[d] + torch.randn(D_MODEL, generator=gen).to(device) * noise_scale, dim=-1).unsqueeze(0)
                        s = int(router.proto_assign(k, update=True, stage=stage_idx, step=step, source="domain").item())
                        non_replay_total += 1
                        if s == replay_slot:
                            non_replay_collisions += 1
                        slot_votes[s][d] += 1
                        slot_counts[s] += 1

            # Held-out evaluation purity (update=False, zero leakage).
            ev_gen = torch.Generator().manual_seed(seed * 8191 + 29)
            correct_purity = 0
            ev_total = 0
            ev_counts = [0] * n_experts
            for d in range(6):
                ek = F.normalize(base_dirs[d].unsqueeze(0) + torch.randn(24, D_MODEL, generator=ev_gen).to(device) * 0.30, dim=-1)
                assigned = router.proto_assign(ek, update=False, stage=3, step=0, source="domain").squeeze(-1).cpu().tolist()
                for s in assigned:
                    ev_counts[int(s)] += 1
                    maj = slot_votes[int(s)].most_common(1)[0][0] if slot_votes[int(s)] else -1
                    if maj == d:
                        correct_purity += 1
                    ev_total += 1

            filled_slots = int(router.proto_filled.sum().item())
            mean_load = sum(slot_counts) / n_experts
            load_ratio = max(slot_counts) / mean_load if mean_load > 0 else float("inf")
            raw_runs.append({
                "schedule": sched_name,
                "seed": seed,
                "filled_slots": filled_slots,
                "non_replay_collisions": round(non_replay_collisions / max(1, non_replay_total), 6),
                "replay_recall": round(replay_hits / max(1, replay_total), 6),
                "routing_purity": round(correct_purity / max(1, ev_total), 6),
                "load_ratio": round(load_ratio, 6),
                "slot_counts": slot_counts,
            })

    summary = []
    keys = ("filled_slots", "non_replay_collisions", "replay_recall", "routing_purity", "load_ratio")
    for sched_name in schedules:
        sub = [r for r in raw_runs if r["schedule"] == sched_name]
        summary.append({"schedule": sched_name, "n_seeds": len(SEEDS), **_agg(sub, keys)})
    return {"summary": summary, "runs": raw_runs}


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    part_a = run_part_a_i18(device)
    part_b = run_part_b_original_i07(device)
    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    wall = round(time.perf_counter() - t0, 3)

    if device.type == "cuda":
        assert peak_vram_mib < 512.0, f"Peak VRAM {peak_vram_mib} MiB exceeded 512 MiB cap"

    payload = {
        "schema_version": 1,
        "simulation": "rima_tmt3_i18_i07_probe",
        "method": "Real src/tmt3 MoERouter.proto_assign() on MX150 cuda:0: Part A (I-18 centered prefix sweep L=16..1024) + Part B (Original I-07 upward sim_threshold 0.75->0.8125->0.88 vs fixed 0.8125 with reserve_replay_slot=1).",
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "gpu_name": gpu_name,
            "peak_vram_mib": peak_vram_mib,
            "platform": platform.platform(),
            "wall_time_s": wall,
        },
        "part_a_i18_proto_assign": part_a,
        "part_b_original_i07_upward": part_b,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"out": str(OUT_PATH), "device": str(device), "gpu": gpu_name, "peak_vram_mib": peak_vram_mib, "wall_time_s": wall}, indent=2))


if __name__ == "__main__":
    main()
