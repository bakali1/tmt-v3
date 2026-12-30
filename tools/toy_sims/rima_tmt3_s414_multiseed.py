#!/usr/bin/env python3
"""S4-14: 5-seed ablation & boundary probe on real src/tmt3/ MX150 cuda:0.

Probe 1 (I-21 + I-16):
  5 seeds (0..4) x 4 arms (baseline, i21_only, i16_only, i21_plus_i16) at
  0.26% and 0.50% rare-byte prevalence on real tmt3 FrontEnd + WindowAttn/RoPE
  blocks (fp32, cuda:0, E49 cone init cos >= 0.99990). Reports mean +- std &
  paired seed diffs vs baseline for rare_ce_delta, worst_e49_byte_ce_delta,
  common_ce_delta, and final_cone_cos_min.

Probe 2 (I-18):
  5 seeds (0..4) x L in {128, 256, 384, 512, 768, 1024} using real host-side
  `MoERouter.proto_assign()` (all 4/4 slots filled, zero eval leakage!).
  Reports mean +- std OOD accuracy, collision rate, load ratio, dead experts,
  latency (ms/query), and speedup vs L=1024.

Saves JSON to tools/toy_sims/results/rima_tmt3_s414_multiseed.json.
Zero edits to src/; zero *.pt/*.npz/*.jsonl blobs; peak VRAM < 512 MiB.
"""
from __future__ import annotations

import json
import math
import platform
import statistics
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from tmt3.cl import train as cl_train
from tmt3.moe.router import MoERouter, RouterConfig

SEEDS = (0, 1, 2, 3, 4)
VOCAB_SIZE = 256
D_MODEL = 64
D_FF = 128
N_LAYERS = 2
N_HEADS = 4
WINDOW = 32
PREFIX_LENS = (128, 256, 384, 512, 768, 1024)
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

E49_BYTES = (0x7B, 0x09, 0x0D)  # '{', '\t', '\r'
COMMON_BYTES = tuple(range(ord("a"), ord("z") + 1)) + (ord(" "), ord("."), ord(","), ord("\n"))
INIT_E49_NORM = 4.08
INIT_COMMON_NORM = 1.65
CONE_NOISE_SCALE = 0.0068
ANCHOR_LAMBDA = 2.0
I16_MAX_WEIGHT = 4.0
SPIKES = (0.0026, 0.0050)
ARMS = ("baseline", "i21_only", "i16_only", "i21_plus_i16")

OUT_PATH = Path(__file__).resolve().parent / "results" / "rima_tmt3_s414_multiseed.json"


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


def _extract_hidden(model, ids: torch.Tensor) -> torch.Tensor:
    h = model.frontend.embed(ids) if hasattr(model.frontend, "embed") else model.frontend(ids)
    for blk in model.blocks:
        out = blk(h)
        h = out[0] if isinstance(out, tuple) else out
    if hasattr(model, "norm") and model.norm is not None:
        h = model.norm(h)
    return h


def _pairwise_cosines(rows: torch.Tensor) -> list[float]:
    n = F.normalize(rows.detach().float(), dim=-1)
    c = n @ n.T
    return [float(c[i, j].item()) for i in range(c.shape[0]) for j in range(i + 1, c.shape[0])]


def _init_e49_cone(weight: torch.Tensor, gen: torch.Generator) -> list[float]:
    with torch.no_grad():
        raw = F.normalize(torch.randn(weight.shape, generator=gen, dtype=torch.float32), dim=-1) * INIT_COMMON_NORM
        weight.copy_(raw.to(weight.device, dtype=weight.dtype))
        base_dir = F.normalize(torch.randn(weight.shape[1], generator=gen, dtype=torch.float32), dim=-1)
        for idx in E49_BYTES:
            jit = torch.randn(weight.shape[1], generator=gen, dtype=torch.float32)
            jit = jit - (jit @ base_dir) * base_dir
            jit = F.normalize(jit, dim=-1) * CONE_NOISE_SCALE
            vec = F.normalize(base_dir + jit, dim=-1) * INIT_E49_NORM
            weight[idx].copy_(vec.to(weight.device, dtype=weight.dtype))
    cos = _pairwise_cosines(weight[list(E49_BYTES)])
    assert min(cos) >= 0.99990, f"Cone cosine too low: {cos}"
    return cos


def _make_e49_batch(bs: int, seq_len: int, spike: float, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    common_t = torch.tensor(COMMON_BYTES, dtype=torch.long)
    e49_t = torch.tensor(E49_BYTES, dtype=torch.long)
    is_rare = torch.rand(bs, seq_len, generator=gen) < spike
    c_idx = torch.randint(0, len(COMMON_BYTES), (bs, seq_len), generator=gen)
    r_idx = torch.randint(0, len(E49_BYTES), (bs, seq_len), generator=gen)
    return torch.where(is_rare, e49_t[r_idx], common_t[c_idx]).to(device)


@torch.no_grad()
def _eval_e49_ce(model, batches: list[torch.Tensor]) -> dict:
    model.eval()
    rare_sum = common_sum = 0.0
    rare_cnt = common_cnt = 0
    per_e49 = {b: [0.0, 0] for b in E49_BYTES}
    for seq in batches:
        h = _extract_hidden(model, seq[:, :-1])
        logits = F.linear(h, model.frontend.embedding.weight)
        tgt = seq[:, 1:].reshape(-1)
        losses = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt, reduction="none")
        is_common = torch.ones_like(tgt, dtype=torch.bool)
        for b in E49_BYTES:
            m = tgt == b
            c = int(m.sum().item())
            if c > 0:
                s = float(losses[m].sum().item())
                per_e49[b][0] += s
                per_e49[b][1] += c
                rare_sum += s
                rare_cnt += c
            is_common &= tgt != b
        cc = int(is_common.sum().item())
        if cc > 0:
            common_sum += float(losses[is_common].sum().item())
            common_cnt += cc
    return {
        "rare_ce": rare_sum / max(1, rare_cnt),
        "common_ce": common_sum / max(1, common_cnt),
        "per_e49": {b: per_e49[b][0] / max(1, per_e49[b][1]) for b in E49_BYTES},
    }


def _agg(vals: list[float]) -> dict:
    return {
        "mean": round(statistics.fmean(vals), 6),
        "std": round(statistics.pstdev(vals), 6) if len(vals) > 1 else 0.0,
    }


def run_probe1_i21_i16(device: torch.device) -> dict:
    raw_runs = []
    for spike in SPIKES:
        for seed in SEEDS:
            seed_rows = {}
            for arm in ARMS:
                torch.manual_seed(seed)
                gen = torch.Generator().manual_seed(seed * 1009 + int(spike * 10000) + 17)
                model = _build_tiny_tmt3(seed, device, seq_len=48)
                init_cos = _init_e49_cone(model.frontend.embedding.weight, gen)
                e49_idx = torch.tensor(E49_BYTES, device=device, dtype=torch.long)
                init_e49 = model.frontend.embedding.weight.index_select(0, e49_idx).detach().clone()

                eval_gen = torch.Generator().manual_seed(seed * 31337 + 99)
                eval_batches = [_make_e49_batch(16, 48, 0.05, eval_gen, device) for _ in range(8)]
                base_m = _eval_e49_ce(model, eval_batches)

                weights = torch.ones(VOCAB_SIZE, device=device)
                if arm in ("i16_only", "i21_plus_i16"):
                    inv_w = min(I16_MAX_WEIGHT, max(1.5, math.sqrt((1.0 - spike) / max(spike, 1e-4))))
                    for b in E49_BYTES:
                        weights[b] = inv_w

                opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
                tr_gen = torch.Generator().manual_seed(seed * 7919 + int(spike * 10000) + 42)
                model.train()
                for _ in range(60):
                    seq = _make_e49_batch(16, 48, spike, tr_gen, device)
                    opt.zero_grad(set_to_none=True)
                    h = _extract_hidden(model, seq[:, :-1])
                    logits = F.linear(h, model.frontend.embedding.weight)
                    loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), seq[:, 1:].reshape(-1), weight=weights)
                    if arm in ("i21_only", "i21_plus_i16"):
                        cur_e49 = model.frontend.embedding.weight.index_select(0, e49_idx)
                        loss = loss + ANCHOR_LAMBDA * F.mse_loss(cur_e49, init_e49)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                post_m = _eval_e49_ce(model, eval_batches)
                fin_e49 = model.frontend.embedding.weight.index_select(0, e49_idx).detach()
                fin_cos = _pairwise_cosines(fin_e49)
                e49_deltas = [post_m["per_e49"][b] - base_m["per_e49"][b] for b in E49_BYTES]
                row = {
                    "spike": spike,
                    "seed": seed,
                    "arm": arm,
                    "rare_ce_delta": round(post_m["rare_ce"] - base_m["rare_ce"], 6),
                    "common_ce_delta": round(post_m["common_ce"] - base_m["common_ce"], 6),
                    "worst_e49_byte_ce_delta": round(max(e49_deltas), 6),
                    "initial_cone_cos_min": round(min(init_cos), 8),
                    "final_cone_cos_min": round(min(fin_cos), 8),
                }
                seed_rows[arm] = row
                raw_runs.append(row)

            # Attach paired seed diffs vs baseline for reporting convenience.
            b = seed_rows["baseline"]
            for arm in ("i21_only", "i16_only", "i21_plus_i16"):
                seed_rows[arm]["paired_rare_vs_baseline"] = round(seed_rows[arm]["rare_ce_delta"] - b["rare_ce_delta"], 6)
                seed_rows[arm]["paired_worst_vs_baseline"] = round(seed_rows[arm]["worst_e49_byte_ce_delta"] - b["worst_e49_byte_ce_delta"], 6)
                seed_rows[arm]["paired_common_vs_baseline"] = round(seed_rows[arm]["common_ce_delta"] - b["common_ce_delta"], 6)

    summary = []
    for spike in SPIKES:
        for arm in ARMS:
            sub = [r for r in raw_runs if r["spike"] == spike and r["arm"] == arm]
            rec = {
                "spike": spike,
                "arm": arm,
                "n_seeds": len(SEEDS),
                "rare_ce_delta": _agg([r["rare_ce_delta"] for r in sub]),
                "common_ce_delta": _agg([r["common_ce_delta"] for r in sub]),
                "worst_e49_byte_ce_delta": _agg([r["worst_e49_byte_ce_delta"] for r in sub]),
                "initial_cone_cos_min": _agg([r["initial_cone_cos_min"] for r in sub]),
                "final_cone_cos_min": _agg([r["final_cone_cos_min"] for r in sub]),
            }
            if arm != "baseline":
                rec["paired_rare_vs_baseline"] = _agg([r["paired_rare_vs_baseline"] for r in sub])
                rec["paired_worst_vs_baseline"] = _agg([r["paired_worst_vs_baseline"] for r in sub])
                rec["paired_common_vs_baseline"] = _agg([r["paired_common_vs_baseline"] for r in sub])
            summary.append(rec)
    return {"summary": summary, "runs": raw_runs}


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


def run_probe2_i18_boundary(device: torch.device) -> dict:
    raw_runs = []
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
        with torch.no_grad():
            h_tr = _extract_hidden(model, tr_x).mean(dim=1)
            mu = h_tr.mean(dim=0, keepdim=True)
            c_tr = h_tr - mu

        router = MoERouter(
            D_MODEL,
            RouterConfig(n_experts=len(DOMAINS), top_k=1, mode="proto", sim_threshold=0.50, ema_beta=0.9),
        ).to(device)
        slot_votes: dict[int, Counter] = {i: Counter() for i in range(len(DOMAINS))}
        for d in range(len(DOMAINS)):
            idxs = [i for i, lbl in enumerate(tr_labels) if lbl == d]
            assigned = router.proto_assign(c_tr[idxs], update=True, stage=0, step=d).squeeze(-1).cpu().tolist()
            for s in assigned:
                slot_votes[int(s)][d] += 1
        slot_to_domain = {s: (cnt.most_common(1)[0][0] if cnt else s) for s, cnt in slot_votes.items()}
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
            raw_runs.append({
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
    for plen in PREFIX_LENS:
        sub = [r for r in raw_runs if r["prefix_len"] == plen]
        summary.append({
            "prefix_len": plen,
            "n_seeds": len(SEEDS),
            "filled_slots": _agg([r["filled_slots"] for r in sub]),
            "ood_accuracy": _agg([r["ood_accuracy"] for r in sub]),
            "collision_rate": _agg([r["collision_rate"] for r in sub]),
            "load_ratio": _agg([r["load_ratio"] for r in sub]),
            "dead_expert_fraction": _agg([r["dead_expert_fraction"] for r in sub]),
            "latency_ms_per_query": _agg([r["latency_ms_per_query"] for r in sub]),
        })
    lat_1024 = next(r["latency_ms_per_query"]["mean"] for r in summary if r["prefix_len"] == 1024)
    for r in summary:
        r["speedup_vs_1024"] = round(lat_1024 / max(r["latency_ms_per_query"]["mean"], 1e-9), 3)
    return {"summary": summary, "runs": raw_runs}


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    probe1 = run_probe1_i21_i16(device)
    probe2 = run_probe2_i18_boundary(device)
    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    wall = round(time.perf_counter() - t0, 3)

    if device.type == "cuda":
        assert peak_vram_mib < 512.0, f"Peak VRAM {peak_vram_mib} MiB exceeded 512 MiB cap"

    payload = {
        "schema_version": 1,
        "simulation": "rima_tmt3_s414_multiseed",
        "method": "S4-14 5-seed ablation (I-21+I-16 @ 0.26%/0.50% fp32) + 5-seed I-18 L boundary curve (L=128..1024, real MoERouter.proto_assign()) on rima MX150 cuda:0.",
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "gpu_name": gpu_name,
            "peak_vram_mib": peak_vram_mib,
            "platform": platform.platform(),
            "wall_time_s": wall,
        },
        "probe1_i21_i16_5seed": probe1,
        "probe2_i18_boundary_5seed": probe2,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"out": str(OUT_PATH), "device": str(device), "gpu": gpu_name, "peak_vram_mib": peak_vram_mib, "wall_time_s": wall}, indent=2))


if __name__ == "__main__":
    main()
