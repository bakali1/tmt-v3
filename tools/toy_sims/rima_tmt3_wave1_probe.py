#!/usr/bin/env python3
"""S4-10: Real src/tmt3/ tiny-model MX150 sm_61 CUDA validation of Wave-1 survivors.

Validates BOTH surviving Wave-1 hypotheses on the actual tmt-v3 architecture
(FrontEnd + WindowAttn/RoPE blocks + MoERouter) running on cuda:0:
  - Probe A (I-18):   Real tmt3 frozen tiny byte model + real MoERouter(mode="proto")
                      sweeping prefix_len in {16, 32, 64, 128, 256, 512, 1024}
                      under adversarial RST/code-like OOD prefix confounds.
                      Measures OOD acc, collision rate, load ratio, dead experts,
                      and real cuda:0 routing latency (ms/query) + speedup vs L=1024.
  - Probe B (I-21+I-16): Real tmt3 tiny model FrontEnd initialized with exact
                         E49 byte trio (0x7b '{', 0x09 '\\t', 0x0d '\\r') pairwise
                         cosine cone 0.99995-0.99996 (matching anchor 3003b015...).
                         Runs continual AdamW training on cuda:0 (fp32 + fp16-amp)
                         across 3 seeds comparing unconstrained, I-21 anchor,
                         I-16 capped inverse-freq calib, and I-21+I-16 combined
                         at 0.26% and 10% rare-byte prevalence.

Saves JSON to tools/toy_sims/results/rima_tmt3_wave1_probe.json.
Zero edits to src/; zero *.pt/*.npz/*.jsonl blobs; peak VRAM < 512 MiB.
"""
from __future__ import annotations

import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from tmt3.cl import train as cl_train
from tmt3.moe.router import MoERouter, RouterConfig

SEEDS = (0, 1, 2)
VOCAB_SIZE = 256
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

E49_BYTES = (0x7B, 0x09, 0x0D)  # '{', '\t', '\r'
COMMON_BYTES = tuple(range(ord("a"), ord("z") + 1)) + (ord(" "), ord("."), ord(","), ord("\n"))
INIT_E49_NORM = 4.08
INIT_COMMON_NORM = 1.65
CONE_NOISE_SCALE = 0.0068  # targets pairwise cosine ~0.99995-0.99996
ANCHOR_LAMBDA = 2.0
I16_MAX_WEIGHT = 4.0
SPIKES = (0.0026, 0.10)
ARMS = ("unconstrained", "i21_anchor", "i16_calib", "i21_plus_i16")

OUT_PATH = Path(__file__).resolve().parent / "results" / "rima_tmt3_wave1_probe.json"


def _build_tiny_tmt3(seed: int, device: torch.device, seq_len: int = 1024, precision: str = "fp32"):
    sub = dict(
        cl_train.TINY_SUBSTRATE,
        d_model=D_MODEL,
        d_ff=D_FF,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        window=WINDOW,
        seq_len=seq_len,
    )
    cfg = cl_train.build_pretrain_config(substrate=sub, seq_len=seq_len, batch_size=8, precision=precision, seed=seed)
    return cl_train.build_model(cfg, device=device)


def _extract_hidden(model, ids: torch.Tensor) -> torch.Tensor:
    """Run real tmt3 forward blocks (no grad) and return final hidden states [B, T, D]."""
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


def _pairwise_cosines(rows: torch.Tensor) -> list[float]:
    n = F.normalize(rows.detach().float(), dim=-1)
    c = n @ n.T
    return [float(c[i, j].item()) for i in range(c.shape[0]) for j in range(i + 1, c.shape[0])]


def _init_e49_cone(weight: torch.Tensor, gen: torch.Generator) -> list[float]:
    with torch.no_grad():
        raw = torch.randn(weight.shape, generator=gen, dtype=torch.float32)
        raw = F.normalize(raw, dim=-1) * INIT_COMMON_NORM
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
def _eval_e49_ce(model, batches: list[torch.Tensor]) -> dict[str, float]:
    model.eval()
    rare_sum = common_sum = 0.0
    rare_cnt = common_cnt = 0
    per_e49 = {b: [0.0, 0] for b in E49_BYTES}
    for seq in batches:
        h = _extract_hidden(model, seq[:, :-1])
        logits = model.frontend.project(h) if hasattr(model.frontend, "project") else F.linear(h, model.frontend.embedding.weight)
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


def _agg(rows: list[dict], keys: tuple[str, ...]) -> dict:
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in rows]
        out[k] = {"mean": round(statistics.fmean(vals), 6), "std": round(statistics.pstdev(vals), 6) if len(vals) > 1 else 0.0}
    return out


def run_probe_a(device: torch.device) -> dict:
    """Probe A (I-18): real frozen tiny tmt3 (RoPE + WindowAttn) + real MoERouter(mode='proto')."""
    all_rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = _build_tiny_tmt3(seed, device, seq_len=1024, precision="fp32")
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()

        # Fit real tmt3 MoERouter(mode="proto") on clean L=128 training windows (zero leakage).
        tr_gen = torch.Generator().manual_seed(seed * 1009 + 7)
        router = MoERouter(D_MODEL, RouterConfig(n_experts=len(DOMAINS), top_k=1, mode="proto", sim_threshold=0.0, ema_beta=0.9)).to(device)
        tr_seqs, tr_labels = [], []
        for d in range(len(DOMAINS)):
            for _ in range(24):
                tr_seqs.append(_sample_domain_seq(d, 128, tr_gen, confound=False))
                tr_labels.append(d)
        tr_x = torch.stack(tr_seqs).to(device)
        tr_y = torch.tensor(tr_labels, dtype=torch.long, device=device)
        with torch.no_grad():
            h_tr = _extract_hidden(model, tr_x).mean(dim=1)
            router.train()
            router.route(h_tr, labels=tr_y, step=0)
            router.eval()

        for plen in PREFIX_LENS:
            ev_gen = torch.Generator().manual_seed(seed * 4099 + plen * 13 + 3)
            ev_seqs, ev_labels = [], []
            for d in range(len(DOMAINS)):
                for _ in range(24):
                    ev_seqs.append(_sample_domain_seq(d, plen, ev_gen, confound=True))
                    ev_labels.append(d)
            ev_x = torch.stack(ev_seqs).to(device)
            ev_y = torch.tensor(ev_labels, dtype=torch.long, device=device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                h_ev = _extract_hidden(model, ev_x).mean(dim=1)
                ro = router.route(h_ev, step=1)
                preds = ro.expert_indices[:, 0].detach().cpu().tolist()
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_ms = 1000.0 * (time.perf_counter() - t0) / len(ev_labels)

            labels_l = ev_y.cpu().tolist()
            n = len(labels_l)
            correct = sum(1 for p, y in zip(preds, labels_l) if p == y)
            counts = [preds.count(i) for i in range(len(DOMAINS))]
            load_ratio = max(counts) / (n / len(DOMAINS))
            dead = sum(1 for c in counts if c < 0.005 * n) / len(DOMAINS)
            acc = correct / max(1, n)
            all_rows.append({
                "seed": seed,
                "prefix_len": plen,
                "ood_accuracy": round(acc, 6),
                "collision_rate": round(1.0 - acc, 6),
                "load_ratio": round(load_ratio, 6),
                "dead_expert_fraction": round(dead, 6),
                "latency_ms_per_query": round(lat_ms, 5),
            })

    summary = []
    keys = ("ood_accuracy", "collision_rate", "load_ratio", "dead_expert_fraction", "latency_ms_per_query")
    for plen in PREFIX_LENS:
        sub = [r for r in all_rows if r["prefix_len"] == plen]
        summary.append({"prefix_len": plen, "n_seeds": len(SEEDS), **_agg(sub, keys)})
    lat_1024 = next(r["latency_ms_per_query"]["mean"] for r in summary if r["prefix_len"] == 1024)
    for r in summary:
        r["speedup_vs_1024"] = round(lat_1024 / max(r["latency_ms_per_query"]["mean"], 1e-9), 3)
    return {"summary": summary, "runs": all_rows}


def run_probe_b(device: torch.device, precision: str = "fp32") -> dict:
    """Probe B (I-21 + I-16): real tiny tmt3 FrontEnd with E49 cone 0.99995-0.99996 on cuda:0."""
    raw_runs = []
    use_amp = (precision == "fp16-amp" and device.type == "cuda")
    for spike in SPIKES:
        for arm in ARMS:
            for seed in SEEDS:
                torch.manual_seed(seed)
                gen = torch.Generator().manual_seed(seed * 1009 + int(spike * 10000) + 17)
                model = _build_tiny_tmt3(seed, device, seq_len=48, precision=precision)
                init_cos = _init_e49_cone(model.frontend.embedding.weight, gen)
                e49_idx = torch.tensor(E49_BYTES, device=device, dtype=torch.long)
                init_e49 = model.frontend.embedding.weight.index_select(0, e49_idx).detach().clone()
                init_norm = float(init_e49.float().norm(dim=-1).mean().item())

                eval_gen = torch.Generator().manual_seed(seed * 31337 + 99)
                eval_batches = [_make_e49_batch(16, 48, max(spike, 0.05), eval_gen, device) for _ in range(8)]
                base_m = _eval_e49_ce(model, eval_batches)

                weights = torch.ones(VOCAB_SIZE, device=device)
                if arm in ("i16_calib", "i21_plus_i16"):
                    inv_w = min(I16_MAX_WEIGHT, max(1.5, math.sqrt((1.0 - spike) / max(spike, 1e-4))))
                    for b in E49_BYTES:
                        weights[b] = inv_w

                opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
                scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None
                tr_gen = torch.Generator().manual_seed(seed * 7919 + int(spike * 10000) + 42)
                model.train()
                for _ in range(60):
                    seq = _make_e49_batch(16, 48, spike, tr_gen, device)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        h = _extract_hidden(model, seq[:, :-1])
                        logits = model.frontend.project(h) if hasattr(model.frontend, "project") else F.linear(h, model.frontend.embedding.weight)
                        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), seq[:, 1:].reshape(-1), weight=weights)
                        if arm in ("i21_anchor", "i21_plus_i16"):
                            cur_e49 = model.frontend.embedding.weight.index_select(0, e49_idx)
                            loss = loss + ANCHOR_LAMBDA * F.mse_loss(cur_e49, init_e49)
                    if use_amp and scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()

                post_m = _eval_e49_ce(model, eval_batches)
                fin_e49 = model.frontend.embedding.weight.index_select(0, e49_idx).detach()
                fin_cos = _pairwise_cosines(fin_e49)
                fin_norm = float(fin_e49.float().norm(dim=-1).mean().item())
                e49_deltas = [post_m["per_e49"][b] - base_m["per_e49"][b] for b in E49_BYTES]
                raw_runs.append({
                    "precision": precision,
                    "seed": seed,
                    "spike": spike,
                    "arm": arm,
                    "rare_ce_delta": round(post_m["rare_ce"] - base_m["rare_ce"], 6),
                    "common_ce_delta": round(post_m["common_ce"] - base_m["common_ce"], 6),
                    "worst_e49_byte_ce_delta": round(max(e49_deltas), 6),
                    "initial_cone_cos_min": round(min(init_cos), 8),
                    "final_cone_cos_min": round(min(fin_cos), 8),
                    "cone_norm_drift": round(fin_norm - init_norm, 6),
                })

    summary = []
    keys = ("rare_ce_delta", "common_ce_delta", "worst_e49_byte_ce_delta", "initial_cone_cos_min", "final_cone_cos_min", "cone_norm_drift")
    for spike in SPIKES:
        for arm in ARMS:
            sub = [r for r in raw_runs if r["spike"] == spike and r["arm"] == arm]
            summary.append({"precision": precision, "spike": spike, "arm": arm, "n_seeds": len(SEEDS), **_agg(sub, keys)})
    return {"summary": summary, "runs": raw_runs}


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    probe_a = run_probe_a(device)
    probe_b_fp32 = run_probe_b(device, precision="fp32")
    probe_b_amp = run_probe_b(device, precision="fp16-amp") if device.type == "cuda" else None
    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    wall = round(time.perf_counter() - t0, 3)

    if device.type == "cuda":
        assert peak_vram_mib < 512.0, f"Peak VRAM {peak_vram_mib} MiB exceeded 512 MiB cap"

    payload = {
        "schema_version": 1,
        "simulation": "rima_tmt3_wave1_probe",
        "method": "Real src/tmt3 tiny model (FrontEnd + WindowAttn/RoPE + MoERouter mode=proto) validated on cuda:0 across 3 seeds.",
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "gpu_name": gpu_name,
            "peak_vram_mib": peak_vram_mib,
            "platform": platform.platform(),
            "wall_time_s": wall,
        },
        "probe_a_i18_tmt3_router": probe_a,
        "probe_b_i21_i16_fp32": probe_b_fp32,
        "probe_b_i21_i16_fp16_amp": probe_b_amp,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"out": str(OUT_PATH), "device": str(device), "gpu": gpu_name, "peak_vram_mib": peak_vram_mib, "wall_time_s": wall}, indent=2))


if __name__ == "__main__":
    main()
