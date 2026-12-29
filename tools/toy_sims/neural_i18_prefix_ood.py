#!/usr/bin/env python3
"""Real PyTorch byte-sequence encoder + centered L6 prototype router simulation (I-18).

Builds a tiny PyTorch byte encoder ([256, 32] embedding + sinusoidal positional
encoding + 2-layer TransformerEncoder producing L6-like hidden states) trained
briefly with real AdamW on clean sequences across 4 distinct byte domains:
  0: prose
  1: code
  2: rst_docs
  3: structured_json

Fits a centered L6 prototype router on clean training embeddings (zero leakage).
Evaluates on held-out sequences with adversarial RST/code-like OOD prefix
confounds (shared boilerplate headers, RST directives, repeated '{', '\\t', '\\r',
indentation prepended before true domain body) across prefix lengths
L in {16, 32, 64, 128, 256, 512, 1024} comparing 4 real routing rules:
  - single_window_mean
  - multi_anchor
  - trimmed_mean
  - margin_gated

Saves empirical JSON to tools/toy_sims/results/neural_i18_prefix_ood.json.
"""
from __future__ import annotations

import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 256
D_MODEL = 32
MAX_LEN = 1024
DOMAINS = ("prose", "code", "rst_docs", "structured_json")
PREFIX_LENS = (16, 32, 64, 128, 256, 512, 1024)
RULES = ("single_window_mean", "multi_anchor", "trimmed_mean", "margin_gated")
SEEDS = (0, 1, 2)
TRAIN_PER_DOMAIN = 48
EVAL_PER_DOMAIN = 32
TRAIN_STEPS = 45
LR = 5e-3
MARGIN_THRESHOLD = 0.08

DOMAIN_PALETTES: list[bytes] = [
    b"The quick brown fox jumps over the lazy dog. Plain English prose reads smoothly.\n",
    b"def compute(x):\n\treturn {k: v * 2 for k, v in x.items()}\n",
    b".. note::\n   This directive documents module behavior.\n   :param x: input value\n",
    b'{"id": 42, "status": "ok", "items": [1, 2, 3], "meta": {"v": 1}}\r\n',
]
# Adversarial shared prefix mimicking T1 slice-#1 RST/code boilerplate collision.
CONFOUND_PREFIX = (
    b".. code-block:: json\r\n"
    b"\t{\t\"header\": \"shared\", \"rst\": \".. note::\"\t}\r\n"
)

OUT_PATH = Path(__file__).resolve().parent / "results" / "neural_i18_prefix_ood.json"


def _sample_domain_seq(domain: int, length: int, gen: torch.Generator, confound: bool) -> torch.Tensor:
    palette = DOMAIN_PALETTES[domain]
    plen = len(palette)
    # Build noisy byte sequence drawn from domain palette with random offsets and rare mutations.
    start = int(torch.randint(0, plen, (1,), generator=gen).item())
    buf = bytearray()
    while len(buf) < length:
        buf.extend(palette[start:])
        start = int(torch.randint(0, plen, (1,), generator=gen).item())
    buf = buf[:length]
    seq = torch.tensor(list(buf), dtype=torch.long)
    # Light 8% byte noise so train and eval aren't verbatim copies.
    noise_mask = torch.rand(length, generator=gen) < 0.08
    noise_bytes = torch.randint(32, 126, (length,), generator=gen)
    seq = torch.where(noise_mask, noise_bytes, seq)

    if confound:
        # Inject misleading RST/code-like prefix over first ~min(40%, 96 bytes) mimicking T1 collision.
        c_len = min(max(8, int(length * 0.40)), 96)
        cbuf = bytearray()
        while len(cbuf) < c_len:
            cbuf.extend(CONFOUND_PREFIX)
        seq[:c_len] = torch.tensor(list(cbuf[:c_len]), dtype=torch.long)
    return seq


def _sinusoidal_pos(length: int, d_model: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(length, d_model, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class TinyByteEncoder(nn.Module):
    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = D_MODEL):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.ln_l6 = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, len(DOMAINS))

    def encode_tokens(self, x: torch.Tensor) -> torch.Tensor:
        _, t = x.shape
        h = self.embed(x) + _sinusoidal_pos(t, D_MODEL, x.device).unsqueeze(0)
        return self.ln_l6(self.encoder(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encode_tokens(x)
        return self.head(h.mean(dim=1))


def _route_hidden(
    h_seq: torch.Tensor,
    mu: torch.Tensor,
    protos: torch.Tensor,
    rule: str,
) -> tuple[int, float]:
    """Return (predicted_domain, top1_minus_top2_margin) for one [T, D] hidden sequence."""
    t = h_seq.shape[0]
    if rule == "single_window_mean":
        vec = h_seq.mean(dim=0) - mu
        sims = F.cosine_similarity(vec.unsqueeze(0), protos, dim=-1)
    elif rule == "multi_anchor":
        n_win = min(4, max(1, t // 8))
        chunks = torch.chunk(h_seq, n_win, dim=0)
        sim_sum = torch.zeros(protos.shape[0], device=h_seq.device)
        for ch in chunks:
            v = ch.mean(dim=0) - mu
            sim_sum = sim_sum + F.cosine_similarity(v.unsqueeze(0), protos, dim=-1)
        sims = sim_sum / n_win
    elif rule == "trimmed_mean":
        # Drop highest-norm 20% outlier/boilerplate positions before pooling.
        centered = h_seq - mu.unsqueeze(0)
        norms = centered.norm(dim=-1)
        keep = max(1, int(math.ceil(0.8 * t)))
        idx = torch.topk(norms, k=keep, largest=False).indices
        vec = centered.index_select(0, idx).mean(dim=0)
        sims = F.cosine_similarity(vec.unsqueeze(0), protos, dim=-1)
    elif rule == "margin_gated":
        vec = h_seq.mean(dim=0) - mu
        sims_single = F.cosine_similarity(vec.unsqueeze(0), protos, dim=-1)
        top2 = torch.topk(sims_single, k=2).values
        margin = float((top2[0] - top2[1]).item())
        if margin >= MARGIN_THRESHOLD:
            return int(sims_single.argmax().item()), margin
        # Low-margin fallback: tail-weighted anchor to escape misleading prefix headers.
        tail = h_seq[t // 2 :] if t >= 2 else h_seq
        v_tail = tail.mean(dim=0) - mu
        sims = F.cosine_similarity(v_tail.unsqueeze(0), protos, dim=-1)
        top2 = torch.topk(sims, k=2).values
        return int(sims.argmax().item()), float((top2[0] - top2[1]).item())
    else:
        raise ValueError(f"Unknown rule: {rule}")

    top2 = torch.topk(sims, k=2).values
    return int(sims.argmax().item()), float((top2[0] - top2[1]).item())


def _metrics_from_preds(preds: list[int], labels: list[int], n_experts: int) -> dict:
    n = len(labels)
    correct = sum(1 for p, y in zip(preds, labels) if p == y)
    counts = [0] * n_experts
    for p in preds:
        counts[p] += 1
    mean_c = n / n_experts
    load_ratio = max(counts) / mean_c if mean_c > 0 else float("inf")
    dead_frac = sum(1 for c in counts if c < 0.005 * n) / n_experts
    probs = [c / n for c in counts if c > 0]
    ent = -sum(p * math.log(p) for p in probs)
    norm_ent = ent / math.log(n_experts) if n_experts > 1 else 1.0
    ood_acc = correct / max(1, n)
    return {
        "ood_accuracy": round(ood_acc, 6),
        "collision_rate": round(1.0 - ood_acc, 6),
        "load_ratio": round(load_ratio, 6),
        "dead_expert_fraction": round(dead_frac, 6),
        "norm_entropy": round(norm_ent, 6),
    }


def run_seed(seed: int, device: torch.device) -> list[dict]:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed * 1009 + 7)
    model = TinyByteEncoder().to(device)

    # Clean training set (len=128) to shape L6 hidden space.
    tr_x_list, tr_y_list = [], []
    for d in range(len(DOMAINS)):
        for _ in range(TRAIN_PER_DOMAIN):
            tr_x_list.append(_sample_domain_seq(d, 128, gen, confound=False))
            tr_y_list.append(d)
    tr_x = torch.stack(tr_x_list).to(device)
    tr_y = torch.tensor(tr_y_list, dtype=torch.long, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    model.train()
    for _ in range(TRAIN_STEPS):
        logits = model(tr_x)
        loss = F.cross_entropy(logits, tr_y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    # Fit centered L6 prototype router on clean training embeddings (zero leakage).
    model.eval()
    with torch.no_grad():
        h_tr = model.encode_tokens(tr_x).mean(dim=1)  # [N, D]
        mu = h_tr.mean(dim=0)
        centered = h_tr - mu.unsqueeze(0)
        protos = torch.stack([centered[tr_y == d].mean(dim=0) for d in range(len(DOMAINS))])

    rows = []
    for plen in PREFIX_LENS:
        ev_gen = torch.Generator().manual_seed(seed * 4099 + plen * 13 + 3)
        ev_seqs = []
        ev_labels = []
        for d in range(len(DOMAINS)):
            for _ in range(EVAL_PER_DOMAIN):
                ev_seqs.append(_sample_domain_seq(d, plen, ev_gen, confound=True))
                ev_labels.append(d)
        ev_x = torch.stack(ev_seqs).to(device)

        with torch.no_grad():
            h_ev = model.encode_tokens(ev_x)  # [N, plen, D]

        for rule in RULES:
            preds = []
            for i in range(h_ev.shape[0]):
                p, _ = _route_hidden(h_ev[i], mu, protos, rule)
                preds.append(p)
            m = _metrics_from_preds(preds, ev_labels, len(DOMAINS))
            rows.append({"seed": seed, "prefix_len": plen, "rule": rule, **m})
    return rows


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cpu")
    all_rows = []
    for seed in SEEDS:
        all_rows.extend(run_seed(seed, device))

    metric_keys = ("ood_accuracy", "collision_rate", "load_ratio", "dead_expert_fraction", "norm_entropy")
    summary = []
    for plen in PREFIX_LENS:
        for rule in RULES:
            sub = [r for r in all_rows if r["prefix_len"] == plen and r["rule"] == rule]
            agg = {}
            for k in metric_keys:
                vals = [float(r[k]) for r in sub]
                agg[k] = {
                    "mean": round(statistics.fmean(vals), 6),
                    "std": round(statistics.pstdev(vals), 6) if len(vals) > 1 else 0.0,
                }
            summary.append({"prefix_len": plen, "rule": rule, "n_seeds": len(SEEDS), **agg})

    wall = round(time.perf_counter() - t0, 3)
    payload = {
        "schema_version": 1,
        "simulation": "neural_i18_prefix_ood",
        "method": "Real PyTorch 2-layer byte-sequence Transformer encoder + centered L6 prototype router under adversarial RST/code prefix confounds.",
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "platform": platform.platform(),
            "wall_time_s": wall,
        },
        "hyperparams": {
            "vocab_size": VOCAB_SIZE,
            "d_model": D_MODEL,
            "domains": list(DOMAINS),
            "prefix_lens": list(PREFIX_LENS),
            "rules": list(RULES),
            "seeds": list(SEEDS),
            "train_per_domain": TRAIN_PER_DOMAIN,
            "eval_per_domain": EVAL_PER_DOMAIN,
            "train_steps": TRAIN_STEPS,
            "lr": LR,
            "margin_threshold": MARGIN_THRESHOLD,
        },
        "summary": summary,
        "runs": all_rows,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"out": str(OUT_PATH), "wall_time_s": wall, "n_summary_rows": len(summary)}, indent=2))


if __name__ == "__main__":
    main()
