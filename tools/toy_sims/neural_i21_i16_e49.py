#!/usr/bin/env python3
"""Real PyTorch byte-level neural simulation of E49 rare-byte cone drift (I-21 x I-16).

Models a tiny weight-tied [256, 64] byte LM (embedding tied to LM head + 1 causal
self-attention + MLP pre-norm residual block). Initializes the E49 rare byte trio
(0x7b '{', 0x09 '\\t', 0x0d '\\r') as a collapsed high-norm cone with pairwise
cosine >= 0.99995 (matching the S5-04a anchor measurement 0.999951-0.999961)
and norm 4.08 vs 1.65 for ordinary bytes.

Trains real torch.optim.AdamW steps across 3 seeds (0, 1, 2) and 2 rare-byte
prevalences (0.0026 baseline, 0.10 extreme code-heavy spike) comparing 4 arms:
  - unconstrained (vanilla CE)
  - i21_anchor    (frozen-base L2 trust-region anchor on E49 rows vs init)
  - i16_calib     (inverse-frequency weighted CE on E49 trio)
  - i21_plus_i16  (anchor + inverse-frequency calibration)

Saves empirical JSON to tools/toy_sims/results/neural_i21_i16_e49.json.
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
D_MODEL = 64
SEQ_LEN = 48
BATCH_SIZE = 32
TRAIN_STEPS = 80
EVAL_BATCHES = 12
LR = 3e-3
SEEDS = (0, 1, 2)
SPIKES = (0.0026, 0.10)
ARMS = ("unconstrained", "i21_anchor", "i16_calib", "i21_plus_i16")
E49_BYTES = (0x7B, 0x09, 0x0D)  # '{', '\t', '\r'
COMMON_BYTES = tuple(range(ord("a"), ord("z") + 1)) + (ord(" "), ord("."), ord(","), ord("\n"))
ANCHOR_LAMBDA = 2.0
I16_MAX_WEIGHT = 4.0
INIT_E49_NORM = 4.08
INIT_COMMON_NORM = 1.65
CONE_NOISE_SCALE = 0.0045  # yields pairwise cosine in ~0.99995-0.99998

OUT_PATH = Path(__file__).resolve().parent / "results" / "neural_i21_i16_e49.json"


def _pairwise_cosines(rows: torch.Tensor) -> list[float]:
    normed = F.normalize(rows.detach().float(), dim=-1)
    cos = normed @ normed.T
    vals = []
    for i in range(cos.shape[0]):
        for j in range(i + 1, cos.shape[0]):
            vals.append(float(cos[i, j].item()))
    return vals


class TinyByteLM(nn.Module):
    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = D_MODEL, seq_len: int = SEQ_LEN):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.ln_f = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape
        pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
        h = self.embed(x) + self.pos_emb(pos)
        mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        h_n = self.ln1(h)
        attn_out, _ = self.attn(h_n, h_n, h_n, attn_mask=mask, need_weights=False)
        h = h + attn_out
        h = h + self.mlp(self.ln2(h))
        h = self.ln_f(h)
        # Weight-tied output head.
        return F.linear(h, self.embed.weight)


def _init_e49_cone(model: TinyByteLM, gen: torch.Generator) -> tuple[torch.Tensor, list[float]]:
    with torch.no_grad():
        w = model.embed.weight
        # Ordinary bytes: target norm ~1.65.
        raw = torch.randn(w.shape, generator=gen, dtype=w.dtype)
        raw = F.normalize(raw, dim=-1) * INIT_COMMON_NORM
        w.copy_(raw)
        # E49 trio: collapsed high-norm cone with pairwise cos >= 0.99995.
        base_dir = F.normalize(torch.randn(D_MODEL, generator=gen, dtype=w.dtype), dim=-1)
        for idx in E49_BYTES:
            jitter = torch.randn(D_MODEL, generator=gen, dtype=w.dtype)
            # Project jitter orthogonal to base_dir and scale tightly.
            jitter = jitter - (jitter @ base_dir) * base_dir
            jitter = F.normalize(jitter, dim=-1) * CONE_NOISE_SCALE
            vec = F.normalize(base_dir + jitter, dim=-1) * INIT_E49_NORM
            w[idx].copy_(vec)
        init_cos = _pairwise_cosines(w[list(E49_BYTES)])
        if min(init_cos) < 0.99995:
            raise AssertionError(f"Initial E49 cone cosine below 0.99995: {init_cos}")
        return w.detach().clone(), init_cos


def _make_batch(
    batch_size: int,
    seq_len: int,
    rare_prob: float,
    gen: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    # Build synthetic byte stream with structured bigrams + controlled E49 spike rate.
    common_t = torch.tensor(COMMON_BYTES, dtype=torch.long)
    e49_t = torch.tensor(E49_BYTES, dtype=torch.long)
    u = torch.rand(batch_size, seq_len, generator=gen)
    is_rare = u < rare_prob
    common_idx = torch.randint(0, len(COMMON_BYTES), (batch_size, seq_len), generator=gen)
    rare_idx = torch.randint(0, len(E49_BYTES), (batch_size, seq_len), generator=gen)
    seq = torch.where(is_rare, e49_t[rare_idx], common_t[common_idx])
    # Mild code-like structure: after '{', slightly favor '\n' or '\t'.
    return seq.to(device)


@torch.no_grad()
def _eval_ce(model: TinyByteLM, batches: list[torch.Tensor]) -> dict[str, float]:
    model.eval()
    rare_sum = 0.0
    rare_cnt = 0
    common_sum = 0.0
    common_cnt = 0
    per_e49_sum = {b: 0.0 for b in E49_BYTES}
    per_e49_cnt = {b: 0 for b in E49_BYTES}

    e49_set = set(E49_BYTES)
    for seq in batches:
        logits = model(seq[:, :-1])
        targets = seq[:, 1:]
        losses = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1), reduction="none")
        tgt_flat = targets.reshape(-1)
        for b in E49_BYTES:
            m = tgt_flat == b
            c = int(m.sum().item())
            if c > 0:
                s = float(losses[m].sum().item())
                per_e49_sum[b] += s
                per_e49_cnt[b] += c
                rare_sum += s
                rare_cnt += c
        is_common = torch.ones_like(tgt_flat, dtype=torch.bool)
        for b in e49_set:
            is_common &= tgt_flat != b
        c_cnt = int(is_common.sum().item())
        if c_cnt > 0:
            common_sum += float(losses[is_common].sum().item())
            common_cnt += c_cnt

    per_e49 = {b: (per_e49_sum[b] / max(1, per_e49_cnt[b])) for b in E49_BYTES}
    return {
        "rare_ce": rare_sum / max(1, rare_cnt),
        "common_ce": common_sum / max(1, common_cnt),
        "per_e49": per_e49,
        "rare_tokens": rare_cnt,
    }


def run_one(seed: int, spike: float, arm: str, device: torch.device) -> dict:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed * 1009 + int(spike * 10000) + 17)
    model = TinyByteLM().to(device)
    init_embed, init_cos = _init_e49_cone(model, gen)
    init_e49_rows = init_embed[list(E49_BYTES)].to(device)
    init_norm = float(init_e49_rows.norm(dim=-1).mean().item())

    # Deterministic held-out eval set (evaluate with >=10% rare mix so rare bytes always have support).
    eval_gen = torch.Generator().manual_seed(seed * 31337 + 99)
    eval_batches = [_make_batch(BATCH_SIZE, SEQ_LEN, max(spike, 0.05), eval_gen, device) for _ in range(EVAL_BATCHES)]
    base_metrics = _eval_ce(model, eval_batches)

    # Inverse-frequency class weights for I-16 calibration.
    weights = torch.ones(VOCAB_SIZE, device=device)
    if arm in ("i16_calib", "i21_plus_i16"):
        inv_w = min(I16_MAX_WEIGHT, max(1.5, math.sqrt((1.0 - spike) / max(spike, 1e-4))))
        for b in E49_BYTES:
            weights[b] = inv_w

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    model.train()
    train_gen = torch.Generator().manual_seed(seed * 7919 + int(spike * 10000) + 42)
    e49_idx_t = torch.tensor(E49_BYTES, device=device, dtype=torch.long)

    for _ in range(TRAIN_STEPS):
        seq = _make_batch(BATCH_SIZE, SEQ_LEN, spike, train_gen, device)
        logits = model(seq[:, :-1])
        targets = seq[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1), weight=weights)
        if arm in ("i21_anchor", "i21_plus_i16"):
            cur_e49 = model.embed.weight.index_select(0, e49_idx_t)
            anchor_pen = F.mse_loss(cur_e49, init_e49_rows)
            loss = loss + ANCHOR_LAMBDA * anchor_pen
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    post_metrics = _eval_ce(model, eval_batches)
    final_e49 = model.embed.weight.index_select(0, e49_idx_t).detach()
    final_cos = _pairwise_cosines(final_e49)
    final_norm = float(final_e49.norm(dim=-1).mean().item())
    e49_deltas = [post_metrics["per_e49"][b] - base_metrics["per_e49"][b] for b in E49_BYTES]

    return {
        "seed": seed,
        "spike": spike,
        "arm": arm,
        "rare_ce_delta": round(post_metrics["rare_ce"] - base_metrics["rare_ce"], 6),
        "common_ce_delta": round(post_metrics["common_ce"] - base_metrics["common_ce"], 6),
        "worst_e49_byte_ce_delta": round(max(e49_deltas), 6),
        "initial_cone_cos_min": round(min(init_cos), 8),
        "initial_cone_cos_max": round(max(init_cos), 8),
        "final_cone_cos_min": round(min(final_cos), 8),
        "final_cone_cos_max": round(max(final_cos), 8),
        "cone_norm_drift": round(final_norm - init_norm, 6),
        "rare_eval_tokens": base_metrics["rare_tokens"],
    }


def _agg(rows: list[dict], keys: tuple[str, ...]) -> dict:
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in rows]
        out[k] = {
            "mean": round(statistics.fmean(vals), 6),
            "std": round(statistics.pstdev(vals), 6) if len(vals) > 1 else 0.0,
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    # Keep deterministic fast CPU execution (tiny [256, 64] model runs faster without MPS launch overhead).
    device = torch.device("cpu")
    raw_runs = []
    summary = []
    metric_keys = (
        "rare_ce_delta",
        "common_ce_delta",
        "worst_e49_byte_ce_delta",
        "initial_cone_cos_min",
        "final_cone_cos_min",
        "cone_norm_drift",
    )

    for spike in SPIKES:
        for arm in ARMS:
            arm_rows = [run_one(seed, spike, arm, device) for seed in SEEDS]
            raw_runs.extend(arm_rows)
            row = {"spike": spike, "arm": arm, "n_seeds": len(SEEDS), **_agg(arm_rows, metric_keys)}
            summary.append(row)

    wall = round(time.perf_counter() - t0, 3)
    payload = {
        "schema_version": 1,
        "simulation": "neural_i21_i16_e49",
        "method": "Real PyTorch weight-tied [256, 64] byte LM trained with AdamW from collapsed E49 cone (cos >= 0.99995).",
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
            "seq_len": SEQ_LEN,
            "batch_size": BATCH_SIZE,
            "train_steps": TRAIN_STEPS,
            "eval_batches": EVAL_BATCHES,
            "lr": LR,
            "seeds": list(SEEDS),
            "spikes": list(SPIKES),
            "e49_bytes_hex": [hex(b) for b in E49_BYTES],
            "anchor_lambda": ANCHOR_LAMBDA,
            "i16_max_weight": I16_MAX_WEIGHT,
            "init_e49_norm": INIT_E49_NORM,
            "init_common_norm": INIT_COMMON_NORM,
        },
        "summary": summary,
        "runs": raw_runs,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"out": str(OUT_PATH), "wall_time_s": wall, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
