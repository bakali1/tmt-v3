#!/usr/bin/env python3
"""Adversarial next-byte Cross-Entropy (BPB) falsification of I-08 LoRA rank allocation.

Builds a real FROZEN byte-LM backbone (nn.Embedding(256, d=64) + 2 causal
self-attention + MLP pre-norm blocks, requires_grad=False, asserted 0.0 drift)
plus K=8 LoRA adapters attached to the final MLP output projection (down_proj).

Constructs K=8 heterogeneous bimodal-entropy next-byte tasks (256-byte vocab):
  - Tasks 0..3: high-entropy complex tasks (diverse Markov transition structure
                over 32-byte alphabets + multi-token motifs)
  - Tasks 4..7: low-entropy structured tasks (tight repetitive templates over
                6-byte alphabets)

Compares two EXACT parameter-budget-matched arms across 3 seeds (0, 1, 2):
  - uniform:             all K=8 adapters receive equal rank r=4 (32 total rank)
  - energy_proportional: ranks allocated from a real 15-step training-split-only
                         gradient-SVD energy probe (zero eval leakage!),
                         clamped to [r_min=1, r_max=8], summing to EXACTLY 32 rank.

Verifies exact total LoRA parameter parity and strict ADR-0027 <=15% active ratio.
Reports held-out BPB (CE / ln 2), mean & worst-task BPB deltas, and raw per-seed
metrics to tools/toy_sims/results/neural_i08_byte_ce.json.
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
SEQ_LEN = 32
K_TASKS = 8
TOTAL_RANK_BUDGET = 32   # 8 * 4 = 32 -> 32 * (64 + 64) = 4,096 LoRA params
UNIFORM_RANK = TOTAL_RANK_BUDGET // K_TASKS  # 4
R_MIN = 1
R_MAX = 8
PROBE_RANK = 12
PROBE_STEPS = 15
TRAIN_STEPS = 100
BATCH_SIZE = 32
N_EVAL_BATCHES = 12
LR = 1.5e-2
SEEDS = (0, 1, 2)
ADR0027_CAP_PCT = 15.0
LN2 = math.log(2.0)

OUT_PATH = Path(__file__).resolve().parent / "results" / "neural_i08_byte_ce.json"


class FrozenCausalBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, num_heads=4, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d * 2, bias=False)
        self.fc2 = nn.Linear(d * 2, d, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, lora_out: torch.Tensor | None = None) -> torch.Tensor:
        hn = self.ln1(x)
        ao, _ = self.attn(hn, hn, hn, attn_mask=mask, need_weights=False)
        x = x + ao
        h2 = F.gelu(self.fc1(self.ln2(x)))
        out = self.fc2(h2)
        if lora_out is not None:
            out = out + lora_out
        return x + out, h2


class FrozenByteLM(nn.Module):
    def __init__(self, vocab: int = VOCAB_SIZE, d: int = D_MODEL, seq_len: int = SEQ_LEN):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.pos_emb = nn.Embedding(seq_len, d)
        self.b1 = FrozenCausalBlock(d)
        self.b2 = FrozenCausalBlock(d)
        self.ln_f = nn.LayerNorm(d)
        # Weight-tied output head via embed.weight.
        for p in self.parameters():
            p.requires_grad_(False)

    def forward_with_lora(self, x: torch.Tensor, lora: nn.Module | None = None) -> torch.Tensor:
        b, t = x.shape
        pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
        h = self.embed(x) + self.pos_emb(pos)
        mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        h, _ = self.b1(h, mask, None)
        # Apply LoRA to block 2 down_proj (fc2: d*2 -> d).
        hn = self.b2.ln1(h)
        ao, _ = self.b2.attn(hn, hn, hn, attn_mask=mask, need_weights=False)
        h = h + ao
        h2 = F.gelu(self.b2.fc1(self.b2.ln2(h)))
        out = self.b2.fc2(h2)
        if lora is not None:
            out = out + lora(h2)
        h = h + out
        h = self.ln_f(h)
        return F.linear(h, self.embed.weight)


class LoRADownProj(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int):
        super().__init__()
        self.rank = rank
        self.a = nn.Parameter(torch.randn(rank, in_dim) * (1.0 / math.sqrt(in_dim)))
        self.b = nn.Parameter(torch.zeros(out_dim, rank))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(h, self.a), self.b)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


def _make_markov_task(task_id: int, seed: int) -> tuple[torch.Tensor, list[int]]:
    """Return (transition_probs [V_sub, V_sub], byte_alphabet)."""
    g = torch.Generator().manual_seed(seed * 4099 + task_id * 131 + 17)
    is_high_ent = task_id < (K_TASKS // 2)
    if is_high_ent:
        # High-entropy complex task: 32-byte alphabet, moderate concentration.
        start = 33 + (task_id * 19) % 60
        alphabet = [int((start + i) % 126) for i in range(32)]
        logits = torch.randn(32, 32, generator=g) * 1.1
    else:
        # Low-entropy structured task: 6-byte alphabet, sharp predictable transitions.
        start = 65 + (task_id * 11) % 40
        alphabet = [int((start + i) % 126) for i in range(6)]
        logits = torch.randn(6, 6, generator=g) * 2.8
    probs = F.softmax(logits, dim=-1)
    return probs, alphabet


def _sample_markov_batch(
    probs: torch.Tensor,
    alphabet: list[int],
    batch_size: int,
    seq_len: int,
    gen: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    n_sym = len(alphabet)
    alpha_t = torch.tensor(alphabet, dtype=torch.long)
    cur = torch.randint(0, n_sym, (batch_size,), generator=gen)
    cols = [cur]
    for _ in range(seq_len - 1):
        p = probs.index_select(0, cur)
        cur = torch.multinomial(p, 1, generator=gen).squeeze(-1)
        cols.append(cur)
    idx = torch.stack(cols, dim=1)
    return alpha_t[idx].to(device)


def _probe_task_svd_energy(
    model: FrozenByteLM,
    task_spec: tuple[torch.Tensor, list[int]],
    seed: int,
    device: torch.device,
) -> list[float]:
    """Run a 15-step training-split-only LoRA probe and return normalized dW SVD energies."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed * 701 + 5)
    probs, alphabet = task_spec
    probe = LoRADownProj(D_MODEL * 2, D_MODEL, PROBE_RANK).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=LR)
    for _ in range(PROBE_STEPS):
        seq = _sample_markov_batch(probs, alphabet, BATCH_SIZE, SEQ_LEN, gen, device)
        logits = model.forward_with_lora(seq[:, :-1], probe)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), seq[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        dw = probe.b @ probe.a
        sv = torch.linalg.svdvals(dw).clamp_min(0.0)
        e = (sv * sv)[:R_MAX].tolist()
        tot = sum(e) + 1e-12
        return [val / tot for val in e]


def _allocate_ranks_exact(energies: list[list[float]], r_min: int, r_max: int, budget: int) -> list[int]:
    ranks = [r_min] * len(energies)
    used = sum(ranks)
    while used < budget:
        best_i = -1
        best_gain = -1.0
        for i, e in enumerate(energies):
            r = ranks[i]
            if r < r_max and r < len(e):
                gain = e[r]
                if gain > best_gain:
                    best_gain = gain
                    best_i = i
        if best_i == -1:
            break
        ranks[best_i] += 1
        used += 1
    assert sum(ranks) == budget, f"Expected rank sum {budget}, got {sum(ranks)}"
    return ranks


def _train_eval_bpb(
    model: FrozenByteLM,
    task_spec: tuple[torch.Tensor, list[int]],
    rank: int,
    seed: int,
    device: torch.device,
) -> tuple[float, int]:
    probs, alphabet = task_spec
    torch.manual_seed(seed)
    tr_gen = torch.Generator().manual_seed(seed * 1009 + 31)
    ev_gen = torch.Generator().manual_seed(seed * 9001 + 73)

    lora = LoRADownProj(D_MODEL * 2, D_MODEL, rank).to(device)
    opt = torch.optim.AdamW(lora.parameters(), lr=LR, weight_decay=1e-4)

    for _ in range(TRAIN_STEPS):
        seq = _sample_markov_batch(probs, alphabet, BATCH_SIZE, SEQ_LEN, tr_gen, device)
        logits = model.forward_with_lora(seq[:, :-1], lora)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), seq[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora.parameters(), 1.0)
        opt.step()

    total_nll = 0.0
    total_toks = 0
    with torch.no_grad():
        for _ in range(N_EVAL_BATCHES):
            seq = _sample_markov_batch(probs, alphabet, BATCH_SIZE, SEQ_LEN, ev_gen, device)
            logits = model.forward_with_lora(seq[:, :-1], lora)
            nll = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), seq[:, 1:].reshape(-1), reduction="sum")
            total_nll += float(nll.item())
            total_toks += int(seq[:, 1:].numel())
    bpb = (total_nll / max(1, total_toks)) / LN2
    return bpb, lora.param_count()


def run_seed(seed: int, device: torch.device) -> dict:
    torch.manual_seed(seed)
    model = FrozenByteLM().to(device)
    model.eval()
    init_snap = [p.detach().clone() for p in model.parameters()]
    base_params = int(sum(p.numel() for p in model.parameters()))

    tasks = [_make_markov_task(i, seed) for i in range(K_TASKS)]
    energies = [_probe_task_svd_energy(model, t, seed * 100 + i, device) for i, t in enumerate(tasks)]
    uniform_ranks = [UNIFORM_RANK] * K_TASKS
    energy_ranks = _allocate_ranks_exact(energies, R_MIN, R_MAX, TOTAL_RANK_BUDGET)

    u_bpbs, e_bpbs = [], []
    u_params, e_params = 0, 0
    for i, task_spec in enumerate(tasks):
        ub, up = _train_eval_bpb(model, task_spec, uniform_ranks[i], seed * 1000 + i, device)
        eb, ep = _train_eval_bpb(model, task_spec, energy_ranks[i], seed * 1000 + i, device)
        u_bpbs.append(ub)
        e_bpbs.append(eb)
        u_params += up
        e_params += ep

    max_drift = max(float((p.detach() - p0).abs().max().item()) for p, p0 in zip(model.parameters(), init_snap))
    assert max_drift == 0.0, f"Frozen byte-LM drifted by {max_drift}"
    assert u_params == e_params, f"Budget parity mismatch: {u_params} vs {e_params}"
    active_pct = 100.0 * e_params / base_params
    assert active_pct <= ADR0027_CAP_PCT, f"ADR-0027 cap violated: {active_pct:.3f}% > {ADR0027_CAP_PCT}%"

    u_mean = statistics.fmean(u_bpbs)
    e_mean = statistics.fmean(e_bpbs)
    u_worst = max(u_bpbs)
    e_worst = max(e_bpbs)
    return {
        "seed": seed,
        "base_params": base_params,
        "uniform_lora_params": u_params,
        "energy_lora_params": e_params,
        "exact_parity": u_params == e_params,
        "active_param_pct": round(active_pct, 4),
        "backbone_max_drift": max_drift,
        "uniform_ranks": uniform_ranks,
        "energy_ranks": energy_ranks,
        "uniform_mean_bpb": round(u_mean, 6),
        "energy_mean_bpb": round(e_mean, 6),
        "mean_bpb_delta": round(e_mean - u_mean, 6),
        "uniform_worst_bpb": round(u_worst, 6),
        "energy_worst_bpb": round(e_worst, 6),
        "worst_bpb_delta": round(e_worst - u_worst, 6),
        "uniform_per_task_bpb": [round(v, 6) for v in u_bpbs],
        "energy_per_task_bpb": [round(v, 6) for v in e_bpbs],
    }


def _agg(rows: list[dict], key: str) -> dict:
    vals = [float(r[key]) for r in rows]
    return {
        "mean": round(statistics.fmean(vals), 6),
        "std": round(statistics.pstdev(vals), 6) if len(vals) > 1 else 0.0,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cpu")
    runs = [run_seed(seed, device) for seed in SEEDS]
    wall = round(time.perf_counter() - t0, 3)

    summary = {
        "n_seeds": len(SEEDS),
        "base_params": runs[0]["base_params"],
        "uniform_lora_params": runs[0]["uniform_lora_params"],
        "energy_lora_params": runs[0]["energy_lora_params"],
        "exact_parity_all_seeds": all(r["exact_parity"] for r in runs),
        "backbone_max_drift_all_seeds": max(r["backbone_max_drift"] for r in runs),
        "active_param_pct": _agg(runs, "active_param_pct"),
        "uniform_mean_bpb": _agg(runs, "uniform_mean_bpb"),
        "energy_mean_bpb": _agg(runs, "energy_mean_bpb"),
        "mean_bpb_delta": _agg(runs, "mean_bpb_delta"),
        "uniform_worst_bpb": _agg(runs, "uniform_worst_bpb"),
        "energy_worst_bpb": _agg(runs, "energy_worst_bpb"),
        "worst_bpb_delta": _agg(runs, "worst_bpb_delta"),
    }

    payload = {
        "schema_version": 1,
        "simulation": "neural_i08_byte_ce",
        "method": "Real frozen 2-block causal byte-LM (256-byte vocab, CrossEntropyLoss -> BPB) + K=8 bimodal-entropy LoRA adapters on block-2 down_proj with exact ADR-0027 budget parity (<=15%).",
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
            "k_tasks": K_TASKS,
            "total_rank_budget": TOTAL_RANK_BUDGET,
            "uniform_rank": UNIFORM_RANK,
            "r_min": R_MIN,
            "r_max": R_MAX,
            "probe_rank": PROBE_RANK,
            "probe_steps": PROBE_STEPS,
            "train_steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "n_eval_batches": N_EVAL_BATCHES,
            "lr": LR,
            "seeds": list(SEEDS),
            "adr0027_cap_pct": ADR0027_CAP_PCT,
        },
        "summary": summary,
        "runs": runs,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"out": str(OUT_PATH), "wall_time_s": wall, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
