#!/usr/bin/env python3
"""S4-09 (I-08v2): Seed-stable entropy-floored byte-CE rank allocation test.

Compares 3 EXACT parameter-budget-matched arms across 3 seeds (0, 1, 2) on the
same frozen 2-block causal byte-LM (256-byte vocab, 85,120 base params,
backbone_max_drift == 0.0) and K=8 bimodal-entropy Markov byte tasks:
  - uniform:             all K=8 tasks get r=6 (total rank=48, 9,216 params = 10.827% <= 15%)
  - energy_proportional: 15-step training-split SVD probe, [r_min=1, r_max=10], sum=48
  - ce_entropy_floored:  strict rank floor r_min=4 (32 ranks), allocating the
                         remaining 16 ranks proportionally to training-split-only
                         initial byte-CE loss (zero eval leakage!), sum=48.

Note: budget raised from 32 -> 48 (10.827% <= 15.0% ADR-0027 cap) because with
K=8 and r_min=4, budget=32 leaves 0 slack above the floor (degenerate = uniform).
Saves JSON output to tools/toy_sims/results/neural_i08v2_byte_ce.json.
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
TOTAL_RANK_BUDGET = 48   # 8 * 6 = 48 -> 48 * 192 = 9,216 LoRA params = 10.827% of 85,120 base params
UNIFORM_RANK = TOTAL_RANK_BUDGET // K_TASKS  # 6
R_MIN_ENERGY = 1
R_MIN_FLOORED = 4
R_MAX = 10
PROBE_RANK = 12
PROBE_STEPS = 15
CE_PROBE_BATCHES = 6
TRAIN_STEPS = 100
BATCH_SIZE = 32
N_EVAL_BATCHES = 12
LR = 1.5e-2
SEEDS = (0, 1, 2)
ADR0027_CAP_PCT = 15.0
LN2 = math.log(2.0)

OUT_PATH = Path(__file__).resolve().parent / "results" / "neural_i08v2_byte_ce.json"


class FrozenCausalBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, num_heads=4, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d * 2, bias=False)
        self.fc2 = nn.Linear(d * 2, d, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hn = self.ln1(x)
        ao, _ = self.attn(hn, hn, hn, attn_mask=mask, need_weights=False)
        x = x + ao
        h2 = F.gelu(self.fc1(self.ln2(x)))
        return x + self.fc2(h2)


class FrozenByteLM(nn.Module):
    def __init__(self, vocab: int = VOCAB_SIZE, d: int = D_MODEL, seq_len: int = SEQ_LEN):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.pos_emb = nn.Embedding(seq_len, d)
        self.b1 = FrozenCausalBlock(d)
        self.b2 = FrozenCausalBlock(d)
        self.ln_f = nn.LayerNorm(d)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward_with_lora(self, x: torch.Tensor, lora: nn.Module | None = None) -> torch.Tensor:
        b, t = x.shape
        pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
        h = self.embed(x) + self.pos_emb(pos)
        mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.b1(h, mask)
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
    g = torch.Generator().manual_seed(seed * 4099 + task_id * 131 + 17)
    is_high_ent = task_id < (K_TASKS // 2)
    if is_high_ent:
        start = 33 + (task_id * 19) % 60
        alphabet = [int((start + i) % 126) for i in range(32)]
        logits = torch.randn(32, 32, generator=g) * 1.1
    else:
        start = 65 + (task_id * 11) % 40
        alphabet = [int((start + i) % 126) for i in range(6)]
        logits = torch.randn(6, 6, generator=g) * 2.8
    return F.softmax(logits, dim=-1), alphabet


def _sample_markov_batch(probs: torch.Tensor, alphabet: list[int], batch_size: int, seq_len: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    n_sym = len(alphabet)
    alpha_t = torch.tensor(alphabet, dtype=torch.long)
    cur = torch.randint(0, n_sym, (batch_size,), generator=gen)
    cols = [cur]
    for _ in range(seq_len - 1):
        cur = torch.multinomial(probs.index_select(0, cur), 1, generator=gen).squeeze(-1)
        cols.append(cur)
    return alpha_t[torch.stack(cols, dim=1)].to(device)


@torch.no_grad()
def _probe_initial_ce(model: FrozenByteLM, task_spec: tuple[torch.Tensor, list[int]], seed: int, device: torch.device) -> float:
    """Training-split-only initial byte-CE loss (zero eval leakage!)."""
    gen = torch.Generator().manual_seed(seed * 503 + 19)
    probs, alphabet = task_spec
    nll, toks = 0.0, 0
    for _ in range(CE_PROBE_BATCHES):
        seq = _sample_markov_batch(probs, alphabet, BATCH_SIZE, SEQ_LEN, gen, device)
        logits = model.forward_with_lora(seq[:, :-1], None)
        nll += float(F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), seq[:, 1:].reshape(-1), reduction="sum").item())
        toks += int(seq[:, 1:].numel())
    return nll / max(1, toks)


def _probe_task_svd_energy(model: FrozenByteLM, task_spec: tuple[torch.Tensor, list[int]], seed: int, device: torch.device) -> list[float]:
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
        sv = torch.linalg.svdvals(probe.b @ probe.a).clamp_min(0.0)
        e = (sv * sv)[:R_MAX].tolist()
        tot = sum(e) + 1e-12
        return [val / tot for val in e]


def _allocate_energy(energies: list[list[float]], r_min: int, r_max: int, budget: int) -> list[int]:
    ranks = [r_min] * len(energies)
    used = sum(ranks)
    while used < budget:
        best_i, best_gain = -1, -1.0
        for i, e in enumerate(energies):
            r = ranks[i]
            if r < r_max and r < len(e) and e[r] > best_gain:
                best_gain = e[r]
                best_i = i
        if best_i == -1:
            break
        ranks[best_i] += 1
        used += 1
    assert sum(ranks) == budget
    return ranks


def _allocate_ce_floored(init_ces: list[float], r_min: int, r_max: int, budget: int) -> list[int]:
    """Allocate slack above r_min proportionally to excess training-split initial byte-CE loss."""
    k = len(init_ces)
    ranks = [r_min] * k
    slack = budget - sum(ranks)
    assert slack > 0, "Need positive slack above r_min"
    # Emphasize tasks with higher initial CE loss relative to minimum task CE.
    c_min = min(init_ces)
    scores = [max(1e-3, c - c_min + 0.05) for c in init_ces]
    tot = sum(scores)
    raw = [slack * s / tot for s in scores]
    add = [min(r_max - r_min, int(math.floor(v))) for v in raw]
    ranks = [r + a for r, a in zip(ranks, add)]
    # Distribute remaining integer ranks by largest fractional remainder (respecting r_max).
    rem = budget - sum(ranks)
    order = sorted(range(k), key=lambda i: (raw[i] - add[i], scores[i]), reverse=True)
    for i in order:
        if rem == 0:
            break
        if ranks[i] < r_max:
            ranks[i] += 1
            rem -= 1
    while rem > 0:
        for i in order:
            if rem == 0:
                break
            if ranks[i] < r_max:
                ranks[i] += 1
                rem -= 1
    assert sum(ranks) == budget
    return ranks


def _train_eval_bpb(model: FrozenByteLM, task_spec: tuple[torch.Tensor, list[int]], rank: int, seed: int, device: torch.device) -> tuple[float, int]:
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

    total_nll, total_toks = 0.0, 0
    with torch.no_grad():
        for _ in range(N_EVAL_BATCHES):
            seq = _sample_markov_batch(probs, alphabet, BATCH_SIZE, SEQ_LEN, ev_gen, device)
            logits = model.forward_with_lora(seq[:, :-1], lora)
            total_nll += float(F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), seq[:, 1:].reshape(-1), reduction="sum").item())
            total_toks += int(seq[:, 1:].numel())
    return (total_nll / max(1, total_toks)) / LN2, lora.param_count()


def run_seed(seed: int, device: torch.device) -> dict:
    torch.manual_seed(seed)
    model = FrozenByteLM().to(device)
    model.eval()
    init_snap = [p.detach().clone() for p in model.parameters()]
    base_params = int(sum(p.numel() for p in model.parameters()))

    tasks = [_make_markov_task(i, seed) for i in range(K_TASKS)]
    init_ces = [_probe_initial_ce(model, t, seed * 100 + i, device) for i, t in enumerate(tasks)]
    energies = [_probe_task_svd_energy(model, t, seed * 100 + i, device) for i, t in enumerate(tasks)]

    allocs = {
        "uniform": [UNIFORM_RANK] * K_TASKS,
        "energy_proportional": _allocate_energy(energies, R_MIN_ENERGY, R_MAX, TOTAL_RANK_BUDGET),
        "ce_entropy_floored": _allocate_ce_floored(init_ces, R_MIN_FLOORED, R_MAX, TOTAL_RANK_BUDGET),
    }

    arm_res = {}
    for arm, ranks in allocs.items():
        bpbs, params = [], 0
        for i, t in enumerate(tasks):
            b, p = _train_eval_bpb(model, t, ranks[i], seed * 1000 + i, device)
            bpbs.append(b)
            params += p
        arm_res[arm] = {"ranks": ranks, "params": params, "bpbs": bpbs, "mean": statistics.fmean(bpbs), "worst": max(bpbs)}

    max_drift = max(float((p.detach() - p0).abs().max().item()) for p, p0 in zip(model.parameters(), init_snap))
    assert max_drift == 0.0
    p_u = arm_res["uniform"]["params"]
    assert arm_res["energy_proportional"]["params"] == p_u
    assert arm_res["ce_entropy_floored"]["params"] == p_u
    active_pct = 100.0 * p_u / base_params
    assert active_pct <= ADR0027_CAP_PCT

    u_mean = arm_res["uniform"]["mean"]
    u_worst = arm_res["uniform"]["worst"]
    return {
        "seed": seed,
        "base_params": base_params,
        "lora_params_each_arm": p_u,
        "exact_parity": True,
        "active_param_pct": round(active_pct, 4),
        "backbone_max_drift": max_drift,
        "init_train_ce": [round(v, 4) for v in init_ces],
        "uniform_ranks": allocs["uniform"],
        "energy_ranks": allocs["energy_proportional"],
        "ce_floored_ranks": allocs["ce_entropy_floored"],
        "uniform_mean_bpb": round(u_mean, 6),
        "energy_mean_bpb": round(arm_res["energy_proportional"]["mean"], 6),
        "ce_floored_mean_bpb": round(arm_res["ce_entropy_floored"]["mean"], 6),
        "energy_mean_delta": round(arm_res["energy_proportional"]["mean"] - u_mean, 6),
        "ce_floored_mean_delta": round(arm_res["ce_entropy_floored"]["mean"] - u_mean, 6),
        "uniform_worst_bpb": round(u_worst, 6),
        "energy_worst_bpb": round(arm_res["energy_proportional"]["worst"], 6),
        "ce_floored_worst_bpb": round(arm_res["ce_entropy_floored"]["worst"], 6),
        "energy_worst_delta": round(arm_res["energy_proportional"]["worst"] - u_worst, 6),
        "ce_floored_worst_delta": round(arm_res["ce_entropy_floored"]["worst"] - u_worst, 6),
        "uniform_per_task_bpb": [round(v, 6) for v in arm_res["uniform"]["bpbs"]],
        "energy_per_task_bpb": [round(v, 6) for v in arm_res["energy_proportional"]["bpbs"]],
        "ce_floored_per_task_bpb": [round(v, 6) for v in arm_res["ce_entropy_floored"]["bpbs"]],
    }


def _agg(rows: list[dict], key: str) -> dict:
    vals = [float(r[key]) for r in rows]
    return {"mean": round(statistics.fmean(vals), 6), "std": round(statistics.pstdev(vals), 6) if len(vals) > 1 else 0.0}


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cpu")
    runs = [run_seed(seed, device) for seed in SEEDS]
    wall = round(time.perf_counter() - t0, 3)

    summary = {
        "n_seeds": len(SEEDS),
        "base_params": runs[0]["base_params"],
        "lora_params_each_arm": runs[0]["lora_params_each_arm"],
        "exact_parity_all_seeds": all(r["exact_parity"] for r in runs),
        "backbone_max_drift_all_seeds": max(r["backbone_max_drift"] for r in runs),
        "active_param_pct": _agg(runs, "active_param_pct"),
        "uniform_mean_bpb": _agg(runs, "uniform_mean_bpb"),
        "energy_mean_bpb": _agg(runs, "energy_mean_bpb"),
        "ce_floored_mean_bpb": _agg(runs, "ce_floored_mean_bpb"),
        "energy_mean_delta": _agg(runs, "energy_mean_delta"),
        "ce_floored_mean_delta": _agg(runs, "ce_floored_mean_delta"),
        "uniform_worst_bpb": _agg(runs, "uniform_worst_bpb"),
        "energy_worst_bpb": _agg(runs, "energy_worst_bpb"),
        "ce_floored_worst_bpb": _agg(runs, "ce_floored_worst_bpb"),
        "energy_worst_delta": _agg(runs, "energy_worst_delta"),
        "ce_floored_worst_delta": _agg(runs, "ce_floored_worst_delta"),
    }

    payload = {
        "schema_version": 1,
        "simulation": "neural_i08v2_byte_ce",
        "method": "S4-09 3-arm exact-parity byte-CE LoRA rank allocation test: uniform (r=6) vs energy_proportional (15-step SVD, r_min=1) vs ce_entropy_floored (training-split initial CE, r_min=4), budget=48 (9,216 params = 10.827% <= 15%).",
        "env": {"python": platform.python_version(), "torch": torch.__version__, "device": str(device), "platform": platform.platform(), "wall_time_s": wall},
        "hyperparams": {
            "vocab_size": VOCAB_SIZE, "d_model": D_MODEL, "seq_len": SEQ_LEN, "k_tasks": K_TASKS,
            "total_rank_budget": TOTAL_RANK_BUDGET, "uniform_rank": UNIFORM_RANK,
            "r_min_energy": R_MIN_ENERGY, "r_min_floored": R_MIN_FLOORED, "r_max": R_MAX,
            "probe_rank": PROBE_RANK, "probe_steps": PROBE_STEPS, "ce_probe_batches": CE_PROBE_BATCHES,
            "train_steps": TRAIN_STEPS, "batch_size": BATCH_SIZE, "n_eval_batches": N_EVAL_BATCHES,
            "lr": LR, "seeds": list(SEEDS), "adr0027_cap_pct": ADR0027_CAP_PCT,
        },
        "summary": summary,
        "runs": runs,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"out": str(OUT_PATH), "wall_time_s": wall, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
