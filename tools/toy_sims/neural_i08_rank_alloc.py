#!/usr/bin/env python3
"""Real PyTorch LoRA rank-allocation simulation under ADR-0027's <=15% cap (I-08).

Builds a frozen base MLP backbone (3 layers of d=128) and K=8 heterogeneous
bimodal-complexity synthetic tasks (4 high-rank intrinsic dim=24, 4 low-rank
intrinsic dim=2). Compares two EXACT parameter-budget-matched arms across
3 seeds (0, 1, 2):
  - uniform:             all K=8 experts receive equal rank r=3 on W_down (24 total rank)
  - energy_proportional: ranks allocated from a real 10-step gradient-SVD energy
                         probe on each task's training split (no oracle peeking!),
                         clamped to [r_min=1, r_max=6], summing to EXACTLY 24 total rank.

Every expert trains real PyTorch LoRA factors (A, B) with torch.optim.AdamW.
Enforces exact total LoRA parameter parity and active_ratio_pct <= 15.0% (ADR-0027).
Saves JSON output to tools/toy_sims/results/neural_i08_rank_alloc.json.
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

D_MODEL = 128
K_TASKS = 8
TOTAL_RANK_BUDGET = 24  # 8 * 3 = 24 -> 24 * (128+128) = 6,144 LoRA params = 12.50% of 49,152 base params
UNIFORM_RANK = TOTAL_RANK_BUDGET // K_TASKS  # 3
R_MIN = 1
R_MAX = 6
PROBE_RANK = 16
PROBE_STEPS = 10
TRAIN_STEPS = 140
N_TRAIN = 256
N_EVAL = 256
BATCH_SIZE = 64
LR = 8e-3
SEEDS = (0, 1, 2)
ADR0027_CAP_PCT = 15.0

OUT_PATH = Path(__file__).resolve().parent / "results" / "neural_i08_rank_alloc.json"


class FrozenBackbone(nn.Module):
    def __init__(self, d: int = D_MODEL):
        super().__init__()
        # 3 square linear layers (3 * 128 * 128 = 49,152 frozen base params, no bias).
        self.l1 = nn.Linear(d, d, bias=False)
        self.l2 = nn.Linear(d, d, bias=False)
        self.l3 = nn.Linear(d, d, bias=False)  # Adapted target (mirrors down_proj).
        for p in self.parameters():
            p.requires_grad_(False)

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.l1(x))
        h = F.gelu(self.l2(h))
        return h

    def forward_base(self, h: torch.Tensor) -> torch.Tensor:
        return self.l3(h)


class LoRAAdapter(nn.Module):
    def __init__(self, d: int, rank: int):
        super().__init__()
        self.rank = rank
        self.a = nn.Parameter(torch.randn(rank, d) * (1.0 / math.sqrt(d)))
        self.b = nn.Parameter(torch.zeros(d, rank))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(h, self.a), self.b)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


def _make_bimodal_tasks(seed: int, device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]]:
    """Return K=8 tuples: (x_tr, y_tr_delta, x_ev, y_ev_delta, true_rank)."""
    gen = torch.Generator().manual_seed(seed * 2027 + 13)
    tasks = []
    for i in range(K_TASKS):
        # 4 high-rank tasks (intrinsic rank=24) and 4 low-rank tasks (intrinsic rank=2).
        true_r = 24 if i < K_TASKS // 2 else 2
        u = torch.randn(D_MODEL, true_r, generator=gen) / math.sqrt(D_MODEL)
        v = torch.randn(true_r, D_MODEL, generator=gen) / math.sqrt(true_r)
        # Match Frobenius scale across tasks so low-rank vs high-rank differ by spectrum, not magnitude.
        dw_true = (u @ v)
        dw_true = dw_true * (1.8 / (dw_true.norm() + 1e-8))

        x_tr = torch.randn(N_TRAIN, D_MODEL, generator=gen)
        x_ev = torch.randn(N_EVAL, D_MODEL, generator=gen)
        noise_tr = torch.randn(N_TRAIN, D_MODEL, generator=gen) * 0.02
        noise_ev = torch.randn(N_EVAL, D_MODEL, generator=gen) * 0.02
        y_tr = x_tr @ dw_true.T + noise_tr
        y_ev = x_ev @ dw_true.T + noise_ev
        tasks.append((x_tr.to(device), y_tr.to(device), x_ev.to(device), y_ev.to(device), true_r))
    return tasks


def _probe_task_energies(backbone: FrozenBackbone, x_tr: torch.Tensor, y_tr: torch.Tensor, seed: int, device: torch.device) -> list[float]:
    """Run a short 10-step probe LoRA fit and return normalized SVD squared singular values of dW."""
    torch.manual_seed(seed)
    probe = LoRAAdapter(D_MODEL, PROBE_RANK).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=LR)
    with torch.no_grad():
        h_tr = backbone.hidden(x_tr)
        base_out = backbone.forward_base(h_tr)
        target = base_out + y_tr
    for step in range(PROBE_STEPS):
        idx = torch.arange(BATCH_SIZE, device=device)
        idx = (idx + step * BATCH_SIZE) % N_TRAIN
        pred = base_out[idx] + probe(h_tr[idx])
        loss = F.mse_loss(pred, target[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        dw = probe.b @ probe.a  # [D, D], rank <= PROBE_RANK
        sv = torch.linalg.svdvals(dw).clamp_min(0.0)
        e = (sv * sv)[:R_MAX].tolist()
        tot = sum(e) + 1e-12
        return [val / tot for val in e]


def _allocate_ranks_exact(energies: list[list[float]], r_min: int, r_max: int, budget: int) -> list[int]:
    """Greedy marginal-energy allocator starting at r_min, capped at r_max, summing to exact budget."""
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
    assert sum(ranks) == budget, f"Expected exact budget {budget}, got {sum(ranks)}"
    return ranks


def _train_eval_expert(
    backbone: FrozenBackbone,
    task: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int],
    rank: int,
    seed: int,
    device: torch.device,
) -> tuple[float, int]:
    x_tr, y_tr, x_ev, y_ev, _ = task
    torch.manual_seed(seed)
    adapter = LoRAAdapter(D_MODEL, rank).to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=LR, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed * 997 + rank)

    with torch.no_grad():
        h_tr = backbone.hidden(x_tr)
        h_ev = backbone.hidden(x_ev)
        base_tr = backbone.forward_base(h_tr)
        base_ev = backbone.forward_base(h_ev)
        tgt_tr = base_tr + y_tr
        tgt_ev = base_ev + y_ev

    for _ in range(TRAIN_STEPS):
        idx = torch.randint(0, N_TRAIN, (BATCH_SIZE,), generator=gen).to(device)
        pred = base_tr[idx] + adapter(h_tr[idx])
        loss = F.mse_loss(pred, tgt_tr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    with torch.no_grad():
        ev_loss = float(F.mse_loss(base_ev + adapter(h_ev), tgt_ev).item())
    return ev_loss, adapter.param_count()


def run_seed(seed: int, device: torch.device) -> dict:
    torch.manual_seed(seed)
    backbone = FrozenBackbone(D_MODEL).to(device)
    base_params = int(sum(p.numel() for p in backbone.parameters()))
    tasks = _make_bimodal_tasks(seed, device)
    true_ranks = [t[4] for t in tasks]

    # Real gradient-SVD probe for energy-proportional allocation.
    energies = [
        _probe_task_energies(backbone, t[0], t[1], seed * 100 + i, device)
        for i, t in enumerate(tasks)
    ]
    uniform_ranks = [UNIFORM_RANK] * K_TASKS
    energy_ranks = _allocate_ranks_exact(energies, R_MIN, R_MAX, TOTAL_RANK_BUDGET)

    u_losses, u_params = [], 0
    e_losses, e_params = [], 0
    for i, task in enumerate(tasks):
        ul, up = _train_eval_expert(backbone, task, uniform_ranks[i], seed * 1000 + i, device)
        el, ep = _train_eval_expert(backbone, task, energy_ranks[i], seed * 1000 + i, device)
        u_losses.append(ul)
        e_losses.append(el)
        u_params += up
        e_params += ep

    active_pct_u = 100.0 * u_params / base_params
    active_pct_e = 100.0 * e_params / base_params
    assert u_params == e_params, f"Budget parity mismatch: uniform={u_params} vs energy={e_params}"
    assert active_pct_e <= ADR0027_CAP_PCT, f"ADR-0027 cap violated: {active_pct_e:.3f}% > {ADR0027_CAP_PCT}%"

    u_mean = statistics.fmean(u_losses)
    e_mean = statistics.fmean(e_losses)
    u_worst = max(u_losses)
    e_worst = max(e_losses)
    return {
        "seed": seed,
        "base_params": base_params,
        "uniform_lora_params": u_params,
        "energy_lora_params": e_params,
        "exact_parity": u_params == e_params,
        "active_param_pct": round(active_pct_e, 4),
        "true_ranks": true_ranks,
        "uniform_ranks": uniform_ranks,
        "energy_ranks": energy_ranks,
        "uniform_mean_mse": round(u_mean, 6),
        "energy_mean_mse": round(e_mean, 6),
        "mean_mse_delta": round(e_mean - u_mean, 6),
        "uniform_worst_mse": round(u_worst, 6),
        "energy_worst_mse": round(e_worst, 6),
        "worst_mse_delta": round(e_worst - u_worst, 6),
        "uniform_per_task_mse": [round(v, 6) for v in u_losses],
        "energy_per_task_mse": [round(v, 6) for v in e_losses],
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
        "active_param_pct": _agg(runs, "active_param_pct"),
        "uniform_mean_mse": _agg(runs, "uniform_mean_mse"),
        "energy_mean_mse": _agg(runs, "energy_mean_mse"),
        "mean_mse_delta": _agg(runs, "mean_mse_delta"),
        "uniform_worst_mse": _agg(runs, "uniform_worst_mse"),
        "energy_worst_mse": _agg(runs, "energy_worst_mse"),
        "worst_mse_delta": _agg(runs, "worst_mse_delta"),
    }

    payload = {
        "schema_version": 1,
        "simulation": "neural_i08_rank_alloc",
        "method": "Real PyTorch frozen 3-layer backbone + K=8 bimodal-complexity LoRA adapters trained with AdamW under exact ADR-0027 budget parity (<=15%).",
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "platform": platform.platform(),
            "wall_time_s": wall,
        },
        "hyperparams": {
            "d_model": D_MODEL,
            "k_tasks": K_TASKS,
            "total_rank_budget": TOTAL_RANK_BUDGET,
            "uniform_rank": UNIFORM_RANK,
            "r_min": R_MIN,
            "r_max": R_MAX,
            "probe_rank": PROBE_RANK,
            "probe_steps": PROBE_STEPS,
            "train_steps": TRAIN_STEPS,
            "n_train": N_TRAIN,
            "n_eval": N_EVAL,
            "batch_size": BATCH_SIZE,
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
