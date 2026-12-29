"""Real seeded simulation of energy-proportional per-expert LoRA rank allocation under ADR-0027's <=15% parameter cap.

Uses Python stdlib only (deterministic seed, <0.5s). Generates K task singular-value
spectra (power-law, bimodal, flat), allocates integer ranks within [r_min, r_max]
respecting the <=15% active parameter cap (normalized against max rank R_full=64
per expert, scaled to ADR-0027's 15% cap at r_avg <= 9.6), and measures exact
unexplained-energy reconstruction loss vs uniform rank allocation.
"""
from __future__ import annotations

import math
import random

R_FULL = 64
ADR0027_CAP_PCT = 15.0
BUDGET_FRAC = 0.135  # Target 13.5% active params (<15% cap with headroom).


def _task_singular_values(spectrum: str, k: int, rng: random.Random) -> list[list[float]]:
    tasks = []
    for i in range(k):
        if spectrum == "power-law":
            # Skewed intrinsic rank across tasks: some low-rank, some heavy-tailed.
            alpha = 0.45 + 1.45 * (i / max(1, k - 1))
            sv = [(j + 1) ** (-alpha) * (1.0 + 0.05 * rng.random()) for j in range(R_FULL)]
        elif spectrum == "bimodal":
            # Half the tasks are high-rank (slow decay), half are low-rank (fast decay).
            alpha = 0.45 if i % 2 == 0 else 1.85
            sv = [(j + 1) ** (-alpha) * (1.0 + 0.05 * rng.random()) for j in range(R_FULL)]
        elif spectrum == "flat":
            # Nearly uniform spectra across tasks.
            alpha = 0.90 + 0.12 * (rng.random() - 0.5)
            sv = [(j + 1) ** (-alpha) for j in range(R_FULL)]
        else:
            raise ValueError(f"Unknown spectrum: {spectrum}")
        energies = [s * s for s in sv]
        total = sum(energies)
        tasks.append([e / total for e in energies])
    return tasks


def _residual_loss(energies: list[float], rank: int) -> float:
    return max(0.0, 1.0 - sum(energies[:rank]))


def _allocate_energy(tasks: list[list[float]], r_min: int, r_max: int, budget: int) -> list[int]:
    """Greedy marginal-energy-gain allocation starting from r_min, capped at r_max and budget."""
    k = len(tasks)
    ranks = [r_min] * k
    used = sum(ranks)
    while used < budget:
        best_i = -1
        best_gain = -1.0
        for i in range(k):
            r = ranks[i]
            if r < r_max:
                gain = tasks[i][r]
                if gain > best_gain:
                    best_gain = gain
                    best_i = i
        if best_i == -1:
            break
        ranks[best_i] += 1
        used += 1
    return ranks


def run(seed: int = 20261229) -> list[dict]:
    rows = []
    for k in (8, 16):
        budget = int(BUDGET_FRAC * k * R_FULL)  # integer total rank budget (<15% cap)
        u_base = budget // k
        u_rem = budget % k
        uniform_ranks = [u_base + (1 if i < u_rem else 0) for i in range(k)]

        for spectrum in ("power-law", "bimodal", "flat"):
            rng = random.Random(seed + k * 31 + len(spectrum) * 7)
            tasks = _task_singular_values(spectrum, k, rng)
            u_losses = [_residual_loss(t, r) for t, r in zip(tasks, uniform_ranks)]
            u_mean = sum(u_losses) / k

            for rmin in (2, 4, 8):
                # Enforce ADR-0027 feasibility: if rmin*k > budget, clamp cleanly and flag.
                eff_budget = min(budget, int(ADR0027_CAP_PCT / 100.0 * k * R_FULL))
                for rmax in (32, 64):
                    if rmin * k > eff_budget:
                        ranks = [eff_budget // k] * k
                    else:
                        ranks = _allocate_energy(tasks, rmin, rmax, eff_budget)
                    active_pct = 100.0 * sum(ranks) / (k * R_FULL)
                    losses = [_residual_loss(t, r) for t, r in zip(tasks, ranks)]
                    mean_loss = sum(losses) / k
                    worst_loss = max(losses)
                    rows.append(
                        {
                            "K": k,
                            "r_min": rmin,
                            "r_max": rmax,
                            "spectrum": spectrum,
                            "ranks_min_max": f"{min(ranks)}-{max(ranks)}",
                            "active_param_pct": round(active_pct, 3),
                            "mean_loss": round(mean_loss, 4),
                            "worst_task_loss": round(worst_loss, 4),
                            "mean_accuracy": round(1.0 - mean_loss, 4),
                            "worst_task_accuracy": round(1.0 - worst_loss, 4),
                            "uniform_loss": round(u_mean, 4),
                            "loss_gap_vs_uniform": round(mean_loss - u_mean, 4),
                        }
                    )
    return rows


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2))
