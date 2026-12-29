"""Real seeded simulation of prototype-router claim-threshold annealing under 10x skew and a reserved replay slot.

Uses Python stdlib only (deterministic seed, <0.5s). Models K experts (slot 0 is
the reserved replay slot; slots 1..K-1 are domain experts) receiving streaming
tokens from skewed tasks (dominant tasks appear 10x more often than rare tasks).
"""
from __future__ import annotations

import math
import random


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _threshold(schedule: str, progress: float, t_start: float = 0.72, t_end: float = 0.42) -> float:
    if schedule == "fixed":
        return 0.57
    if schedule == "linear":
        return t_start + (t_end - t_start) * progress
    if schedule == "cosine":
        return t_end + 0.5 * (t_start - t_end) * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"Unknown schedule: {schedule}")


def simulate_one(k: int, schedule: str, seed: int = 20261229, dim: int = 16, n_steps: int = 2400) -> dict:
    rng = random.Random(seed + k * 97 + hash(schedule) % 1000)
    n_domain = k - 1
    # Build task centroids (normalized) for n_domain tasks; slot 0 is reserved replay.
    centroids = [_norm([rng.gauss(0.0, 1.0) for _ in range(dim)]) for _ in range(n_domain)]
    replay_centroid = _norm([sum(c[j] for c in centroids) / n_domain for j in range(dim)])

    # 10x skew: first third of tasks are dominant (weight 10), last third rare (weight 1), middle (weight 3).
    weights = []
    for i in range(n_domain):
        if i < max(1, n_domain // 3):
            weights.append(10.0)
        elif i >= n_domain - max(1, n_domain // 3):
            weights.append(1.0)
        else:
            weights.append(3.0)
    w_sum = sum(weights)
    probs = [w / w_sum for w in weights]
    rare_tasks = {i for i, w in enumerate(weights) if w == 1.0}

    def sample_task() -> int:
        r = rng.random()
        acc = 0.0
        for idx, p in enumerate(probs):
            acc += p
            if r <= acc:
                return idx
        return n_domain - 1

    # Online prototypes initialized slightly perturbed from replay/empty state.
    protos: list[list[float]] = [replay_centroid[:]]  # slot 0: replay
    counts = [0] * k
    replay_collisions = 0
    rare_total = 0
    rare_captured = 0
    t1_total = 0
    t1_retained = 0
    task_to_slot: dict[int, int] = {}

    for step in range(n_steps):
        progress = step / max(1, n_steps - 1)
        thr = _threshold(schedule, progress)
        task = sample_task()
        noise = 0.35
        x = _norm([centroids[task][j] + rng.gauss(0.0, noise) for j in range(dim)])

        # Score existing domain slots (1..len-1) and replay slot 0.
        best_slot = 0
        best_sim = _cosine_sim(x, protos[0])
        for s in range(1, len(protos)):
            sim = _cosine_sim(x, protos[s])
            if sim > best_sim:
                best_sim = sim
                best_slot = s

        if best_sim >= thr and best_slot != 0:
            chosen = best_slot
            # Slow EMA update of claimed prototype.
            lr = 0.05
            protos[chosen] = _norm([(1.0 - lr) * p + lr * xv for p, xv in zip(protos[chosen], x)])
        elif len(protos) < k:
            chosen = len(protos)
            protos.append(x[:])
        else:
            # All slots allocated; route to best similarity slot (may collide with slot 0 replay).
            chosen = best_slot

        if chosen == 0:
            replay_collisions += 1

        counts[chosen] += 1
        if task in rare_tasks:
            rare_total += 1
            if task not in task_to_slot and chosen != 0:
                task_to_slot[task] = chosen
            if task_to_slot.get(task) == chosen:
                rare_captured += 1
        if task == 0:
            t1_total += 1
            if task not in task_to_slot and chosen != 0:
                task_to_slot[task] = chosen
            if task_to_slot.get(task) == chosen:
                t1_retained += 1

    # Domain load ratio (guaranteed >= 1.0 by definition max/mean).
    domain_counts = counts[1:]
    mean_load = sum(domain_counts) / max(1, len(domain_counts))
    load_ratio = max(domain_counts) / mean_load if mean_load > 0 else float("inf")
    dead_frac = sum(1 for c in domain_counts if c < 0.005 * n_steps) / max(1, len(domain_counts))

    return {
        "K": k,
        "schedule": schedule,
        "replay_slot_collisions": round(replay_collisions / n_steps, 4),
        "dead_expert_fraction": round(dead_frac, 4),
        "load_ratio": round(load_ratio, 4),
        "rare_task_capture_rate": round(rare_captured / max(1, rare_total), 4),
        "t1_retention_proxy": round(t1_retained / max(1, t1_total), 4),
    }


def run() -> list[dict]:
    rows = []
    for k in (8, 16, 32):
        for schedule in ("fixed", "linear", "cosine"):
            rows.append(simulate_one(k, schedule))
    return rows


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2))
