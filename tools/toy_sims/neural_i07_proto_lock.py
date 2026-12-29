#!/usr/bin/env python3
"""Real PyTorch prototype-router continual-learning sim under 10x skew (I-07).

Models K=8 experts (slot 0 reserved replay slot; slots 1..7 domain experts) with
a real tiny PyTorch MLP encoder (Linear->GELU->Linear) and per-slot PyTorch
Linear(16, 4) expert heads trained online with AdamW on a 10x-skewed multi-task
stream (T1 = task 0). Compares 4 arms across 3 seeds (0, 1, 2):
  - fixed:                   constant claim threshold 0.55, no slot locking
  - cosine_unlocked:         cosine annealing 0.78 -> 0.42, no slot locking
  - cosine_locked:           cosine annealing 0.78 -> 0.42 WITH slot locking
                             (oracle task_id lookup at train & eval; upper bound)
  - cosine_locked_sim_infer: cosine annealing 0.78 -> 0.42 WITH slot locking
                             during TRAINING only; eval/inference uses PURE
                             per-sample cosine-similarity routing with ZERO
                             task_id oracle lookup!

Measures real held-out load_ratio (max/mean >= 1.0), dead_expert_fraction,
replay_slot_collisions, t1_initial_acc, t1_final_acc, t1_bwt (final - initial),
mean_final_acc across all 7 domain tasks, and routing_agreement_vs_oracle.
Saves JSON output to tools/toy_sims/results/neural_i07_proto_lock.json.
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

K_SLOTS = 8          # slot 0 = reserved replay; slots 1..7 = domain experts
N_TASKS = 7          # T1 = task 0, plus 6 subsequent tasks
X_DIM = 24
H_DIM = 32
Z_DIM = 16
N_CLASSES = 4
STREAM_STEPS = 420   # real AdamW online steps across skewed multi-task stream
T1_WARMUP_STEPS = 60 # pure T1 phase to establish baseline t1_initial_acc
BATCH_SIZE = 32
EVAL_PER_TASK = 128
LR = 1e-2
T_START = 0.78
T_END = 0.42
T_FIXED = 0.55
SEEDS = (0, 1, 2)
ARMS = ("fixed", "cosine_unlocked", "cosine_locked", "cosine_locked_sim_infer")

OUT_PATH = Path(__file__).resolve().parent / "results" / "neural_i07_proto_lock.json"


class FeatureEncoder(nn.Module):
    def __init__(self, x_dim: int = X_DIM, h_dim: int = H_DIM, z_dim: int = Z_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(x_dim, h_dim),
            nn.GELU(),
            nn.Linear(h_dim, z_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class ExpertBank(nn.Module):
    def __init__(self, k: int = K_SLOTS, z_dim: int = Z_DIM, n_classes: int = N_CLASSES):
        super().__init__()
        self.heads = nn.ModuleList([nn.Linear(z_dim, n_classes) for _ in range(k)])

    def forward_slot(self, slot: int, z: torch.Tensor) -> torch.Tensor:
        return self.heads[slot](z)


def _threshold(arm: str, progress: float) -> float:
    if arm == "fixed":
        return T_FIXED
    return T_END + 0.5 * (T_START - T_END) * (1.0 + math.cos(math.pi * progress))


def _make_task_data(seed: int, device: torch.device) -> tuple[list[torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]]:
    """Build 7 synthetic tasks with distinct centroids and class hyperplanes (zero train/eval overlap)."""
    gen = torch.Generator().manual_seed(seed * 3001 + 29)
    centroids = []
    eval_sets = []
    for t in range(N_TASKS):
        c = F.normalize(torch.randn(X_DIM, generator=gen), dim=-1) * 1.4
        centroids.append(c.to(device))
        w_cls = torch.randn(X_DIM, N_CLASSES, generator=gen)
        x_ev = c.unsqueeze(0) + torch.randn(EVAL_PER_TASK, X_DIM, generator=gen) * 0.55
        y_ev = (x_ev @ w_cls).argmax(dim=-1)
        eval_sets.append((x_ev.to(device), y_ev.to(device), w_cls.to(device)))
    return centroids, eval_sets


@torch.no_grad()
def _eval_task(encoder: FeatureEncoder, bank: ExpertBank, slot: int, x_ev: torch.Tensor, y_ev: torch.Tensor) -> float:
    z = encoder(x_ev)
    logits = bank.forward_slot(slot, z)
    return float((logits.argmax(dim=-1) == y_ev).float().mean().item())


def run_one(seed: int, arm: str, device: torch.device) -> dict:
    torch.manual_seed(seed)
    encoder = FeatureEncoder().to(device)
    bank = ExpertBank().to(device)
    # Freeze encoder after tiny random projection? No — train encoder + active head jointly with AdamW!
    centroids, eval_sets = _make_task_data(seed, device)
    # Store replay centroid as mean of centroids (slot 0 reserved replay).
    replay_proto = F.normalize(torch.stack(centroids).mean(dim=0), dim=-1)

    with torch.no_grad():
        protos: list[torch.Tensor] = [encoder(replay_proto.unsqueeze(0)).squeeze(0)]
    locked_slots: dict[int, int] = {}  # task_id -> locked slot_id (only used in cosine_locked)
    slot_owner: dict[int, int] = {}    # slot_id -> owning task_id
    slot_counts = [0] * K_SLOTS
    replay_collisions = 0
    gen = torch.Generator().manual_seed(seed * 7001 + 11)

    # 10x skew weights: tasks 1, 2 dominant (10), tasks 0, 3 medium (3), tasks 4, 5, 6 rare (1).
    weights = torch.tensor([3.0, 10.0, 10.0, 3.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    probs = weights / weights.sum()

    # Dedicated AdamW optimizer per component so online updates stay clean.
    opt = torch.optim.AdamW(list(encoder.parameters()) + list(bank.parameters()), lr=LR, weight_decay=1e-4)

    def sample_batch(task_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        c = centroids[task_id]
        w_cls = eval_sets[task_id][2]
        x = c.unsqueeze(0) + torch.randn(BATCH_SIZE, X_DIM, generator=gen).to(device) * 0.55
        y = (x @ w_cls).argmax(dim=-1)
        return x, y

    def route_and_update(task_id: int, step_idx: int, total_steps: int, lock_enabled: bool) -> int:
        nonlocal replay_collisions
        progress = step_idx / max(1, total_steps - 1)
        thr = _threshold(arm, progress)
        x, y = sample_batch(task_id)
        z = encoder(x)
        z_mean = F.normalize(z.detach().mean(dim=0), dim=-1)

        if lock_enabled and task_id in locked_slots:
            chosen = locked_slots[task_id]
        else:
            proto_mat = torch.stack(protos)  # [len(protos), Z_DIM]
            sims = proto_mat @ z_mean
            best_sim = float(sims.max().item())
            best_slot = int(sims.argmax().item())

            if lock_enabled and best_slot in slot_owner and slot_owner[best_slot] != task_id:
                # Find best unlocked non-replay slot, or allocate a new slot.
                candidate = None
                for s in range(1, len(protos)):
                    if s not in slot_owner:
                        if candidate is None or float(sims[s].item()) > float(sims[candidate].item()):
                            candidate = s
                if candidate is not None and float(sims[candidate].item()) >= thr:
                    chosen = candidate
                elif len(protos) < K_SLOTS:
                    chosen = len(protos)
                    protos.append(z_mean.clone())
                else:
                    chosen = best_slot
            elif best_sim >= thr and best_slot != 0:
                chosen = best_slot
                protos[chosen] = F.normalize(0.92 * protos[chosen] + 0.08 * z_mean, dim=-1)
            elif len(protos) < K_SLOTS:
                chosen = len(protos)
                protos.append(z_mean.clone())
            else:
                chosen = best_slot

            if lock_enabled and chosen != 0 and task_id not in locked_slots and chosen not in slot_owner:
                locked_slots[task_id] = chosen
                slot_owner[chosen] = task_id

        if chosen == 0:
            replay_collisions += 1
        slot_counts[chosen] += 1

        logits = bank.forward_slot(chosen, z)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return chosen

    lock_enabled = arm in ("cosine_locked", "cosine_locked_sim_infer")
    oracle_eval = arm == "cosine_locked"
    # Phase 1: T1 warmup -> establish t1_initial_acc on T1's claimed slot.
    t1_slot = 1
    for s in range(T1_WARMUP_STEPS):
        t1_slot = route_and_update(0, s, STREAM_STEPS, lock_enabled)
    t1_initial_acc = _eval_task(encoder, bank, t1_slot, eval_sets[0][0], eval_sets[0][1])

    # Phase 2: 10x-skewed multi-task continual stream.
    for s in range(T1_WARMUP_STEPS, STREAM_STEPS):
        task_id = int(torch.multinomial(probs, 1, generator=gen).item())
        route_and_update(task_id, s, STREAM_STEPS, lock_enabled)

    # Evaluate T1 retention (BWT) and all tasks.
    # For cosine_locked_sim_infer, eval uses PURE per-sample similarity routing (ZERO task_id oracle!).
    task_accs = []
    agree_hits = 0
    total_eval_samples = 0
    t1_final_acc = _eval_task(encoder, bank, t1_slot, eval_sets[0][0], eval_sets[0][1])

    with torch.no_grad():
        domain_protos = torch.stack(protos[1:]) if len(protos) > 1 else None
        for t in range(N_TASKS):
            x_ev, y_ev, _ = eval_sets[t]
            oracle_slot = locked_slots.get(t, t1_slot if t == 0 else -1)
            if oracle_eval and t in locked_slots:
                sl = locked_slots[t]
                acc = _eval_task(encoder, bank, sl, x_ev, y_ev)
                if oracle_slot != -1:
                    agree_hits += x_ev.shape[0]
                total_eval_samples += x_ev.shape[0]
            elif arm == "cosine_locked_sim_infer":
                # PURE per-sample similarity routing over frozen domain prototypes (zero task_id!).
                z_ev = encoder(x_ev)
                if domain_protos is not None:
                    chosen_slots = (z_ev @ domain_protos.T).argmax(dim=-1) + 1  # [N]
                else:
                    chosen_slots = torch.zeros(x_ev.shape[0], dtype=torch.long, device=x_ev.device)
                correct = 0
                for s_id in range(K_SLOTS):
                    mask = chosen_slots == s_id
                    if bool(mask.any().item()):
                        preds = bank.forward_slot(s_id, z_ev[mask]).argmax(dim=-1)
                        correct += int((preds == y_ev[mask]).sum().item())
                acc = correct / max(1, x_ev.shape[0])
                if t == 0:
                    t1_final_acc = acc
                if oracle_slot != -1:
                    agree_hits += int((chosen_slots == oracle_slot).sum().item())
                total_eval_samples += x_ev.shape[0]
            else:
                zt = encoder(centroids[t].unsqueeze(0)).squeeze(0)
                if domain_protos is not None:
                    sims = domain_protos @ zt
                    sl = int(sims.argmax().item()) + 1
                else:
                    sl = 0
                acc = _eval_task(encoder, bank, sl, x_ev, y_ev)
                if oracle_slot != -1 and sl == oracle_slot:
                    agree_hits += x_ev.shape[0]
                total_eval_samples += x_ev.shape[0]
            task_accs.append(acc)

    routing_agree = agree_hits / max(1, total_eval_samples)
    domain_counts = slot_counts[1:]
    mean_load = sum(domain_counts) / max(1, len(domain_counts))
    load_ratio = max(domain_counts) / mean_load if mean_load > 0 else float("inf")
    dead_frac = sum(1 for c in domain_counts if c < 0.005 * STREAM_STEPS) / max(1, len(domain_counts))

    return {
        "seed": seed,
        "arm": arm,
        "load_ratio": round(load_ratio, 6),
        "dead_expert_fraction": round(dead_frac, 6),
        "replay_slot_collisions": round(replay_collisions / STREAM_STEPS, 6),
        "t1_initial_acc": round(t1_initial_acc, 6),
        "t1_final_acc": round(t1_final_acc, 6),
        "t1_bwt": round(t1_final_acc - t1_initial_acc, 6),
        "mean_final_acc": round(statistics.fmean(task_accs), 6),
        "rare_tasks_final_acc": round(statistics.fmean(task_accs[4:]), 6),
        "routing_agreement_vs_oracle": round(routing_agree, 6),
        "slot_counts": slot_counts,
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
    device = torch.device("cpu")
    runs = []
    summary = []
    keys = (
        "load_ratio",
        "dead_expert_fraction",
        "replay_slot_collisions",
        "t1_initial_acc",
        "t1_final_acc",
        "t1_bwt",
        "mean_final_acc",
        "rare_tasks_final_acc",
        "routing_agreement_vs_oracle",
    )
    for arm in ARMS:
        arm_rows = [run_one(seed, arm, device) for seed in SEEDS]
        runs.extend(arm_rows)
        summary.append({"arm": arm, "n_seeds": len(SEEDS), **_agg(arm_rows, keys)})

    wall = round(time.perf_counter() - t0, 3)
    payload = {
        "schema_version": 1,
        "simulation": "neural_i07_proto_lock",
        "method": "Real PyTorch MLP encoder + per-slot Linear expert bank trained online with AdamW across 10x-skewed multi-task streams (T1 warmup + continual phase).",
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "platform": platform.platform(),
            "wall_time_s": wall,
        },
        "hyperparams": {
            "k_slots": K_SLOTS,
            "n_tasks": N_TASKS,
            "x_dim": X_DIM,
            "h_dim": H_DIM,
            "z_dim": Z_DIM,
            "stream_steps": STREAM_STEPS,
            "t1_warmup_steps": T1_WARMUP_STEPS,
            "batch_size": BATCH_SIZE,
            "eval_per_task": EVAL_PER_TASK,
            "lr": LR,
            "t_start": T_START,
            "t_end": T_END,
            "t_fixed": T_FIXED,
            "seeds": list(SEEDS),
            "skew_weights": [3.0, 10.0, 10.0, 3.0, 1.0, 1.0, 1.0],
        },
        "summary": summary,
        "runs": runs,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"out": str(OUT_PATH), "wall_time_s": wall, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
