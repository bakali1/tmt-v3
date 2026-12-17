"""Pretrain entry point for the Phase 2 bake-off arms (frozen interface).

Reference: unified plan §8 Phase 2 + §5 precision matrix. The trainer is
token-batched over packed sequences, FP16 AMP + GradScaler with FP32 master
weights on T4, FP32 norms/RoPE/softmax/loss/delta state/keys/inversions/gates.
S3 checkpoint sync is wired through train.sync_hook (open_sync_hook): promotion
boundaries enqueue, and a FAILED sync stops the run loudly.

Filled in Phase 2 Wave 1 (W-C4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: Bake-off arms (unified plan §8 Phase 2).
BAKEOFF_ARMS = ("window", "hybrid", "tmt0")


@dataclass
class PretrainConfig:
    arm: str = "window"  # one of BAKEOFF_ARMS
    d_model: int = 640
    n_layers: int = 12
    d_ff: int = 1280
    window: int = 512
    chunk: int = 64
    vocab: str = "byte"
    seq_len: int = 1024
    batch_size: int = 8
    lr: float = 3e-4
    wd: float = 0.1
    steps: int = 1000
    seed: int = 0
    precision: str = "fp32"  # "fp16-amp" on T4
    sync: bool = False  # S3: mirror promoted checkpoints to HuggingFace
    out_dir: str = "runs/pretrain"
    extras: dict[str, Any] = field(default_factory=dict)


def train_arm(cfg: PretrainConfig, data: Any, sync_hook: Any = None) -> dict:
    """Train one arm and return metrics (bpb±SE, tok/s, parity, checkpoint tags)."""
    raise NotImplementedError
