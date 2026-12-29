"""Shared deterministic helpers for small, CPU-friendly falsification fixtures."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
SEED = 46046

def dump(name, data):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')

def softmax(x, axis=-1):
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)

def ce(logits, labels):
    p = softmax(logits)
    return float(-np.log(np.maximum(p[np.arange(len(labels)), labels], 1e-12)).mean())
