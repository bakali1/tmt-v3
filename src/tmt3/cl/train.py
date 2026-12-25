"""Phase 4a model assembly, frozen-base loading and fresh-optimizer helpers.

The Phase 3 base checkpoint carries its own Phase 3 optimizer state.  Phase 4a
arms deliberately do NOT resume that optimizer: every trained arm builds a
fresh AdamW (``reset_optimizer=True``) with zero first/second moments.  These
helpers make that contract explicit and testable.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from tmt3 import checkpoint_hub as hub
from tmt3.cl import lora as lora_mod
from tmt3.cl import upload as upload_mod
from tmt3.train import pretrain

#: Locked Phase 3 substrate (base checkpoint shape)
BASE_SUBSTRATE = {
    "arm": "window",
    "d_model": 640,
    "n_layers": 12,
    "d_ff": 1280,
    "window": 512,
    "chunk": 64,
    "vocab": "byte",
    "seq_len": 1024,
    "n_heads": 8,
}

#: Tiny CPU model used by smoke tests / fast plumbing checks (not 49M).
TINY_SUBSTRATE = {
    "arm": "window",
    "d_model": 32,
    "n_layers": 2,
    "d_ff": 64,
    "window": 8,
    "chunk": 8,
    "vocab": "byte",
    "seq_len": 32,
    "n_heads": 4,
}

#: Hyperparameters pinned per arm
ARM_HYPERPARAMS: dict[str, dict[str, Any]] = {
    "A0": {
        "trainable": False,
        "optimizer": None,
        "replay_ratio": 0.0,
        "lr": None,
        "weight_decay": None,
        "grad_clip": None,
        "betas": None,
        "reset_optimizer": None,
    },
    "A1": {
        "trainable": True,
        "optimizer": "full_adamw",
        "replay_ratio": 0.0,
        "lr": 1e-4,
        "weight_decay": 0.1,
        "grad_clip": 1.0,
        "betas": (0.9, 0.95),
        "reset_optimizer": True,
    },
    "A2": {
        "trainable": True,
        "optimizer": "full_adamw",
        "replay_ratio": 0.25,
        "lr": 1e-4,
        "weight_decay": 0.1,
        "grad_clip": 1.0,
        "betas": (0.9, 0.95),
        "reset_optimizer": True,
    },
    "A3": {
        "trainable": True,
        "optimizer": "lora_adamw",
        "replay_ratio": 0.25,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "betas": (0.9, 0.95),
        "reset_optimizer": True,
        "lora_rank": 16,
        "lora_alpha": 32.0,
        "lora_scale": 32.0 / 16.0,
        "lora_targets": list(lora_mod.LORA_TARGETS),
    },
    "A4": {
        "trainable": False,
        "optimizer": None,
        "replay_ratio": 0.0,
        "lr": None,
        "weight_decay": None,
        "grad_clip": None,
        "betas": None,
        "reset_optimizer": None,
    },
}

ARMS = ("A0", "A1", "A2", "A3", "A4")


def build_pretrain_config(
    *,
    substrate: Mapping[str, Any],
    seq_len: int | None = None,
    batch_size: int = 8,
    precision: str = "fp32",
    seed: int = 0,
    out_dir: str = "runs/phase4a",
) -> pretrain.PretrainConfig:
    values = dict(substrate)
    n_heads = int(values.pop("n_heads", 8))
    arm = str(values.pop("arm", "window"))
    seq = int(seq_len if seq_len is not None else values.pop("seq_len", 1024))
    values["seq_len"] = seq
    return pretrain.PretrainConfig(
        arm=arm,
        d_model=int(values["d_model"]),
        n_layers=int(values["n_layers"]),
        d_ff=int(values["d_ff"]),
        window=int(values["window"]),
        chunk=int(values.get("chunk", 64)),
        vocab=str(values.get("vocab", "byte")),
        seq_len=seq,
        batch_size=int(batch_size),
        lr=3e-4,
        wd=0.1,
        steps=1,
        seed=int(seed),
        precision=str(precision),
        out_dir=str(out_dir),
        extras={"n_heads": n_heads},
    )


def build_model(
    pretrain_cfg: pretrain.PretrainConfig,
    *,
    device,
):
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("Phase 4a training needs torch; set TMT_TORCH_SITE")
    torch.manual_seed(int(pretrain_cfg.seed))
    model = pretrain.ArmModel(pretrain_cfg)
    model.to(device)
    return model


def load_base_weights(
    model,
    checkpoint_path: str | Any,
    *,
    expected_sha256: str | None = None,
    verify_sha: bool = True,
) -> dict[str, Any]:
    """Load ONLY the base weights from a Phase 3 checkpoint (no optimizer).

    Phase 3 optimizer moments are deliberately ignored: Phase 4a starts from
    a fresh optimizer.  Parameter names and shapes must match the assembled
    base model exactly (``lora.*`` is attached only after this call).
    """
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("needs torch; set TMT_TORCH_SITE")
    path = str(checkpoint_path)
    if verify_sha and expected_sha256 is not None:
        digest = hub.sha256_file(path)
        if digest != expected_sha256:
            raise hub.HubCorruptionError(
                f"base checkpoint sha256 {digest[:12]} != pinned {expected_sha256[:12]}"
            )
    payload = hub.load_checkpoint(path)
    named = dict(model.named_parameters())
    if any(name.startswith("lora.") for name in named):
        raise ValueError("load_base_weights must run before attach_lora")
    named_base = {name: p for name, p in named.items() if not name.startswith("lora.")}
    missing = sorted(set(named_base) - set(payload.params))
    unknown = sorted(set(payload.params) - set(named_base))
    if missing or unknown:
        raise ValueError(
            f"base checkpoint {path} does not match the model: missing "
            f"{missing[:5]}, unknown {unknown[:5]}"
        )
    with torch.no_grad():
        for name, param in named_base.items():
            value = torch.from_numpy(np.array(payload.params[name]))
            if tuple(value.shape) != tuple(param.shape):
                raise ValueError(
                    f"base parameter {name!r}: shape {tuple(value.shape)} "
                    f"!= model {tuple(param.shape)}"
                )
            param.copy_(value.to(dtype=param.dtype, device=param.device))
    return {
        "path": path,
        "step": payload.step,
        "stream_pos": payload.stream_pos,
        "param_count": len(named_base),
        "base_optimizer_state_loaded": False,
        "base_optimizer_entries_ignored": len(payload.optimizer),
        "base_sha256": hub.sha256_file(path),
    }


def attach_arm_adapters(
    model,
    arm: str,
    *,
    seed: int = 0,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
) -> lora_mod.LoRAAdapters | None:
    """Attach LoRA for A3 and freeze/unfreeze base parameters by arm."""
    arm = str(arm).upper()
    if arm == "A3":
        adapters = lora_mod.attach_lora(
            model,
            rank=int(lora_rank),
            alpha=float(lora_alpha),
            seed=int(seed),
        )
        return adapters
    # A0/A1/A2/A4 have no adapters.
    for param in model.parameters():
        param.requires_grad_(arm in ("A1", "A2"))
    return None


def _optimizer_params(model, arm: str) -> list[Any]:
    arm = str(arm).upper()
    if arm in ("A1", "A2"):
        return [p for p in model.parameters() if p.requires_grad]
    if arm == "A3":
        if not hasattr(model, "lora"):
            raise ValueError("A3 optimizer requires attached LoRA adapters")
        return [p for p in model.lora.parameters()]
    return []


def build_cl_optimizer(
    model,
    arm: str,
    *,
    lr: float | None = None,
    weight_decay: float | None = None,
    betas: tuple[float, float] | None = None,
    clip: float | None = None,
):
    """Build a FRESH AdamW (``reset_optimizer=True``) for the trained arm.

    No optimizer state is loaded from the base checkpoint; the returned
    optimizer has an empty ``state`` dict (all moments implicitly zero).
    """
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("needs torch; set TMT_TORCH_SITE")
    arm = str(arm).upper()
    hp = ARM_HYPERPARAMS[arm]
    if not hp["trainable"]:
        return None, {
            "trainable": False,
            "optimizer": None,
            "reset_optimizer": False,
            "fresh_optimizer": False,
            "state_entries_before_step": 0,
            "moments_zero": True,
            "param_count": 0,
            "param_elements": 0,
            "lr": None,
            "weight_decay": None,
            "grad_clip": None,
            "betas": None,
        }
    lr_value = float(hp["lr"] if lr is None else lr)
    wd_value = float(hp["weight_decay"] if weight_decay is None else weight_decay)
    betas_value = tuple(hp["betas"] if betas is None else betas)
    clip_value = float(hp["grad_clip"] if clip is None else clip)
    params = _optimizer_params(model, arm)
    if not params:
        raise ValueError(f"no trainable parameters for arm {arm}")
    optimizer = torch.optim.AdamW(
        params, lr=lr_value, weight_decay=wd_value, betas=betas_value
    )
    # Fresh-optimizer verification: state is empty before the first step
    # (an empty state dict means implicit zero m and v for every parameter).
    fresh = not optimizer.state
    moments_zero = fresh
    if not fresh:
        raise RuntimeError("fresh optimizer unexpectedly carries state")
    report = {
        "trainable": True,
        "optimizer": hp["optimizer"],
        "reset_optimizer": True,
        "fresh_optimizer": True,
        "state_entries_before_step": len(optimizer.state),
        "moments_zero": bool(moments_zero),
        "param_count": len(params),
        "param_elements": int(sum(p.numel() for p in params)),
        "lr": lr_value,
        "weight_decay": wd_value,
        "grad_clip": clip_value,
        "betas": [float(betas_value[0]), float(betas_value[1])],
        "phase3_optimizer_loaded": False,
    }
    return optimizer, report


def optimizer_state_zero(optimizer) -> bool:
    """True iff every tracked moment tensor is exactly zero (or state empty)."""
    torch = pretrain.torch
    if torch is None:
        return True
    for state in optimizer.state.values():
        for key in ("exp_avg", "exp_avg_sq"):
            tensor = state.get(key)
            if tensor is not None and bool(torch.any(tensor != 0).item()):
                return False
    return True


def _param_names_for_arm(model, arm: str) -> dict[int, str]:
    arm = str(arm).upper()
    if arm == "A3":
        if not hasattr(model, "lora"):
            raise ValueError("A3 requires lora")
        return {
            id(p): f"lora.{name}" for name, p in model.lora.named_parameters()
        }
    return {
        id(p): name
        for name, p in model.named_parameters()
        if not name.startswith("lora.")
    }


def export_arm_params(model, arm: str) -> dict[str, np.ndarray]:
    """NumPy parameter arrays for checkpointing/upload.

    A1/A2: all base weights (``weights``); A3: only ``lora.*`` adapters.
    """
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("needs torch")
    arm = str(arm).upper()
    named = _param_names_for_arm(model, arm)
    if arm == "A3":
        params = {
            f"lora.{name}": param.detach().cpu().numpy().copy()
            for name, param in model.lora.named_parameters()
        }
    else:
        params = {
            name: param.detach().cpu().numpy().copy()
            for name, param in model.named_parameters()
            if not name.startswith("lora.")
        }
    return params


def export_optimizer_state(optimizer, model, arm: str) -> dict[str, np.ndarray]:
    """Export AdamW moments keyed ``<param_name>::m`` / ``<param_name>::v``."""
    if optimizer is None:
        return {}
    names = _param_names_for_arm(model, arm)
    out: dict[str, np.ndarray] = {}
    for param, state in optimizer.state.items():
        name = names.get(id(param))
        if name is None:
            raise KeyError("optimizer references a parameter not in the arm")
        for key, suffix in (("exp_avg", "m"), ("exp_avg_sq", "v")):
            tensor = state.get(key)
            if tensor is not None:
                out[f"{name}::{suffix}"] = (
                    tensor.detach().cpu().numpy().copy()
                )
    return out


def load_optimizer_state(
    optimizer,
    model,
    arm: str,
    saved_optimizer: Mapping[str, np.ndarray],
    *,
    step: int,
) -> None:
    """Restore AdamW moments (if present) into a freshly built optimizer."""
    torch = pretrain.torch
    if optimizer is None or not saved_optimizer:
        return
    arm_norm = str(arm).upper()
    id_to_param: dict[str, Any] = {}
    if arm_norm == "A3":
        if not hasattr(model, "lora"):
            raise ValueError("cannot restore A3 optimizer without lora")
        for n, p in model.lora.named_parameters():
            id_to_param[f"lora.{n}"] = p
    else:
        for n, p in model.named_parameters():
            if not n.startswith("lora."):
                id_to_param[n] = p
    grouped: dict[str, dict[str, np.ndarray]] = {}
    for key, value in saved_optimizer.items():
        name, sep, suffix = str(key).rpartition("::")
        if not sep or suffix not in ("m", "v"):
            continue
        grouped.setdefault(name, {})[suffix] = np.asarray(value)
    for name, moments in grouped.items():
        param = id_to_param.get(name)
        if param is None:
            raise KeyError(f"optimizer state references unknown parameter {name!r}")
        if "m" in moments and "v" in moments:
            m_t = torch.from_numpy(moments["m"]).to(device=param.device, dtype=param.dtype)
            v_t = torch.from_numpy(moments["v"]).to(device=param.device, dtype=param.dtype)
            if tuple(m_t.shape) != tuple(param.shape) or tuple(v_t.shape) != tuple(param.shape):
                raise ValueError(
                    f"optimizer state {name!r}: moments shape != parameter shape"
                )
            optimizer.state[param] = {
                "step": torch.tensor(float(step), dtype=torch.float32),
                "exp_avg": m_t,
                "exp_avg_sq": v_t,
            }


def adapter_state_dict(model) -> dict[str, Any]:
    """In-memory adapter tensors keyed by ``lora.*`` name."""
    if not hasattr(model, "lora"):
        return {}
    return {
        f"lora.{name}": param.detach().clone()
        for name, param in model.lora.named_parameters()
    }


def load_adapter_tensors(model, saved_params: Mapping[str, np.ndarray], arm: str) -> None:
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("needs torch")
    arm = str(arm).upper()
    if arm == "A3":
        if not hasattr(model, "lora"):
            raise ValueError("cannot load A3 adapter params without lora")
        adapters = {
            f"lora.{name}": param
            for name, param in model.lora.named_parameters()
        }
        missing = sorted(set(adapters) - set(saved_params))
        unknown = sorted(set(saved_params) - set(adapters))
        if missing or unknown:
            raise ValueError(
                f"adapter checkpoint mismatch: missing {missing[:5]}, "
                f"unknown {unknown[:5]}"
            )
        with torch.no_grad():
            for name, param in adapters.items():
                value = torch.from_numpy(np.array(saved_params[name]))
                if tuple(value.shape) != tuple(param.shape):
                    raise ValueError(
                        f"adapter {name!r}: shape {tuple(value.shape)} != "
                        f"{tuple(param.shape)}"
                    )
                param.data.copy_(value.to(dtype=param.dtype, device=param.device))
        return
    # Full-weight A1/A2 resume: copy weights onto base params.
    saved = {k: v for k, v in saved_params.items() if not k.startswith("lora.")}
    named = {
        name: param
        for name, param in model.named_parameters()
        if not name.startswith("lora.")
    }
    missing = sorted(set(named) - set(saved))
    unknown = sorted(set(saved) - set(named))
    if missing or unknown:
        raise ValueError(
            f"weight checkpoint mismatch: missing {missing[:5]}, unknown {unknown[:5]}"
        )
    with torch.no_grad():
        for name, param in named.items():
            value = torch.from_numpy(np.array(saved[name]))
            if tuple(value.shape) != tuple(param.shape):
                raise ValueError(
                    f"parameter {name!r}: shape {tuple(value.shape)} != "
                    f"{tuple(param.shape)}"
                )
            param.data.copy_(value.to(dtype=param.dtype, device=param.device))


def save_arm_checkpoint(
    path: str | Any,
    *,
    model,
    optimizer,
    arm: str,
    seed: int,
    step: int,
    stream_pos: int,
    rng: np.random.Generator,
    base_checkpoint: Mapping[str, Any],
    lora_config: Mapping[str, Any] | None,
    extra_state: Mapping[str, Any],
) -> dict[str, Any]:
    """Save a checkpoint_hub-valid Phase 4a checkpoint for A1/A2/A3."""
    arm = str(arm).upper()
    if arm not in ("A1", "A2", "A3"):
        raise ValueError(f"no checkpoints for arm {arm}")
    kind = "adapter" if arm == "A3" else "weights"
    params = export_arm_params(model, arm)
    opt_state = export_optimizer_state(optimizer, model, arm)
    if not opt_state:
        # checkpoint_hub requires optimizer arrays; an untrained step has no
        # moments yet, so store explicit zero moments for the arm params.
        opt_state = {
            f"{name}::m": np.zeros_like(arr) for name, arr in params.items()
        }
        opt_state.update(
            {f"{name}::v": np.zeros_like(arr) for name, arr in params.items()}
        )
    upload_mod.save_phase4a_checkpoint(
        path,
        arm=arm,
        seed=seed,
        checkpoint_kind=kind,
        params=params,
        optimizer=opt_state,
        rng=rng,
        stream_pos=int(stream_pos),
        step=int(step),
        base_checkpoint=base_checkpoint,
        lora_config=lora_config,
        extra_state=extra_state,
    )
    return {
        "path": str(path),
        "arm": arm,
        "seed": int(seed),
        "kind": kind,
        "step": int(step),
        "stream_pos": int(stream_pos),
        "params": len(params),
        "param_arrays": len(opt_state),
    }


__all__ = [
    "ARM_HYPERPARAMS",
    "ARMS",
    "BASE_SUBSTRATE",
    "TINY_SUBSTRATE",
    "adapter_state_dict",
    "attach_arm_adapters",
    "build_cl_optimizer",
    "build_model",
    "build_pretrain_config",
    "export_arm_params",
    "export_optimizer_state",
    "load_adapter_tensors",
    "load_base_weights",
    "load_optimizer_state",
    "optimizer_state_zero",
    "save_arm_checkpoint",
]
