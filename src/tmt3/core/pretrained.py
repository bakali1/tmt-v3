"""Track 4M pretrained core: offline search, HF loader, rank-16 LoRA, headroom gate.

Reference: unified plan §8 Phase 4M and §7.1 ruler 6 (headroom gate); swarm plan
W-M1. Track 4M runs the compressed-life arms on a pretrained 100-150M core, so
this module provides what must exist before any life run:

1. OFFLINE-FIRST MODEL SEARCH (:func:`scan_for_models` / :func:`find_offline_models`)
   - never download when the machine may already hold a checkpoint.
2. :class:`PretrainedCore` - a dependency-light loader (torch only; safetensors
   when importable, else ``torch.load``) for HF-style llama checkpoints that is
   frozen at load and exposes ``encode(ids) -> hidden`` and ``logits(ids)``.
3. :class:`LoRALinear` + :func:`attach_lora` - rank-16 adapters on the canonical
   target set (MLP ``down_proj`` + attention ``o_proj``), generic over the base
   model's shapes, countable before and after attachment.
4. :func:`headroom_gate` - §7.1 ruler 6: a domain survives only if the
   joint-trained CE improves on the base core by at least the pre-registered
   margin (default 5x the pilot SE).

Offline model search - 2026-12-17, repo HEAD bdf6201
-----------------------------------------------------
Roots: ``~/.cache/huggingface/hub``, ``~/models``, ``~/.cache/uv``, ``~/Projects``
(``$TMT_MODEL_SEARCH_ROOTS`` unset here) plus a wider pass over the other model
caches on the machine. Every ``config.json`` found, classified:

* ``models--Systran--faster-whisper-{tiny,base,medium}`` - whisper speech models,
  not text LMs;
* ``models--sentence-transformers--all-MiniLM-L6-v2`` and ``~/models/all-MiniLM-L6-v2``
  - sentence-embedding models, not causal LMs;
* ``~/models/moulsot.v0.3`` - Qwen3-ASR config (no weights), billions of params;
* ``~/.cache/tmt-teacher/LFM2.5-230M-Base`` - 230M LFM2, above the band and not
  a llama-style stack;
* ``~/programing/opensource/new-llm/Qwen3-1.7B`` - 1.7B, above the band;
* ``~/.lmstudio/hub/models/liquid/lfm2.5-1.2b`` - manifest only, no weights.

Result: **no 100-150M pretrained causal LM exists offline on this machine.**

Fallback, now VERIFIED on disk (2026-12-17, W-M1b): ``HuggingFaceTB/SmolLM2-135M``
- a llama-style model (30 layers, hidden 576, 9 heads / 3 KV heads, FFN 1536,
vocab 49152, max positions 8192, rope theta 100k, tied embeddings; see
:data:`SMOLLM2_135M_CONFIG`) downloaded to ``~/models/SmolLM2-135M``. Its real
``config.json`` matches every documented constant, and the state dict holds
**134,515,008** parameters across 272 tensors (the config-only estimate
:func:`estimate_params` gives 134,479,872 because it ignores norms). Nothing in
this module or its tests downloads anything.

Headroom gate numbers: **PENDING** (no life run has been trained yet). The
harness runs on the verified core; ``domains.json`` maps name ->
{"train": [ids], "eval": [ids]}::

    TMT_TORCH_SITE=<offline torch site-packages> .venv/bin/python -m tmt3.core.pretrained scan
    TMT_TORCH_SITE=<offline torch site-packages> PYTHONPATH=src \\
        .venv/bin/python -m tmt3.core.pretrained headroom \\
        --model-dir ~/models/SmolLM2-135M --domains domains.json

torch is not a repo dependency: it is imported from the environment or from the
site-packages directory named by ``$TMT_TORCH_SITE`` when set. Everything except
the torch classes (model search, parameter estimate, headroom gate) runs
without it.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import random
import statistics
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# optional torch / safetensors
# ---------------------------------------------------------------------------


def _import_optional(module_name: str):
    """Import ``module_name``, falling back to the $TMT_TORCH_SITE offline build."""
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError:
        site = os.environ.get("TMT_TORCH_SITE")
        if not site:
            return None
        if site not in sys.path:
            sys.path.append(site)
        try:
            return importlib.import_module(module_name)
        except ModuleNotFoundError:
            return None


#: The torch module (or None). Tests may monkeypatch this to simulate absence.
torch = _import_optional("torch")
#: ``safetensors.torch`` (or None): preferred weight format when importable.
safetensors_torch = _import_optional("safetensors.torch") if torch is not None else None


# ---------------------------------------------------------------------------
# model search (no torch needed)
# ---------------------------------------------------------------------------

#: The Track-4M core band from the plan (D6): a pretrained 100-150M core.
MODEL_BAND = (100_000_000, 150_000_000)

#: Default offline search roots, relative to $HOME (task list for W-M1).
DEFAULT_SEARCH_DIRS = (
    "~/.cache/huggingface/hub",
    "~/models",
    "~/.cache/uv",
    "~/Projects",
)

#: Directory names never worth descending into during the scan.
SCAN_PRUNE = ("node_modules", ".git", "__pycache__")

#: The Track-4M fallback core: SmolLM2-135M. Every value was checked against
#: the real config.json of the checkpoint at ~/models/SmolLM2-135M (2026-12-17).
SMOLLM2_135M_CONFIG = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "vocab_size": 49152,
    "hidden_size": 576,
    "intermediate_size": 1536,
    "num_hidden_layers": 30,
    "num_attention_heads": 9,
    "num_key_value_heads": 3,
    "tie_word_embeddings": True,
    "rms_norm_eps": 1e-5,
    "rope_theta": 100000.0,
    "max_position_embeddings": 8192,
}

#: True: SMOLLM2_135M_CONFIG was checked against the real offline config on
#: 2026-12-17 (W-M1b); the state dict holds 134,515,008 parameters.
SMOLLM2_135M_VERIFIED_OFFLINE = True


def search_roots(extra: list[str | os.PathLike] | None = None) -> list[Path]:
    """The offline search roots: plan defaults + $TMT_MODEL_SEARCH_ROOTS + extra.

    Missing directories are kept (the scan skips them) so the list is a stable
    description of where to look, not of what happens to exist.
    """
    raw = list(DEFAULT_SEARCH_DIRS)
    env = os.environ.get("TMT_MODEL_SEARCH_ROOTS")
    if env:
        raw.extend(part for part in env.split(os.pathsep) if part)
    if extra:
        raw.extend(str(part) for part in extra)
    seen: dict[Path, None] = {}
    for part in raw:
        path = Path(part).expanduser()
        seen.setdefault(path, None)
    return list(seen)


def estimate_params(config: Mapping) -> int | None:
    """Parameter count of a llama-style causal LM from its config, else None.

    Counts embeddings (tied or not), attention (GQA-aware) and SwiGLU
    projections; norms and biases are ignored (<0.1% at 100M+). Returns None
    when the config does not carry the llama-style fields - e.g. whisper
    (``d_model``), GPT-2 (``n_embd``) and OPT (``ffn_dim``) use other key names,
    so those families are reported as unclassified rather than mis-estimated.
    """
    required = ("hidden_size", "num_hidden_layers", "num_attention_heads", "vocab_size")
    if any(key not in config for key in required):
        return None
    hidden = int(config["hidden_size"])
    heads = int(config["num_attention_heads"])
    kv_heads = int(config.get("num_key_value_heads", heads))
    layers = int(config["num_hidden_layers"])
    vocab = int(config["vocab_size"])
    intermediate = int(config.get("intermediate_size", 4 * hidden))
    head_dim = int(config.get("head_dim", hidden // heads))
    embed = vocab * hidden
    total = embed if config.get("tie_word_embeddings") else 2 * embed
    per_layer = (
        hidden * heads * head_dim  # q_proj
        + 2 * hidden * kv_heads * head_dim  # k_proj + v_proj
        + heads * head_dim * hidden  # o_proj
        + 3 * hidden * intermediate  # gate_proj + up_proj + down_proj
    )
    return total + layers * per_layer


def in_band(params: int | None, band: tuple[int, int] = MODEL_BAND) -> bool:
    return params is not None and band[0] <= params <= band[1]


#: Config model types the loader can actually build (llama-style decoder stack).
#: The scan reports everything it finds, but only these count as usable cores.
LOADABLE_MODEL_TYPES = ("llama",)


@dataclass(frozen=True)
class ModelCandidate:
    """One ``config.json`` found by the offline scan, with its classification."""

    path: Path
    model_type: str
    params: int | None
    in_band: bool

    @property
    def loadable(self) -> bool:
        return self.model_type in LOADABLE_MODEL_TYPES

    @property
    def usable(self) -> bool:
        """In the 100-150M band AND a stack :class:`PretrainedCore` can load."""
        return self.in_band and self.loadable

    @property
    def reason(self) -> str:
        if self.params is None:
            return f"unclassified architecture ({self.model_type})"
        if not self.in_band:
            low, high = MODEL_BAND[0] / 1e6, MODEL_BAND[1] / 1e6
            return f"{self.params / 1e6:.1f}M params outside {low:.0f}-{high:.0f}M"
        if not self.loadable:
            return (
                f"{self.params / 1e6:.1f}M params in band but {self.model_type} is "
                f"not a loadable llama-style stack"
            )
        return f"{self.params / 1e6:.1f}M params in band"

    def to_dict(self) -> dict:
        return {
            "path": str(self.path),
            "model_type": self.model_type,
            "params": self.params,
            "in_band": self.in_band,
            "loadable": self.loadable,
            "reason": self.reason,
        }


def scan_for_models(
    roots: list[str | os.PathLike] | None = None,
    band: tuple[int, int] = MODEL_BAND,
) -> list[ModelCandidate]:
    """Every ``config.json`` under ``roots``, classified against ``band``.

    Local filesystem only - this never touches the network. Symlinks are not
    followed (HF hub snapshots are symlinked files, not directories, so they
    are still read), and heavy build directories are pruned.
    """
    candidates: list[ModelCandidate] = []
    seen_dirs: set[Path] = set()
    for root in roots if roots is not None else search_roots():
        root = Path(root).expanduser()
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in SCAN_PRUNE)
            if "config.json" not in filenames:
                continue
            directory = Path(dirpath)
            if directory in seen_dirs:
                continue
            seen_dirs.add(directory)
            try:
                raw = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(raw, dict):
                continue
            params = estimate_params(raw)
            candidates.append(
                ModelCandidate(
                    path=directory,
                    model_type=str(raw.get("model_type", "unknown")),
                    params=params,
                    in_band=in_band(params, band),
                )
            )
    return candidates


def find_offline_models(
    roots: list[str | os.PathLike] | None = None,
    band: tuple[int, int] = MODEL_BAND,
) -> list[ModelCandidate]:
    """In-band llama-style candidates: the 100-150M cores this loader can load."""
    return [c for c in scan_for_models(roots, band) if c.usable]


# ---------------------------------------------------------------------------
# headroom gate (§7.1 ruler 6) - no torch needed
# ---------------------------------------------------------------------------

#: Pre-registered default margin: base-core CE - joint CE >= 5 x pilot SE.
DEFAULT_HEADROOM_MARGIN_SE = 5.0


def headroom_gate(
    base_ce: Mapping[str, float],
    joint_ce: Mapping[str, float],
    pilot_se: float | Mapping[str, float],
    margin_se: float = DEFAULT_HEADROOM_MARGIN_SE,
) -> dict[str, dict]:
    """§7.1 ruler 6: keep a domain only if it has headroom over the base core.

    ``keep`` iff ``base_ce[d] - joint_ce[d] >= margin_se * pilot_se[d]`` - the
    plan's "≥5× pilot SE" is inclusive at exactly 5x. Domains whose joint CE is
    worse than the base CE are dropped regardless of the SE. The margin is
    pre-registered: callers pass it in (or take the default) before seeing the
    numbers; this function only applies it.

    ``pilot_se`` is one scalar or a per-domain mapping. Returns, per domain,
    ``{"decision": "keep"|"drop", "gap", "threshold", "pilot_se", "reason"}``.
    """
    if set(base_ce) != set(joint_ce):
        raise ValueError(
            f"base_ce and joint_ce must cover the same domains: "
            f"{sorted(set(base_ce) ^ set(joint_ce))} differ"
        )
    if isinstance(pilot_se, Mapping):
        if set(pilot_se) != set(base_ce):
            raise ValueError(
                f"pilot_se must cover exactly the domains: "
                f"{sorted(set(pilot_se) ^ set(base_ce))} differ"
            )
        se_by_domain = {d: float(pilot_se[d]) for d in base_ce}
    else:
        se_by_domain = {d: float(pilot_se) for d in base_ce}
    decisions: dict[str, dict] = {}
    for domain in sorted(base_ce):
        gap = float(base_ce[domain]) - float(joint_ce[domain])
        se = se_by_domain[domain]
        threshold = float(margin_se) * se
        if gap < 0:
            decision = "drop"
            reason = f"joint CE is worse than base by {-gap:.4f} nats - dropped"
        elif gap >= threshold:
            decision = "keep"
            reason = (
                f"gap {gap:.4f} >= {margin_se:g} x pilot SE "
                f"({margin_se:g} x {se:.4f} = {threshold:.4f})"
            )
        else:
            decision = "drop"
            reason = (
                f"gap {gap:.4f} < {margin_se:g} x pilot SE "
                f"({margin_se:g} x {se:.4f} = {threshold:.4f}) - no headroom"
            )
        decisions[domain] = {
            "decision": decision,
            "gap": gap,
            "threshold": threshold,
            "pilot_se": se,
            "reason": reason,
        }
    return decisions


# ---------------------------------------------------------------------------
# LoRA configuration (plan §4.1 / D9) - constants usable without torch
# ---------------------------------------------------------------------------

#: Canonical LoRA target set (plan §4.1): MLP down_proj + attention o_proj.
DEFAULT_LORA_TARGETS = ("down_proj", "o_proj")
#: Rank fixed by the plan's expert arithmetic (D9).
DEFAULT_LORA_RANK = 16
#: Substring that marks a LoRA parameter in ``named_parameters``.
LORA_PARAM_MARKERS = (".lora_A", ".lora_B")


def _is_lora_param_name(name: str) -> bool:
    return any(marker in name for marker in LORA_PARAM_MARKERS)


# ---------------------------------------------------------------------------
# torch: HF-style llama core, rank-16 LoRA, quick headroom harness
# ---------------------------------------------------------------------------

if torch is not None:  # pragma: no branch - the classes exist iff torch does
    nn = torch.nn
    F = torch.nn.functional

    # Phase 3.5 uses the byte ArmModel layout, distinct from the HF core below.
    def _arm_layers(model, x, start, stop):
        for index in range(start, stop):
            x = x + model.blocks[index](model.norms[index](x))
            x = x + model.mlps[index](model.mlp_norms[index](x))
        return x

    def forward_lower_trunk(model, ids, split_layer):
        """Residual stream entering norms[split_layer], before its routing hook."""
        return _arm_layers(model, model.frontend.embed(ids), 0, split_layer)

    def forward_upper_trunk(model, hidden, split_layer):
        """Resume at the split pre-hook, including the tied vocabulary head."""
        x = _arm_layers(model, hidden, split_layer, len(model.blocks))
        return model.frontend.logits(model.final_norm(x))

    @dataclass(frozen=True)
    class PretrainedConfig:
        """The llama-style fields this loader understands (HF config.json)."""

        vocab_size: int
        hidden_size: int
        intermediate_size: int
        num_hidden_layers: int
        num_attention_heads: int
        num_key_value_heads: int
        tie_word_embeddings: bool = False
        rms_norm_eps: float = 1e-6
        rope_theta: float = 10000.0
        model_type: str = "llama"
        head_dim: int | None = None

        def __post_init__(self) -> None:
            explicit = self.head_dim
            if explicit is not None and (
                isinstance(explicit, bool)
                or not isinstance(explicit, int)
                or explicit <= 0
            ):
                raise ValueError(
                    f"head_dim must be a positive integer, got {explicit!r}"
                )
            # Keep the explicit value so to_dict() omits head_dim when the
            # source config did not specify one; expose the effective value.
            object.__setattr__(self, "_explicit_head_dim", explicit)
            if explicit is None:
                object.__setattr__(
                    self,
                    "head_dim",
                    self.hidden_size // self.num_attention_heads,
                )

        def to_dict(self) -> dict:
            payload = {
                "vocab_size": self.vocab_size,
                "hidden_size": self.hidden_size,
                "intermediate_size": self.intermediate_size,
                "num_hidden_layers": self.num_hidden_layers,
                "num_attention_heads": self.num_attention_heads,
                "num_key_value_heads": self.num_key_value_heads,
                "tie_word_embeddings": self.tie_word_embeddings,
                "rms_norm_eps": self.rms_norm_eps,
                "rope_theta": self.rope_theta,
                "model_type": self.model_type,
            }
            if self._explicit_head_dim is not None:
                payload["head_dim"] = self._explicit_head_dim
            return payload

        @classmethod
        def from_dict(cls, raw: Mapping) -> "PretrainedConfig":
            hidden = int(raw["hidden_size"])
            heads = int(raw["num_attention_heads"])
            if "head_dim" in raw:
                head_dim = raw["head_dim"]
                if head_dim is None:
                    raise ValueError("head_dim must be a positive integer, got None")
            else:
                head_dim = None
            return cls(
                vocab_size=int(raw["vocab_size"]),
                hidden_size=hidden,
                intermediate_size=int(raw.get("intermediate_size", 4 * hidden)),
                num_hidden_layers=int(raw["num_hidden_layers"]),
                num_attention_heads=heads,
                num_key_value_heads=int(raw.get("num_key_value_heads", heads)),
                tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
                rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
                rope_theta=float(raw.get("rope_theta", 10000.0)),
                model_type=str(raw.get("model_type", "llama")),
                head_dim=head_dim,
            )

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float) -> None:
            super().__init__()
            self.eps = float(eps)
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            return normed * self.weight

    def _rotate_half(x):
        first, second = x.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    def _rope_cos_sin(
        position_ids, head_dim: int, theta: float, dtype
    ):
        inv_freq = 1.0 / (
            theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        freqs = position_ids.to(torch.float32).unsqueeze(-1) * inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def _apply_rope(x, cos, sin):
        cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim)
        sin = sin.unsqueeze(0).unsqueeze(0)
        return x * cos + _rotate_half(x) * sin

    class _Attention(nn.Module):
        def __init__(self, config: PretrainedConfig) -> None:
            super().__init__()
            self.n_heads = config.num_attention_heads
            self.n_kv_heads = config.num_key_value_heads
            self.head_dim = config.head_dim
            hidden = config.hidden_size
            self.q_proj = nn.Linear(hidden, self.n_heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(hidden, self.n_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(hidden, self.n_kv_heads * self.head_dim, bias=False)
            self.o_proj = nn.Linear(self.n_heads * self.head_dim, hidden, bias=False)

        def forward(self, x, cos, sin):
            batch, seq, _ = x.shape
            q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
            if self.n_kv_heads != self.n_heads:
                repeat = self.n_heads // self.n_kv_heads
                k = k.repeat_interleave(repeat, dim=1)
                v = v.repeat_interleave(repeat, dim=1)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out = out.transpose(1, 2).reshape(batch, seq, self.n_heads * self.head_dim)
            return self.o_proj(out)

    class _MLP(nn.Module):
        def __init__(self, config: PretrainedConfig) -> None:
            super().__init__()
            hidden = config.hidden_size
            inter = config.intermediate_size
            self.gate_proj = nn.Linear(hidden, inter, bias=False)
            self.up_proj = nn.Linear(hidden, inter, bias=False)
            self.down_proj = nn.Linear(inter, hidden, bias=False)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _DecoderLayer(nn.Module):
        def __init__(self, config: PretrainedConfig) -> None:
            super().__init__()
            self.self_attn = _Attention(config)
            self.mlp = _MLP(config)
            self.input_layernorm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
            self.post_attention_layernorm = _RMSNorm(
                config.hidden_size, config.rms_norm_eps
            )

        def forward(self, x, cos, sin):
            x = x + self.self_attn(self.input_layernorm(x), cos, sin)
            return x + self.mlp(self.post_attention_layernorm(x))

    class _LlamaModel(nn.Module):
        """The HF ``model.*`` tree: embed_tokens -> layers -> norm."""

        def __init__(self, config: PretrainedConfig) -> None:
            super().__init__()
            self.config = config
            self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
            self.layers = nn.ModuleList(
                _DecoderLayer(config) for _ in range(config.num_hidden_layers)
            )
            self.norm = _RMSNorm(config.hidden_size, config.rms_norm_eps)

        def forward(self, ids):
            _, seq = ids.shape
            hidden = self.embed_tokens(ids)
            position_ids = torch.arange(seq, device=ids.device)
            cos, sin = _rope_cos_sin(
                position_ids,
                self.config.head_dim,
                self.config.rope_theta,
                hidden.dtype,
            )
            for layer in self.layers:
                hidden = layer(hidden, cos, sin)
            return self.norm(hidden)

    class PretrainedCore(nn.Module):
        """A frozen HF-style llama causal LM (local checkpoint directory only).

        ``encode(ids)`` returns the final hidden states ``(B, T, hidden)`` after
        the last norm; ``logits(ids)`` / ``forward(ids)`` return the vocabulary
        logits ``(B, T, vocab)``. Every base parameter is frozen at load
        (``requires_grad=False``, asserted by :meth:`assert_base_frozen`); the
        only trainable parameters ever added are LoRA adapters
        (:func:`attach_lora`).
        """

        def __init__(self, config: PretrainedConfig) -> None:
            super().__init__()
            self.config = config
            self.model = _LlamaModel(config)
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            if config.tie_word_embeddings:
                self.lm_head.weight = self.model.embed_tokens.weight
            self.freeze_base()

        @classmethod
        def from_pretrained(
            cls, model_dir: str | os.PathLike, device: str = "cpu"
        ) -> "PretrainedCore":
            """Load a local HF-style checkpoint dir - never downloads anything."""
            directory = Path(model_dir).expanduser()
            config_path = directory / "config.json"
            if not config_path.is_file():
                raise FileNotFoundError(f"no config.json in {directory}")
            raw = json.loads(config_path.read_text(encoding="utf-8"))
            config = PretrainedConfig.from_dict(raw)
            core = cls(config)
            state = load_state_dict(directory)
            missing, unexpected = core.load_state_dict(state, strict=False)
            if config.tie_word_embeddings:
                # tied checkpoints usually omit lm_head.weight - it is the same tensor
                missing = [key for key in missing if key != "lm_head.weight"]
            if missing or unexpected:
                raise RuntimeError(
                    f"checkpoint in {directory} does not match the llama-style "
                    f"model built from its config: missing={missing[:8]} "
                    f"unexpected={unexpected[:8]}"
                )
            core.to(device=device, dtype=torch.float32)
            core.freeze_base()
            return core

        # -- frozen base ------------------------------------------------
        def base_parameters(self):
            for name, param in self.named_parameters():
                if not _is_lora_param_name(name):
                    yield name, param

        def freeze_base(self) -> None:
            for _, param in self.base_parameters():
                param.requires_grad_(False)
            self.assert_base_frozen()

        def assert_base_frozen(self) -> None:
            """Raise if any base parameter is trainable or any LoRA one is not."""
            leaked = [name for name, p in self.base_parameters() if p.requires_grad]
            if leaked:
                raise AssertionError(f"base parameters are not frozen: {leaked[:8]}")
            stuck = [
                name
                for name, p in self.named_parameters()
                if _is_lora_param_name(name) and not p.requires_grad
            ]
            if stuck:
                raise AssertionError(f"LoRA parameters are not trainable: {stuck[:8]}")

        # -- read-only forward ------------------------------------------
        def encode(self, ids):
            """(B, T) token ids -> (B, T, hidden) final hidden states."""
            if not torch.is_tensor(ids):
                ids = torch.as_tensor(ids, dtype=torch.long)
            return self.model(ids.long())

        def logits(self, ids):
            """(B, T) token ids -> (B, T, vocab) logits."""
            return self.lm_head(self.encode(ids))

        def forward(self, ids):
            return self.logits(ids)

        def num_parameters(self) -> int:
            return int(sum(p.numel() for p in self.parameters()))

    # -- weight loading -------------------------------------------------
    def _weight_files(directory: Path) -> tuple[str, list[Path]]:
        """(format, shard files); safetensors when importable AND present."""
        if safetensors_torch is not None:
            single = directory / "model.safetensors"
            index = directory / "model.safetensors.index.json"
            if single.is_file():
                return "safetensors", [single]
            if index.is_file():
                weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
                shards = sorted(set(weight_map.values()))
                return "safetensors", [directory / name for name in shards]
        single = directory / "pytorch_model.bin"
        index = directory / "pytorch_model.bin.index.json"
        if single.is_file():
            return "torch", [single]
        if index.is_file():
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            return "torch", [directory / name for name in sorted(set(weight_map.values()))]
        raise FileNotFoundError(
            f"no weights in {directory}: expected model.safetensors (safetensors "
            f"{'importable' if safetensors_torch is not None else 'NOT importable'}) "
            f"or pytorch_model.bin"
        )

    def load_state_dict(directory: str | os.PathLike) -> dict:
        """Read a checkpoint's tensors on CPU (safetensors if importable, else torch.load).

        ``torch.load`` uses ``weights_only=True`` (safe default: no arbitrary
        pickle code from an untrusted checkpoint). A checkpoint that needs the
        unsafe path must be converted to safetensors first.
        """
        directory = Path(directory).expanduser()
        format_, files = _weight_files(directory)
        state: dict = {}
        for file in files:
            if format_ == "safetensors":
                state.update(safetensors_torch.load_file(str(file)))
            else:
                loaded = torch.load(file, map_location="cpu", weights_only=True)
                if isinstance(loaded, dict):
                    for key in ("state_dict", "model"):
                        if isinstance(loaded.get(key), dict):
                            loaded = loaded[key]
                            break
                state.update(loaded)
        return state

    # -- rank-16 LoRA on down_proj + o_proj ------------------------------
    class LoRALinear(nn.Module):
        """A frozen ``nn.Linear`` plus a trainable rank-``r`` update.

        ``y = base(x) + scaling * B(A(x))`` with ``A: (r, in)``, ``B: (out, r)``
        and ``scaling = alpha / r``. ``B`` starts at zero so the adapter is a
        no-op before training and the base output is unchanged.
        """

        def __init__(
            self,
            base: nn.Linear,
            rank: int = DEFAULT_LORA_RANK,
            alpha: float | None = None,
        ) -> None:
            super().__init__()
            if not isinstance(base, nn.Linear):
                raise TypeError(f"LoRA can only wrap nn.Linear, got {type(base).__name__}")
            self.base = base
            for param in base.parameters():
                param.requires_grad_(False)
            self.rank = int(rank)
            self.alpha = float(self.rank if alpha is None else alpha)
            self.lora_A = nn.Parameter(torch.zeros(self.rank, base.in_features))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        @property
        def scaling(self) -> float:
            return self.alpha / self.rank

        def delta(self, x):
            return (x @ self.lora_A.T) @ self.lora_B.T * self.scaling

        def forward(self, x):
            return self.base(x) + self.delta(x)

        def parameter_count(self) -> int:
            """Trainable adapter parameters: ``(in + out) * rank``."""
            return int(self.lora_A.numel() + self.lora_B.numel())

    def attach_lora(
        core: nn.Module,
        rank: int = DEFAULT_LORA_RANK,
        targets: tuple[str, ...] = DEFAULT_LORA_TARGETS,
        alpha: float | None = None,
    ) -> dict[str, LoRALinear]:
        """Wrap every targeted ``nn.Linear``, returning ``module path -> adapter``.

        The canonical target set is ``down_proj`` (every layer's MLP) and
        ``o_proj`` (every layer's attention output); shapes come from the base
        model, so this is generic over hidden/intermediate sizes.
        """
        adapters: dict[str, LoRALinear] = {}
        for name, module in list(core.named_modules()):
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in targets or not isinstance(module, nn.Linear):
                continue
            parent_name, _, _ = name.rpartition(".")
            parent = core.get_submodule(parent_name) if parent_name else core
            wrapped = LoRALinear(module, rank=rank, alpha=alpha)
            setattr(parent, leaf, wrapped)
            adapters[name] = wrapped
        return adapters

    def expected_lora_params(
        config: PretrainedConfig,
        rank: int = DEFAULT_LORA_RANK,
        targets: tuple[str, ...] = DEFAULT_LORA_TARGETS,
    ) -> int:
        """Closed-form adapter count for the canonical target set: ``layers x per-layer``.

        ``down_proj`` is ``(intermediate + hidden) x rank``; ``o_proj`` is
        ``(hidden + hidden) x rank``.
        """
        if set(targets) - set(DEFAULT_LORA_TARGETS):
            unknown = sorted(set(targets) - set(DEFAULT_LORA_TARGETS))
            raise ValueError(f"unknown LoRA targets: {unknown}")
        per_layer = 0
        if "down_proj" in targets:
            per_layer += (config.intermediate_size + config.hidden_size) * rank
        if "o_proj" in targets:
            per_layer += 2 * config.hidden_size * rank
        return config.num_hidden_layers * per_layer

    def count_trainable_parameters(module: nn.Module) -> int:
        return int(sum(p.numel() for p in module.parameters() if p.requires_grad))

    # -- quick headroom-gate harness ------------------------------------
    def _block_ces(core: PretrainedCore, ids, seq_len: int) -> list[float]:
        """Per-block next-token CE over contiguous ``seq_len + 1`` token blocks."""
        ids = torch.as_tensor(ids, dtype=torch.long)
        if ids.numel() < seq_len + 2:
            raise ValueError(f"need at least {seq_len + 2} tokens, got {ids.numel()}")
        losses = []
        with torch.no_grad():
            for start in range(0, ids.numel() - seq_len, seq_len):
                block = ids[start : start + seq_len + 1].unsqueeze(0)
                logits = core(block[:, :-1])
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), block[:, 1:].reshape(-1)
                )
                losses.append(float(loss))
        return losses

    def _standard_error(values: list[float]) -> float:
        if len(values) < 2:
            raise ValueError("pilot SE needs at least 2 evaluation slices")
        return statistics.stdev(values) / math.sqrt(len(values))

    def _train_lora(
        core: PretrainedCore,
        domains: Mapping[str, Mapping[str, list[int]]],
        steps: int,
        lr: float,
        seq_len: int,
        seed: int,
    ) -> float:
        """Train only the LoRA params on the domains' train ids; last loss."""
        params = [p for p in core.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr)
        rng = random.Random(seed)
        core.train()
        names = sorted(domains)
        last = float("nan")
        for step in range(steps):
            name = names[step % len(names)]
            ids = torch.as_tensor(domains[name]["train"], dtype=torch.long)
            if ids.numel() < seq_len + 2:
                raise ValueError(f"domain {name!r} train split is too short")
            start = rng.randrange(0, ids.numel() - seq_len - 1)
            block = ids[start : start + seq_len + 1].unsqueeze(0)
            logits = core(block[:, :-1])
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), block[:, 1:].reshape(-1)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            last = float(loss.detach())
        core.eval()
        return last

    def run_headroom_harness(
        model_dir: str | os.PathLike,
        domains: Mapping[str, Mapping[str, list[int]]],
        *,
        rank: int = DEFAULT_LORA_RANK,
        steps: int = 20,
        lr: float = 1e-3,
        seq_len: int = 64,
        margin_se: float = DEFAULT_HEADROOM_MARGIN_SE,
        seed: int = 0,
    ) -> dict:
        """Quick §7.1.6 harness: base CE -> short LoRA training -> joint CE -> gate.

        ``domains`` maps name -> {"train": [token ids], "eval": [token ids]}. The
        pilot SE is the standard error of the per-block eval CE (>= 2 slices
        required). The margin is applied by :func:`headroom_gate`, unchanged.
        """
        core = PretrainedCore.from_pretrained(model_dir)
        base_ce: dict[str, float] = {}
        pilot_se: dict[str, float] = {}
        for name, split in domains.items():
            losses = _block_ces(core, split["eval"], seq_len)
            base_ce[name] = sum(losses) / len(losses)
            pilot_se[name] = _standard_error(losses)
        attach_lora(core, rank=rank)
        final_loss = _train_lora(core, domains, steps, lr, seq_len, seed)
        joint_ce: dict[str, float] = {}
        for name, split in domains.items():
            losses = _block_ces(core, split["eval"], seq_len)
            joint_ce[name] = sum(losses) / len(losses)
        gate = headroom_gate(base_ce, joint_ce, pilot_se, margin_se=margin_se)
        return {
            "model_dir": str(model_dir),
            "rank": rank,
            "steps": steps,
            "final_train_loss": final_loss,
            "lora_params": count_trainable_parameters(core),
            "margin_se": margin_se,
            "domains": {
                name: {
                    "base_ce": base_ce[name],
                    "joint_ce": joint_ce[name],
                    **gate[name],
                }
                for name in sorted(domains)
            },
        }


else:  # pragma: no cover - exercised only where torch is not installed
    PretrainedConfig = None
    PretrainedCore = None
    LoRALinear = None
    attach_lora = None
    expected_lora_params = None
    count_trainable_parameters = None
    load_state_dict = None
    run_headroom_harness = None


# ---------------------------------------------------------------------------
# CLI: `scan` works without torch, `headroom` needs it
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tmt3.core.pretrained",
        description="Track 4M pretrained core: offline search + headroom harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("scan", help="search local roots for a 100-150M LM")
    scan.add_argument("--root", action="append", default=None)
    scan.add_argument("--json", action="store_true")
    head = sub.add_parser("headroom", help="quick headroom-gate harness")
    head.add_argument("--model-dir", required=True)
    head.add_argument(
        "--domains", required=True, help='JSON {name: {"train": [ids], "eval": [ids]}}'
    )
    head.add_argument("--rank", type=int, default=DEFAULT_LORA_RANK)
    head.add_argument("--steps", type=int, default=20)
    head.add_argument("--lr", type=float, default=1e-3)
    head.add_argument("--seq-len", type=int, default=64)
    head.add_argument("--margin-se", type=float, default=DEFAULT_HEADROOM_MARGIN_SE)
    head.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    if args.command == "scan":
        roots = args.root if args.root is not None else search_roots()
        candidates = scan_for_models(roots)
        usable = [candidate for candidate in candidates if candidate.usable]
        payload = {
            "roots": [str(Path(root).expanduser()) for root in roots],
            "candidates": [candidate.to_dict() for candidate in candidates],
            "usable": [str(candidate.path) for candidate in usable],
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            for candidate in candidates:
                print(f"{candidate.path}  [{candidate.model_type}]  {candidate.reason}")
            if not usable:
                print(
                    "PENDING: no 100-150M pretrained LM offline. The verified "
                    "Track-4M core is HuggingFaceTB/SmolLM2-135M (see "
                    "SMOLLM2_135M_CONFIG); this scan never downloads anything."
                )
                print(
                    "Next: fetch the fallback outside this tool, then run "
                    "`python -m tmt3.core.pretrained headroom --model-dir <dir> "
                    "--domains domains.json`"
                )
        return 0

    if run_headroom_harness is None:
        print(
            "the headroom harness needs torch; set TMT_TORCH_SITE to an offline "
            "torch site-packages",
            file=sys.stderr,
        )
        return 2
    domains_path = Path(args.domains).expanduser()
    domains = json.loads(domains_path.read_text(encoding="utf-8"))
    report = run_headroom_harness(
        args.model_dir,
        domains,
        rank=args.rank,
        steps=args.steps,
        lr=args.lr,
        seq_len=args.seq_len,
        margin_se=args.margin_se,
    )
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).expanduser().write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
