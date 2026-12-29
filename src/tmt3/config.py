"""Config + run-card schema for tmt3 runs.

Reference: TMT-UNIFIED-PLAN.md §4 (architecture), §5 (hardware/precision),
§7 (rulers), §8 Phase 0 deliverable 2, §11 (decisions + arithmetic checksum).

``configs/example.yaml`` is the fully commented reference document and lists
every schema field. :func:`load_config` validates a YAML file and raises
:class:`ConfigError` - a ``ValueError`` naming the dotted path of the first
offending field. :class:`RunCard` is the pinned run-identity record written as
JSON next to every run.

The parameter-count helpers are arithmetic over the reference shape, never
measurements; they exist so the §11 checksum is gated by tests.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, NoReturn

import yaml

#: Training modes of the system (unified plan §6).
PHASES = ("pretrain", "memory-wake", "consolidate", "RFT")

#: Optimizer parameter-role taxonomy (unified plan §4.4; F3).
PARAM_ROLES = ("weight", "decay", "gate", "memory", "router")

#: Roles that are weight-decay exempt with their own LR multiplier (§4.4, F3).
WD_EXEMPT_ROLES = tuple(role for role in PARAM_ROLES if role != "weight")

#: Schema version accepted by :func:`load_config`.
CONFIG_VERSION = 1

#: Precision profiles from the §5 hardware matrix.
PRECISIONS = ("fp32", "fp16-amp")

#: Expert routing granularities admitted in Phase 0 (top-1, locked per turn).
ROUTING_MODES = ("top1-per-episode", "top1-per-turn")

#: Hard expert cap: live adapter params <= 15% of core params (§6.4, D9).
EXPERT_FRACTION_CAP = 0.15

#: Top-level config sections (plus ``version``).
SECTIONS = (
    "version",
    "run",
    "model",
    "hardware",
    "ruler",
    "store",
    "experts",
    "param_roles",
    "budget",
    "paths",
)


class ConfigError(ValueError):
    """Invalid tmt3 configuration; the message starts with the field path."""


@dataclass(frozen=True)
class Config:
    """Validated run configuration. See configs/example.yaml for the full schema.

    Construct through :func:`load_config` or :meth:`from_dict`, which validate;
    ``raw`` is a deep-copied plain dict, so a config can be dumped and hashed.
    """

    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Config":
        """Validate a plain mapping and wrap it."""
        return cls(raw=validate_config(raw))

    def dump(self) -> dict[str, Any]:
        """Return the validated configuration as a plain dict (round-trip form)."""
        return copy.deepcopy(self.raw)

    def to_dict(self) -> dict[str, Any]:
        """Alias for :meth:`dump`."""
        return self.dump()

    def to_yaml(self) -> str:
        """Serialize back to YAML (``load_config`` accepts the result)."""
        return yaml.safe_dump(self.raw, sort_keys=False)

    def hash(self) -> str:
        """Content hash of the configuration (feeds ``RunCard.config_hash``)."""
        return hash_payload(self.raw)

    @property
    def phase(self) -> str:
        """The run's training mode (one of :data:`PHASES`)."""
        return self.raw["run"]["phase"]

    def get(self, path: str, default: Any = None) -> Any:
        """Dotted-path lookup, e.g. ``cfg.get("model.d_model")``."""
        node: Any = self.raw
        for part in path.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]


@dataclass
class RunCard:
    """Pinned run-identity record (unified plan §8 Phase 0 deliverable 2)."""

    git_sha: str
    config_hash: str
    corpus_hash: str
    seed: int
    bpb: float | None = None
    bpb_se: float | None = None
    cl_scores: dict[str, float] = field(default_factory=dict)
    train_tok_s: float | None = None
    gen_tok_s_p50: float | None = None
    gen_tok_s_p99: float | None = None
    hardware: str = "cpu"

    def to_dict(self) -> dict[str, Any]:
        """The pinned fields as a plain dict, in declaration order."""
        return {spec.name: getattr(self, spec.name) for spec in fields(self)}

    def to_json(self) -> str:
        """Serialize the pinned fields as JSON (stable key order, trailing newline)."""
        return json.dumps(self.to_dict(), indent=2) + "\n"

    def write(self, path: str | Path) -> None:
        """Write the run card to ``path`` as JSON (atomic replace)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(self.to_json(), encoding="utf-8")
        os.replace(tmp, target)


def canonical_json(payload: Any) -> str:
    """Deterministic JSON (sorted keys, no whitespace) for content hashing."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def hash_payload(payload: Any) -> str:
    """SHA-256 of the canonical JSON form (feeds config/corpus hashes)."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def core_param_count(model: Mapping[str, Any], *, with_xattn: bool | None = None) -> int:
    """Parameter count of the §4.1 reference core, from its shape fields alone.

    Tied BPE embeddings + a SwiGLU MLP on every layer + four projections per
    layer + delta gates + optional memory cross-attention in the window layers
    (query to cached key space, keys, values, output projection, gate). This is
    plan-level arithmetic, not a measurement of a built model.
    """
    d_model = model["d_model"]
    d_ff = model["d_ff"]
    count = model["vocab_size"] * d_model
    count += model["layers"] * 3 * d_model * d_ff
    count += model["window_layers"] * 4 * d_model * d_model
    count += model["delta_layers"] * (4 * d_model * d_model + 2 * d_model)
    if with_xattn is None:
        with_xattn = model["memory_xattn"]
    if with_xattn:
        key_dim = model["embedder"]["dim"]
        count += model["window_layers"] * (
            d_model * key_dim  # query -> cached key space
            + key_dim * key_dim  # keys
            + key_dim * d_model  # values
            + d_model * d_model  # output projection
            + 2 * d_model  # gate
        )
    return count


def expert_param_count(model: Mapping[str, Any], rank: int) -> int:
    """Rank-``rank`` LoRA params per expert (§4.1 D9).

    ``down_proj`` on all layers plus the window layers' ``o_proj``; at the
    reference shape and rank 16 this is 12*(1280+640)*16 + 3*(640+640)*16.
    """
    d_model = model["d_model"]
    d_ff = model["d_ff"]
    down_proj = model["layers"] * (d_ff + d_model) * rank
    window_o_proj = model["window_layers"] * (d_model + d_model) * rank
    return down_proj + window_o_proj


def loads_config(text: str) -> Config:
    """Parse and validate YAML text."""
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"config: invalid YAML: {exc}") from exc
    if raw is None:
        raise ConfigError("config: empty document")
    return Config.from_dict(raw)


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML run configuration (raises :class:`ConfigError`)."""
    return loads_config(Path(path).read_text(encoding="utf-8"))


def validate_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a raw config mapping and return a deep copy of it.

    Raises :class:`ConfigError` naming the dotted path of the first field that
    is missing, unknown, mistyped, out of range, or arithmetically inconsistent.
    """
    if not isinstance(raw, Mapping):
        _fail("config", f"expected a mapping, got {type(raw).__name__}")
    cfg = copy.deepcopy(dict(raw))
    _check_keys(cfg, set(SECTIONS), "config")
    _validate_version(cfg)
    _validate_run(_section(cfg, "run"))
    model = _section(cfg, "model")
    _validate_model(model)
    _validate_hardware(_section(cfg, "hardware"))
    _validate_ruler(_section(cfg, "ruler"))
    _validate_store(_section(cfg, "store"), model)
    _validate_experts(_section(cfg, "experts"), model)
    _validate_param_roles(_section(cfg, "param_roles"))
    _validate_budget(_section(cfg, "budget"))
    _validate_paths(_section(cfg, "paths"))
    return cfg


# --------------------------------------------------------------------------- #
# Validation primitives
# --------------------------------------------------------------------------- #


def _fail(path: str, message: str) -> NoReturn:
    raise ConfigError(f"{path}: {message}")


def _get(mapping: Mapping[str, Any], key: str, path: str) -> Any:
    if key not in mapping:
        _fail(path, f"missing required field {key!r}")
    return mapping[key]


def _section(cfg: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    return _as_mapping(_get(cfg, key, "config"), key)


def _check_keys(mapping: Mapping[str, Any], allowed: set[str], path: str) -> None:
    unknown = [key for key in mapping if key not in allowed]
    if unknown:
        _fail(path, f"unknown field(s): {', '.join(sorted(map(str, unknown)))}")


def _as_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(path, f"expected a mapping, got {type(value).__name__}")
    return value


def _as_str(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        _fail(path, f"expected a non-empty string, got {value!r}")
    return value


def _as_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _fail(path, f"expected a boolean, got {type(value).__name__}")
    return value


def _as_int(value: Any, path: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(path, f"expected an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        _fail(path, f"must be >= {minimum}, got {value}")
    return value


def _as_number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(path, f"expected a number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        _fail(path, f"expected a finite number, got {value}")
    return out


def _as_list(value: Any, path: str, *, allow_empty: bool = False) -> list[Any]:
    if not isinstance(value, list):
        _fail(path, f"expected a list, got {type(value).__name__}")
    if not value and not allow_empty:
        _fail(path, "must not be empty")
    return value


# --------------------------------------------------------------------------- #
# Section validators
# --------------------------------------------------------------------------- #

RUN_FIELDS = ("name", "phase", "seed", "seeds", "git_sha", "tags")
MODEL_FIELDS = (
    "vocab_size",
    "layers",
    "d_model",
    "d_ff",
    "delta_layers",
    "window_layers",
    "window_tokens",
    "chunk_size",
    "tied_embeddings",
    "norm",
    "pos_emb",
    "mlp",
    "memory_xattn",
    "embedder",
)
EMBEDDER_FIELDS = ("name", "dim", "max_wordpieces", "truncation_wordpieces")
HARDWARE_FIELDS = ("profile", "profiles")
PROFILE_FIELDS = ("device", "precision", "fp32_master_weights", "fp32_params", "vram_gb")
RULER_FIELDS = ("ce", "cl", "speed")
CE_FIELDS = ("min_slices", "min_slice_bytes", "require_se", "domains")
CL_FIELDS = ("pass_delta_nats_per_byte", "pass_se_multiplier", "retain_min")
SPEED_FIELDS = ("gen_p50_ms", "gen_p99_ms", "retrieval_overhead_pct")
STORE_FIELDS = (
    "max_slots",
    "payload_tokens",
    "resident_keys",
    "key_dim",
    "read_k",
    "prepend_tokens_max",
)
EXPERT_FIELDS = (
    "max_live",
    "rank",
    "params_per_expert",
    "max_fraction_of_core",
    "routing",
    "targets",
)
PARAM_ROLE_FIELDS = ("roles", "weight_decay_exempt", "lr_multiplier")
BUDGET_FIELDS = ("phases", "total_t4_hours")
PATH_FIELDS = ("data", "runs", "results", "checkpoints")


def _validate_version(cfg: Mapping[str, Any]) -> None:
    version = _as_int(_get(cfg, "version", "config"), "config.version", minimum=1)
    if version != CONFIG_VERSION:
        _fail(
            "config.version",
            f"unsupported schema version {version}; expected {CONFIG_VERSION}",
        )


def _validate_run(run: Mapping[str, Any]) -> None:
    path = "run"
    _check_keys(run, set(RUN_FIELDS), path)
    _as_str(_get(run, "name", path), f"{path}.name")
    phase = _as_str(_get(run, "phase", path), f"{path}.phase")
    if phase not in PHASES:
        _fail(f"{path}.phase", f"unsupported phase {phase!r}; expected one of {PHASES}")
    _as_int(_get(run, "seed", path), f"{path}.seed", minimum=0)
    seeds = _as_list(_get(run, "seeds", path), f"{path}.seeds")
    for seed in seeds:
        _as_int(seed, f"{path}.seeds", minimum=0)
    if len(set(seeds)) != len(seeds):
        _fail(f"{path}.seeds", f"seeds must be unique, got {seeds}")
    git_sha = _get(run, "git_sha", path)
    if git_sha is not None:
        _as_str(git_sha, f"{path}.git_sha")
    tags = _as_list(_get(run, "tags", path), f"{path}.tags", allow_empty=True)
    for tag in tags:
        _as_str(tag, f"{path}.tags")


def _validate_model(model: Mapping[str, Any]) -> None:
    path = "model"
    _check_keys(model, set(MODEL_FIELDS), path)
    for key in (
        "vocab_size",
        "layers",
        "d_model",
        "d_ff",
        "delta_layers",
        "window_layers",
        "window_tokens",
        "chunk_size",
    ):
        _as_int(_get(model, key, path), f"{path}.{key}", minimum=1)
    if model["d_model"] % 2:
        _fail(f"{path}.d_model", f"must be even for RoPE, got {model['d_model']}")
    split = model["delta_layers"] + model["window_layers"]
    if split != model["layers"]:
        _fail(
            f"{path}.layers",
            f"must equal delta_layers + window_layers ({split}), got {model['layers']}",
        )
    if model["chunk_size"] > model["window_tokens"]:
        _fail(
            f"{path}.chunk_size",
            f"must be <= window_tokens ({model['window_tokens']}), got {model['chunk_size']}",
        )
    _as_bool(_get(model, "tied_embeddings", path), f"{path}.tied_embeddings")
    _as_bool(_get(model, "memory_xattn", path), f"{path}.memory_xattn")
    for key, allowed in (
        ("norm", ("rmsnorm",)),
        ("pos_emb", ("rope",)),
        ("mlp", ("swiglu",)),
    ):
        value = _as_str(_get(model, key, path), f"{path}.{key}")
        if value not in allowed:
            _fail(f"{path}.{key}", f"unsupported {key} {value!r}; expected one of {allowed}")
    _validate_embedder(_as_mapping(_get(model, "embedder", path), f"{path}.embedder"))


def _validate_embedder(embedder: Mapping[str, Any]) -> None:
    path = "model.embedder"
    _check_keys(embedder, set(EMBEDDER_FIELDS), path)
    _as_str(_get(embedder, "name", path), f"{path}.name")
    _as_int(_get(embedder, "dim", path), f"{path}.dim", minimum=1)
    max_wordpieces = _as_int(
        _get(embedder, "max_wordpieces", path), f"{path}.max_wordpieces", minimum=1
    )
    truncation = _as_int(
        _get(embedder, "truncation_wordpieces", path),
        f"{path}.truncation_wordpieces",
        minimum=1,
    )
    if max_wordpieces > truncation:
        _fail(
            f"{path}.max_wordpieces",
            f"must be <= truncation_wordpieces ({truncation}), got {max_wordpieces}",
        )


def _validate_hardware(hardware: Mapping[str, Any]) -> None:
    path = "hardware"
    _check_keys(hardware, set(HARDWARE_FIELDS), path)
    profile = _as_str(_get(hardware, "profile", path), f"{path}.profile")
    profiles = _as_mapping(_get(hardware, "profiles", path), f"{path}.profiles")
    if not profiles:
        _fail(f"{path}.profiles", "at least one profile is required")
    if profile not in profiles:
        _fail(f"{path}.profile", f"unknown profile {profile!r}; defined: {sorted(profiles)}")
    if "cpu" not in profiles:
        _fail(f"{path}.profiles", "the CPU FP32 profile is required")
    for name, spec in profiles.items():
        _validate_profile(str(name), _as_mapping(spec, f"{path}.profiles.{name}"))


def _validate_profile(name: str, spec: Mapping[str, Any]) -> None:
    path = f"hardware.profiles.{name}"
    _check_keys(spec, set(PROFILE_FIELDS), path)
    device = _as_str(_get(spec, "device", path), f"{path}.device")
    if device not in ("cpu", "cuda"):
        _fail(f"{path}.device", f"expected 'cpu' or 'cuda', got {device!r}")
    precision = _as_str(_get(spec, "precision", path), f"{path}.precision")
    if precision not in PRECISIONS:
        _fail(f"{path}.precision", f"expected one of {PRECISIONS}, got {precision!r}")
    if device == "cpu" and precision != "fp32":
        _fail(f"{path}.precision", "the CPU profile is FP32 (§5)")
    if precision == "fp16-amp":
        if device != "cuda":
            _fail(f"{path}.device", "fp16-amp requires a cuda device")
        master = _as_bool(
            _get(spec, "fp32_master_weights", path), f"{path}.fp32_master_weights"
        )
        if not master:
            _fail(f"{path}.fp32_master_weights", "FP16 AMP requires FP32 master weights (§5)")
        for item in _as_list(_get(spec, "fp32_params", path), f"{path}.fp32_params"):
            _as_str(item, f"{path}.fp32_params")
    elif "fp32_master_weights" in spec:
        _fail(f"{path}.fp32_master_weights", "only meaningful with precision fp16-amp")
    if "vram_gb" in spec:
        vram = _as_number(spec["vram_gb"], f"{path}.vram_gb")
        if vram <= 0:
            _fail(f"{path}.vram_gb", f"must be positive, got {vram}")


def _validate_ruler(ruler: Mapping[str, Any]) -> None:
    path = "ruler"
    _check_keys(ruler, set(RULER_FIELDS), path)

    ce = _as_mapping(_get(ruler, "ce", path), f"{path}.ce")
    _check_keys(ce, set(CE_FIELDS), f"{path}.ce")
    _as_int(_get(ce, "min_slices", path), "ruler.ce.min_slices", minimum=3)
    _as_int(_get(ce, "min_slice_bytes", path), "ruler.ce.min_slice_bytes", minimum=20_000)
    require_se = _as_bool(_get(ce, "require_se", path), "ruler.ce.require_se")
    if not require_se:
        _fail("ruler.ce.require_se", "a CE without its SE is not a result (§7.1)")
    for domain in _as_list(_get(ce, "domains", path), "ruler.ce.domains"):
        _as_str(domain, "ruler.ce.domains")

    cl = _as_mapping(_get(ruler, "cl", path), f"{path}.cl")
    _check_keys(cl, set(CL_FIELDS), f"{path}.cl")
    delta = _as_number(
        _get(cl, "pass_delta_nats_per_byte", path), "ruler.cl.pass_delta_nats_per_byte"
    )
    if delta <= 0:
        _fail("ruler.cl.pass_delta_nats_per_byte", f"must be positive, got {delta}")
    multiplier = _as_number(_get(cl, "pass_se_multiplier", path), "ruler.cl.pass_se_multiplier")
    if multiplier < 1:
        _fail("ruler.cl.pass_se_multiplier", f"must be >= 1, got {multiplier}")
    retain = _as_number(_get(cl, "retain_min", path), "ruler.cl.retain_min")
    if not 0 <= retain <= 1:
        _fail("ruler.cl.retain_min", f"must be in [0, 1], got {retain}")

    speed = _as_mapping(_get(ruler, "speed", path), f"{path}.speed")
    _check_keys(speed, set(SPEED_FIELDS), f"{path}.speed")
    p50 = _as_number(_get(speed, "gen_p50_ms", path), "ruler.speed.gen_p50_ms")
    p99 = _as_number(_get(speed, "gen_p99_ms", path), "ruler.speed.gen_p99_ms")
    overhead = _as_number(
        _get(speed, "retrieval_overhead_pct", path), "ruler.speed.retrieval_overhead_pct"
    )
    if p50 <= 0:
        _fail("ruler.speed.gen_p50_ms", f"must be positive, got {p50}")
    if p99 <= p50:
        _fail("ruler.speed.gen_p99_ms", f"must exceed gen_p50_ms ({p50}), got {p99}")
    if not 0 < overhead <= 100:
        _fail("ruler.speed.retrieval_overhead_pct", f"must be in (0, 100], got {overhead}")


def _validate_store(store: Mapping[str, Any], model: Mapping[str, Any]) -> None:
    path = "store"
    _check_keys(store, set(STORE_FIELDS), path)
    for key in STORE_FIELDS:
        _as_int(_get(store, key, path), f"{path}.{key}", minimum=1)
    if store["resident_keys"] > store["max_slots"]:
        _fail(f"{path}.resident_keys", f"must be <= max_slots ({store['max_slots']})")
    embedder_dim = model["embedder"]["dim"]
    if store["key_dim"] != embedder_dim:
        _fail(
            f"{path}.key_dim",
            f"must equal model.embedder.dim ({embedder_dim}), got {store['key_dim']}",
        )
    prepend_budget = store["read_k"] * store["payload_tokens"]
    if prepend_budget > store["prepend_tokens_max"]:
        _fail(
            f"{path}.prepend_tokens_max",
            f"must be >= read_k * payload_tokens ({prepend_budget}), "
            f"got {store['prepend_tokens_max']}",
        )
    window = model["window_tokens"]
    if store["prepend_tokens_max"] > window:
        _fail(
            f"{path}.prepend_tokens_max",
            f"must be <= model.window_tokens ({window}), got {store['prepend_tokens_max']}",
        )


def _validate_experts(experts: Mapping[str, Any], model: Mapping[str, Any]) -> None:
    path = "experts"
    _check_keys(experts, set(EXPERT_FIELDS), path)
    max_live = _as_int(_get(experts, "max_live", path), f"{path}.max_live", minimum=1)
    rank = _as_int(_get(experts, "rank", path), f"{path}.rank", minimum=1)
    params = _as_int(
        _get(experts, "params_per_expert", path), f"{path}.params_per_expert", minimum=1
    )
    fraction = _as_number(
        _get(experts, "max_fraction_of_core", path), f"{path}.max_fraction_of_core"
    )
    if not 0 < fraction <= EXPERT_FRACTION_CAP:
        _fail(
            f"{path}.max_fraction_of_core",
            f"must be in (0, {EXPERT_FRACTION_CAP}] (§6.4 hard gate), got {fraction}",
        )
    routing = _as_str(_get(experts, "routing", path), f"{path}.routing")
    if routing not in ROUTING_MODES:
        _fail(
            f"{path}.routing",
            f"unsupported routing {routing!r}; expected one of {ROUTING_MODES}",
        )
    for target in _as_list(_get(experts, "targets", path), f"{path}.targets"):
        _as_str(target, f"{path}.targets")

    expected = expert_param_count(model, rank)
    if params != expected:
        _fail(
            f"{path}.params_per_expert",
            f"must equal the rank-{rank} LoRA arithmetic {expected}, got {params}",
        )
    core = core_param_count(model, with_xattn=False)
    live = max_live * params
    limit = fraction * core
    if live > limit:
        _fail(
            f"{path}.max_live",
            f"{max_live} live experts = {live} params exceeds {fraction:.0%} of the "
            f"{core}-param core ({limit:.0f})",
        )


def _validate_param_roles(section: Mapping[str, Any]) -> None:
    path = "param_roles"
    _check_keys(section, set(PARAM_ROLE_FIELDS), path)
    roles = _as_list(_get(section, "roles", path), f"{path}.roles")
    if tuple(roles) != PARAM_ROLES:
        _fail(f"{path}.roles", f"must be exactly {PARAM_ROLES}, got {tuple(roles)}")
    exempt = _as_list(_get(section, "weight_decay_exempt", path), f"{path}.weight_decay_exempt")
    if sorted(map(str, exempt)) != sorted(WD_EXEMPT_ROLES):
        _fail(
            f"{path}.weight_decay_exempt",
            f"must be exactly {WD_EXEMPT_ROLES}, got {tuple(exempt)}",
        )
    multipliers = _as_mapping(
        _get(section, "lr_multiplier", path), f"{path}.lr_multiplier"
    )
    _check_keys(multipliers, set(PARAM_ROLES), f"{path}.lr_multiplier")
    for role in PARAM_ROLES:
        value = _as_number(
            _get(multipliers, role, f"{path}.lr_multiplier"),
            f"{path}.lr_multiplier.{role}",
        )
        if value <= 0:
            _fail(f"{path}.lr_multiplier.{role}", f"must be positive, got {value}")


def _validate_budget(budget: Mapping[str, Any]) -> None:
    path = "budget"
    _check_keys(budget, set(BUDGET_FIELDS), path)
    phases = _as_mapping(_get(budget, "phases", path), f"{path}.phases")
    if not phases:
        _fail(f"{path}.phases", "must not be empty")
    total = _as_number(_get(budget, "total_t4_hours", path), f"{path}.total_t4_hours")
    if total <= 0:
        _fail(f"{path}.total_t4_hours", f"must be positive, got {total}")
    accounted = 0.0
    for name, value in phases.items():
        amount = _as_number(value, f"{path}.phases.{name}")
        if amount < 0:
            _fail(f"{path}.phases.{name}", f"must be >= 0, got {amount}")
        accounted += amount
    if abs(accounted - total) > 1e-9:
        _fail(
            f"{path}.total_t4_hours",
            f"must equal the sum of phases ({accounted:g}), got {total:g}",
        )


def _validate_paths(paths: Mapping[str, Any]) -> None:
    _check_keys(paths, set(PATH_FIELDS), "paths")
    for key in PATH_FIELDS:
        _as_str(_get(paths, key, "paths"), f"paths.{key}")
