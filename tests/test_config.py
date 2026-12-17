"""Gates for the config + run-card schema (Phase 0 Wave 1, W1).

The arithmetic tests recompute the §11 checksum from the reference shape in
``configs/example.yaml`` and compare it with the plan's rounded component
numbers. No magic number is asserted directly: every count is derived from the
shape fields, and the configured attestations are checked against the derived
values.
"""

import copy
import json
from pathlib import Path

import pytest
import yaml

from tmt3.config import (
    PARAM_ROLES,
    PHASES,
    Config,
    ConfigError,
    RunCard,
    core_param_count,
    expert_param_count,
    hash_payload,
    load_config,
    loads_config,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "configs" / "example.yaml"

M = 1_000_000  # one million, for comparing rounded plan numbers

#: §11 component numbers are rounded to ~3 significant figures; the x-attn
#: estimate is the roughest, hence a single generous relative tolerance.
TOL_COMPONENT = 0.10
#: Totals are quoted as ~58M / ~54M - tight relative tolerance.
TOL_TOTAL = 0.02

PINNED_RUN_CARD_FIELDS = {
    "git_sha",
    "config_hash",
    "corpus_hash",
    "seed",
    "bpb",
    "bpb_se",
    "cl_scores",
    "train_tok_s",
    "gen_tok_s_p50",
    "gen_tok_s_p99",
    "hardware",
}


def _example_raw() -> dict:
    return yaml.safe_load(EXAMPLE.read_text())


def _set(raw: dict, path: str, value) -> None:
    node = raw
    *parents, leaf = path.split(".")
    for part in parents:
        node = node[part]
    node[leaf] = value


def _delete(raw: dict, path: str) -> None:
    node = raw
    *parents, leaf = path.split(".")
    for part in parents:
        node = node[part]
    del node[leaf]


# --------------------------------------------------------------------------- #
# Round-trip
# --------------------------------------------------------------------------- #


def test_example_round_trip(tmp_path):
    raw = _example_raw()
    cfg = load_config(EXAMPLE)
    assert cfg.dump() == raw
    assert cfg.to_dict() == raw
    assert Config.from_dict(raw) == cfg

    repath = tmp_path / "roundtrip.yaml"
    repath.write_text(cfg.to_yaml())
    assert load_config(repath) == cfg


def test_reference_phase_is_a_pinned_mode():
    cfg = load_config(EXAMPLE)
    assert cfg.phase in PHASES


# --------------------------------------------------------------------------- #
# Invalid configs -> named error
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("mutation", "field_path"),
    [
        (lambda c: _set(c, "run.phase", "mid"), "run.phase"),
        (lambda c: _set(c, "model.window_layers", 4), "model.layers"),
        (lambda c: _set(c, "model.d_ff_", 1280), "model"),
        (lambda c: _set(c, "model.embedder.dim", 512), "store.key_dim"),
        (lambda c: _set(c, "experts.params_per_expert", 123), "experts.params_per_expert"),
        (lambda c: _set(c, "experts.max_live", 64), "experts.max_live"),
        (lambda c: _set(c, "experts.max_fraction_of_core", 0.2), "experts.max_fraction_of_core"),
        (lambda c: _set(c, "store.read_k", 16), "store.prepend_tokens_max"),
        (lambda c: _set(c, "store.prepend_tokens_max", 1024), "store.prepend_tokens_max"),
        (lambda c: _delete(c, "ruler"), "ruler"),
        (lambda c: _set(c, "ruler.ce.require_se", False), "ruler.ce.require_se"),
        (
            lambda c: _set(c, "hardware.profiles.t4.fp32_master_weights", False),
            "hardware.profiles.t4",
        ),
        (lambda c: _set(c, "budget.total_t4_hours", 100), "budget.total_t4_hours"),
        (lambda c: _set(c, "param_roles.roles", ["weight"]), "param_roles.roles"),
        (lambda c: _set(c, "run.seeds", [0, 0]), "run.seeds"),
    ],
)
def test_invalid_config_rejected_with_named_error(mutation, field_path):
    raw = copy.deepcopy(_example_raw())
    mutation(raw)
    with pytest.raises(ConfigError) as excinfo:
        Config.from_dict(raw)
    assert field_path in str(excinfo.value)
    # Named error: a ValueError subclass, never a bare Exception.
    assert isinstance(excinfo.value, ValueError)


@pytest.mark.parametrize(
    "text",
    [
        "",  # empty document
        "[]",  # not a mapping
        "just a string",  # scalar document
        "version: [",  # YAML syntax error
    ],
)
def test_invalid_yaml_document_rejected(text):
    with pytest.raises(ConfigError):
        loads_config(text)


def test_missing_config_file_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_config(Path("/nonexistent/tmt3/missing.yaml"))


# --------------------------------------------------------------------------- #
# Run card
# --------------------------------------------------------------------------- #


def _run_card(cfg: Config, **overrides) -> RunCard:
    payload = dict(
        git_sha="0123456789abcdef0123456789abcdef01234567",
        config_hash=cfg.hash(),
        corpus_hash=hash_payload({"corpus": "snapshot-v1"}),
        seed=cfg["run"]["seed"],
        hardware=cfg["hardware"]["profile"],
    )
    payload.update(overrides)
    return RunCard(**payload)


def test_run_card_writes_pinned_fields_as_json(tmp_path):
    cfg = load_config(EXAMPLE)
    path = tmp_path / "nested" / "run_card.json"
    _run_card(cfg).write(path)

    data = json.loads(path.read_text())
    assert set(data) == PINNED_RUN_CARD_FIELDS
    assert data["config_hash"] == cfg.hash()
    assert data["corpus_hash"] == hash_payload({"corpus": "snapshot-v1"})
    assert data["seed"] == cfg["run"]["seed"]
    assert data["hardware"] == cfg["hardware"]["profile"]
    assert data["bpb"] is None and data["bpb_se"] is None
    assert data["cl_scores"] == {}


def test_run_card_changes_when_hashed_input_changes(tmp_path):
    cfg = load_config(EXAMPLE)
    base_path = tmp_path / "base.json"
    _run_card(cfg).write(base_path)
    base_json = base_path.read_text()

    # A changed config is a changed config_hash, hence a changed run card.
    changed = cfg.dump()
    changed["model"]["d_model"] = 512
    assert hash_payload(changed) != cfg.hash()
    config_path = tmp_path / "config_changed.json"
    _run_card(cfg, config_hash=hash_payload(changed)).write(config_path)
    assert config_path.read_text() != base_json

    # A changed corpus is a changed corpus_hash, hence a changed run card.
    corpus_path = tmp_path / "corpus_changed.json"
    _run_card(cfg, corpus_hash=hash_payload({"corpus": "snapshot-v2"})).write(corpus_path)
    assert corpus_path.read_text() != base_json

    # Identical hashed inputs produce an identical card (byte-for-byte).
    repeat_path = tmp_path / "repeat.json"
    _run_card(cfg).write(repeat_path)
    assert repeat_path.read_text() == base_json


def test_hash_payload_is_canonical():
    assert hash_payload({"a": 1, "b": [2, 3]}) == hash_payload({"b": [2, 3], "a": 1})
    assert hash_payload({"a": 1}) != hash_payload({"a": 2})
    assert len(hash_payload({"a": 1})) == 64


# --------------------------------------------------------------------------- #
# §11 arithmetic checksum (recomputed from the reference shape)
# --------------------------------------------------------------------------- #


def _shape_components(model: dict) -> dict[str, int]:
    """The §11 core components, derived only from shape fields."""
    d = model["d_model"]
    f = model["d_ff"]
    key_dim = model["embedder"]["dim"]
    return {
        "embed": model["vocab_size"] * d,
        "mlp": model["layers"] * 3 * d * f,
        "window": model["window_layers"] * 4 * d * d,
        "delta": model["delta_layers"] * (4 * d * d + 2 * d),
        "xattn": model["window_layers"]
        * (d * key_dim + key_dim * key_dim + key_dim * d + d * d + 2 * d),
    }


def test_core_parameter_checksum():
    cfg = load_config(EXAMPLE)
    model = cfg["model"]
    components = _shape_components(model)

    assert components["embed"] == pytest.approx(5.24 * M, rel=TOL_COMPONENT)
    assert components["mlp"] == pytest.approx(29.49 * M, rel=TOL_COMPONENT)
    assert components["window"] == pytest.approx(4.92 * M, rel=TOL_COMPONENT)
    assert components["delta"] == pytest.approx(14.7 * M, rel=TOL_COMPONENT)
    assert components["xattn"] == pytest.approx(3.4 * M, rel=TOL_COMPONENT)

    prepend_only = sum(
        components[key] for key in ("embed", "mlp", "window", "delta")
    )
    with_xattn = prepend_only + components["xattn"]
    assert prepend_only == pytest.approx(54 * M, rel=TOL_TOTAL)
    assert with_xattn == pytest.approx(58 * M, rel=TOL_TOTAL)

    # config.py's arithmetic must agree with the independent recomputation.
    assert core_param_count(model, with_xattn=False) == prepend_only
    assert core_param_count(model, with_xattn=True) == with_xattn
    selected = with_xattn if model["memory_xattn"] else prepend_only
    assert core_param_count(model) == selected


def test_expert_parameter_checksum_and_cap():
    cfg = load_config(EXAMPLE)
    model = cfg["model"]
    experts = cfg["experts"]
    d = model["d_model"]
    f = model["d_ff"]
    rank = experts["rank"]

    expected = (
        model["layers"] * (f + d) * rank  # down_proj LoRA on every layer
        + model["window_layers"] * (d + d) * rank  # window o_proj LoRA
    )
    assert expected == 430_080  # exact §11 arithmetic
    assert experts["params_per_expert"] == expected
    assert expert_param_count(model, rank) == expected

    live = experts["max_live"] * expected
    assert live == pytest.approx(6.88 * M, rel=0.01)
    assert experts["max_fraction_of_core"] <= 0.15
    for with_xattn in (False, True):
        core = core_param_count(model, with_xattn=with_xattn)
        assert live <= experts["max_fraction_of_core"] * core


def test_retrieval_budget_fits_window():
    cfg = load_config(EXAMPLE)
    store = cfg["store"]
    window = cfg["model"]["window_tokens"]
    budget = store["read_k"] * store["payload_tokens"]
    assert budget == 256  # 4 slots x 64 tokens, the §11 number
    assert budget <= store["prepend_tokens_max"] <= window


def test_embedder_input_cap():
    cfg = load_config(EXAMPLE)
    embedder = cfg["model"]["embedder"]
    assert embedder["max_wordpieces"] == 128
    assert embedder["max_wordpieces"] <= embedder["truncation_wordpieces"]
    assert cfg["store"]["key_dim"] == embedder["dim"]


def test_phase_budget_sums_to_67_t4_hours():
    cfg = load_config(EXAMPLE)
    budget = cfg["budget"]
    assert sum(budget["phases"].values()) == 67
    assert budget["total_t4_hours"] == 67
    assert budget["phases"]["phase0_spine_kernel_gate"] <= 2


# --------------------------------------------------------------------------- #
# Reference schema content (§4/§5/§7 pins carried by example.yaml)
# --------------------------------------------------------------------------- #


def test_reference_model_shape():
    model = load_config(EXAMPLE)["model"]
    assert model["layers"] == 12
    assert model["d_model"] == 640
    assert model["d_ff"] == 1280
    assert model["delta_layers"] == 9
    assert model["window_layers"] == 3
    assert model["delta_layers"] + model["window_layers"] == model["layers"]
    assert model["window_tokens"] == 512
    assert model["vocab_size"] == 8192  # BPE-8k


def test_hardware_precision_matrix():
    profiles = load_config(EXAMPLE)["hardware"]["profiles"]
    assert profiles["cpu"]["device"] == "cpu"
    assert profiles["cpu"]["precision"] == "fp32"
    assert profiles["t4"]["precision"] == "fp16-amp"
    assert profiles["t4"]["fp32_master_weights"] is True
    for required in ("master_weights", "norms", "rope", "softmax", "loss",
                     "delta_state", "delta_keys", "delta_inversions", "gates"):
        assert required in profiles["t4"]["fp32_params"]
    assert profiles["mx150-4gb"]["precision"] == "fp32"
    assert profiles["mx150-4gb"]["vram_gb"] == 4
    assert profiles["mx150-2gb"]["precision"] == "fp32"
    assert profiles["mx150-2gb"]["vram_gb"] == 2


def test_store_capacity_pins():
    store = load_config(EXAMPLE)["store"]
    assert store["max_slots"] == 200_000
    assert store["payload_tokens"] == 64
    assert store["resident_keys"] == 50_000
    assert store["key_dim"] == 384


def test_ruler_threshold_pins():
    ruler = load_config(EXAMPLE)["ruler"]
    assert ruler["ce"]["min_slices"] >= 3
    assert ruler["ce"]["min_slice_bytes"] >= 20_000
    assert ruler["cl"]["pass_delta_nats_per_byte"] == 0.02
    assert ruler["cl"]["pass_se_multiplier"] == 2
    assert ruler["speed"]["gen_p50_ms"] == 65
    assert ruler["speed"]["gen_p99_ms"] == 200
    assert ruler["speed"]["retrieval_overhead_pct"] == 10


def test_phase_and_role_taxonomy():
    cfg = load_config(EXAMPLE)
    assert PHASES == ("pretrain", "memory-wake", "consolidate", "RFT")
    assert PARAM_ROLES == ("weight", "decay", "gate", "memory", "router")
    assert tuple(cfg["param_roles"]["roles"]) == PARAM_ROLES
    assert set(cfg["param_roles"]["weight_decay_exempt"]) == set(PARAM_ROLES) - {"weight"}
    assert set(cfg["param_roles"]["lr_multiplier"]) == set(PARAM_ROLES)


def test_seeds_and_paths():
    cfg = load_config(EXAMPLE)
    seeds = cfg["run"]["seeds"]
    assert cfg["run"]["seed"] in seeds
    assert len(set(seeds)) == len(seeds)
    assert set(cfg["paths"]) == {"data", "runs", "results", "checkpoints"}
