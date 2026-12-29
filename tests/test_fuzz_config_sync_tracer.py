"""Hypothesis fuzz tests for config.py, consolidate/sync.py, train/tracer.py and core/rope.py.

CPU-only, small shapes, fast deterministic property tests
(``@settings(max_examples=25, deadline=None)``). torch is only imported inside
the RoPE tests and the torch-dependent tracer pipeline test, so the config,
sync and numpy-only tracer coverage stays usable without torch.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import string
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (REPO_ROOT / "src",):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st  # noqa: E402

from tmt3 import checkpoint_hub as hub  # noqa: E402
from tmt3.config import (  # noqa: E402
    CONFIG_VERSION,
    PARAM_ROLES,
    PHASES,
    SECTIONS,
    WD_EXEMPT_ROLES,
    Config,
    ConfigError,
    RunCard,
    canonical_json,
    core_param_count,
    expert_param_count,
    hash_payload,
    load_config,
    loads_config,
    validate_config,
)
from tmt3.consolidate import sync  # noqa: E402
from tmt3.core import rope  # noqa: E402
from tmt3.data.synthetic import RecallQuery, StreamItem  # noqa: E402
from tmt3.formats.lifelog import SlotRecord, count_core_tokens  # noqa: E402
from tmt3.store.read_path import PackedContext  # noqa: E402
from tmt3.train import tracer  # noqa: E402

EXAMPLE = REPO_ROOT / "configs" / "example.yaml"
TEXT_ALPHABET = string.ascii_letters + string.digits + " _-.:#"
WORD_ALPHABET = string.ascii_lowercase + string.digits


# ---------------------------------------------------------------------------
# config.py
# ---------------------------------------------------------------------------
def _example_raw() -> dict:
    return yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))


def _set_path(raw: dict, path: str, value) -> None:
    node = raw
    *parents, leaf = path.split(".")
    for part in parents:
        node = node[part]
    node[leaf] = value


@settings(max_examples=25, deadline=None)
@given(
    name=st.text(alphabet=TEXT_ALPHABET, min_size=1, max_size=24),
    tags=st.lists(
        st.text(alphabet=TEXT_ALPHABET, min_size=1, max_size=12),
        max_size=4,
        unique=True,
    ),
)
def test_config_roundtrip_serialization_and_hash(name, tags):
    raw = _example_raw()
    raw["run"]["name"] = name
    raw["run"]["tags"] = tags
    cfg = Config.from_dict(raw)
    assert cfg.dump() == raw
    assert cfg.to_dict() == raw
    assert cfg.dump() is not cfg.raw and cfg.dump()["run"] is not raw["run"]
    assert cfg.hash() == hash_payload(raw) == hash_payload(cfg.to_dict())
    assert len(cfg.hash()) == 64
    assert canonical_json(raw) == canonical_json(cfg.to_dict())
    # YAML serialization round-trips through load_config / loads_config.
    assert loads_config(cfg.to_yaml()) == cfg
    assert Config.from_dict(cfg.dump()) == cfg
    # Changing a leaf changes the content hash.
    mutated = copy.deepcopy(raw)
    mutated["run"]["name"] = name + "x"
    assert Config.from_dict(mutated).hash() != cfg.hash()


@settings(max_examples=25, deadline=None)
@given(phase=st.sampled_from(PHASES), seed=st.integers(min_value=0, max_value=10_000))
def test_config_accessors_deepcopy_and_phase(phase, seed):
    raw = _example_raw()
    raw["run"]["phase"] = phase
    raw["run"]["seed"] = seed
    raw["run"]["tags"] = []
    cfg = Config.from_dict(raw)
    assert cfg.phase == phase
    assert cfg["run"]["phase"] == phase
    assert cfg["run"]["seed"] == seed
    assert cfg.get("model.d_model") == raw["model"]["d_model"]
    assert cfg.get("model.embedder.dim") == raw["model"]["embedder"]["dim"]
    assert cfg.get("model.no_such_field", "fallback") == "fallback"
    assert cfg.get("run.name.deeper", "fallback") == "fallback"
    # Validation returns a deep copy: mutating the input never touches the config.
    raw["model"]["d_model"] = 2
    raw["run"]["tags"].append("mutated")
    assert cfg.raw["model"]["d_model"] != 2
    assert cfg.raw["run"]["tags"] == []


def test_loads_config_rejects_empty_and_malformed_yaml():
    for text in ("", "null", "---\n", "[", "a: [b", "run: {name: x"):
        with pytest.raises(ConfigError) as exc:
            loads_config(text)
        assert str(exc.value).startswith("config:")


@given(raw=st.sampled_from([None, [], "config", 42, True, 3.5]))
def test_config_rejects_non_mapping_input(raw):
    with pytest.raises(ConfigError) as exc:
        validate_config(raw)
    assert str(exc.value).startswith("config: expected a mapping")


@given(section=st.sampled_from(SECTIONS))
def test_config_rejects_missing_section(section):
    raw = _example_raw()
    del raw[section]
    with pytest.raises(ConfigError) as exc:
        Config.from_dict(raw)
    msg = str(exc.value)
    assert msg.startswith("config:") and section in msg


def test_config_rejects_unknown_top_level_field():
    raw = _example_raw()
    raw["mystery"] = 1
    with pytest.raises(ConfigError) as exc:
        Config.from_dict(raw)
    assert str(exc.value).startswith("config: unknown field(s): mystery")


@given(version=st.sampled_from([0, -3, 2, 3, True, False, "1", 1.0, None]))
def test_config_rejects_invalid_version(version):
    raw = _example_raw()
    raw["version"] = version
    with pytest.raises(ConfigError) as exc:
        Config.from_dict(raw)
    assert str(exc.value).startswith("config.version:")


RUN_INVALID_CASES = [
    ("run.name", "", "run.name"),
    ("run.name", 123, "run.name"),
    ("run.phase", "train", "run.phase"),
    ("run.phase", "", "run.phase"),
    ("run.seed", -1, "run.seed"),
    ("run.seed", True, "run.seed"),
    ("run.seed", "0", "run.seed"),
    ("run.seeds", [], "run.seeds"),
    ("run.seeds", [0, 0], "run.seeds"),
    ("run.seeds", [0, -1], "run.seeds"),
    ("run.seeds", [True], "run.seeds"),
    ("run.git_sha", "", "run.git_sha"),
    ("run.git_sha", 5, "run.git_sha"),
    ("run.tags", "x", "run.tags"),
    ("run.tags", [""], "run.tags"),
    ("run.tags", [1], "run.tags"),
    ("run.extra", 1, "run"),
]


@settings(max_examples=25, deadline=None)
@given(case=st.sampled_from(RUN_INVALID_CASES))
def test_config_rejects_invalid_run_values(case):
    path, value, prefix = case
    raw = _example_raw()
    _set_path(raw, path, value)
    with pytest.raises(ConfigError) as exc:
        Config.from_dict(raw)
    assert str(exc.value).startswith(prefix)


MODEL_INVALID_CASES = [
    ("model.vocab_size", 0, "model.vocab_size"),
    ("model.layers", 0, "model.layers"),
    ("model.d_model", 641, "model.d_model"),
    ("model.d_model", 640.0, "model.d_model"),
    ("model.layers", 13, "model.layers"),
    ("model.chunk_size", 0, "model.chunk_size"),
    ("model.chunk_size", 513, "model.chunk_size"),
    ("model.delta_layers", 0, "model.delta_layers"),
    ("model.window_tokens", 0, "model.window_tokens"),
    ("model.tied_embeddings", 1, "model.tied_embeddings"),
    ("model.memory_xattn", "false", "model.memory_xattn"),
    ("model.norm", "layernorm", "model.norm"),
    ("model.pos_emb", "absolute", "model.pos_emb"),
    ("model.mlp", "gelu", "model.mlp"),
    ("model.embedder.name", "", "model.embedder.name"),
    ("model.embedder.dim", 0, "model.embedder.dim"),
    ("model.embedder.dim", "384", "model.embedder.dim"),
    ("model.embedder.max_wordpieces", 0, "model.embedder.max_wordpieces"),
    ("model.embedder.max_wordpieces", 300, "model.embedder.max_wordpieces"),
    (
        "model.embedder.truncation_wordpieces",
        0,
        "model.embedder.truncation_wordpieces",
    ),
    ("model.embedder.extra", 1, "model.embedder"),
    ("model.extra", 1, "model"),
]


@settings(max_examples=25, deadline=None)
@given(case=st.sampled_from(MODEL_INVALID_CASES))
def test_config_rejects_invalid_model_and_embedder(case):
    path, value, prefix = case
    raw = _example_raw()
    _set_path(raw, path, value)
    with pytest.raises(ConfigError) as exc:
        Config.from_dict(raw)
    assert str(exc.value).startswith(prefix)


HARDWARE_INVALID_CASES = [
    ("hardware.profile", "", "hardware.profile"),
    ("hardware.profile", "missing", "hardware.profile"),
    ("hardware.profiles", {}, "hardware.profiles"),
    ("hardware.profiles.cpu.device", "tpu", "hardware.profiles.cpu.device"),
    (
        "hardware.profiles.cpu.precision",
        "fp16-amp",
        "hardware.profiles.cpu.precision",
    ),
    (
        "hardware.profiles.cpu.fp32_master_weights",
        True,
        "hardware.profiles.cpu.fp32_master_weights",
    ),
    ("hardware.profiles.t4.precision", "bf16", "hardware.profiles.t4.precision"),
    (
        "hardware.profiles.t4.fp32_master_weights",
        False,
        "hardware.profiles.t4.fp32_master_weights",
    ),
    ("hardware.profiles.t4.fp32_params", [], "hardware.profiles.t4.fp32_params"),
    ("hardware.profiles.t4.fp32_params", [1], "hardware.profiles.t4.fp32_params"),
    ("hardware.profiles.t4.vram_gb", 0, "hardware.profiles.t4.vram_gb"),
    ("hardware.profiles.t4.vram_gb", "16", "hardware.profiles.t4.vram_gb"),
    ("hardware.profiles.t4.extra", 1, "hardware.profiles.t4"),
    ("hardware.extra", 1, "hardware"),
]


@settings(max_examples=25, deadline=None)
@given(case=st.sampled_from(HARDWARE_INVALID_CASES))
def test_config_rejects_invalid_hardware(case):
    path, value, prefix = case
    raw = _example_raw()
    _set_path(raw, path, value)
    with pytest.raises(ConfigError) as exc:
        Config.from_dict(raw)
    assert str(exc.value).startswith(prefix)


def test_config_requires_cpu_profile():
    raw = _example_raw()
    raw["hardware"]["profile"] = "t4"
    del raw["hardware"]["profiles"]["cpu"]
    with pytest.raises(ConfigError) as exc:
        Config.from_dict(raw)
    assert str(exc.value).startswith("hardware.profiles")


RULER_STORE_INVALID_CASES = [
    ("ruler.ce.min_slices", 2, "ruler.ce.min_slices"),
    ("ruler.ce.min_slice_bytes", 19_999, "ruler.ce.min_slice_bytes"),
    ("ruler.ce.require_se", False, "ruler.ce.require_se"),
    ("ruler.ce.domains", [], "ruler.ce.domains"),
    ("ruler.ce.domains", [""], "ruler.ce.domains"),
    ("ruler.cl.pass_delta_nats_per_byte", 0, "ruler.cl.pass_delta_nats_per_byte"),
    ("ruler.cl.pass_se_multiplier", 0.99, "ruler.cl.pass_se_multiplier"),
    ("ruler.cl.retain_min", -0.01, "ruler.cl.retain_min"),
    ("ruler.cl.retain_min", 1.01, "ruler.cl.retain_min"),
    ("ruler.speed.gen_p50_ms", 0, "ruler.speed.gen_p50_ms"),
    ("ruler.speed.gen_p99_ms", 10, "ruler.speed.gen_p99_ms"),
    ("ruler.speed.retrieval_overhead_pct", 0, "ruler.speed.retrieval_overhead_pct"),
    ("ruler.speed.retrieval_overhead_pct", 100.1, "ruler.speed.retrieval_overhead_pct"),
    ("ruler.speed.gen_p50_ms", "65", "ruler.speed.gen_p50_ms"),
    ("ruler.extra", 1, "ruler"),
    ("store.max_slots", 0, "store.max_slots"),
    ("store.payload_tokens", True, "store.payload_tokens"),
    ("store.resident_keys", 200_001, "store.resident_keys"),
    ("store.key_dim", 383, "store.key_dim"),
    ("store.read_k", 5, "store.prepend_tokens_max"),
    ("store.prepend_tokens_max", 513, "store.prepend_tokens_max"),
    ("store.extra", 1, "store"),
]


@settings(max_examples=25, deadline=None)
@given(case=st.sampled_from(RULER_STORE_INVALID_CASES))
def test_config_rejects_invalid_ruler_and_store(case):
    path, value, prefix = case
    raw = _example_raw()
    _set_path(raw, path, value)
    with pytest.raises(ConfigError) as exc:
        Config.from_dict(raw)
    assert str(exc.value).startswith(prefix)


EXPERTS_ROLES_BUDGET_INVALID_CASES = [
    ("experts.max_live", 0, "experts.max_live"),
    ("experts.rank", 0, "experts.rank"),
    ("experts.params_per_expert", 1, "experts.params_per_expert"),
    ("experts.max_fraction_of_core", 0, "experts.max_fraction_of_core"),
    ("experts.max_fraction_of_core", 0.16, "experts.max_fraction_of_core"),
    ("experts.max_live", 40, "experts.max_live"),
    ("experts.routing", "top2", "experts.routing"),
    ("experts.targets", [], "experts.targets"),
    ("experts.targets", [1], "experts.targets"),
    ("experts.extra", 1, "experts"),
    ("param_roles.roles", list(reversed(PARAM_ROLES)), "param_roles.roles"),
    ("param_roles.roles", [], "param_roles.roles"),
    (
        "param_roles.weight_decay_exempt",
        ["decay"],
        "param_roles.weight_decay_exempt",
    ),
    ("param_roles.lr_multiplier.weight", 0, "param_roles.lr_multiplier.weight"),
    ("param_roles.lr_multiplier.extra", 1, "param_roles.lr_multiplier"),
    ("param_roles.extra", 1, "param_roles"),
    ("budget.phases", {}, "budget.phases"),
    ("budget.total_t4_hours", 0, "budget.total_t4_hours"),
    ("budget.total_t4_hours", 66, "budget.total_t4_hours"),
    ("budget.total_t4_hours", True, "budget.total_t4_hours"),
    (
        "budget.phases.phase0_spine_kernel_gate",
        -1,
        "budget.phases.phase0_spine_kernel_gate",
    ),
    (
        "budget.phases.phase0_spine_kernel_gate",
        "2",
        "budget.phases.phase0_spine_kernel_gate",
    ),
    ("budget.extra", 1, "budget"),
    ("paths.data", "", "paths.data"),
    ("paths.runs", 123, "paths.runs"),
    ("paths.extra", 1, "paths"),
]


@settings(max_examples=25, deadline=None)
@given(case=st.sampled_from(EXPERTS_ROLES_BUDGET_INVALID_CASES))
def test_config_rejects_invalid_experts_roles_budget_paths(case):
    path, value, prefix = case
    raw = _example_raw()
    _set_path(raw, path, value)
    with pytest.raises(ConfigError) as exc:
        Config.from_dict(raw)
    assert str(exc.value).startswith(prefix)


def test_config_requires_all_paths_and_role_multipliers():
    raw = _example_raw()
    del raw["paths"]["checkpoints"]
    with pytest.raises(ConfigError) as exc:
        Config.from_dict(raw)
    assert str(exc.value).startswith("paths")

    raw = _example_raw()
    del raw["param_roles"]["lr_multiplier"]["weight"]
    with pytest.raises(ConfigError) as exc:
        Config.from_dict(raw)
    assert str(exc.value).startswith("param_roles.lr_multiplier")


@settings(max_examples=25, deadline=None)
@given(
    d_model=st.integers(min_value=2, max_value=16),
    d_ff=st.integers(min_value=2, max_value=32),
    vocab=st.integers(min_value=1, max_value=256),
    delta_layers=st.integers(min_value=0, max_value=4),
    window_layers=st.integers(min_value=0, max_value=4),
    key_dim=st.integers(min_value=1, max_value=16),
    rank=st.integers(min_value=1, max_value=8),
    xattn=st.booleans(),
)
def test_config_param_count_arithmetic_helpers(
    d_model, d_ff, vocab, delta_layers, window_layers, key_dim, rank, xattn
):
    layers = delta_layers + window_layers
    model = {
        "vocab_size": vocab,
        "layers": layers,
        "d_model": d_model,
        "d_ff": d_ff,
        "delta_layers": delta_layers,
        "window_layers": window_layers,
        "memory_xattn": xattn,
        "embedder": {"dim": key_dim},
    }
    base = (
        vocab * d_model
        + layers * 3 * d_model * d_ff
        + window_layers * 4 * d_model * d_model
        + delta_layers * (4 * d_model * d_model + 2 * d_model)
    )
    xattn_params = window_layers * (
        d_model * key_dim
        + key_dim * key_dim
        + key_dim * d_model
        + d_model * d_model
        + 2 * d_model
    )
    assert core_param_count(model, with_xattn=False) == base
    assert core_param_count(model, with_xattn=True) == base + xattn_params
    assert core_param_count(model) == base + (xattn_params if xattn else 0)
    assert core_param_count(model, with_xattn=True) >= core_param_count(
        model, with_xattn=False
    )
    expected_expert = (
        layers * (d_ff + d_model) * rank + window_layers * (2 * d_model) * rank
    )
    assert expert_param_count(model, rank) == expected_expert
    slope = layers * (d_ff + d_model) + window_layers * 2 * d_model
    assert expert_param_count(model, rank + 1) - expert_param_count(model, rank) == slope


@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=2**31),
    bpb=st.one_of(
        st.none(),
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False),
    ),
    hardware=st.sampled_from(["cpu", "t4", "mx150-4gb"]),
)
def test_config_run_card_serialization_roundtrip(tmp_path, seed, bpb, hardware):
    card = RunCard(
        git_sha="a" * 40,
        config_hash="b" * 64,
        corpus_hash="c" * 64,
        seed=seed,
        bpb=bpb,
        cl_scores={"A": 0.5},
        hardware=hardware,
    )
    data = card.to_dict()
    assert list(data) == [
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
    ]
    text = card.to_json()
    assert text.endswith("\n")
    assert json.loads(text) == data
    target = tmp_path / "nested" / f"run-card-{uuid4().hex}.json"
    card.write(target)
    assert json.loads(target.read_text(encoding="utf-8")) == data
    assert not target.with_name(target.name + ".tmp").exists()


# ---------------------------------------------------------------------------
# consolidate/sync.py
# ---------------------------------------------------------------------------
RETAIN_ST = st.one_of(
    st.none(),
    st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
NO_REGRESSION_ST = st.sampled_from([None, True, False])
THRESHOLD_ST = st.sampled_from([0.0, 0.5, 0.9, 1.0])


def _expected_promoted(retain, no_regression, *, retain_required, threshold):
    if retain is None:
        return (not retain_required) and no_regression is not False
    if no_regression is not True:
        return False
    return float(retain) >= float(threshold)


@settings(max_examples=25, deadline=None)
@given(
    retain=RETAIN_ST,
    no_regression=NO_REGRESSION_ST,
    threshold=THRESHOLD_ST,
    keep_last_n=st.integers(min_value=0, max_value=5),
    upload_final=st.booleans(),
)
def test_sync_policy_promoted_pretraining_and_aliases(
    retain, no_regression, threshold, keep_last_n, upload_final
):
    strict = sync.SyncPolicy(
        retain_threshold=threshold,
        keep_last_n=keep_last_n,
        upload_final=upload_final,
    )
    relaxed = sync.SyncPolicy.pretraining(
        retain_threshold=threshold,
        keep_last_n=keep_last_n,
        upload_final=upload_final,
    )
    assert strict.retain_required is True
    assert relaxed.retain_required is False
    assert strict.retain_min == threshold and relaxed.retain_min == threshold
    assert relaxed.keep_last_n == keep_last_n
    assert relaxed.upload_final is upload_final
    assert strict.promoted(retain=retain, no_regression=no_regression) == (
        _expected_promoted(
            retain,
            no_regression,
            retain_required=True,
            threshold=threshold,
        )
    )
    assert relaxed.promoted(retain=retain, no_regression=no_regression) == (
        _expected_promoted(
            retain,
            no_regression,
            retain_required=False,
            threshold=threshold,
        )
    )


@settings(max_examples=25, deadline=None)
@given(
    retain=RETAIN_ST,
    no_regression=NO_REGRESSION_ST,
    is_final=st.booleans(),
    upload_final=st.booleans(),
    entry_promoted=st.booleans(),
)
def test_sync_policy_select_and_admits(
    retain, no_regression, is_final, upload_final, entry_promoted
):
    manifest = hub.Manifest(tag="t", sha256="a" * 64, size_bytes=1)
    policy = sync.SyncPolicy(upload_final=upload_final)
    card = {}
    if retain is not None:
        card["retain"] = retain
    if no_regression is not None:
        card["no_regression"] = no_regression
    expected = (
        bool(upload_final)
        if is_final
        else policy.promoted(retain=retain, no_regression=no_regression)
    )
    assert policy.select(manifest, card, is_final=is_final) is expected
    assert policy.select(manifest, None, is_final=is_final) is (
        bool(upload_final) if is_final else False
    )
    entry = sync.SyncEntry(
        seq=1,
        manifest=manifest.to_dict(),
        promoted=entry_promoted,
        retain=retain,
        no_regression=no_regression,
        final=is_final,
    )
    expected_admits = (
        bool(upload_final)
        if is_final
        else bool(entry_promoted)
        and policy.promoted(retain=retain, no_regression=no_regression)
    )
    assert policy.admits(entry) is expected_admits
    with pytest.raises(TypeError):
        policy.select({"tag": "t"}, card, is_final=is_final)


@settings(max_examples=25, deadline=None)
@given(
    attempts=st.integers(min_value=-5, max_value=40),
    base=st.floats(min_value=0.01, max_value=100.0, allow_nan=False),
    cap=st.floats(min_value=0.01, max_value=1000.0, allow_nan=False),
)
def test_sync_backoff_delay_bounds_and_monotonicity(tmp_path, attempts, base, cap):
    queue = sync.SyncQueue(
        tmp_path / "unused-backoff.jsonl",
        backoff_base_s=base,
        backoff_max_s=cap,
    )
    delay = queue.backoff_delay(attempts)
    exponent = max(int(attempts) - 1, 0)
    assert delay == min(base * (2**exponent), cap)
    assert delay <= cap
    assert delay >= min(base, cap)
    assert queue.backoff_delay(attempts + 1) >= delay - 1e-12


@settings(max_examples=25, deadline=None)
@given(
    verdicts=st.lists(
        st.tuples(
            st.booleans(),
            RETAIN_ST,
            NO_REGRESSION_ST,
            st.booleans(),
        ),
        min_size=1,
        max_size=6,
    )
)
def test_sync_queue_enqueue_idempotent_last_verdict_wins(tmp_path, verdicts):
    path = tmp_path / f"q-{uuid4().hex}.jsonl"
    policy = sync.SyncPolicy(keep_last_n=1)
    queue = sync.SyncQueue(path, policy=policy)
    manifest = hub.Manifest(tag="ckpt", sha256="d" * 64, size_bytes=42)
    expected_promoted = False
    expected_retain = None
    expected_nr = None
    expected_final = False
    timestamp = None
    for promoted, retain, nr, final in verdicts:
        entry = queue.enqueue(
            manifest,
            promoted=promoted,
            retain=retain,
            no_regression=nr,
            final=final,
        )
        expected_promoted = expected_promoted or promoted
        if retain is not None:
            expected_retain = retain
        if nr is not None:
            expected_nr = nr
        expected_final = expected_final or final
        assert entry.seq == 1
        assert entry.promoted == expected_promoted
        assert entry.retain == expected_retain
        assert entry.no_regression == expected_nr
        assert entry.final == expected_final
        assert entry.state == (
            sync.PENDING if policy.admits(entry) else sync.HELD
        )
        if timestamp is None:
            timestamp = entry.enqueued_at
            assert timestamp
        assert entry.enqueued_at == timestamp
        # Re-enqueue with no new verdict is a no-op: same record, no new line.
        lines_before = len(path.read_text(encoding="utf-8").splitlines())
        again = queue.enqueue(manifest)
        assert again == queue.entry(manifest.sha256)
        assert len(path.read_text(encoding="utf-8").splitlines()) == lines_before
    with pytest.raises(TypeError):
        queue.enqueue({"tag": "not-a-manifest"})


@settings(max_examples=25, deadline=None)
@given(
    terminal=st.sampled_from([sync.SYNCED, sync.FAILED]),
    promoted=st.booleans(),
)
def test_sync_queue_terminal_states_never_reopen(tmp_path, terminal, promoted):
    path = tmp_path / f"q-{uuid4().hex}.jsonl"
    queue = sync.SyncQueue(path)
    manifest = hub.Manifest(tag="terminal", sha256="e" * 64, size_bytes=7)
    queue.enqueue(
        manifest,
        promoted=promoted,
        retain=0.95,
        no_regression=True,
    )
    queue.mark(manifest.sha256, state=terminal, attempts=3, last_error="done")
    before = queue.entry(manifest.sha256)
    after = queue.enqueue(
        manifest,
        promoted=True,
        retain=1.0,
        no_regression=True,
        final=True,
    )
    assert after == before and after.state == terminal
    assert queue.mark_final(manifest.sha256) == before


@settings(max_examples=25, deadline=None)
@given(
    n=st.integers(min_value=0, max_value=6),
    keep_last_n=st.integers(min_value=-2, max_value=4),
    flags=st.lists(st.booleans(), min_size=6, max_size=6),
)
def test_sync_queue_rebalance_rolling_window(tmp_path, n, keep_last_n, flags):
    path = tmp_path / f"q-{uuid4().hex}.jsonl"
    policy = sync.SyncPolicy(keep_last_n=keep_last_n)
    queue = sync.SyncQueue(path, policy=policy)
    manifests = []
    for i in range(n):
        manifest = hub.Manifest(
            tag=f"ckpt-{i}",
            sha256=f"{i + 1:064x}",
            size_bytes=i + 1,
        )
        manifests.append(manifest)
        promoted = flags[i]
        queue.enqueue(
            manifest,
            promoted=promoted,
            retain=0.95 if promoted else 0.5,
            no_regression=True if promoted else None,
        )
    entries = queue.entries()
    assert [entry.sha256 for entry in entries] == [
        manifest.sha256 for manifest in manifests
    ]
    window = max(keep_last_n, 0)
    recent = {entry.sha256 for entry in entries[-window:]} if window else set()
    for i, entry in enumerate(entries):
        if flags[i]:
            assert entry.state == sync.PENDING
        elif entry.sha256 in recent:
            assert entry.state == sync.HELD
        else:
            assert entry.state == sync.ARCHIVED
    # Replaying the log reproduces the same decisions.
    replayed = sync.SyncQueue(path, policy=policy)
    assert [e.to_dict() for e in replayed.entries()] == [
        e.to_dict() for e in entries
    ]


@settings(max_examples=25, deadline=None)
@given(
    corrupt=st.sampled_from(
        [
            '{"seq": 1, "manifest": {"tag": "x"',
            "not json at all",
            "[]",
            "{}",
            '{"seq": "bad"}',
            '{"seq": 1, "manifest": {"tag": "x", "sha256": "e"}}',
            "   ",
        ]
    )
)
def test_sync_queue_torn_line_replay_and_uploading_reset(tmp_path, corrupt):
    path = tmp_path / f"q-{uuid4().hex}.jsonl"
    queue = sync.SyncQueue(path)
    m1 = hub.Manifest(tag="a", sha256="a" * 64, size_bytes=1)
    m2 = hub.Manifest(tag="b", sha256="b" * 64, size_bytes=2)
    queue.enqueue(m1, promoted=True, retain=0.95, no_regression=True)
    queue.enqueue(m2, promoted=True, retain=0.95, no_regression=True)
    queue.mark(m1.sha256, state=sync.UPLOADING)
    queue.mark(
        m2.sha256,
        state=sync.PENDING,
        attempts=2,
        last_error="boom",
        next_attempt_at=1234.5,
    )
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(corrupt)
    replayed = sync.SyncQueue(path)
    e1 = replayed.entry(m1.sha256)
    e2 = replayed.entry(m2.sha256)
    assert e1 is not None and e1.state == sync.PENDING
    assert e2 is not None
    assert e2.state == sync.PENDING
    assert e2.attempts == 2
    assert e2.last_error == "boom"
    assert e2.next_attempt_at is None
    assert [entry.sha256 for entry in replayed.entries()] == [
        m1.sha256,
        m2.sha256,
    ]


def test_sync_queue_empty_file_and_mark_validation(tmp_path):
    path = tmp_path / "runs" / "run-1" / "sync_queue.jsonl"
    queue = sync.SyncQueue(path)
    assert queue.entries() == []
    assert queue.pending() == []
    assert queue.failed() == []
    assert queue.held() == []
    assert queue.archived() == []
    assert queue.synced() == []
    queue.raise_if_failed()  # no failure: no-op

    manifest = hub.Manifest(tag="m", sha256="f" * 64, size_bytes=3)
    queue.enqueue(manifest, final=True, path=None)
    assert queue.entry(manifest.sha256).state == sync.PENDING
    with pytest.raises(KeyError):
        queue.mark("missing", state=sync.SYNCED)
    with pytest.raises(KeyError):
        queue.mark_final("missing")
    with pytest.raises(ValueError):
        queue.mark(manifest.sha256, state="NOT_A_STATE")
    # Blank/foreign lines and a CRLF-free trailing garbage line are ignored.
    path.write_text("\n\n   \nnot-json\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    assert sync.SyncQueue(path).entry(manifest.sha256) is not None


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = float(now)

    def __call__(self) -> float:
        return self.now


class FakeRemote:
    """In-memory RemoteBackend fake (upload/verify/set_latest)."""

    repo_id = "fake/fuzz-checkpoints"

    def __init__(self, *, fail_times: int = 0) -> None:
        self.files: dict[str, bytes] = {}
        self.uploads: list[str] = []
        self.fail_times = fail_times
        self.latest: hub.Manifest | None = None
        self.set_latest_calls = 0

    def upload(self, manifest, source):
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("network down")
        payload = Path(source).read_bytes()
        self.files[manifest.sha256] = payload
        self.uploads.append(manifest.sha256)

    def verify(self, manifest):
        payload = self.files.get(manifest.sha256)
        return (
            payload is not None
            and hashlib.sha256(payload).hexdigest() == manifest.sha256
        )

    def set_latest(self, manifest):
        self.set_latest_calls += 1
        self.latest = manifest


def _blob_manifest(tmp_path: Path, payload: bytes):
    source = tmp_path / f"blob-{uuid4().hex}.bin"
    source.write_bytes(payload)
    manifest = hub.Manifest(
        tag="ckpt.bin",
        sha256=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
    )
    return source, manifest


@settings(max_examples=25, deadline=None)
@given(
    payload=st.binary(min_size=1, max_size=64),
    tag=st.text(alphabet="abcxyz", min_size=1, max_size=8),
)
def test_sync_queue_drain_uploads_verifies_and_persists(tmp_path, payload, tag):
    path = tmp_path / f"q-{uuid4().hex}.jsonl"
    queue = sync.SyncQueue(path)
    source, manifest = _blob_manifest(tmp_path, payload)
    manifest = hub.Manifest(
        tag=tag,
        sha256=manifest.sha256,
        size_bytes=manifest.size_bytes,
    )
    entry = queue.enqueue(
        manifest,
        path=source,
        promoted=True,
        retain=0.95,
        no_regression=True,
    )
    assert entry.state == sync.PENDING
    remote = FakeRemote()
    report = queue.drain(remote, clock=FakeClock(10.0))
    assert report.synced == [manifest.sha256]
    assert report.failed == []
    assert report.deferred == []
    assert report.pending == []
    assert report.ok is True
    synced = queue.entry(manifest.sha256)
    assert synced.state == sync.SYNCED
    assert synced.synced_at is not None
    assert synced.last_error is None
    assert synced.next_attempt_at is None
    assert remote.files[manifest.sha256] == payload
    assert remote.latest == manifest
    assert remote.set_latest_calls == 1
    assert sync.SyncQueue(path).entry(manifest.sha256).state == sync.SYNCED


def test_sync_queue_drain_retries_backoff_and_then_fails_safe(tmp_path):
    path = tmp_path / "runs" / "run-42" / "sync_queue.jsonl"
    queue = sync.SyncQueue(
        path, max_attempts=3, backoff_base_s=2.0, backoff_max_s=10.0
    )
    source, manifest = _blob_manifest(tmp_path, b"weights")
    queue.enqueue(
        manifest,
        path=source,
        promoted=True,
        retain=0.95,
        no_regression=True,
    )
    remote = FakeRemote(fail_times=99)
    clock = FakeClock(0.0)

    r1 = queue.drain(remote, clock=clock)
    entry = queue.entry(manifest.sha256)
    assert entry.state == sync.PENDING and entry.attempts == 1
    assert entry.next_attempt_at == 2.0
    assert manifest.sha256 in r1.deferred
    assert manifest.sha256 in r1.pending
    assert r1.failed == [] and r1.ok is True

    clock.now = 1.0
    r2 = queue.drain(remote, clock=clock)
    assert queue.entry(manifest.sha256).attempts == 1
    assert manifest.sha256 in r2.deferred

    clock.now = 2.0
    queue.drain(remote, clock=clock)
    entry = queue.entry(manifest.sha256)
    assert entry.attempts == 2 and entry.next_attempt_at == 6.0
    assert entry.state == sync.PENDING

    clock.now = 6.0
    r3 = queue.drain(remote, clock=clock)
    entry = queue.entry(manifest.sha256)
    assert entry.state == sync.FAILED
    assert entry.attempts == 3
    assert entry.next_attempt_at is None
    assert "network down" in (entry.last_error or "")
    assert r3.failed == [manifest.sha256] and r3.ok is False
    with pytest.raises(sync.SyncFailedError):
        queue.raise_if_failed()

    replayed = sync.SyncQueue(path)
    assert replayed.entry(manifest.sha256).state == sync.FAILED
    assert replayed.enqueue(manifest, final=True).state == sync.FAILED


def test_sync_drain_no_remote_and_parameter_validation(tmp_path):
    path = tmp_path / "q.jsonl"
    queue = sync.SyncQueue(path)
    source, manifest = _blob_manifest(tmp_path, b"abc")
    queue.enqueue(manifest, path=source, final=True)
    report = queue.drain(None)
    assert report.pending == [manifest.sha256]
    assert report.synced == [] and report.failed == []
    assert queue.entry(manifest.sha256).state == sync.PENDING
    with pytest.raises(TypeError):
        sync.drain(None, queue, hub=object())
    # One-call drain applies its retry envelope to the queue.
    summary = sync.drain(
        FakeRemote(),
        queue,
        hub=source.parent,
        budget_s=5.0,
        max_attempts=2,
        backoff_s=1.5,
        clock=FakeClock(1.0),
    )
    assert queue.max_attempts == 2 and queue.backoff_base_s == 1.5
    assert summary["synced"] == [manifest.sha256]
    assert summary["ok"] is True


# ---------------------------------------------------------------------------
# train/tracer.py (numpy-only fakes; torch only for the pipeline gate)
# ---------------------------------------------------------------------------
class FakeEmbedder:
    encoder_version_hash = "stand-in:fuzz:v1"

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def encode(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for i, ch in enumerate(str(text)):
            vec[(ord(ch) + i) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if not norm:
            return vec
        return [v / norm for v in vec]


class FakeSlotStore:
    def __init__(self) -> None:
        self.records: list[SlotRecord] = []

    def append(self, record):
        record.validate()
        stored = replace(record, slot_id=len(self.records))
        stored.validate()
        self.records.append(stored)
        return stored.slot_id

    def get_record(self, slot_id):
        return self.records[int(slot_id)]

    def __len__(self) -> int:
        return len(self.records)


class FakeSurpriseBuffer:
    def __init__(self) -> None:
        self.entries: list[tuple[int, float]] = []

    def add(self, slot_id, score) -> None:
        self.entries.append((int(slot_id), float(score)))


class FakeCore:
    n_params = 1_234_567

    def __init__(self, seed: int = 0, config: dict | None = None) -> None:
        self.seed = int(seed)
        self.config = dict(config or tracer.TRACER_CORE_CONFIG)
        self.trained = []
        self.generated = []

    def loss(self, text: str) -> float:
        return float(len(text) % 5) / 10.0

    def generate(self, prompt: str, max_new_bytes=None) -> str:
        n = 8 if max_new_bytes is None else max(0, int(max_new_bytes))
        output = "a" * n
        self.generated.append(output)
        return output

    def train_copy(self, pool, epochs=None, seed=0, **kwargs) -> dict:
        resolved = tracer.COPY_EPOCHS if epochs is None else int(epochs)
        self.trained.append({"copy_pool": list(pool), "epochs": resolved, "seed": seed})
        return {
            "epochs": resolved,
            "examples": 0,
            "steps": 0,
            "final_loss": None,
            "mean_loss": None,
        }

    def answers(self, context: str, continuation: str) -> bool:
        return bool(continuation) and continuation in context


class TextStore:
    """Minimal store for fit_context_to_window/get_record reads."""

    def __init__(self, payloads: list[str]) -> None:
        self._records = {
            i: SimpleNamespace(payload_raw_text=text)
            for i, text in enumerate(payloads)
        }

    def get_record(self, slot_id):
        return self._records[int(slot_id)]


def _make_record(
    slot_id: int,
    payload: str,
    *,
    trust_tier: str = "T1",
    role: str = "external",
    status: str = "active",
    fact_id: str | None = None,
) -> SlotRecord:
    provenance = {
        "source": "stream:fact",
        "stream_hash": "stream-hash",
        "step": slot_id,
    }
    if fact_id is not None:
        provenance["fact_id"] = fact_id
    embedder = FakeEmbedder()
    return SlotRecord(
        slot_id=slot_id,
        episode_id=f"ep-{slot_id}",
        chunk_idx=0,
        key_vector=embedder.encode(payload or " "),
        payload_raw_text=payload,
        provenance=provenance,
        trust_tier=trust_tier,
        role=role,
        created_at_step=slot_id,
        encoder_version_hash=embedder.encoder_version_hash,
        status=status,
    )


@settings(max_examples=25, deadline=None)
@given(
    n_facts=st.integers(min_value=0, max_value=3),
    n_distractors=st.integers(min_value=0, max_value=3),
    n_probes=st.integers(min_value=0, max_value=2),
    n_queries=st.integers(min_value=0, max_value=2),
    slot_tokens=st.integers(min_value=1, max_value=64),
    generate_bytes=st.integers(min_value=0, max_value=8),
)
def test_tracer_run_wake_recording_quarantine_and_monotonic_steps(
    n_facts, n_distractors, n_probes, n_queries, slot_tokens, generate_bytes
):
    items = []
    step = 0
    for i in range(n_facts):
        items.append(
            StreamItem(
                step=step,
                text=f"fact{i} value{i}",
                kind="fact",
                fact_id=f"F{i}",
                domain="A",
            )
        )
        step += 1
    for i in range(n_distractors):
        items.append(StreamItem(step=step, text=f"noise{i}", kind="distractor"))
        step += 1
    for i in range(n_probes):
        items.append(
            StreamItem(
                step=step,
                text=f"probe{i} secret{i}",
                kind="fact",
                fact_id=f"P{i}",
                domain="B",
                is_probe=True,
            )
        )
        step += 1
    for i in range(n_queries):
        items.append(StreamItem(step=step, text=f"question{i}", kind="query"))
        step += 1

    embedder = FakeEmbedder()
    store = FakeSlotStore()
    surprise = FakeSurpriseBuffer()
    core = FakeCore()
    stream_hash = "fuzzhash"
    state = tracer.run_wake(
        items,
        store=store,
        surprise=surprise,
        core=core,
        embedder=embedder,
        slot_tokens=slot_tokens,
        stream_hash=stream_hash,
        generate_bytes=generate_bytes,
    )

    assert state.probe_skipped == n_probes
    assert state.n_facts == n_facts
    assert state.n_distractors == n_distractors
    assert state.n_queries == n_queries
    assert len(state.written) == len(store.records)
    assert [r.slot_id for r in state.written] == list(range(len(state.written)))
    assert [r.payload_raw_text for r in state.written] == [
        r.payload_raw_text for r in store.records
    ]
    # Written records preserve stream order (step monotonicity, including chunks).
    steps = [r.created_at_step for r in state.written]
    assert steps == sorted(steps)
    for record in state.written:
        assert record.provenance["step"] == record.created_at_step
        assert record.episode_id == f"{stream_hash[:8]}-{record.created_at_step}"

    observations = [r for r in state.written if r.trust_tier == "T1"]
    t0 = [r for r in state.written if r.trust_tier == "T0"]
    assert all(
        r.role == "external" and r.status == "active" and r.is_retrievable
        for r in observations
    )
    assert len(observations) == len(surprise.entries)
    assert surprise.entries == [
        (r.slot_id, core.loss(r.payload_raw_text)) for r in observations
    ]
    assert set(state.fact_slots) == {f"F{i}" for i in range(n_facts)}
    obs_ids = {r.slot_id for r in observations}
    for ids in state.fact_slots.values():
        assert ids and set(ids) <= obs_ids
    probe_texts = [f"probe{i} secret{i}" for i in range(n_probes)]
    obs_payloads = [r.payload_raw_text for r in observations]
    assert all(text not in payload for text in probe_texts for payload in obs_payloads)
    assert all(f"P{i}" not in state.fact_slots for i in range(n_probes))

    assert len(t0) == n_queries == len(core.generated) == len(state.query_outputs)
    assert [r.slot_id for r in t0] == state.query_outputs
    assert [r.payload_raw_text for r in t0] == core.generated
    for record, output in zip(t0, core.generated):
        assert record.role == "assistant_unverified"
        assert record.status == "quarantined"
        assert not record.is_retrievable
        assert record.provenance["source"] == "core:unverified"
        assert len(record.payload_raw_text.encode("utf-8")) <= generate_bytes
        assert output == record.payload_raw_text


@settings(max_examples=25, deadline=None)
@given(kind=st.sampled_from([None, "", "observation", "FACT", 123]))
def test_tracer_run_wake_rejects_unknown_item_kind(kind):
    item = SimpleNamespace(step=0, text="x", kind=kind, fact_id=None, is_probe=False)
    with pytest.raises(ValueError, match="unknown stream item kind"):
        tracer.run_wake(
            [item],
            store=FakeSlotStore(),
            surprise=FakeSurpriseBuffer(),
            core=FakeCore(),
            embedder=FakeEmbedder(),
        )


@settings(max_examples=25, deadline=None)
@given(
    words=st.lists(
        st.text(alphabet=WORD_ALPHABET, min_size=1, max_size=40),
        max_size=10,
    ),
    cap=st.integers(min_value=-2, max_value=80),
)
def test_tracer_split_slots_cap_and_content_preservation(words, cap):
    text = " ".join(words)
    effective_cap = max(1, min(int(cap), tracer.MAX_PAYLOAD_TOKENS))
    chunks = tracer.split_slots(text, cap)
    if not text.strip():
        assert chunks == [text]
        return
    assert chunks
    assert all(chunk for chunk in chunks)
    assert all(count_core_tokens(chunk) <= effective_cap for chunk in chunks)
    assert "".join(chunks) == "".join(text.split())


@settings(max_examples=25, deadline=None)
@given(
    specs=st.lists(
        st.tuples(
            st.sampled_from(["active", "quarantined", "archived"]),
            st.sampled_from(["T0", "T1", "T2"]),
            st.sampled_from(["external", "assistant_unverified"]),
            st.sampled_from(
                ["F-0: red", "F-0: red", "F-1: blue", "noise chatter", "F-2: green"]
            ),
            st.sampled_from([None, "F-0", "F-1", "F-2"]),
        ),
        max_size=8,
    )
)
def test_tracer_sleep_backlog_and_copy_pool_filtering(specs):
    records = [
        _make_record(
            i,
            payload,
            trust_tier=tier,
            role=role,
            status=status,
            fact_id=fid,
        )
        for i, (status, tier, role, payload, fid) in enumerate(specs)
    ]
    backlog = tracer.sleep_backlog(records)
    expected_backlog = []
    seen = set()
    for record in records:
        if record.trust_tier not in ("T1", "T2"):
            continue
        if record.role == "assistant_unverified" or record.status != "active":
            continue
        text = record.payload_raw_text
        if not text or text in seen:
            continue
        seen.add(text)
        expected_backlog.append(text)
    assert backlog == expected_backlog
    pool = tracer.copy_pool(records)
    expected_pool = []
    seen_ids = set()
    for record in records:
        if record.trust_tier not in ("T1", "T2"):
            continue
        if record.role == "assistant_unverified" or record.status != "active":
            continue
        fid = record.provenance.get("fact_id")
        text = record.payload_raw_text
        if not fid or fid in seen_ids or ": " not in text:
            continue
        seen_ids.add(fid)
        expected_pool.append((str(fid), text.split(": ", 1)[1]))
    assert pool == expected_pool
    # Empty and T0-only backlogs are no-ops for the copy curriculum.
    assert tracer.sleep_backlog([]) == []
    assert tracer.copy_pool([]) == []
    core = FakeCore()
    info = tracer.sleep_cycle(core, [], epochs=0, seed=7)
    assert info["n_backlog"] == 0 and info["n_copy_facts"] == 0
    assert core.trained and core.trained[-1]["copy_pool"] == []


@settings(max_examples=25, deadline=None)
@given(
    n_pool=st.integers(min_value=1, max_value=5),
    max_slots=st.integers(min_value=0, max_value=4),
    max_len=st.one_of(st.none(), st.integers(min_value=80, max_value=400)),
    seed=st.integers(min_value=0, max_value=2**31),
)
def test_tracer_copy_example_structure_and_window_budget(
    n_pool, max_slots, max_len, seed
):
    pool = [(f"F-{i}", f"payload-{i}") for i in range(n_pool)]
    valid_lines = {
        f"{fid}: {payload}"
        for fid in [fact_id for fact_id, _ in pool]
        for _fid2, payload in pool
    }
    rng = random.Random(seed)
    context, target = tracer.copy_example(
        pool, rng, max_slots=max_slots, max_len=max_len
    )
    assert context.endswith("\n")
    lines = context.split("\n")
    assert lines[-1] == ""
    prompt_line = lines[-2]
    query_id = next(
        (
            fid
            for fid, _ in pool
            if prompt_line
            == (fid + tracer.QUERY_PROMPT.format(fact_id=fid)).rstrip("\n")
        ),
        None,
    )
    assert query_id is not None
    slot_lines = lines[:-2]
    assert 1 <= len(slot_lines) <= max(1, max_slots)
    assert all(line in valid_lines for line in slot_lines)
    assert len({line.split(": ", 1)[0] for line in slot_lines}) == len(slot_lines)
    if max_len is None:
        assert target in valid_lines
        assert target.startswith(f"{query_id}: ")
    else:
        assert target
        assert len((context + target).encode("utf-8")) <= max_len
        assert target.startswith(f"{query_id}: ")
    # Degenerate window: prompt alone does not fit -> empty target, no crash.
    tiny_context, tiny_target = tracer.copy_example(
        [("F", "x" * 100)], random.Random(seed), max_slots=4, max_len=5
    )
    assert tiny_target == ""
    assert "F" in tiny_context


@settings(max_examples=25, deadline=None)
@given(
    payloads=st.lists(
        st.text(alphabet=WORD_ALPHABET + " _", max_size=20),
        max_size=5,
    ),
    tail=st.text(alphabet=WORD_ALPHABET + " :\n", max_size=12),
    max_len=st.integers(min_value=-5, max_value=150),
    reserve=st.integers(min_value=0, max_value=20),
)
def test_tracer_fit_context_to_window_whole_slots_and_budget(
    payloads, tail, max_len, reserve
):
    store = TextStore(payloads)
    slots = list(reversed(range(len(payloads))))
    packed = PackedContext(text="", slots=slots, n_tokens=0, arm="dense")
    room = int(max_len) - len(tail.encode("utf-8")) - max(0, int(reserve))
    if room < 0:
        with pytest.raises(ValueError, match="does not fit"):
            tracer.fit_context_to_window(
                store, packed, tail=tail, max_len=max_len, reserve=reserve
            )
        return
    context, kept, dropped = tracer.fit_context_to_window(
        store, packed, tail=tail, max_len=max_len, reserve=reserve
    )
    assert kept + dropped == slots
    assert kept == slots[: len(kept)]
    pieces = []
    used = 0
    for position, slot_id in enumerate(slots):
        text = payloads[slot_id]
        need = len(text.encode("utf-8")) + (1 if pieces else 0)
        if used + need > room:
            assert kept == slots[:position]
            assert dropped == slots[position:]
            break
        pieces.append(text)
        used += need
    assert kept == slots[: len(pieces)]
    assert dropped == slots[len(pieces):]
    expected_prefix = "\n".join(pieces)
    expected_context = (
        f"{expected_prefix}\n{tail}" if expected_prefix else tail
    )
    assert context == expected_context
    assert len(context.encode("utf-8")) + max(0, int(reserve)) <= max_len + 1


@settings(max_examples=25, deadline=None)
@given(
    payloads=st.lists(
        st.sampled_from(
            ["F-0: alpha", "F-1: beta", "noise F-0", "F-0 extra", "F-1: gamma"]
        ),
        max_size=5,
    ),
    query_ids=st.lists(
        st.sampled_from(["F-0", "F-1", "F-2"]),
        max_size=4,
    ),
    k=st.integers(min_value=-2, max_value=6),
)
def test_tracer_raw_lexical_recall_definition(payloads, query_ids, k):
    records = [
        _make_record(
            i,
            text,
            status="active" if i % 2 == 0 else "quarantined",
            fact_id=text.split(":")[0] if ": " in text else None,
        )
        for i, text in enumerate(payloads)
    ]
    fact_slots: dict[str, list[int]] = {}
    for i, text in enumerate(payloads):
        for fid in ("F-0", "F-1"):
            if fid in text:
                fact_slots.setdefault(fid, []).append(i)
    queries = [
        RecallQuery(step=j, fact_id=fid, gold_text="", lag=1)
        for j, fid in enumerate(query_ids)
    ]
    hits = 0
    for query in queries:
        gold = set(fact_slots.get(query.fact_id, []))
        if not gold:
            continue
        matches = [
            record.slot_id
            for record in records
            if record.is_retrievable and query.fact_id in record.payload_raw_text
        ]
        if any(match in gold for match in matches[: max(1, int(k))]):
            hits += 1
    expected = hits / len(queries) if queries else 0.0
    assert (
        tracer.raw_lexical_recall(
            records, queries, fact_slots=fact_slots, k=k
        )
        == expected
    )


def test_tracer_empty_aggregation_and_disabled_torch(monkeypatch):
    assert tracer.raw_lexical_recall([], [], fact_slots={}) == 0.0
    query = RecallQuery(step=0, fact_id="F-0", gold_text="x", lag=1)
    assert tracer.retrieval_recall(
        [], [query], FakeEmbedder(), arm="dense"
    ) == {1: 0.0, 4: 0.0, 8: 0.0}
    assert tracer.retrieval_recall(
        [], [query], FakeEmbedder(), arm="no_store", ks=(1, 2)
    ) == {1: 0.0, 2: 0.0}
    monkeypatch.setattr(tracer, "torch", None)
    with pytest.raises(RuntimeError, match="needs torch"):
        tracer._require_torch()
    with pytest.raises(RuntimeError, match="needs torch"):
        tracer.run_trace([], arm="dense")


def test_tracer_run_trace_empty_stream_and_invalid_arm(monkeypatch):
    pytest.importorskip("torch")
    if tracer.torch is None:
        pytest.skip("tracer loaded without torch")
    monkeypatch.setattr(
        tracer,
        "TinyByteCore",
        lambda seed=0, config=None: FakeCore(seed=seed, config=config),
    )
    monkeypatch.setattr(tracer, "SlotStore", FakeSlotStore)
    monkeypatch.setattr(tracer, "SurpriseBuffer", FakeSurpriseBuffer)
    monkeypatch.setattr(tracer, "HashingEmbedder", FakeEmbedder)
    for arm in ("dense", "no_store"):
        result = tracer.run_trace([], arm=arm, k=4, slot_tokens=16, seed=3)
        assert result.arm == arm
        assert result.k == 4 and result.slot_tokens == 16
        assert result.retrieval_recall == {1: 0.0, 4: 0.0, 8: 0.0}
        assert result.end_to_end_recall == 0.0
        assert result.no_store_recall == 0.0
        assert result.raw_lexical_recall == 0.0
        assert result.n_params == FakeCore.n_params
        assert result.notes["n_slots"] == 0
        assert result.notes["n_queries"] == 0
        assert result.notes["n_queries_dropped"] == 0
        assert result.notes["n_t0_outputs"] == 0
        assert result.notes["retrieval_verdict"] == "PENDING-D2"
        assert result.notes["core"]["n_params"] == FakeCore.n_params
    with pytest.raises(ValueError, match="arm must be one of"):
        tracer.run_trace([], arm="bogus")


# ---------------------------------------------------------------------------
# core/rope.py (torch-dependent; skipped cleanly without torch)
# ---------------------------------------------------------------------------
def _require_rope_torch():
    torch = pytest.importorskip("torch")
    if rope.torch is None:
        pytest.skip("rope loaded without torch")
    return torch


@settings(max_examples=25, deadline=None)
@given(
    n_pos=st.integers(min_value=1, max_value=16),
    half_dim=st.integers(min_value=1, max_value=8),
    base=st.floats(min_value=0.1, max_value=100000.0, allow_nan=False),
)
def test_rope_tables_shape_dtype_unit_norm_and_angles(n_pos, half_dim, base):
    torch = _require_rope_torch()
    cos, sin = rope.rope_tables(n_pos, half_dim, base=base)
    assert tuple(cos.shape) == (n_pos, half_dim)
    assert tuple(sin.shape) == (n_pos, half_dim)
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()
    assert torch.allclose(
        cos * cos + sin * sin, torch.ones_like(cos), atol=1e-4, rtol=0.0
    )
    inv_freq = 1.0 / (
        base ** (torch.arange(0, half_dim, dtype=torch.float32) / half_dim)
    )
    positions = torch.arange(n_pos, dtype=torch.float32)
    angles = positions[:, None] * inv_freq[None, :]
    assert torch.allclose(cos, angles.cos(), atol=1e-3, rtol=0.0)
    assert torch.allclose(sin, angles.sin(), atol=1e-3, rtol=0.0)


def test_rope_tables_boundaries_and_validation():
    torch = _require_rope_torch()
    cos, sin = rope.rope_tables(1, 1)
    assert tuple(cos.shape) == (1, 1) and tuple(sin.shape) == (1, 1)
    assert torch.allclose(cos, torch.ones_like(cos))
    assert torch.allclose(sin, torch.zeros_like(sin))
    for args in ((0, 2), (-1, 2), (4, 0), (4, -1)):
        with pytest.raises(ValueError):
            rope.rope_tables(*args)
    for base in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            rope.rope_tables(4, 2, base=base)


@settings(max_examples=25, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=2),
    heads=st.integers(min_value=1, max_value=2),
    T=st.integers(min_value=1, max_value=6),
    head_dim=st.sampled_from([2, 4, 6, 8]),
    offset=st.integers(min_value=0, max_value=4),
    seed=st.integers(min_value=0, max_value=1000),
)
def test_rope_apply_norm_preservation_offset_and_T1(
    batch, heads, T, head_dim, offset, seed
):
    torch = _require_rope_torch()
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, heads, T, head_dim, generator=g, dtype=torch.float32)
    cos, sin = rope.rope_tables(offset + T, head_dim // 2)
    cos_s = cos[offset:offset + T]
    sin_s = sin[offset:offset + T]
    y = rope.apply_rope(x, cos_s, sin_s)
    assert y.shape == x.shape and y.dtype == x.dtype == torch.float32
    # Offset equivariance: independent angle computation at absolute positions.
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(head_dim // 2, dtype=torch.float32) / (head_dim // 2))
    )
    positions = torch.arange(offset, offset + T, dtype=torch.float32)
    angles = positions[:, None] * inv_freq[None, :]
    c = angles.cos().reshape((1, 1, T, head_dim // 2))
    s = angles.sin().reshape((1, 1, T, head_dim // 2))
    x1, x2 = x[..., 0::2], x[..., 1::2]
    expected = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)
    assert torch.allclose(y, expected, atol=1e-4, rtol=1e-4)
    assert torch.allclose(
        y.norm(dim=-1), x.norm(dim=-1), atol=1e-4, rtol=1e-4
    )
    assert torch.equal(y, rope.apply_rope(x, cos_s, sin_s))
    if T == 1:
        assert y.shape[-2:] == (1, head_dim)


@settings(max_examples=25, deadline=None)
@given(
    T=st.integers(min_value=1, max_value=5),
    D=st.sampled_from([2, 4, 8]),
    dtype_name=st.sampled_from(["float16", "bfloat16", "float32", "float64"]),
    seed=st.integers(min_value=0, max_value=100),
)
def test_rope_apply_preserves_dtype_across_precisions(T, D, dtype_name, seed):
    torch = _require_rope_torch()
    dtype = getattr(torch, dtype_name)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, T, D, generator=g, dtype=torch.float32).to(dtype)
    cos, sin = rope.rope_tables(T, D // 2)
    y = rope.apply_rope(x, cos, sin)
    assert y.shape == x.shape and y.dtype == dtype
    assert torch.isfinite(y).all()
    tol = 1e-4 if dtype in (torch.float32, torch.float64) else 5e-2
    assert torch.allclose(
        y.float().norm(dim=-1), x.float().norm(dim=-1), atol=tol, rtol=tol
    )


def test_rope_T1_and_complex_fast_path_parity():
    torch = _require_rope_torch()
    for D in (2, 4, 8):
        x = torch.arange(1, D + 1, dtype=torch.float32).reshape(1, D)
        # Position 0 is the identity rotation.
        cos0, sin0 = rope.rope_tables(1, D // 2)
        assert torch.allclose(rope.apply_rope(x, cos0, sin0), x, atol=1e-6)
        # Non-zero position, T=1 boundary with explicit (cos, sin).
        cos_all, sin_all = rope.rope_tables(4, D // 2)
        cos, sin = cos_all[2:3], sin_all[2:3]
        y = rope.apply_rope(x, cos, sin)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        expected = torch.stack(
            (x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1
        ).flatten(-2)
        assert torch.allclose(y, expected, atol=1e-6)
        rot = torch.complex(cos, sin)
        assert rot.dtype == torch.complex64
        yc = rope.apply_rope_complex(x, rot)
        assert yc.shape == x.shape and yc.dtype == x.dtype
        assert torch.allclose(yc, y, atol=1e-5, rtol=1e-5)
    # Complex path agrees on a larger T with offset tables.
    x = torch.randn(2, 3, 5, 8)
    cos_all, sin_all = rope.rope_tables(8, 4)
    cos, sin = cos_all[2:7], sin_all[2:7]
    y = rope.apply_rope(x, cos, sin)
    yc = rope.apply_rope_complex(x, torch.complex(cos, sin))
    assert torch.allclose(yc, y, atol=1e-5, rtol=1e-5)


def test_rope_apply_invalid_dims_and_head_rejections():
    torch = _require_rope_torch()
    cos, sin = rope.rope_tables(3, 2)
    with pytest.raises(ValueError):
        rope.apply_rope(torch.zeros(()), cos, sin)
    with pytest.raises(ValueError):
        rope.apply_rope(torch.zeros(4), cos, sin)
    with pytest.raises(ValueError):
        rope.apply_rope(torch.zeros(3, 3), cos, sin)
    good = torch.zeros(3, 4)
    with pytest.raises(ValueError):
        rope.apply_rope(good, cos[:, :1], sin[:, :1])
    with pytest.raises(ValueError):
        rope.apply_rope(good, cos, sin[:, :1])
    cos2, sin2 = rope.rope_tables(2, 2)
    with pytest.raises(ValueError):
        rope.apply_rope(good, cos2, sin2)
    rot = torch.complex(cos, sin)
    with pytest.raises(ValueError):
        rope.apply_rope_complex(torch.zeros(4), rot)
    with pytest.raises(ValueError):
        rope.apply_rope_complex(torch.zeros(3, 3), rot)
    with pytest.raises(ValueError):
        rope.apply_rope_complex(good, rot[:, :1])
    rot2 = torch.complex(cos2, sin2)
    with pytest.raises(ValueError):
        rope.apply_rope_complex(good, rot2)
    for bad_head in (0, 1, -2, 3, 5):
        with pytest.raises(ValueError):
            rope.RoPE(bad_head)
    for bad_base in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            rope.RoPE(4, base=bad_base)


@settings(max_examples=25, deadline=None)
@given(
    head_dim=st.sampled_from([2, 4, 6, 8]),
    T=st.integers(min_value=1, max_value=5),
    base=st.floats(min_value=0.1, max_value=100000.0, allow_nan=False),
    offset=st.integers(min_value=0, max_value=3),
    seed=st.integers(min_value=0, max_value=100),
)
def test_rope_class_frozen_tables_and_apply_properties(
    head_dim, T, base, offset, seed
):
    torch = _require_rope_torch()
    conv = rope.RoPE(head_dim, base=base)
    assert conv.half_dim == head_dim // 2
    with pytest.raises(FrozenInstanceError):
        conv.head_dim = 8
    cos, sin = conv.tables(offset + T)
    assert tuple(cos.shape) == (offset + T, head_dim // 2)
    assert tuple(sin.shape) == (offset + T, head_dim // 2)
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32
    assert torch.allclose(
        cos * cos + sin * sin, torch.ones_like(cos), atol=1e-4, rtol=0.0
    )
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, T, head_dim, generator=g, dtype=torch.float32)
    y = conv.apply(x, cos[offset:offset + T], sin[offset:offset + T])
    assert y.shape == x.shape and y.dtype == x.dtype
    assert torch.allclose(
        y.norm(dim=-1), x.norm(dim=-1), atol=1e-4, rtol=1e-4
    )
    with pytest.raises(ValueError):
        conv.apply(torch.randn(1, T, head_dim + 2))
