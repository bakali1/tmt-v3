"""Gate for the Track 4M pretrained core (W-M1): loader, LoRA, headroom gate.

CPU-only and fast. torch is not a repo dependency: torch-dependent tests run
when torch is importable (or ``$TMT_TORCH_SITE`` points at the offline CPU
build) and skip with a reason otherwise. Nothing here downloads anything: the
offline model search is exercised on synthetic config trees, the loader on a
tiny locally-written checkpoint, and the real-checkpoint test loads the
verified SmolLM2-135M core at ~/models/SmolLM2-135M when it is present (it is
on this machine - see the module docstring).
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import pytest

from tmt3.core import pretrained

torch = pretrained.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; set TMT_TORCH_SITE to the offline CPU build",
)

#: A tiny llama-style config: the loader/LoRA code paths at gate size.
TINY_CONFIG = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "tie_word_embeddings": False,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
}
TINY_VOCAB = TINY_CONFIG["vocab_size"]
TINY_HIDDEN = TINY_CONFIG["hidden_size"]
TINY_INTER = TINY_CONFIG["intermediate_size"]
TINY_LAYERS = TINY_CONFIG["num_hidden_layers"]
TINY_RANK = 16


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _write_config(directory: Path, raw: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(raw), encoding="utf-8")


def _tiny_core():
    return pretrained.PretrainedCore(pretrained.PretrainedConfig.from_dict(TINY_CONFIG))


def _write_checkpoint(
    directory: Path, *, fmt: str = "safetensors", tie: bool = False
) -> None:
    """Write a tiny llama checkpoint locally - constructed, never downloaded."""
    raw = dict(TINY_CONFIG, tie_word_embeddings=tie)
    core = pretrained.PretrainedCore(pretrained.PretrainedConfig.from_dict(raw))
    state = dict(core.state_dict())
    if tie:
        state.pop("lm_head.weight")  # tied checkpoints usually omit it
    (directory / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    if fmt == "safetensors":
        if pretrained.safetensors_torch is None:
            pytest.skip("safetensors not importable in this environment")
        pretrained.safetensors_torch.save_file(
            {name: tensor.contiguous() for name, tensor in state.items()},
            str(directory / "model.safetensors"),
        )
    else:
        torch.save(state, directory / "pytorch_model.bin")


# ---------------------------------------------------------------------------
# offline model search + parameter estimate (no torch needed)
# ---------------------------------------------------------------------------
def test_smollm2_config_is_in_band_and_verified_offline():
    """The verified fallback: ~134.5M by hand arithmetic, checked on disk."""
    params = pretrained.estimate_params(pretrained.SMOLLM2_135M_CONFIG)
    # 30 layers x (q 331,776 + k/v 2x110,592 + o 331,776 + mlp 2,654,208)
    # = 30 x 3,538,944 = 106,168,320, plus the tied 49,152 x 576 embedding
    # = 28,311,552 -> 134,479,872.
    assert params == 134_479_872
    assert pretrained.in_band(params)
    assert pretrained.SMOLLM2_135M_VERIFIED_OFFLINE is True


def test_estimate_params_returns_none_for_other_architectures():
    assert pretrained.estimate_params({"model_type": "whisper", "d_model": 512}) is None
    assert (
        pretrained.estimate_params({"model_type": "gpt2", "n_embd": 768, "n_layer": 12})
        is None
    )


def test_scan_classifies_every_config_and_finds_only_in_band_llamas(tmp_path):
    _write_config(tmp_path / "smollm2", pretrained.SMOLLM2_135M_CONFIG)
    _write_config(tmp_path / "tiny", TINY_CONFIG)
    _write_config(tmp_path / "whisper", {"model_type": "whisper", "d_model": 512})
    # in band by the arithmetic, but not a causal LM the loader can build
    _write_config(
        tmp_path / "bert-in-band", dict(pretrained.SMOLLM2_135M_CONFIG, model_type="bert")
    )

    candidates = pretrained.scan_for_models([tmp_path])
    by_name = {candidate.path.name: candidate for candidate in candidates}
    assert set(by_name) == {"smollm2", "tiny", "whisper", "bert-in-band"}
    assert by_name["smollm2"].in_band
    assert by_name["smollm2"].model_type == "llama"
    assert by_name["smollm2"].usable
    assert not by_name["tiny"].in_band
    assert by_name["whisper"].params is None
    assert not by_name["whisper"].in_band
    assert "unclassified" in by_name["whisper"].reason
    assert by_name["bert-in-band"].in_band
    assert not by_name["bert-in-band"].usable
    assert "not a loadable" in by_name["bert-in-band"].reason

    found = pretrained.find_offline_models([tmp_path])
    assert [candidate.path.name for candidate in found] == ["smollm2"]


def test_scan_skips_missing_roots_and_prunes_heavy_dirs(tmp_path):
    _write_config(tmp_path / "node_modules" / "pkg", pretrained.SMOLLM2_135M_CONFIG)
    _write_config(tmp_path / "real", pretrained.SMOLLM2_135M_CONFIG)
    candidates = pretrained.scan_for_models([tmp_path / "does-not-exist", tmp_path])
    assert [candidate.path.name for candidate in candidates] == ["real"]


def test_search_roots_reads_the_env_var(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "TMT_MODEL_SEARCH_ROOTS",
        os.pathsep.join([str(tmp_path / "a"), str(tmp_path / "b")]),
    )
    roots = pretrained.search_roots()
    assert tmp_path / "a" in roots
    assert tmp_path / "b" in roots
    # the default roots are still searched
    assert Path("~/.cache/huggingface/hub").expanduser() in roots


# ---------------------------------------------------------------------------
# headroom gate (§7.1 ruler 6) - no torch needed
# ---------------------------------------------------------------------------
def test_headroom_gate_keeps_a_domain_with_a_big_gap():
    gate = pretrained.headroom_gate({"d": 2.0}, {"d": 1.5}, 0.05)
    cell = gate["d"]
    assert cell["decision"] == "keep"
    assert cell["gap"] == pytest.approx(0.5)
    assert cell["threshold"] == pytest.approx(0.25)


def test_headroom_gate_drops_a_domain_with_a_small_gap():
    gate = pretrained.headroom_gate({"d": 2.0}, {"d": 1.9}, 0.05)
    cell = gate["d"]
    assert cell["decision"] == "drop"
    assert cell["gap"] == pytest.approx(0.1)
    assert "no headroom" in cell["reason"]


def test_headroom_gate_boundary_is_inclusive():
    """Exactly 5 x pilot SE keeps: the plan says '>= 5x pilot SE'."""
    gate = pretrained.headroom_gate({"d": 2.0}, {"d": 1.75}, 0.05)
    assert gate["d"]["gap"] == pytest.approx(gate["d"]["threshold"])
    assert gate["d"]["decision"] == "keep"


def test_headroom_gate_drops_a_regressed_domain():
    gate = pretrained.headroom_gate({"d": 1.0}, {"d": 1.2}, 0.01)
    assert gate["d"]["decision"] == "drop"
    assert "worse" in gate["d"]["reason"]


def test_headroom_gate_per_domain_se_and_domain_validation():
    gate = pretrained.headroom_gate(
        {"a": 2.0, "b": 2.0}, {"a": 1.0, "b": 1.95}, {"a": 0.1, "b": 0.02}
    )
    assert gate["a"]["decision"] == "keep"  # gap 1.0 >= 5 x 0.1
    assert gate["b"]["decision"] == "drop"  # gap 0.05 < 5 x 0.02
    with pytest.raises(ValueError):
        pretrained.headroom_gate({"a": 2.0}, {"b": 1.0}, 0.1)
    with pytest.raises(ValueError):
        pretrained.headroom_gate({"a": 2.0}, {"a": 1.0}, {"b": 0.1})


# ---------------------------------------------------------------------------
# PretrainedCore loader
# ---------------------------------------------------------------------------
@requires_torch
def test_loader_loads_a_local_checkpoint_and_logits_have_vocab_size(tmp_path):
    _write_checkpoint(tmp_path)
    core = pretrained.PretrainedCore.from_pretrained(tmp_path)
    ids = torch.randint(0, TINY_VOCAB, (2, 8))
    hidden = core.encode(ids)
    assert tuple(hidden.shape) == (2, 8, TINY_HIDDEN)
    logits = core.logits(ids)
    assert tuple(logits.shape) == (2, 8, TINY_VOCAB)
    assert core.num_parameters() > 0
    for name, param in core.named_parameters():
        assert not param.requires_grad, name
    core.assert_base_frozen()


@requires_torch
def test_loader_reads_pytorch_bin_when_no_safetensors(tmp_path):
    _write_checkpoint(tmp_path, fmt="torch")
    core = pretrained.PretrainedCore.from_pretrained(tmp_path)
    logits = core.logits(torch.zeros((1, 4), dtype=torch.long))
    assert tuple(logits.shape) == (1, 4, TINY_VOCAB)


@requires_torch
def test_loader_accepts_tied_checkpoint_without_lm_head(tmp_path):
    _write_checkpoint(tmp_path, fmt="torch", tie=True)
    core = pretrained.PretrainedCore.from_pretrained(tmp_path)
    assert core.lm_head.weight is core.model.embed_tokens.weight
    assert core.logits(torch.zeros((1, 4), dtype=torch.long)).shape[-1] == TINY_VOCAB


@requires_torch
def test_loader_rejects_a_mismatched_checkpoint(tmp_path):
    _write_checkpoint(tmp_path, fmt="torch")
    raw = dict(TINY_CONFIG, num_hidden_layers=TINY_LAYERS + 1)
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(RuntimeError, match="does not match"):
        pretrained.PretrainedCore.from_pretrained(tmp_path)


@requires_torch
def test_loader_reports_missing_weights(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(TINY_CONFIG), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="no weights"):
        pretrained.PretrainedCore.from_pretrained(tmp_path)


@requires_torch
def test_weight_files_prefers_safetensors_when_importable(tmp_path):
    if pretrained.safetensors_torch is None:
        pytest.skip("safetensors not importable in this environment")
    _write_checkpoint(tmp_path)
    torch.save({}, tmp_path / "pytorch_model.bin")
    fmt, files = pretrained._weight_files(tmp_path)
    assert fmt == "safetensors"
    assert files == [tmp_path / "model.safetensors"]


# ---------------------------------------------------------------------------
# rank-16 LoRA on the canonical target set
# ---------------------------------------------------------------------------
@requires_torch
def test_lora_attaches_to_canonical_targets_at_rank_16():
    core = _tiny_core()
    adapters = pretrained.attach_lora(core)
    expected = {
        f"model.layers.{i}.self_attn.o_proj" for i in range(TINY_LAYERS)
    } | {f"model.layers.{i}.mlp.down_proj" for i in range(TINY_LAYERS)}
    assert set(adapters) == expected
    for adapter in adapters.values():
        assert isinstance(adapter, pretrained.LoRALinear)
        assert adapter.rank == TINY_RANK
        assert tuple(adapter.lora_A.shape) == (TINY_RANK, adapter.base.in_features)
        assert tuple(adapter.lora_B.shape) == (adapter.base.out_features, TINY_RANK)
        assert adapter.lora_A.requires_grad
        assert adapter.lora_B.requires_grad
    # nothing else was wrapped
    assert not isinstance(core.model.layers[0].self_attn.q_proj, pretrained.LoRALinear)
    assert not isinstance(core.model.layers[0].mlp.gate_proj, pretrained.LoRALinear)
    core.assert_base_frozen()


@requires_torch
def test_base_frozen_lora_trainable_after_attach():
    core = _tiny_core()
    pretrained.attach_lora(core)
    base = dict(core.base_parameters())
    assert base and all(not param.requires_grad for param in base.values())
    lora = [(name, param) for name, param in core.named_parameters() if ".lora_" in name]
    assert len(lora) == 2 * TINY_LAYERS * 2  # A and B on o_proj + down_proj per layer
    assert all(param.requires_grad for _, param in lora)
    core.assert_base_frozen()


@requires_torch
def test_lora_param_count_matches_hand_computation_for_one_layer():
    core = _tiny_core()
    adapters = pretrained.attach_lora(core, rank=TINY_RANK)
    # hand arithmetic for one layer, rank 16:
    #   down_proj (inter x hidden): (64 + 32) x 16 = 1,536
    #   o_proj    (hidden x hidden): (32 + 32) x 16 = 1,024
    hand_one_layer = (TINY_INTER + TINY_HIDDEN) * TINY_RANK + 2 * TINY_HIDDEN * TINY_RANK
    assert hand_one_layer == 2_560
    layer0 = sum(
        adapter.parameter_count()
        for name, adapter in adapters.items()
        if name.startswith("model.layers.0.")
    )
    assert layer0 == hand_one_layer
    assert sum(a.parameter_count() for a in adapters.values()) == hand_one_layer * TINY_LAYERS
    config = pretrained.PretrainedConfig.from_dict(TINY_CONFIG)
    assert pretrained.expected_lora_params(config) == hand_one_layer * TINY_LAYERS
    assert pretrained.count_trainable_parameters(core) == hand_one_layer * TINY_LAYERS


@requires_torch
def test_gradients_reach_only_lora_parameters():
    core = _tiny_core()
    pretrained.attach_lora(core)
    ids = torch.randint(0, TINY_VOCAB, (1, 8))
    targets = torch.randint(0, TINY_VOCAB, (8,))
    logits = core(ids)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, TINY_VOCAB), targets)
    loss.backward()
    lora = [p for n, p in core.named_parameters() if ".lora_" in n]
    base = [p for n, p in core.named_parameters() if ".lora_" not in n]
    assert lora and all(param.grad is not None for param in lora)
    assert base and all(param.grad is None for param in base)


# ---------------------------------------------------------------------------
# real offline checkpoint: SmolLM2-135M, verified on disk 2026-12-17
# ---------------------------------------------------------------------------
#: The verified Track-4M core (W-M1b); absent on other machines.
VERIFIED_CORE_DIR = Path("~/models/SmolLM2-135M").expanduser()
#: Exact state-dict parameter count of the verified SmolLM2-135M checkpoint
#: (272 tensors; the tied lm_head is omitted from the file).
VERIFIED_CORE_PARAMS = 134_515_008
#: Rank-16 LoRA on down_proj + o_proj: 30 layers x ((1536 + 576) + 2 x 576) x 16.
VERIFIED_CORE_LORA_PARAMS = 1_566_720

_OFFLINE_MODELS = None


def _offline_models():
    global _OFFLINE_MODELS
    if _OFFLINE_MODELS is None:
        _OFFLINE_MODELS = pretrained.find_offline_models()
    return _OFFLINE_MODELS


def _verified_core() -> Path | None:
    return VERIFIED_CORE_DIR if (VERIFIED_CORE_DIR / "config.json").is_file() else None


def _loadable_weights_skip_reason(directory: Path) -> str | None:
    """Return a skip reason if ``directory`` lacks complete, loadable weights."""
    try:
        _, files = pretrained._weight_files(directory)
    except FileNotFoundError as exc:
        has_safetensors = (directory / "model.safetensors").is_file() or (
            directory / "model.safetensors.index.json"
        ).is_file()
        if has_safetensors and pretrained.safetensors_torch is None:
            return (
                f"offline checkpoint at {directory} has safetensors weights "
                "but safetensors is not importable in this environment"
            )
        return f"offline checkpoint at {directory} is incomplete: {exc}"
    missing = [str(path.name) for path in files if not path.is_file()]
    if missing:
        return (
            f"offline checkpoint at {directory} is missing weight shard(s): "
            f"{', '.join(missing[:4])}"
        )
    return None


def _select_offline_model_dir() -> tuple[Path | None, str | None]:
    """Return ``(directory, None)`` if loadable, else ``(None, skip_reason)``."""
    directory = _verified_core()
    if directory is not None:
        reason = _loadable_weights_skip_reason(directory)
        return (None, reason) if reason is not None else (directory, None)
    found = _offline_models()
    if not found:
        return None, (
            "no 100-150M pretrained LM offline and the SmolLM2-135M "
            "checkpoint is not present; nothing is downloaded"
        )
    last_reason = None
    for candidate in found:
        reason = _loadable_weights_skip_reason(candidate.path)
        if reason is None:
            return candidate.path, None
        last_reason = reason
    return None, last_reason


def test_real_smollm2_config_matches_the_documented_constants():
    directory = _verified_core()
    if directory is None:
        pytest.skip(f"verified SmolLM2-135M checkpoint not present at {VERIFIED_CORE_DIR}")
    assert pretrained.SMOLLM2_135M_VERIFIED_OFFLINE is True
    raw = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    for key, documented in pretrained.SMOLLM2_135M_CONFIG.items():
        assert raw[key] == documented, key
    assert pretrained.in_band(pretrained.estimate_params(raw))


@requires_torch
def test_offline_100_150m_model_loads_if_present():
    directory, skip_reason = _select_offline_model_dir()
    if skip_reason is not None:
        pytest.skip(skip_reason)
    assert directory is not None
    core = pretrained.PretrainedCore.from_pretrained(directory)
    logits = core.logits(torch.zeros((1, 4), dtype=torch.long))
    assert logits.shape[-1] == core.config.vocab_size
    core.assert_base_frozen()
    if directory == VERIFIED_CORE_DIR:
        # the verified checkpoint: exact counts, not estimates
        assert core.config.vocab_size == 49152
        assert core.num_parameters() == VERIFIED_CORE_PARAMS
        assert core.lm_head.weight is core.model.embed_tokens.weight
        pretrained.attach_lora(core)
        assert pretrained.count_trainable_parameters(core) == VERIFIED_CORE_LORA_PARAMS
        assert pretrained.expected_lora_params(core.config) == VERIFIED_CORE_LORA_PARAMS
        core.assert_base_frozen()


@requires_torch
def test_offline_100_150m_guard_skips_absent_or_incomplete_and_loads_fixture(
    monkeypatch, tmp_path
):
    import sys

    this_mod = sys.modules[__name__]
    # 1. Absent verified core and no offline models -> skip cleanly
    monkeypatch.setattr(this_mod, "VERIFIED_CORE_DIR", tmp_path / "missing-smollm2")
    monkeypatch.setattr(this_mod, "_offline_models", lambda: [])
    with pytest.raises(pytest.skip.Exception, match="not present"):
        test_offline_100_150m_model_loads_if_present()

    # 2. Config present but no weight files -> skip cleanly
    incomplete = tmp_path / "incomplete"
    _write_config(incomplete, TINY_CONFIG)
    monkeypatch.setattr(this_mod, "VERIFIED_CORE_DIR", incomplete)
    with pytest.raises(pytest.skip.Exception, match="incomplete"):
        test_offline_100_150m_model_loads_if_present()

    # 3. Safetensors file present but safetensors not importable -> skip cleanly
    st_only = tmp_path / "safetensors-only"
    _write_config(st_only, TINY_CONFIG)
    (st_only / "model.safetensors").write_bytes(b"")
    monkeypatch.setattr(pretrained, "safetensors_torch", None)
    monkeypatch.setattr(this_mod, "VERIFIED_CORE_DIR", st_only)
    with pytest.raises(pytest.skip.Exception, match="safetensors is not importable"):
        test_offline_100_150m_model_loads_if_present()

    # 4. Sharded index referencing a missing shard -> skip cleanly
    sharded = tmp_path / "sharded-incomplete"
    _write_config(sharded, TINY_CONFIG)
    (sharded / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"w": "pytorch_model-00001-of-00002.bin"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(this_mod, "VERIFIED_CORE_DIR", sharded)
    with pytest.raises(pytest.skip.Exception, match="missing weight shard"):
        test_offline_100_150m_model_loads_if_present()

    # 5. Complete local fixture (pytorch_model.bin) -> loads and passes strictly
    fixture = tmp_path / "complete-fixture"
    fixture.mkdir()
    _write_checkpoint(fixture, fmt="torch")
    monkeypatch.setattr(this_mod, "VERIFIED_CORE_DIR", tmp_path / "missing-smollm2")
    monkeypatch.setattr(
        this_mod,
        "_offline_models",
        lambda: [type("Candidate", (), {"path": fixture})()],
    )
    test_offline_100_150m_model_loads_if_present()


# ---------------------------------------------------------------------------
# quick headroom harness end to end
# ---------------------------------------------------------------------------
@requires_torch
def test_headroom_harness_runs_on_a_tiny_checkpoint(tmp_path):
    _write_checkpoint(tmp_path)
    rng = random.Random(0)
    domains = {
        "learnable": {
            "train": [i % 8 for i in range(256)],
            "eval": [i % 8 for i in range(128)],
        },
        "noise": {
            "train": [rng.randrange(TINY_VOCAB) for _ in range(256)],
            "eval": [rng.randrange(TINY_VOCAB) for _ in range(128)],
        },
    }
    report = pretrained.run_headroom_harness(
        tmp_path, domains, steps=8, seq_len=16, lr=1e-2
    )
    config = pretrained.PretrainedConfig.from_dict(TINY_CONFIG)
    assert report["lora_params"] == pretrained.expected_lora_params(config)
    for name in domains:
        cell = report["domains"][name]
        assert cell["decision"] in ("keep", "drop")
        assert math.isfinite(cell["base_ce"]) and math.isfinite(cell["joint_ce"])
        assert cell["pilot_se"] >= 0
        assert cell["reason"]
    # the reported gate is exactly headroom_gate applied to the reported numbers
    recomputed = pretrained.headroom_gate(
        {name: report["domains"][name]["base_ce"] for name in domains},
        {name: report["domains"][name]["joint_ce"] for name in domains},
        {name: report["domains"][name]["pilot_se"] for name in domains},
    )
    assert {name: recomputed[name]["decision"] for name in domains} == {
        name: report["domains"][name]["decision"] for name in domains
    }
