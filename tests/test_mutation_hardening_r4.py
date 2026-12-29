"""Focused contracts for Round 4 AST mutation survivors."""
from __future__ import annotations

import builtins
import math
import os
import sys
import types
from pathlib import Path

import pytest
import yaml

from tmt3 import checkpoint_hub as hub
from tmt3 import config as config_mod
from tmt3.config import (
    WD_EXEMPT_ROLES,
    Config,
    RunCard,
    canonical_json,
    core_param_count,
)
from tmt3.consolidate import sync
from tmt3.core import rope
from tmt3.train import tracer

EXAMPLE = Path(__file__).resolve().parents[1] / "configs" / "example.yaml"
requires_torch = pytest.mark.skipif(
    rope.torch is None or tracer.torch is None,
    reason="torch not importable; set TMT_TORCH_SITE to an offline torch site-packages",
)


# ---------------------------------------------------------------------------
# config.py
# ---------------------------------------------------------------------------
def test_weight_decay_exempt_roles_exclude_weight():
    assert WD_EXEMPT_ROLES == ("decay", "gate", "memory", "router")
    assert "weight" not in WD_EXEMPT_ROLES


def test_config_dotted_get_handles_missing_and_non_mapping_segments():
    cfg = config_mod.load_config(EXAMPLE)
    raw = yaml.safe_load(EXAMPLE.read_text())
    assert cfg.get("model.d_model") == raw["model"]["d_model"]
    assert cfg.get("model.no_such_key", "fallback") == "fallback"
    assert cfg.get("model.d_model.deeper", "fallback") == "fallback"


def test_config_to_yaml_preserves_section_order():
    cfg = config_mod.load_config(EXAMPLE)
    raw = yaml.safe_load(EXAMPLE.read_text())
    text = cfg.to_yaml()
    assert text.startswith("version:")
    assert list(yaml.safe_load(text)) == list(raw)


def test_canonical_json_sorts_keys_and_escapes_non_ascii():
    payload = {"z": "é", "a": "☃"}
    assert canonical_json(payload) == '{"a":"\\u2603","z":"\\u00e9"}'


def test_run_card_write_leaves_only_target_json(tmp_path):
    card = RunCard(
        git_sha="abc",
        config_hash="def",
        corpus_hash="ghi",
        seed=7,
    )
    target = tmp_path / "card.json"
    card.write(target)
    assert target.read_text(encoding="utf-8").endswith("\n")
    assert list(tmp_path.iterdir()) == [target]


def test_core_param_count_exact_formula_with_optional_xattn():
    model = {
        "vocab_size": 11,
        "d_model": 7,
        "d_ff": 13,
        "layers": 2,
        "window_layers": 3,
        "delta_layers": 4,
        "memory_xattn": False,
        "embedder": {"dim": 5},
    }
    base = (
        11 * 7
        + 2 * 3 * 7 * 13
        + 3 * 4 * 7 * 7
        + 4 * (4 * 7 * 7 + 2 * 7)
    )
    xattn = 3 * (7 * 5 + 5 * 5 + 5 * 7 + 7 * 7 + 2 * 7)
    assert core_param_count(model) == base
    assert core_param_count(model, with_xattn=False) == base
    assert core_param_count(model, with_xattn=True) == base + xattn


# ---------------------------------------------------------------------------
# consolidate/sync.py
# ---------------------------------------------------------------------------
def _manifest() -> hub.Manifest:
    return hub.Manifest(tag="step-1", sha256="a" * 64, size_bytes=10)


def _entry(**overrides) -> sync.SyncEntry:
    fields = {
        "seq": 1,
        "manifest": _manifest().to_dict(),
        "promoted": True,
        "retain": 0.95,
        "no_regression": True,
    }
    fields.update(overrides)
    return sync.SyncEntry(**fields)


def test_sync_policy_retain_threshold_is_inclusive_and_strict_below():
    policy = sync.SyncPolicy()
    assert policy.promoted(retain=0.90, no_regression=True) is True
    assert policy.promoted(retain=0.899999, no_regression=True) is False


def test_sync_select_validates_manifest_type_and_final_card_semantics():
    policy = sync.SyncPolicy(upload_final=True)
    manifest = _manifest()
    with pytest.raises(TypeError, match="expected Manifest"):
        policy.select(object())
    assert policy.select(
        manifest, {"retain": 0.95, "no_regression": True}
    ) is True
    assert policy.select(
        manifest, {"retain": 0.50, "no_regression": True}
    ) is False
    assert policy.select(manifest, {"retain": 0.50, "no_regression": False},
                         is_final=True) is True
    strict_final = sync.SyncPolicy(upload_final=False)
    assert strict_final.select(manifest, {}, is_final=True) is False


def test_sync_promoted_missing_or_false_no_regression_never_passes():
    policy = sync.SyncPolicy()
    assert policy.promoted(retain=None, no_regression=True) is False
    assert policy.promoted(retain=None, no_regression=None) is False
    assert policy.promoted(retain=None, no_regression=False) is False
    assert policy.promoted(retain=0.95, no_regression=None) is False
    assert policy.promoted(retain=0.95, no_regression=False) is False
    assert sync.SyncPolicy.pretraining().promoted(
        retain=None, no_regression=None
    ) is True
    assert sync.SyncPolicy.pretraining().promoted(
        retain=None, no_regression=True
    ) is True
    assert sync.SyncPolicy.pretraining().promoted(
        retain=None, no_regression=False
    ) is False


def test_sync_admits_requires_entry_promoted_and_handles_final():
    policy = sync.SyncPolicy(upload_final=True)
    assert policy.admits(_entry()) is True
    assert policy.admits(
        _entry(promoted=False, retain=0.99, no_regression=True)
    ) is False
    assert policy.admits(_entry(promoted=False, final=True)) is True
    strict_final = sync.SyncPolicy(upload_final=False)
    assert strict_final.admits(_entry(final=True, promoted=False)) is False


# ---------------------------------------------------------------------------
# train/tracer.py
# ---------------------------------------------------------------------------
def _fake_torch_import(monkeypatch):
    """Make the first ``import torch`` fail, then later imports succeed."""
    calls = {"count": 0}
    real_import = builtins.__import__
    sentinel = types.ModuleType("torch")
    sentinel.VALUE = 123

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            if calls["count"] == 0:
                calls["count"] += 1
                raise ModuleNotFoundError("torch unavailable", name="torch")
            return sentinel
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    return sentinel


def test_tracer_load_torch_site_fallback_contract(tmp_path, monkeypatch):
    sentinel = _fake_torch_import(monkeypatch)
    site = tmp_path / "torch-site"
    site.mkdir()

    monkeypatch.delenv("TMT_TORCH_SITE", raising=False)
    assert tracer._load_torch() is None

    monkeypatch.setenv("TMT_TORCH_SITE", str(site))
    assert tracer._load_torch() is sentinel


def test_tracer_require_torch_rejects_missing_torch(monkeypatch):
    monkeypatch.setattr(tracer, "torch", None)
    with pytest.raises(RuntimeError, match="torch"):
        tracer._require_torch()


@requires_torch
def test_tracer_block_dimensions_and_residual_additions():
    torch = tracer.torch
    block = tracer._Block(8, 2, 16)
    assert block.d_head == 4
    assert block.qkv.out_features == 24

    for attr, target in (("out", [1.0, 2.0, 3.0, 4.0]),
                         ("down", [1.0, 2.0, 3.0, 4.0])):
        residual_block = tracer._Block(4, 2, 8)
        residual_block.eval()
        with torch.no_grad():
            for param in residual_block.parameters():
                param.zero_()
            getattr(residual_block, attr).bias.copy_(torch.tensor(target))
            out = residual_block(torch.zeros(1, 1, 4))
        assert torch.equal(out, torch.tensor(target).view(1, 1, 4))


@requires_torch
def test_tracer_embeddings_add_token_and_position_tables():
    torch = tracer.torch
    net = tracer._ByteTransformer({
        "vocab_size": 2,
        "d_model": 2,
        "n_layers": 0,
        "n_heads": 1,
        "d_ff": 2,
        "max_len": 4,
    })
    net.tok.weight.data.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    net.pos.weight.data.copy_(torch.tensor([
        [0.5, 0.25], [1.5, 1.25], [2.5, 2.25], [3.5, 3.25],
    ]))
    net.ln_f = torch.nn.Identity()
    net.head.weight.data.copy_(torch.eye(2))
    ids = torch.tensor([[0, 1, 0]])
    expected = net.tok(ids) + net.pos(torch.arange(3)[None, :])
    assert torch.equal(net(ids), expected)


@requires_torch
def test_tracer_custom_core_config_and_short_text_loss_contract():
    torch = tracer.torch
    tiny = {
        "vocab_size": 256,
        "d_model": 8,
        "n_layers": 1,
        "n_heads": 2,
        "d_ff": 16,
        "max_len": 8,
        "tie_weights": False,
    }
    core = tracer.TinyByteCore(seed=0, config=tiny)
    assert core.config == tiny
    assert core.loss("") == 0.0
    assert core.loss("a") == 0.0
    two_byte_loss = core.loss("ab")
    assert math.isfinite(two_byte_loss) and two_byte_loss > 0.0
    three_byte_loss = core.loss("abc")
    assert math.isfinite(three_byte_loss) and three_byte_loss > 0.0


# ---------------------------------------------------------------------------
# core/rope.py
# ---------------------------------------------------------------------------
def test_rope_load_torch_site_fallback_contract(tmp_path, monkeypatch):
    sentinel = _fake_torch_import(monkeypatch)
    site = tmp_path / "torch-site"
    site.mkdir()

    monkeypatch.delenv("TMT_TORCH_SITE", raising=False)
    assert rope._load_torch() is None

    monkeypatch.setenv("TMT_TORCH_SITE", str(site))
    assert rope._load_torch() is sentinel


def test_rope_require_torch_rejects_missing_torch(monkeypatch):
    monkeypatch.setattr(rope, "torch", None)
    with pytest.raises(RuntimeError, match="RoPE needs torch"):
        rope._require_torch()


@requires_torch
def test_rope_tables_boundaries_and_base_validation():
    torch = rope.torch
    cos, sin = rope.rope_tables(1, 1, base=0.5)
    assert tuple(cos.shape) == (1, 1) and tuple(sin.shape) == (1, 1)
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32

    with pytest.raises(ValueError, match="n_pos"):
        rope.rope_tables(0, 2)
    with pytest.raises(ValueError, match="half_dim"):
        rope.rope_tables(2, 0)
    for base in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="base"):
            rope.rope_tables(2, 2, base=base)


@requires_torch
def test_rope_table_angles_follow_position_times_inverse_frequency():
    torch = rope.torch
    cos, sin = rope.rope_tables(4, 2, base=10000.0)
    inv_freq = [1.0, 0.01]
    for pos in range(4):
        for pair, freq in enumerate(inv_freq):
            angle = pos * freq
            assert math.isclose(
                float(cos[pos, pair]), math.cos(angle), rel_tol=1e-6, abs_tol=1e-6
            )
            assert math.isclose(
                float(sin[pos, pair]), math.sin(angle), rel_tol=1e-6, abs_tol=1e-6
            )
