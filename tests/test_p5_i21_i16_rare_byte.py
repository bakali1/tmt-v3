"""Tests for opt-in Phase 5 I-21 + I-16 rare-byte anchor & CE upweighting."""

from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

import run_phase35_upcycle as runner  # noqa: E402
from tmt3.cl import rare_byte_loss as rbl  # noqa: E402
from tmt3.config import hash_payload  # noqa: E402
from test_t2_split_trunk import _case  # noqa: E402


def test_e49_bytes_match_eval_v2plus():
    import build_eval_v2plus  # noqa: E402

    assert rbl.E49_RARE_BYTES == (0x7B, 0x09, 0x0D)
    assert rbl.E49_RARE_BYTES == build_eval_v2plus.E49_RARE_BYTES


def test_default_off_exact_parity_and_signatures():
    # Historical positional signatures remain callable when kwargs are omitted.
    assert list(inspect.signature(runner._token_loss).parameters)[:2] == ["logits", "targets"]
    assert list(inspect.signature(runner._forward_loss).parameters)[:5] == [
        "forward_model", "inputs", "targets", "device", "use_amp",
    ]

    torch.manual_seed(0)
    logits = torch.randn(4, 16, 256, requires_grad=True)
    targets = torch.randint(0, 256, (4, 16))
    ref = F.cross_entropy(
        logits.reshape(-1, 256), targets.reshape(-1), reduction="none"
    ).mean()
    got = runner._token_loss(logits, targets)
    assert torch.equal(got, ref)
    assert (got - ref).abs().item() == 0.0

    # _UpperLoss and _forward_loss default-OFF parity
    model, stack, ids = _case()
    x = ids[:, :-1]
    y = ids[:, 1:]
    stack.set_step(0)
    _, hidden = stack.frozen_split(model, x, 6)
    upper = runner._UpperLoss(model, 6)
    loss_upper = upper(hidden, y)
    loss_ref = runner._token_loss(model(x), y)
    assert (loss_upper - loss_ref).abs().item() == 0.0

    loss_fwd = runner._forward_loss(
        model, x.numpy(), y.numpy(), torch.device("cpu"), False
    )
    assert (loss_fwd - loss_ref).abs().item() == 0.0

    # CLI defaults are OFF and prereg_hash excludes rare_byte when disabled.
    args = runner.build_parser().parse_args(["--mode", "cl_eval", "--tiny-model"])
    assert args.rare_byte_upweight is False
    assert args.rare_byte_max_weight == 4.0
    assert args.rare_byte_weight is None
    assert args.rare_byte_anchor_lambda == 0.0

    prereg = runner._prereg_dict(args, mode="cl_eval")
    assert "rare_byte" not in prereg
    base_hash = hash_payload(prereg)

    args_on = runner.build_parser().parse_args([
        "--mode", "cl_eval", "--tiny-model", "--rare-byte-upweight",
        "--rare-byte-anchor-lambda", "2.0",
    ])
    prereg_on = runner._prereg_dict(args_on, mode="cl_eval")
    assert "rare_byte" in prereg_on
    assert prereg_on["rare_byte"]["upweight"] is True
    assert prereg_on["rare_byte"]["anchor_lambda"] == 2.0
    assert hash_payload(prereg_on) != base_hash


def test_weight_math_normalization_and_validation():
    # Default off returns None.
    assert rbl.build_rare_byte_weight_table(
        rbl.RareByteConfig(), device=torch.device("cpu")
    ) is None

    # S4-14 capped inverse-freq formula checks.
    assert rbl.compute_capped_inverse_freq_weight(0.0026) == 4.0
    assert rbl.compute_capped_inverse_freq_weight(0.0050) == 4.0
    assert rbl.compute_capped_inverse_freq_weight(0.10) == pytest.approx(
        math.sqrt(0.9 / 0.1), rel=1e-7
    )
    assert rbl.compute_capped_inverse_freq_weight(0.50) == 1.5

    # Empirical table from train_bytes: 10% rare ('{'), 90% common ('a').
    train_blob = b"{" * 100 + b"a" * 900
    cfg = rbl.RareByteConfig(upweight=True, max_weight=4.0, min_weight=1.5)
    tbl = rbl.build_rare_byte_weight_table(
        cfg, device=torch.device("cpu"), train_bytes=train_blob
    )
    assert tbl is not None
    assert tbl.shape == (256,)
    assert tbl.dtype == torch.float32
    expected_w = math.sqrt(0.9 / 0.1)
    for b in rbl.E49_RARE_BYTES:
        assert tbl[b].item() == pytest.approx(expected_w, rel=1e-6)
        assert tbl[b].item() <= 4.0
    for b in range(256):
        if b not in rbl.E49_RARE_BYTES:
            assert tbl[b].item() == 1.0

    # Exact parity vs F.cross_entropy(..., weight=tbl) and scale invariance.
    torch.manual_seed(123)
    logits = torch.randn(3, 12, 256, requires_grad=True)
    targets = torch.randint(0, 256, (3, 12))
    targets[0, :3] = torch.tensor(rbl.E49_RARE_BYTES)
    got = rbl.weighted_token_loss(logits, targets, token_weights=tbl)
    ref = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1), weight=tbl)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-6)

    scaled = rbl.weighted_token_loss(logits, targets, token_weights=tbl * 7.5)
    assert torch.allclose(got, scaled, atol=1e-6, rtol=1e-6)

    # Explicit override honored.
    cfg_ov = rbl.RareByteConfig(upweight=True, rare_weight=2.75, max_weight=4.0)
    tbl_ov = rbl.build_rare_byte_weight_table(cfg_ov, device=torch.device("cpu"))
    assert all(tbl_ov[b].item() == pytest.approx(2.75) for b in rbl.E49_RARE_BYTES)
    assert tbl_ov[ord("a")].item() == 1.0

    # Fail-closed validation checks.
    with pytest.raises(ValueError, match="train_bytes or explicit rare_weight"):
        rbl.build_rare_byte_weight_table(cfg, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="nonempty"):
        rbl.build_rare_byte_weight_table(cfg, device=torch.device("cpu"), train_bytes=b"")
    with pytest.raises(ValueError, match="rare_weight"):
        rbl.RareByteConfig(upweight=True, rare_weight=4.5, max_weight=4.0)
    with pytest.raises(ValueError, match="rare_weight"):
        rbl.RareByteConfig(upweight=True, rare_weight=0.5, max_weight=4.0)
    with pytest.raises(ValueError, match="max_weight"):
        rbl.RareByteConfig(max_weight=float("nan"))
    with pytest.raises(ValueError, match="anchor_lambda"):
        rbl.RareByteConfig(anchor_lambda=-0.1)
    with pytest.raises(ValueError, match="rare-byte flags require --mode cl_eval"):
        runner.main(["--mode", "upcycle", "--rare-byte-upweight"])


def test_i21_anchor_unfrozen_active_and_frozen_noop():
    model, stack, ids = _case()
    emb = model.frontend.embedding.weight
    assert not emb.requires_grad

    # Frozen core (B2_PROTO): I-21 is a strict 0.0-grad no-op.
    anchor_frozen = rbl.RareByteEmbeddingAnchor(model, anchor_lambda=2.0)
    status = anchor_frozen.status(model)
    assert status["frozen_core_noop"] is True
    assert status["active"] is False
    assert anchor_frozen.loss(model) is None

    # Unfrozen embedding: active MSE loss and gradients strictly on E49 rows.
    emb_snapshot = emb.detach().clone()
    emb.requires_grad_(True)
    try:
        anchor_live = rbl.RareByteEmbeddingAnchor(model, anchor_lambda=2.0)
        assert anchor_live.status(model)["active"] is True
        loss0 = anchor_live.loss(model)
        assert loss0 is not None and loss0.item() == 0.0

        with torch.no_grad():
            emb[list(rbl.E49_RARE_BYTES)] += 0.25
        loss1 = anchor_live.loss(model)
        assert loss1 is not None and loss1.item() > 0.0
        loss1.backward()
        assert emb.grad is not None
        rare_mask = torch.zeros(emb.shape[0], dtype=torch.bool)
        rare_mask[list(rbl.E49_RARE_BYTES)] = True
        assert emb.grad[rare_mask].abs().sum().item() > 0.0
        assert emb.grad[~rare_mask].abs().max().item() == 0.0
    finally:
        with torch.no_grad():
            emb.copy_(emb_snapshot)
            emb.grad = None
        emb.requires_grad_(False)


def test_upper_loss_dynamo_fullgraph_fp16_and_frozen_core():
    from torch._dynamo.testing import CompileCounter

    model, stack, ids = _case()
    cfg = rbl.RareByteConfig(upweight=True, rare_weight=4.0)
    tbl = rbl.build_rare_byte_weight_table(cfg, device=torch.device("cpu"))
    assert tbl is not None

    base = [(p, p.detach().clone()) for p in model.parameters() if not p.requires_grad]
    counter = CompileCounter()
    upper = runner._UpperLoss(model, 6, seq_len=32, token_weights=tbl)
    compiled_upper = torch.compile(upper, backend=counter, fullgraph=True)

    params = [p for p in stack.blocks.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3)

    x0 = ids.roll(0, 1)
    y0 = x0.roll(-1, 1)
    _, h0 = stack.frozen_split(model, x0, 6)
    explain = torch._dynamo.explain(upper)(h0, y0)
    assert explain.graph_break_count == 0

    for step in range(3):
        x = ids.roll(step, 1)
        y = x.roll(-1, 1)
        stack.set_step(step)
        _, hidden = stack.frozen_split(model, x, 6)
        opt.zero_grad(set_to_none=True)
        loss = compiled_upper(hidden, y)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()

    assert counter.frame_count == 1
    assert all(p.grad is None and torch.equal(p, old) for p, old in base)

    # FP16 autocast / --lower-trunk-fp16 compatibility check on CPU.
    torch.manual_seed(7)
    logits_fp32 = torch.randn(2, 16, 256, requires_grad=True)
    logits_fp16 = logits_fp32.detach().half().requires_grad_(True)
    targets = torch.randint(0, 256, (2, 16))
    targets[0, 0] = rbl.E49_RARE_BYTES[0]
    loss_f32 = rbl.weighted_token_loss(logits_fp32, targets, token_weights=tbl)
    loss_f16 = rbl.weighted_token_loss(logits_fp16, targets, token_weights=tbl)
    assert loss_f16.dtype == torch.float16
    assert torch.isfinite(loss_f16)
    assert torch.allclose(loss_f16.float(), loss_f32, atol=2e-2, rtol=2e-2)

    with torch.autocast("cpu", dtype=torch.float16):
        _, h_amp = stack.frozen_split(model, x0, 6)
        loss_amp = upper(h_amp, y0)
    assert torch.isfinite(loss_amp)
    loss_amp.backward()
    assert all(p.grad is None and torch.equal(p, old) for p, old in base)
