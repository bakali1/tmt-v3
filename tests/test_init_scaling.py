"""Step-0 logit/CE scale of the assembled bake-off arms (init-scaling gate).

Regression for the tied-embedding init: ``nn.Embedding``'s N(0, 1) default
(which survives the tie, because the head's own init is discarded) made the
step-0 logits O(d_model). After the final RMSNorm the hidden state has norm
``sqrt(d_model)``, so the logits were ~sqrt(d_model)*std with an O(d_model)
margin on the token's own row - step-0 CE in the hundreds of nats instead of
~ln(256)=5.545, and an fp16 overflow in the backward.

The fix is an init change only (``pretrain.EMBED_INIT_STD``, applied by
``ArmModel``): parameter shapes, counts and every mathematical op are
unchanged, so the MX150 floor artefact stays valid - the recorded parameter
counts are asserted here.

CPU-only, production width (d_model 640, 12 layers), short sequences.
"""

from __future__ import annotations

import math

import pytest

from tmt3.core import param_roles
from tmt3.train import pretrain

torch = pretrain.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; set TMT_TORCH_SITE to the offline CPU build",
)

#: Locked per-arm head counts at d_model=640 (window 8, hybrid 10, tmt0 8).
N_HEADS = {"window": 8, "hybrid": 10, "tmt0": 8}
ARMS = sorted(N_HEADS)

#: Parameter counts recorded in results/bakeoff_mx150_post_wc18_cached.json for
#: the three production arms - the init fix must not change a single shape.
PARAMS = {"window": 49_362_560, "hybrid": 49_454_900, "tmt0": 34_609_280}

VOCAB = 256
SEQ = 32
#: Near-random step-0 CE band: around ln(256)=5.545, never hundreds of nats.
CE_RANGE = (4.5, 7.0)


def _cfg(arm: str) -> pretrain.PretrainConfig:
    return pretrain.PretrainConfig(
        arm=arm,
        d_model=640,
        n_layers=12,
        d_ff=1280,
        window=512,
        chunk=64,
        seq_len=SEQ,
        batch_size=1,
        precision="fp32",
        extras={"n_heads": N_HEADS[arm]},
    )


def _model(arm: str, seed: int = 0):
    torch.manual_seed(seed)
    return pretrain.ArmModel(_cfg(arm))


def _ids(seed: int = 7):
    return torch.randint(
        0, VOCAB, (1, SEQ), generator=torch.Generator().manual_seed(seed)
    )


def _ce(logits, ids) -> float:
    targets = torch.roll(ids, -1, dims=1)
    return float(
        torch.nn.functional.cross_entropy(
            logits.reshape(-1, VOCAB), targets.reshape(-1)
        )
    )


@requires_torch
@pytest.mark.parametrize("arm", ARMS)
def test_init_preserves_parameter_shapes_and_counts(arm):
    assert sum(p.numel() for p in _model(arm).parameters()) == PARAMS[arm]


@requires_torch
def test_tied_embedding_init_is_transformer_scale():
    model = _model("window")
    weight = model.frontend.embedding.weight
    assert model.frontend.head.weight is weight  # still one tied Parameter
    std = float(weight.detach().std())
    assert std == pytest.approx(pretrain.EMBED_INIT_STD, rel=0.1)
    assert std < 0.1  # not the nn.Embedding N(0, 1) default


@requires_torch
@pytest.mark.parametrize("arm", ARMS)
def test_step0_ce_is_near_random_entropy(arm):
    model = _model(arm)
    ids = _ids()
    with torch.no_grad():
        logits = model(ids)
    assert bool(torch.isfinite(logits).all())
    assert float(logits.std()) < 2.0  # O(1) logits, never O(d_model)
    assert float(logits.abs().max()) < 10.0
    ce = _ce(logits, ids)
    assert math.isfinite(ce)
    assert CE_RANGE[0] <= ce <= CE_RANGE[1], ce
    assert abs(ce - math.log(VOCAB)) < 1.5


@requires_torch
def test_tmt0_step0_logits_are_not_inflated_by_a_double_residual():
    """TMT0 returns a delta: ArmModel applies its residual exactly once.

    With the block's internal residual added on top of ArmModel's, the
    residual stream is dominated by ``norm(x)``: step-0 logit max ~6.3
    (``~= 640 * 0.01``, the tied-row alignment) and CE ~6.35 instead of the
    ~5.55 the other arms show. One residual puts tmt0 in the same band.
    """
    model = _model("tmt0")
    ids = _ids()
    with torch.no_grad():
        logits = model(ids)
    assert float(logits.abs().max()) < 2.0
    ce = _ce(logits, ids)
    assert abs(ce - math.log(VOCAB)) < 0.5, ce


@requires_torch
@pytest.mark.parametrize("arm", ARMS)
def test_step0_ce_under_fp16_autocast(arm):
    """The AMP forward keeps O(1) logits and a near-random CE on every arm."""
    model = _model(arm)
    ids = _ids()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
        logits = model(ids)
        ce = _ce(logits, ids)
    assert bool(torch.isfinite(logits).all())
    assert CE_RANGE[0] <= ce <= CE_RANGE[1], ce


class _SkippingScaler:
    """GradScaler stand-in whose step is always skipped (fp16 overflow)."""

    def __init__(self, scale: float = 65536.0) -> None:
        self._scale = float(scale)

    def get_scale(self):
        return self._scale

    def unscale_(self, optimizer):
        return None

    def step(self, optimizer):
        return None  # the overflow skip: optimizer.step() is never called

    def update(self):
        self._scale /= 2.0


@requires_torch
def test_amp_overflow_skip_is_detected_and_leaves_no_optimizer_state():
    model = _model("window")
    optimizer = param_roles.build_optimizer(
        param_roles.tag_parameters(model), lr=1e-3
    )
    ids = _ids()
    logits = model(ids)
    torch.nn.functional.cross_entropy(
        logits.reshape(-1, VOCAB), torch.roll(ids, -1, dims=1).reshape(-1)
    ).backward()

    scaler = _SkippingScaler()
    assert (
        pretrain._apply_optimizer_step(scaler, optimizer, 1.0, model.parameters())
        is False
    )
    assert optimizer.state == {}  # the skipped step wrote nothing
    assert scaler.get_scale() == 32768.0  # update() halved it: the skip signal


@requires_torch
def test_grad_scaler_does_not_skip_step_zero():
    """A real CPU GradScaler executes step 0 after the init fix (no overflow)."""
    model = _model("window")
    optimizer = param_roles.build_optimizer(
        param_roles.tag_parameters(model), lr=1e-3
    )
    try:
        scaler = torch.amp.GradScaler("cpu")
    except (TypeError, RuntimeError) as exc:  # older torch without a CPU scaler
        pytest.skip(f"CPU GradScaler unavailable: {exc}")
    ids = _ids()
    with torch.autocast("cpu", dtype=torch.float16):
        logits = model(ids)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, VOCAB), torch.roll(ids, -1, dims=1).reshape(-1)
        )
    scaler.scale(loss).backward()
    scale_before = float(scaler.get_scale())
    assert pretrain._apply_optimizer_step(scaler, optimizer, 1.0, model.parameters())
    assert float(scaler.get_scale()) == scale_before  # no overflow skip
    assert optimizer.state  # the step really executed
