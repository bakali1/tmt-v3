"""Focused boundary contracts for Round 2 AST mutation survivors."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tmt3.cl import data as cl_data
from tmt3.cl import eval as cl_eval
from tmt3.moe import experts as moe_experts
from tmt3.moe import serving as moe_serving


def test_expert_config_rejects_boolean_and_invalid_boundaries():
    with pytest.raises(ValueError):
        moe_experts.ExpertConfig(n_experts=True)
    with pytest.raises(ValueError):
        moe_experts.ExpertConfig(rank=True)
    with pytest.raises(ValueError):
        moe_experts.ExpertConfig(rank=0)
    assert moe_experts.ExpertConfig(rank=1).rank == 1


def test_document_split_validates_fraction_and_preserves_small_corpora():
    for fraction in (-0.1, 0.0, 1.0, 1.1):
        with pytest.raises(ValueError):
            cl_data.split_documents(b"a\n\nb", train_fraction=fraction)

    assert cl_data.split_documents(b"a\n\nb", train_fraction=0.01) == (
        [b"a"], [b"b"]
    )
    assert cl_data.split_documents(b"a\n\nb", train_fraction=0.99) == (
        [b"a"], [b"b"]
    )
    assert cl_data.split_documents(
        b"a\n\nb\n\nc", train_fraction=0.5
    ) == ([b"a"], [b"b", b"c"])
    assert cl_data.split_documents(b"a", train_fraction=0.01) == ([], [b"a"])

    summary = cl_data.DomainSplit(
        "T1", [b"a"], [b"b"], b"a", b"b", "digest", 4
    ).summary()
    assert summary["doc_count"] == 2
    assert summary["train_doc_count"] == 1
    assert summary["eval_doc_count"] == 1


def test_eval_token_tensor_cache_accounts_bytes_and_evicts_oldest():
    assert cl_eval.bounded_blob(b"abc", 1) == b"a"
    with pytest.raises(ValueError):
        cl_eval.bounded_blob(b"abc", 0)

    evaluator = cl_eval.ArmLogprobs(
        SimpleNamespace(), block=1, device=torch.device("cpu")
    )
    assert evaluator._token_tensor_cache_limit == 8 * 1024 * 1024
    evaluator._token_tensor_cache_limit = 18
    first = evaluator._token_tensor(b"ab")
    assert evaluator._token_tensor_bytes == 18
    assert evaluator._token_tensor(b"ab") is first
    assert evaluator._token_tensor_cache_hits == 1

    evaluator._token_tensor(b"c")
    assert list(evaluator._token_tensors) == [b"c"]
    assert evaluator._token_tensor_bytes == 9

    evaluator._token_tensors.clear()
    evaluator._token_tensor_bytes = 0
    evaluator._token_tensor_cache_limit = 18
    evaluator._token_tensor(b"x")
    evaluator._token_tensor(b"y")
    assert list(evaluator._token_tensors) == [b"x", b"y"]
    assert evaluator._token_tensor_bytes == 18

    evaluator._token_tensor_cache_limit = 27
    evaluator._token_tensors.clear()
    evaluator._token_tensor_bytes = 0
    evaluator._token_tensor(b"x")
    evaluator._token_tensor(b"y")
    assert list(evaluator._token_tensors) == [b"x", b"y"]


def test_serving_config_inference_and_invalid_slot_resolution():
    model = SimpleNamespace(
        blocks=[SimpleNamespace(kind="window", block=SimpleNamespace(
            window=8, chunk=4, n_heads=2
        ))],
        frontend=SimpleNamespace(
            embedding=SimpleNamespace(weight=torch.zeros(256, 16)), kind="byte"
        ),
        mlps=[SimpleNamespace(gate=SimpleNamespace(weight=torch.zeros(32, 16)))],
    )
    cfg = moe_serving.infer_pretrain_config(model)
    assert (cfg.d_ff, cfg.window, cfg.chunk, cfg.extras["n_heads"]) == (32, 8, 4, 2)

    class _Slots:
        assignment = [3]
        slot_of = torch.tensor([-1, 0])

        def flush(self):
            self.flushed = True

        def ensure(self, experts):
            self.ensured = experts

    slots = _Slots()
    stack = SimpleNamespace(slots=slots)
    with pytest.raises(RuntimeError, match="did not make expert"):
        moe_serving._resolve_serving_index(stack, 1)
    assert slots.flushed and slots.ensured == [1]

    slots.slot_of = torch.tensor([0, 0])
    slots.assignment = [1]
    assert moe_serving._resolve_serving_index(stack, 1) == 0
