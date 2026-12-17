"""Smoke test: every frozen interface exists and imports on CPU.

This test must stay green across the whole of Phase 0: workers replace stub
bodies with implementations, they never remove or rename the interfaces.
"""

import inspect

from tmt3 import checkpoint_hub, config
from tmt3 import consolidate, core, experts, serve, store, train  # empty packages import
from tmt3.core import delta_block, frontend, param_roles, tmt0_block, window_attn
from tmt3.data import contamination, corpus, synthetic
from tmt3.eval import ce_ruler, cl_ruler, ngram, retrieval
from tmt3.formats import expert_package, lifelog
from tmt3.store import embedding, read_path, slot_store
from tmt3.train import pretrain, tracer


def test_config_interface():
    assert callable(config.load_config)
    assert hasattr(config, "RunCard")
    assert callable(config.RunCard.write)
    assert config.PHASES == ("pretrain", "memory-wake", "consolidate", "RFT")
    assert config.PARAM_ROLES == ("weight", "decay", "gate", "memory", "router")


def test_eval_interfaces():
    assert callable(ce_ruler.evaluate_ce)
    assert hasattr(ce_ruler, "CEResult")
    assert callable(ngram.order8_nll)
    assert callable(cl_ruler.evaluate_cl)
    assert hasattr(cl_ruler, "CLResult")
    assert callable(retrieval.recall_at_k)
    assert hasattr(retrieval, "RetrievalResult")


def test_checkpoint_hub_interface():
    assert callable(checkpoint_hub.push)
    assert callable(checkpoint_hub.pull)
    assert callable(checkpoint_hub.verify)
    assert hasattr(checkpoint_hub, "Manifest")


def test_formats_interface():
    for cls in (lifelog.SlotRecord, lifelog.LifeLogRecord, expert_package.ExpertPackage):
        assert inspect.isclass(cls)
    assert lifelog.TRUST_TIERS == ("T0", "T1", "T2", "T3")
    assert lifelog.ROLES == ("user", "external", "assistant_unverified")


def test_contamination_interface():
    assert callable(contamination.check_overlap)
    assert hasattr(contamination, "Report")


def test_phase1_interfaces():
    assert callable(slot_store.SlotStore)
    assert callable(slot_store.SurpriseBuffer)
    assert hasattr(slot_store, "RetrievedSlot")
    assert hasattr(slot_store, "RetrievabilityViolation")
    assert callable(embedding.HashingEmbedder)
    assert hasattr(embedding, "EmbedderProtocol")
    assert read_path.READ_ARMS == ("dense", "bm25", "hybrid_rrf", "no_store")
    assert callable(read_path.pack_context)
    assert hasattr(read_path, "PackedContext")
    assert synthetic.DOMAINS == ("A", "B", "C")
    assert callable(synthetic.generate_stream)
    assert callable(synthetic.recall_queries)
    assert callable(tracer.run_trace)
    assert hasattr(tracer, "TraceResult")


def test_phase2_interfaces():
    assert frontend.VOCAB_SIZES == {"byte": 256, "bpe8k": 8000}
    assert callable(delta_block.DeltaBlock)
    assert hasattr(delta_block, "DeltaState")
    assert callable(window_attn.WindowAttention)
    assert callable(tmt0_block.TMT0Block)
    assert param_roles.ROLES == ("weight", "decay", "gate", "memory", "router")
    assert callable(param_roles.tag_parameters)
    assert callable(param_roles.build_optimizer)
    assert pretrain.BAKEOFF_ARMS == ("window", "hybrid", "tmt0")
    assert callable(pretrain.train_arm)
    assert hasattr(pretrain, "PretrainConfig")
    assert callable(corpus.build_sample)
    assert hasattr(corpus, "SampleManifest")
