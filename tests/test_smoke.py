"""Smoke test: every frozen interface exists and imports on CPU.

This test must stay green across the whole of Phase 0: workers replace stub
bodies with implementations, they never remove or rename the interfaces.
"""

import inspect

from tmt3 import checkpoint_hub, config
from tmt3 import consolidate, core, experts, serve, store, train  # empty packages import
from tmt3.data import contamination
from tmt3.eval import ce_ruler, cl_ruler, ngram, retrieval
from tmt3.formats import expert_package, lifelog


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
