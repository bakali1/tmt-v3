"""Determinism and split-disjointness checks for tools/make_synth_facts.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL = REPO_ROOT / "tools" / "make_synth_facts.py"


def _load():
    spec = importlib.util.spec_from_file_location("make_synth_facts", TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_deterministic_bytes(tmp_path):
    mod = _load()
    a = mod.build(tmp_path / "a", train_per_domain=8, eval_facts=4)
    b = mod.build(tmp_path / "a", train_per_domain=8, eval_facts=4)
    c = mod.build(tmp_path / "c", train_per_domain=8, eval_facts=4)
    assert a == b
    assert a["files"] == c["files"]
    for name in ("synth_train.txt", "synth_fact_eval.txt"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "c" / name).read_bytes()


def test_held_out_facts_disjoint_from_train(tmp_path):
    mod = _load()
    mod.build(tmp_path, train_per_domain=12, eval_facts=5)

    def parse(path: Path):
        cards, queries = [], []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("#") or not line:
                continue
            fields = line.split("|")
            assert "|" not in "".join(fields) or len(fields) >= 4
            if fields[0] == "card":
                cards.append(fields)
            elif fields[0] == "query":
                queries.append(fields)
        return cards, queries

    train_cards, _ = parse(tmp_path / "synth_train.txt")
    eval_cards, eval_queries = parse(tmp_path / "synth_fact_eval.txt")
    assert train_cards and eval_cards and eval_queries

    train_text = "\n".join(c[3] for c in train_cards)
    eval_text = "\n".join(c[3] for c in eval_cards)
    for fid, kind, prompt, gold in ((q[2], q[3], q[4], q[5]) for q in eval_queries):
        assert kind in ("exact_span", "generation")
        assert gold and gold not in prompt
        assert fid in {c[1] for c in eval_cards}
    # held-out cards must not reuse the train templates' slots verbatim
    for card in eval_cards:
        text = card[3]
        assert text not in train_text
    assert eval_text not in train_text
