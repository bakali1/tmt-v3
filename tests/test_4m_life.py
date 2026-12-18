"""Gate for the Track 4M life runner (W-M2): arms, schedule, quarantine, metrics.

CPU-only and fast: every test runs the constructed tiny fake core (the real
PretrainedCore classes at gate size, never a checkpoint), and the SmolLM2 path
is only asserted to be SELECTABLE - the dry run is run with
``PretrainedCore.from_pretrained`` patched to raise, proving it is never called.
torch comes from ``$TMT_TORCH_SITE`` like the sibling gates; tests skip with a
reason when it is absent.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import string
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import run_4m_life as runner  # noqa: E402
from tmt3.core import pretrained  # noqa: E402

torch = runner.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; set TMT_TORCH_SITE to the offline CPU build",
)
CAP = runner.TOKEN_CAP_PER_LIFE


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def bundle():
    if torch is None:  # pragma: no cover - the gate command sets TMT_TORCH_SITE
        pytest.skip("torch not installed")
    return runner.make_fake_bundle(0)


@pytest.fixture(scope="module")
def artifact():
    if torch is None:  # pragma: no cover
        pytest.skip("torch not installed")
    return runner.run_schedule(runner.DRY_RUN_CONFIG, repo_root=REPO_ROOT)


def _domain(name: str, text: str) -> runner.DomainData:
    return runner.DomainData(
        name=name, train_text=text, eval_text=text,
        spec=runner.DomainSpec(name=name, source="test", contamination_risk="none"),
    )


def _wake_inputs(bundle):
    embedder = runner.select_embedder("hashing")
    wake = runner.new_wake()
    budget = runner.TokenBudget()
    return wake, budget, embedder


# ---------------------------------------------------------------------------
# arms: exactly (i)-(vi), (iv') parameter-matched to (v)
# ---------------------------------------------------------------------------
def test_arm_enumeration_is_exactly_i_to_vi():
    assert runner.ARM_LABELS == ("(i)", "(ii)", "(iii)", "(iv)", "(iv')", "(v)", "(vi)")
    assert len(runner.ARM_NAMES) == len(set(runner.ARM_NAMES)) == 7
    assert runner.SEQUENTIAL_FAMILIES == (
        "naive_ft",
        "store_only",
        "replay_single_lora",
        "store_replay_single_lora",
        "store_oracle_experts",
    )
    # (iv') is never a standalone life family: it rides in the (iv) lives.
    assert "store_replay_single_lora_matched" not in runner.SEQUENTIAL_FAMILIES
    assert runner.LIFE_BRANCHES["store_replay_single_lora"] == (
        "store_replay_single_lora",
        "store_replay_single_lora_matched",
    )
    for spec in runner.ARMS:
        assert spec.label and spec.description
    assert runner.arm_spec("joint_lora").order_free
    assert not runner.arm_spec("store_replay_single_lora_matched").order_free


@requires_torch
@pytest.mark.parametrize("k", [2, 3, 4])
def test_iv_prime_is_parameter_matched_to_v(bundle, k):
    iv = runner.build_arm_runtime(
        bundle, "store_replay_single_lora", k_experts=k, lr=1e-2, seed=0)
    iv_prime = runner.build_arm_runtime(
        bundle, "store_replay_single_lora_matched", k_experts=k, lr=1e-2, seed=0)
    v = runner.build_arm_runtime(
        bundle, "store_oracle_experts", k_experts=k, lr=1e-2, seed=0)
    # the isolating comparison: equal trainable parameters
    assert iv_prime.n_trainable == v.n_trainable
    assert iv_prime.rank == runner.LORA_RANK * k
    assert iv.rank == runner.LORA_RANK
    assert v.rank == runner.LORA_RANK
    # K rank-16 experts == one rank-16K adapter, and == K x the rank-16 adapter
    assert v.n_trainable == k * iv.n_trainable
    assert v.per_expert == iv.n_trainable
    assert len(v.banks) == 2 * 2  # o_proj + down_proj on every layer of the tiny core
    assert all(len(bank.experts) == k for bank in v.banks.values())


@requires_torch
def test_iv_prime_uses_the_canonical_target_set(bundle):
    v = runner.build_arm_runtime(
        bundle, "store_oracle_experts", k_experts=3, lr=1e-2, seed=0)
    iv = runner.build_arm_runtime(
        bundle, "store_replay_single_lora", k_experts=3, lr=1e-2, seed=0)
    lora_names = {
        name for name, module in iv.core.named_modules()
        if isinstance(module, pretrained.LoRALinear)
    }
    assert set(v.banks) == lora_names
    assert all(name.endswith(("down_proj", "o_proj")) for name in lora_names)
    # store-only has nothing trainable; joint is matched to the largest arm
    store_only = runner.build_arm_runtime(
        bundle, "store_only", k_experts=3, lr=1e-2, seed=0)
    joint = runner.build_arm_runtime(
        bundle, "joint_lora", k_experts=3, lr=1e-2, seed=0)
    assert store_only.n_trainable == 0 and store_only.optimizer is None
    assert joint.rank == runner.LORA_RANK * 3
    assert joint.n_trainable == v.n_trainable


# ---------------------------------------------------------------------------
# schedule: 22 lives, 2 counterbalanced orders, seeds recorded
# ---------------------------------------------------------------------------
def test_schedule_has_22_lives_two_orders_and_seeds():
    lives = runner.build_schedule(("a", "b", "c"), seeds=(0, 1))
    summary = runner.schedule_summary(lives)
    assert len(lives) == 22 == summary["n_lives"]
    assert summary["n_sequential_lives"] == 20
    assert summary["n_joint_lives"] == 2
    assert summary["n_orders"] == 2
    assert summary["orders"] == [["a", "b", "c"], ["c", "b", "a"]]
    assert summary["seeds"] == [0, 1]
    # (iv') rides in exactly the 4 (iv) lives; nothing is pruned
    hosts = [life for life in lives if "store_replay_single_lora" in life.branches]
    assert len(hosts) == 4
    assert all("store_replay_single_lora_matched" in life.branches for life in hosts)
    assert summary["n_arm_runs"] == 26  # 20 lives + 4 extra (iv') branches + 2 joint
    # every sequential life carries a full permutation; joint lives carry no order
    for life in lives:
        if life.order_free:
            assert life.order is None and life.branches == ("joint_lora",)
        else:
            assert sorted(life.order) == ["a", "b", "c"]
        assert life.token_cap == CAP
    # both directions are represented for every sequential family
    for family in runner.SEQUENTIAL_FAMILIES:
        orders = {life.order for life in lives if family in life.branches}
        assert orders == {("a", "b", "c"), ("c", "b", "a")}, family
    ids = [life.life_id for life in lives]
    assert len(set(ids)) == 22


def test_schedule_records_extra_seeds_and_no_order_for_joint():
    lives = runner.build_schedule(("a", "b"), seeds=(3, 4, 5))
    summary = runner.schedule_summary(lives)
    assert summary["seeds"] == [3, 4, 5]
    assert len(lives) == 5 * 2 * 3 + 3
    assert [life.seed for life in lives if life.order_free] == [3, 4, 5]


def test_one_domain_has_no_counterbalancing():
    lives = runner.build_schedule(("only",), seeds=(0, 1))
    summary = runner.schedule_summary(lives)
    assert summary["n_orders"] == 1
    assert len(lives) == 5 * 1 * 2 + 2  # documented degenerate case


# ---------------------------------------------------------------------------
# token cap per life (evals included)
# ---------------------------------------------------------------------------
def test_token_cap_is_hard():
    with pytest.raises(ValueError, match="hard"):
        runner.TokenBudget(cap=CAP + 1)
    budget = runner.TokenBudget(cap=10)
    budget.spend(10, "exactly")
    assert budget.remaining == 0
    with pytest.raises(runner.TokenBudgetExceeded):
        budget.spend(1, "one too many")
    assert budget.spent == 10
    with pytest.raises(ValueError, match="token_cap"):
        runner.Life("Lx", ("naive_ft",), ("a",), 0, token_cap=CAP + 1)
    with pytest.raises(ValueError, match="token_cap"):
        runner.RunnerConfig(token_cap=CAP + 1)
    ledger = budget.ledger()
    assert ledger["cap"] == 10 and ledger["spent"] == 10


@requires_torch
def test_a_life_that_would_exceed_the_cap_raises(bundle):
    data = runner.load_domains(("repo_docs",), max_bytes=512)
    config = runner.replace(
        runner.DRY_RUN_CONFIG, steps_per_domain=10**6, seq_len=8, eval_blocks=1
    )
    life = runner.Life(
        "Lx", ("naive_ft",), ("repo_docs",), 0, token_cap=1000
    )
    with pytest.raises(runner.TokenBudgetExceeded):
        runner.run_life(
            life, bundle, runner.select_embedder("hashing"), data, config,
            k_experts=1, expert_index={"repo_docs": 0},
        )


# ---------------------------------------------------------------------------
# probe quarantine (structural, gated on the real store + surprise buffer)
# ---------------------------------------------------------------------------
@requires_torch
def test_probe_in_the_stream_never_reaches_store_or_surprise(bundle):
    stream = runner.generate_stream(seed=3, n_steps=60, probe_rate=0.2)
    probes = [item for item in stream if item.kind == "fact" and item.is_probe]
    queries = [item for item in stream if item.kind == "query"]
    assert probes and queries
    wake, budget, embedder = _wake_inputs(bundle)
    runner.run_wake(
        runner.stream_items("synthetic", stream), wake, bundle.core,
        bundle.tokenizer, embedder, "stream-hash", budget,
    )
    assert wake.quarantined == len(probes) + len(queries)
    for item in probes + queries:
        assert wake.guard.contains_quarantined(item.text) is not None
    audit = wake.audit()
    assert audit["clean"] and audit["store_leaks"] == 0 and audit["surprise_leaks"] == 0
    payloads = [text for _, text in wake.store.iter_payloads(retrievable_only=False)]
    for item in probes + queries:
        assert all(item.text not in payload for payload in payloads)
    surprise_texts = [
        wake.store.get_record(slot_id).payload_raw_text
        for slot_id, _ in wake.surprise.items()
    ]
    for item in probes + queries:
        assert all(item.text not in text for text in surprise_texts)


@requires_torch
def test_writing_a_probe_item_raises_and_leaves_the_store_empty(bundle):
    wake, budget, embedder = _wake_inputs(bundle)
    probe = runner.LifeItem(
        domain="synthetic", step=0, text="A-0000: kd qw zm tn", kind="probe",
        fact_id="A-0000", is_probe=True,
    )
    with pytest.raises(runner.QuarantineViolation):
        runner.wake_step(
            probe, wake, bundle.core, bundle.tokenizer, embedder, "h", budget
        )
    assert len(wake.store) == 0 and len(wake.surprise) == 0


@requires_torch
def test_query_text_smuggled_into_a_chunk_raises(bundle):
    wake, budget, embedder = _wake_inputs(bundle)
    wake.guard.quarantine("what was A-0003?")
    smuggled = runner.LifeItem(
        domain="synthetic", step=1,
        text="a harmless looking chunk ... what was A-0003? ... trailing",
        kind="chunk",
    )
    with pytest.raises(runner.QuarantineViolation):
        runner.wake_step(
            smuggled, wake, bundle.core, bundle.tokenizer, embedder, "h", budget
        )
    assert len(wake.store) == 0 and len(wake.surprise) == 0
    assert wake.guard.violations == 1


# ---------------------------------------------------------------------------
# headroom gate: keep a big gap, drop no headroom, record the decision
# ---------------------------------------------------------------------------
def test_headroom_records_keep_and_drop():
    report = runner.record_headroom_decisions(
        {"keepable": 4.0, "flat": 4.0},
        {"keepable": 3.0, "flat": 3.9},
        {"keepable": 0.05, "flat": 0.05},
    )
    assert report["domains"]["keepable"]["decision"] == "keep"
    assert report["domains"]["flat"]["decision"] == "drop"
    assert "no headroom" in report["domains"]["flat"]["reason"]
    assert report["kept"] == ["keepable"]
    assert report["dropped"] == ["flat"]
    assert report["decisions_recorded"] is True
    assert report["domains"]["keepable"]["threshold"] == pytest.approx(0.25)
    # a plan domain carries its recorded contamination risk, never silently clean
    wave2 = runner.record_headroom_decisions(
        {"wave2_sample": 4.0}, {"wave2_sample": 3.0}, 0.05
    )
    assert "HIGH" in wave2["domains"]["wave2_sample"]["contamination_risk"]
    docs = runner.record_headroom_decisions(
        {"repo_docs": 4.0}, {"repo_docs": 3.0}, 0.05
    )
    assert "zero" in docs["domains"]["repo_docs"]["contamination_risk"]


@requires_torch
def test_headroom_gate_end_to_end_keeps_a_learnable_domain(bundle):
    learnable = "the quick brown fox jumps over the lazy dog. " * 60
    rng = random.Random(0)
    noise = "".join(
        rng.choice(string.ascii_lowercase + "0123456789 ") for _ in range(len(learnable))
    )
    report = runner.run_headroom_gate(
        bundle,
        {"learnable": _domain("learnable", learnable), "noise": _domain("noise", noise)},
        runner.DRY_RUN_CONFIG,
    )
    assert report["decisions_recorded"] is True
    assert report["domains"]["learnable"]["decision"] == "keep"
    assert report["domains"]["learnable"]["gap"] > 0
    for name in ("learnable", "noise"):
        cell = report["domains"][name]
        assert math.isfinite(cell["base_ce"]) and math.isfinite(cell["joint_ce"])
        assert cell["pilot_se"] >= 0 and cell["reason"]


def test_headroom_steps_per_domain_is_explicit_and_validated():
    config = runner.RunnerConfig(headroom_steps_per_domain=3)
    payload = config.to_dict()
    assert payload["headroom_steps_per_domain"] == 3
    assert "headroom_steps" not in payload  # the old total-vs-per-domain field is gone
    assert runner.RunnerConfig().headroom_steps_per_domain == 4
    with pytest.raises(ValueError, match="headroom_steps_per_domain"):
        runner.RunnerConfig(headroom_steps_per_domain=-1)


def test_cli_rejects_the_removed_headroom_steps_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        runner.main(["--dry-run", "--headroom-steps", "4"])
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "--headroom-steps-per-domain" in err
    assert "per-domain" in err


@requires_torch
def test_headroom_trains_each_domain_explicitly_and_records_the_loss_curve(artifact):
    headroom = artifact["headroom"]
    per_domain = int(runner.DRY_RUN_CONFIG.headroom_steps_per_domain)
    assert per_domain >= 1
    assert headroom["steps_per_domain"] == per_domain
    assert headroom["headroom_steps_per_domain"] == per_domain
    assert "headroom_steps" not in headroom
    names = sorted(headroom["domains"])
    assert names == sorted(runner.DRY_RUN_CONFIG.domain_names)
    curve = headroom["loss_curve"]
    # exactly one optimizer step per domain per configured step
    assert len(curve) == len(names) * per_domain
    # monotonic global step with no gaps
    assert [entry["step"] for entry in curve] == list(range(len(curve)))
    # explicit per-domain blocks in sorted order (not round-robin), each with
    # its own step index and a finite loss
    for index, name in enumerate(names):
        block = curve[index * per_domain:(index + 1) * per_domain]
        assert {entry["domain"] for entry in block} == {name}
        assert [entry["domain_step"] for entry in block] == list(range(per_domain))
        assert all(math.isfinite(entry["loss"]) for entry in block)
    json.dumps(curve)  # every recorded value is JSONable as-is


# ---------------------------------------------------------------------------
# metrics: RETAIN 3 ways, gap-to-joint, NO-REGRESSION, recorded tokens
# ---------------------------------------------------------------------------
@requires_torch
def test_dry_run_metrics_are_present_and_complete(artifact):
    assert artifact["mode"] == "dry-run"
    assert len(artifact["lives"]) == 22
    joint_seen = 0
    for life in artifact["lives"]:
        assert life["tokens"]["spent"] <= life["tokens"]["cap"] == CAP
        assert life["wake"]["audit"]["clean"]
        for branch in life["branches"].values():
            assert set(branch["retain"]) >= {"core", "store", "experts"}
            for way in ("core", "store", "experts"):
                cell = branch["retain"][way]
                assert set(cell) == {"ratio", "status", "why"}
                assert cell["status"] in ("PASS", "FAIL", "UNMEASURED")
            assert branch["retain"]["core"]["ratio"] == pytest.approx(1.0)
            # gap-to-joint is present per domain and finite where measured
            assert branch["gap_to_joint"]
            assert math.isfinite(branch["gap_to_joint_mean"])
            for domain, cell in branch["gap_to_joint"].items():
                assert {"ce", "joint_ce", "gap"} <= set(cell)
                assert cell["gap"] == pytest.approx(cell["ce"] - cell["joint_ce"])
            # the acquisition split has both paths
            acquisition = branch["acquisition_split"]
            assert {"store_path_gain", "parametric_path_gain", "new_domain"} <= set(
                acquisition
            )
            # NO-REGRESSION uses the plan's inequality
            no_reg = branch["no_regression"]
            assert no_reg["status"] in ("PASS", "FAIL", "UNMEASURED")
            assert no_reg["bound_rule"] == "dCE <= max(+0.02 nats/B, 2 x pilot SE)"
            if no_reg["pilot_se"] is not None:
                assert no_reg["bound"] == pytest.approx(
                    max(0.02, 2.0 * no_reg["pilot_se"])
                )
            if branch["arm"] == "joint_lora":
                joint_seen += 1
    assert joint_seen == 2


def test_retain_unmeasured_is_never_a_pass():
    way = runner._retain_way("experts", 1.0, float("nan"))
    assert way["status"] == "UNMEASURED"
    assert math.isnan(way["ratio"])
    assert runner._retain_way("core", 2.0, 2.0)["status"] == "PASS"
    assert runner._retain_way("core", 1.0, 2.0)["status"] == "FAIL"


def test_no_regression_rule_is_applied():
    assert runner.no_regression_verdict(0.01, 0.001)["status"] == "PASS"
    assert runner.no_regression_verdict(0.05, 0.001)["status"] == "FAIL"
    assert runner.no_regression_verdict(0.05, None)["status"] == "UNMEASURED"
    # 2 x pilot SE can raise the bound above the +0.02 floor
    verdict = runner.no_regression_verdict(0.05, 0.1)
    assert verdict["bound"] == pytest.approx(0.2)
    assert verdict["status"] == "PASS"


# ---------------------------------------------------------------------------
# run card: domains, headroom decisions, param match, real path recorded
# ---------------------------------------------------------------------------
@requires_torch
def test_run_card_records_domains_headroom_and_param_match(artifact):
    card = artifact["run_card"]
    assert card["tool"] == "run_4m_life"
    assert card["git_sha"] is None or isinstance(card["git_sha"], str)
    assert card["config_hash"] == runner.DRY_RUN_CONFIG.hash()
    assert card["seeds"] == [0, 1]
    assert card["n_lives"] == 22 and card["n_arm_runs"] == 26
    assert card["n_orders"] == 2
    assert card["token_cap_per_life"] == CAP
    assert card["param_match"]["iv_prime_equals_v"] is True
    assert card["param_match"]["iv_prime"] == card["param_match"]["v"]
    # every plan domain has a recorded decision with source and contamination risk
    for name in runner.DOMAIN_NAMES:
        cell = card["domains"][name]
        assert cell["headroom"]["decision"] in ("keep", "drop")
        assert cell["source"] and cell["contamination_risk"]
        assert math.isfinite(cell["headroom"]["gap"])
    assert "HIGH" in card["domains"]["wave2_sample"]["contamination_risk"]
    assert card["kept_domains"] and card["headroom_decisions_recorded"] is True
    assert "NOT executed" in card["real_core_path"]
    # probe quarantine is summarised from every life, and probes really occurred
    assert card["quarantine"]["clean"] is True
    assert card["quarantine"]["violations"] == 0
    assert card["quarantine"]["quarantined_items"] > 0
    # the artefact is JSON-serializable end to end
    json.dumps(runner._jsonable(artifact))


# ---------------------------------------------------------------------------
# dry-run: deterministic, and the real core is never loaded
# ---------------------------------------------------------------------------
@requires_torch
def test_dry_run_is_deterministic_and_never_loads_a_checkpoint(artifact, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("a dry run must never load a pretrained checkpoint")

    monkeypatch.setattr(runner.pretrained.PretrainedCore, "from_pretrained", boom)
    again = runner.run_schedule(runner.DRY_RUN_CONFIG, repo_root=REPO_ROOT)
    assert again["schedule"] == artifact["schedule"]
    assert json.dumps(runner._jsonable(again), sort_keys=True) == json.dumps(
        runner._jsonable(artifact), sort_keys=True
    )


def test_real_core_is_selectable_but_requires_explicit_inputs():
    spec = runner.CoreSpec(kind="real")
    assert spec.kind == "real"
    with pytest.raises(ValueError, match="model-dir"):
        runner.make_core_bundle(spec)  # fails before touching any checkpoint
    with pytest.raises(ValueError, match="core kind"):
        runner.CoreSpec(kind="gpu")


def test_byte_mapping_tokenizer_reads_a_256_entry_json(tmp_path):
    ids = [(i * 7) % 512 for i in range(256)]
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps({"byte_to_id": ids, "vocab_size": 512}), encoding="utf-8")
    tokenizer = runner.ByteMappingTokenizer.from_json(path)
    assert tokenizer.vocab_size == 512
    text = "hi!"
    assert tokenizer.encode(text) == [ids[b] for b in text.encode("utf-8")]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError, match="256"):
        runner.ByteMappingTokenizer.from_json(bad)
    # the byte tokenizer is exact at vocab 256 and wraps deterministically below it
    assert runner.ByteTokenizer(256).encode("hi!") == list(b"hi!")
    assert all(0 <= i < 64 for i in runner.ByteTokenizer(64).encode("hi!"))


def test_cli_rejects_dry_run_with_a_real_core():
    with pytest.raises(SystemExit):
        runner.main(["--dry-run", "--core", "real", "--model-dir", "/nowhere"])


@requires_torch
def test_cli_dry_run_writes_the_artefact(tmp_path):
    out = tmp_path / "4m_life_dry.json"
    assert runner.main(["--dry-run", "--steps", "1", "--out", str(out)]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["mode"] == "dry-run"
    assert payload["run_card"]["n_lives"] == 22


@requires_torch
def test_cli_headroom_only_runs_only_the_gate(tmp_path, monkeypatch):
    def no_life(*args, **kwargs):
        raise AssertionError("--headroom-only must never run a life")

    monkeypatch.setattr(runner, "run_life", no_life)
    out = tmp_path / "4m_headroom_only.json"
    assert runner.main([
        "--dry-run", "--headroom-only",
        "--domains", "synthetic", "repo_docs",
        "--headroom-steps-per-domain", "1",
        "--out", str(out),
    ]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["kind"] == "4m_headroom_gate"
    assert "lives" not in payload and "schedule" not in payload
    config = runner.RunnerConfig(
        domain_names=("synthetic", "repo_docs"), headroom_steps_per_domain=1
    )
    assert payload["config_hash"] == config.hash()
    headroom = payload["result"]
    assert sorted(headroom["domains"]) == ["repo_docs", "synthetic"]
    assert sorted(headroom["kept"] + headroom["dropped"]) == ["repo_docs", "synthetic"]
    curve = headroom["loss_curve"]
    assert [entry["domain"] for entry in curve] == ["repo_docs", "synthetic"]
    assert all(math.isfinite(entry["loss"]) for entry in curve)
    for cell in headroom["domains"].values():
        assert cell["decision"] in ("keep", "drop")
        assert math.isfinite(cell["gap"])


# ---------------------------------------------------------------------------
# real-core tokenization: HF tokenizer.json (BPE) vs the flat byte map
# ---------------------------------------------------------------------------
SMOLLM2_DIR = Path("/home/baku/models/SmolLM2-135M")
SMOLLM2_TOKENIZER = SMOLLM2_DIR / "tokenizer.json"


def _import_tokenizers():
    try:
        import tokenizers
    except Exception:
        return None
    return tokenizers


requires_tokenizers = pytest.mark.skipif(
    _import_tokenizers() is None,
    reason="tokenizers package not importable in this environment",
)
requires_smollm2_tokenizer = pytest.mark.skipif(
    not SMOLLM2_TOKENIZER.is_file(),
    reason=f"offline SmolLM2 tokenizer not present at {SMOLLM2_TOKENIZER}",
)


def _tiny_bpe_tokenizer_json() -> dict:
    """A hand-written HF tokenizer.json: byte alphabet, 6 merges, 1 added token."""
    vocab = {char: byte for byte, char in runner.BYTES_TO_UNICODE.items()}
    merges = [
        ("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o"), ("Ġ", "w"), ("Ġw", "o"),
    ]
    for rank, (left, right) in enumerate(merges):
        vocab[left + right] = 256 + rank
    return {
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [f"{left} {right}" for left, right in merges],
            "unk_token": None,
            "byte_fallback": False,
        },
        "added_tokens": [
            {
                "id": 262, "content": "<|eot|>", "single_word": False,
                "lstrip": False, "rstrip": False, "normalized": False,
                "special": True,
            }
        ],
        "pre_tokenizer": {
            "type": "ByteLevel", "add_prefix_space": False,
            "trim_offsets": True, "use_regex": True,
        },
        "decoder": {
            "type": "ByteLevel", "add_prefix_space": True,
            "trim_offsets": True, "use_regex": True,
        },
        "normalizer": None,
        "post_processor": None,
    }


def test_tokenizer_json_kind_detection_and_provenance(tmp_path):
    ids = [(i * 7) % 512 for i in range(256)]
    byte_map = tmp_path / "bytes.json"
    byte_map.write_text(json.dumps({"byte_to_id": ids, "vocab_size": 512}), encoding="utf-8")
    tokenizer = runner.load_tokenizer(byte_map)
    assert isinstance(tokenizer, runner.ByteMappingTokenizer)
    provenance = runner.tokenizer_provenance(tokenizer)
    assert provenance["kind"] == "byte-map"
    assert provenance["vocab_size"] == 512
    assert provenance["path"] == str(byte_map)
    assert provenance["sha256"] == hashlib.sha256(byte_map.read_bytes()).hexdigest()

    # a flat 256-entry {byte: id} mapping is still accepted
    flat = tmp_path / "flat.json"
    flat.write_text(json.dumps({str(b): ids[b] for b in range(256)}), encoding="utf-8")
    assert runner.ByteMappingTokenizer.from_json(flat).encode("hi") == [
        ids[ord("h")], ids[ord("i")],
    ]

    # a full HF tokenizer.json is detected and loaded by the BPE encoder
    bpe_path = tmp_path / "tokenizer.json"
    bpe_path.write_text(json.dumps(_tiny_bpe_tokenizer_json()), encoding="utf-8")
    bpe = runner.load_tokenizer(bpe_path, prefer_native=False)
    assert isinstance(bpe, runner.HfBpeTokenizer)
    assert bpe.provenance()["kind"] == "hf-bpe"
    assert bpe.provenance()["vocab_size"] == 263
    assert bpe.provenance()["sha256"] == hashlib.sha256(bpe_path.read_bytes()).hexdigest()
    assert bpe.provenance()["backend"] == "self-contained-bpe"

    bogus = tmp_path / "not_hf.json"
    bogus.write_text(json.dumps({"model": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="HF tokenizer"):
        runner.load_tokenizer(bogus)


def test_hf_bpe_matches_a_hand_checked_fixture(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(_tiny_bpe_tokenizer_json()), encoding="utf-8")
    tokenizer = runner.HfBpeTokenizer.from_json(path)
    vocab = tokenizer.vocab
    # merges rank by list position: h+e, l+l, he+ll, hell+o, Ġ+w, Ġw+o
    assert tokenizer.encode("hello world") == [
        vocab["hello"], vocab["Ġwo"], vocab["r"], vocab["l"], vocab["d"],
    ]
    assert tokenizer.encode("hello") == [vocab["hello"]]
    assert tokenizer.encode("hell") == [vocab["hell"]]
    # the added token is extracted before pre-tokenization and decodes literally
    assert tokenizer.encode("<|eot|>") == [262]
    assert tokenizer.decode([262]) == "<|eot|>"
    assert tokenizer.decode(tokenizer.encode("hello world")) == "hello world"


@requires_tokenizers
def test_hf_bpe_matches_tokenizers_on_the_fixture(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(_tiny_bpe_tokenizer_json()), encoding="utf-8")
    tokenizer = runner.HfBpeTokenizer.from_json(path)
    native = _import_tokenizers().Tokenizer.from_file(str(path))
    for text in (
        "hello world", "hell", "hello", " world", "hello <|eot|> world",
        "hello\nworld", "hello, world!",
    ):
        assert tokenizer.encode(text) == native.encode(text).ids, text


def test_hf_bpe_round_trips_multibyte_utf8(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(_tiny_bpe_tokenizer_json()), encoding="utf-8")
    tokenizer = runner.HfBpeTokenizer.from_json(path)
    for text in (
        "héllo wörld", "日本語のテキスト", "😀🎉🚀", "mixed: naïve café 世界 😀\n",
    ):
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text, text


@requires_smollm2_tokenizer
def test_smollm2_bpe_round_trips_ascii_and_multibyte():
    tokenizer = runner.HfBpeTokenizer.from_json(SMOLLM2_TOKENIZER)
    ascii_text = "Hello, world!\nThe quick brown fox jumps over the lazy dog. 1234567890"
    assert tokenizer.decode(tokenizer.encode(ascii_text)) == ascii_text
    for text in (
        "héllo wörld", "naïve café", "日本語のテキスト", "😀🎉🚀",
        "mixed: naïve café 世界 😀 123",
    ):
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text, text
        assert any(token_id > 255 for token_id in ids), text  # merged, not raw bytes


@requires_tokenizers
@requires_smollm2_tokenizer
def test_smollm2_bpe_matches_tokenizers_exactly():
    tokenizer = runner.HfBpeTokenizer.from_json(SMOLLM2_TOKENIZER)
    native = _import_tokenizers().Tokenizer.from_file(str(SMOLLM2_TOKENIZER))
    for text in (
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog. 1234567890",
        "it's a test: they've, we'll, I'm, don't",
        "  leading and trailing  ",
        "line one\nline two\r\n\ttabbed",
        "héllo wörld",
        "日本語のテキスト",
        "😀🎉🚀",
        "mixed: naïve café 世界 😀 123",
    ):
        assert tokenizer.encode(text) == native.encode(text).ids, text


@requires_tokenizers
@requires_smollm2_tokenizer
def test_smollm2_bpe_missing_bytes_match_the_reference():
    tokenizer = runner.HfBpeTokenizer.from_json(SMOLLM2_TOKENIZER)
    native = _import_tokenizers().Tokenizer.from_file(str(SMOLLM2_TOKENIZER))
    # 21 bytes have no single-token entry in this checkpoint; with no unk token
    # the reference BPE drops them - the self-contained encoder mirrors that
    # exactly (parity, not a pass: these strings do NOT round-trip).
    for text in ("a\x04b", "\U00040000"):
        assert tokenizer.encode(text) == native.encode(text).ids, text


@requires_smollm2_tokenizer
def test_smollm2_tokenizer_provenance():
    tokenizer = runner.load_tokenizer(SMOLLM2_TOKENIZER)
    provenance = runner.tokenizer_provenance(tokenizer)
    assert provenance["kind"] == "hf-bpe"
    assert provenance["path"] == str(SMOLLM2_TOKENIZER)
    assert provenance["sha256"] == hashlib.sha256(
        SMOLLM2_TOKENIZER.read_bytes()
    ).hexdigest()
    assert provenance["vocab_size"] == 49152
    assert provenance["backend"] in ("tokenizers", "self-contained-bpe")


@requires_torch
def test_run_card_records_tokenizer_provenance(artifact):
    assert artifact["run_card"]["tokenizer"] == {
        "kind": "byte", "path": None, "sha256": None, "vocab_size": 256,
    }


@requires_torch
def test_real_core_checks_the_tokenizer_vocab(monkeypatch, bundle, tmp_path):
    bpe_path = tmp_path / "tokenizer.json"
    bpe_path.write_text(json.dumps(_tiny_bpe_tokenizer_json()), encoding="utf-8")
    spec = runner.CoreSpec(
        kind="real", model_dir=str(tmp_path), tokenizer_json=str(bpe_path)
    )
    monkeypatch.setattr(
        runner.pretrained.PretrainedCore, "from_pretrained",
        staticmethod(lambda model_dir: bundle.core),
    )
    with pytest.raises(ValueError, match="tokenizer vocab"):
        runner.make_core_bundle(spec)

    config = runner.pretrained.PretrainedConfig.from_dict(
        {**runner.FAKE_CORE_CONFIG, "vocab_size": 263}
    )
    matched = runner.pretrained.PretrainedCore(config)
    monkeypatch.setattr(
        runner.pretrained.PretrainedCore, "from_pretrained",
        staticmethod(lambda model_dir: matched),
    )
    core_bundle = runner.make_core_bundle(spec)
    assert core_bundle.source == "real"
    assert core_bundle.tokenizer.provenance()["kind"] == "hf-bpe"
    assert core_bundle.vocab_size == 263
