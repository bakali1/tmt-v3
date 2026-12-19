"""Gate for the Phase 3 window runner scaffold (tools/run_phase3.py).

CPU only and fast: no training is ever launched. The dry-run/pre-registration
paths are exercised for real, and a fake ``train_arm`` returns promotion metrics
for the artefact/segment-chaining contract. The eval adapter test runs a tiny
real ArmModel on CPU and skips with a reason when torch is absent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import run_phase3 as phase3  # noqa: E402
from tmt3 import checkpoint_hub as hub  # noqa: E402
from tmt3.config import hash_payload  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

torch = pretrain.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; set TMT_TORCH_SITE to the offline CPU build",
)


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------
@pytest.fixture()
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "a.txt").write_bytes(b"alpha " * 600)
    (root / "b.txt").write_bytes(b"beta " * 600)
    (root / "manifest.json").write_text(
        json.dumps({"files": {"a.txt": 3600, "b.txt": 2400}, "total_bytes": 6000}),
        encoding="utf-8",
    )
    return root


@pytest.fixture()
def hub_dir(tmp_path, monkeypatch):
    root = tmp_path / "hub"
    monkeypatch.setenv(hub.HUB_DIR_ENV, str(root))
    return root


def _no_training(*args, **kwargs):
    raise AssertionError("training must not be launched here")


def _fake_train_arm(calls):
    """A stand-in segment: writes a real checkpoint and returns trainer metrics."""

    def fake(cfg, data):
        calls.append(
            {
                "steps": cfg.steps,
                "resume": cfg.resume,
                "resume_from": cfg.resume_from,
                "batch_size": cfg.batch_size,
                "extras": dict(cfg.extras),
            }
        )
        run_dir = Path(cfg.out_dir)
        tag = f"window-final-step{cfg.steps:06d}"
        path = run_dir / "checkpoints" / f"{tag}.npz"
        hub.save_checkpoint(
            path,
            params={"w": np.ones((2, 2))},
            optimizer={"w.m": np.zeros((2, 2)), "w.v": np.zeros((2, 2))},
            rng=np.random.default_rng(0),
            stream_pos=cfg.steps * phase3.EFFECTIVE_BATCH_TOKENS,
            step=cfg.steps,
            extra_state={"skipped_steps": 0, "optimizer_steps": cfg.steps},
        )
        manifest = hub.push(path, tag=tag)
        return {
            "arm": "window",
            "seed": 0,
            "steps": cfg.steps,
            "tokens": cfg.steps * phase3.EFFECTIVE_BATCH_TOKENS,
            "loss": 1.5,
            "loss_tail": [1.5],
            "optimizer_steps": cfg.steps,
            "skipped_steps": 0,
            "val_loss": 1.0,
            "bpb": 1.0 + 0.001 * cfg.steps,
            "bpb_se": 0.01,
            "tok_per_s": 1234.0,
            "checkpoints": [tag],
            "final_manifest": manifest.to_dict(),
        }

    return fake


# ---------------------------------------------------------------------------
# dry run / prereg hash
# ---------------------------------------------------------------------------
def test_dry_run_is_deterministic_and_prints_the_prereg_hash(corpus, capsys):
    argv = ["--print-config-hash", "--data", str(corpus)]
    assert phase3.main(argv) == 0
    first = capsys.readouterr().out
    assert phase3.main(argv) == 0
    second = capsys.readouterr().out
    assert first == second
    cfg = phase3.Phase3Config(data=(str(corpus),))
    _, provenance = phase3.resolve_data([str(corpus)])
    expected = hash_payload(phase3.prereg_payload(cfg, phase3.corpus_identity(provenance)))
    assert expected in first


def test_dry_run_json_resolves_the_locked_recipe(corpus, capsys):
    assert phase3.main(["--dry-run", "--data", str(corpus), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    recipe = payload["resolved"]
    assert recipe["total_steps"] == 61_035
    assert recipe["trained_tokens"] == 61_035 * 8192
    # the 100M-token milestone is inserted into the 5,000-step grid
    assert recipe["promotion_steps"][:3] == [5_000, 10_000, 12_208]
    trainer = recipe["pretrain"]
    assert trainer["arm"] == "window"
    assert trainer["batch_size"] == 8
    assert trainer["extras"]["val_fraction"] == 0.001
    assert trainer["extras"]["promote_every"] == 5_000
    assert trainer["extras"]["n_heads"] == 8


def test_corpus_manifest_sha_changes_the_prereg_hash(corpus):
    cfg = phase3.Phase3Config()
    _, first = phase3.resolve_data([str(corpus)])
    first_hash = hash_payload(phase3.prereg_payload(cfg, phase3.corpus_identity(first)))
    (corpus / "manifest.json").write_text(
        json.dumps({"files": {"a.txt": 1}}), encoding="utf-8"
    )
    _, second = phase3.resolve_data([str(corpus)])
    second_hash = hash_payload(phase3.prereg_payload(cfg, phase3.corpus_identity(second)))
    assert first["manifest_sha256"] != second["manifest_sha256"]
    assert first_hash != second_hash


def test_eval_probes_enter_the_prereg_hash():
    corpus = {"manifest_sha256": None, "n_files": None, "total_bytes": None}
    off = phase3.prereg_payload(phase3.Phase3Config(), corpus)
    on = phase3.prereg_payload(phase3.Phase3Config(eval_probes=True), corpus)
    assert hash_payload(off) != hash_payload(on)


# ---------------------------------------------------------------------------
# locked substrate and batching
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "overrides",
    [
        {"arm": "hybrid"},
        {"arm": "tmt0"},
        {"d_model": 512},
        {"n_layers": 10},
        {"d_ff": 1024},
        {"window": 256},
        {"chunk": 32},
        {"n_heads": 10},
        {"head_dim": 64},
        {"vocab": "bpe8k"},
        {"seq_len": 512},
        {"precision": "fp32"},
        {"lr": 1e-3},
        {"wd": 0.0},
        {"grad_clip": 0.5},
        {"seed": 1},
    ],
)
def test_non_window_substrate_or_unlocked_value_is_rejected(overrides):
    with pytest.raises(phase3.Phase3Error):
        phase3.Phase3Config(**overrides).validate()


def test_cli_rejects_a_non_window_arm():
    with pytest.raises(SystemExit) as excinfo:
        phase3.main(["--dry-run", "--arm", "hybrid"])
    assert excinfo.value.code == 2


def test_effective_batch_stays_8192_with_grad_accumulation():
    default = phase3.Phase3Config()
    assert default.effective_batch_tokens == 8192
    assert default.total_steps == 61_035
    for micro, accum in ((8, 1), (4, 2), (2, 4), (1, 8)):
        cfg = phase3.Phase3Config(batch_size=micro, grad_accum=accum)
        cfg.validate()
        assert cfg.effective_batch_tokens == 8192
        trainer = phase3.pretrain_config(cfg, steps=10)
        assert trainer.batch_size == micro
        assert trainer.extras.get("grad_accum", 1) == accum
    # b16 x accum 4 = 65,536 tokens at seq_len 1024: rejected, never accepted silently.
    with pytest.raises(phase3.Phase3Error, match="8192"):
        phase3.Phase3Config(batch_size=16, grad_accum=4).validate()
    # a micro-batch alone (accum left at 1) halves the effective batch: rejected.
    with pytest.raises(phase3.Phase3Error, match="8192"):
        phase3.Phase3Config(batch_size=4).validate()


def test_grad_accum_is_refused_when_the_trainer_cannot_honour_it(corpus, monkeypatch):
    cfg = phase3.Phase3Config(batch_size=4, grad_accum=2, data=(str(corpus),))
    monkeypatch.setattr(phase3, "pretrain_supports_grad_accum", lambda: False)
    monkeypatch.setattr(phase3.pretrain, "train_arm", _no_training)
    with pytest.raises(phase3.Phase3Error, match="accumulation"):
        phase3.run_phase3(cfg)


# ---------------------------------------------------------------------------
# guards
# ---------------------------------------------------------------------------
def test_guard_envelope_refuses_bad_cap_or_floor():
    with pytest.raises(phase3.Phase3Error):
        phase3.Phase3Config(max_wall_hours=0).validate()
    with pytest.raises(phase3.Phase3Error):
        phase3.Phase3Config(abort_below_cu=-1).validate()

    report = phase3.guard_report(phase3.Phase3Config(colab_balance_cu=58.36))
    assert report["ok"] is True
    assert report["projected_spend_cu"] == pytest.approx(14.52)
    assert report["projected_balance_cu"] == pytest.approx(43.84)
    assert phase3.check_guards(phase3.Phase3Config(colab_balance_cu=58.36))["ok"] is True
    with pytest.raises(phase3.Phase3Error, match="abort floor"):
        phase3.check_guards(phase3.Phase3Config(colab_balance_cu=50.0))
    with pytest.raises(phase3.Phase3Error, match="abort floor"):
        phase3.check_guards(phase3.Phase3Config(colab_balance_cu=40.0))
    # no balance supplied: PENDING, never assumed to pass
    assert phase3.guard_report(phase3.Phase3Config())["ok"] is None


def test_colab_usage_parsing():
    text = "Balance: 58.36 CU\nUsage rate: 1.32 CU/hr\nActive assignments: 0"
    assert phase3.parse_colab_usage(text) == {
        "balance_cu": 58.36,
        "usage_rate_cu_per_hour": 1.32,
    }
    parsed = phase3.parse_colab_usage(json.dumps({"balance": 58.36, "usage_rate": 1.32}))
    assert parsed == {"balance_cu": 58.36, "usage_rate_cu_per_hour": 1.32}
    assert phase3.parse_colab_usage("nothing to parse") == {
        "balance_cu": None,
        "usage_rate_cu_per_hour": None,
    }


# ---------------------------------------------------------------------------
# sync gating
# ---------------------------------------------------------------------------
def test_sync_is_gated_on_the_hf_remote(tmp_path, monkeypatch):
    phase3.require_hf_remote("hf")
    with pytest.raises(phase3.Phase3Error, match="TMT_HUB_REMOTE"):
        phase3.require_hf_remote("local")

    cfg = phase3.Phase3Config(sync=True, run_dir=tmp_path / "run")
    monkeypatch.setenv("TMT_HUB_REMOTE", "local")
    with pytest.raises(phase3.Phase3Error, match="TMT_HUB_REMOTE"):
        phase3.open_phase3_sync_hook(cfg)
    assert phase3.sync_block(cfg)["would_refuse"] is True

    opened = {}

    def fake_open(run_dir, **kwargs):
        opened["run_dir"] = str(run_dir)
        return "HOOK"

    monkeypatch.setattr(phase3.sync_hook, "open_sync_hook", fake_open)
    monkeypatch.setenv("TMT_HUB_REMOTE", "hf")
    assert phase3.open_phase3_sync_hook(cfg) == "HOOK"
    assert opened["run_dir"] == str(tmp_path / "run")
    assert phase3.sync_block(cfg)["would_refuse"] is False
    assert phase3.open_phase3_sync_hook(phase3.Phase3Config(sync=False)) is None


def test_cli_sync_with_a_local_remote_refuses_before_training(corpus, tmp_path, monkeypatch):
    monkeypatch.setenv("TMT_HUB_REMOTE", "local")
    monkeypatch.setattr(phase3.pretrain, "train_arm", _no_training)
    with pytest.raises(SystemExit) as excinfo:
        phase3.main(
            [
                "--data",
                str(corpus),
                "--tokens",
                "8192",
                "--sync",
                "--run-dir",
                str(tmp_path / "run"),
                "--out",
                str(tmp_path / "artifact.json"),
            ]
        )
    assert excinfo.value.code == 2


# ---------------------------------------------------------------------------
# schedule
# ---------------------------------------------------------------------------
def test_milestone_and_promotion_schedule():
    assert phase3.milestone_step(100_000_000) == 12_208
    assert phase3.milestone_step(0) is None
    boundaries = phase3.promotion_steps(61_035, 5_000, 12_208)
    assert boundaries[0] == 5_000
    assert boundaries[-1] == 61_035
    assert boundaries.count(12_208) == 1
    # 12 promotions on the grid + the 100M milestone + final
    assert len(boundaries) == 14
    assert phase3.promotion_steps(10, 5, 5) == [5, 10]
    assert phase3.promotion_steps(10, 5, None, start_step=7) == [10]


def test_eval_probe_sets_default_and_override():
    assert phase3.Phase3Config().probe_sets == ()
    assert phase3.resolve_probe_sets(phase3.Phase3Config()) == []
    cfg = phase3.Phase3Config(eval_probes=True)
    assert phase3.resolve_probe_sets(cfg) == [("eval", "eval"), ("eval_shift", "eval_shift")]
    override = phase3.Phase3Config(
        eval_probes=True, probe_sets=(("heldout", "/tmp/x"),)
    )
    assert phase3.resolve_probe_sets(override) == [("heldout", "/tmp/x")]


# ---------------------------------------------------------------------------
# artefact
# ---------------------------------------------------------------------------
def test_artifact_schema_contains_required_keys(corpus):
    cfg = phase3.Phase3Config(data=(str(corpus),))
    artifact = phase3.scaffold_artifact(cfg)
    required = {
        "tool",
        "schema",
        "date",
        "status",
        "prereg",
        "corpus",
        "data",
        "provenance",
        "recipe",
        "guards",
        "sync",
        "design",
        "promotions",
        "milestone_100m",
        "final",
        "resume",
        "wall_clock",
    }
    assert required <= set(artifact)
    assert artifact["status"] == "DRY_RUN"
    identity = phase3.corpus_identity(artifact["data"])
    assert artifact["prereg"]["config_hash"] == phase3.config_hash(cfg, identity)
    assert artifact["corpus"]["manifest_sha256"] == artifact["data"]["manifest_sha256"]
    assert artifact["provenance"]["git_sha"]  # this repo has git history
    json.dumps(artifact)  # strict-JSON serializable


def test_fake_run_records_promotions_and_chains_resume(
    corpus, hub_dir, tmp_path, monkeypatch
):
    calls: list[dict] = []
    monkeypatch.setattr(phase3.pretrain, "train_arm", _fake_train_arm(calls))
    out = tmp_path / "phase3-window.json"
    cfg = phase3.Phase3Config(
        tokens=4 * 8192,
        promote_every=2,
        data=(str(corpus),),
        run_dir=tmp_path / "run",
        out=out,
    )
    artifact = phase3.run_phase3(cfg)

    assert calls[0]["steps"] == 2 and calls[1]["steps"] == 4
    assert calls[0]["resume_from"] is None
    assert calls[1]["resume_from"] == str(
        tmp_path / "run" / "checkpoints" / "window-final-step000002.npz"
    )
    assert calls[0]["extras"]["promote_every"] == 0  # one promotion per segment
    assert [record["step"] for record in artifact["promotions"]] == [2, 4]

    first = artifact["promotions"][0]
    for key in (
        "step",
        "tokens",
        "bpb",
        "bpb_se",
        "train_loss",
        "tok_per_s",
        "skipped_steps",
        "optimizer_state_entries",
        "external_eval",
    ):
        assert key in first
    assert first["optimizer_state_entries"] == 2  # w.m + w.v
    assert first["external_eval"]["status"] == "DISABLED"
    assert artifact["final"]["complete"] is True
    assert artifact["status"] == "COMPLETED"

    saved = json.loads(out.read_text(encoding="utf-8"))
    assert list(saved) == sorted(saved)  # sorted keys, indented JSON
    assert saved["prereg"]["config_hash"] == artifact["prereg"]["config_hash"]


def test_wall_clock_cap_stops_before_the_next_segment(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(phase3.pretrain, "train_arm", _no_training)
    cfg = phase3.Phase3Config(
        tokens=2 * 8192,
        promote_every=1,
        data=(str(corpus),),
        run_dir=tmp_path / "run",
        out=tmp_path / "artifact.json",
        max_wall_hours=11.0,
        elapsed_hours_before=11.0,
    )
    artifact = phase3.run_phase3(cfg)
    assert artifact["status"] == "STOPPED_WALL_CLOCK"
    assert artifact["promotions"] == []
    assert artifact["wall_clock"]["stopped"] is True


# ---------------------------------------------------------------------------
# external-eval adapter (tiny real model, CPU)
# ---------------------------------------------------------------------------
@requires_torch
def test_arm_logprobs_matches_a_direct_forward():
    cfg = pretrain.PretrainConfig(
        arm="window",
        d_model=16,
        n_layers=2,
        d_ff=24,
        window=4,
        chunk=2,
        seq_len=8,
        batch_size=1,
        steps=1,
        precision="fp32",
        extras={"n_heads": 2},
    )
    model = pretrain.ArmModel(cfg)
    model.eval()
    data = bytes(range(12))
    for block in (8, 4):
        adapter = phase3.ArmLogprobs(model, block=block, device=torch.device("cpu"))
        got = adapter.logprobs(data)
        assert got.shape == (12, 256)
        assert np.isfinite(got[1:]).all()
        with torch.no_grad():
            for position in (1, 5, 8, 9, 11):
                ids = torch.frombuffer(
                    bytearray(data[:position]), dtype=torch.uint8
                ).long()[None]
                expected = torch.log_softmax(
                    model(ids)[0, -1].float(), dim=-1
                ).numpy()
                np.testing.assert_allclose(got[position], expected, atol=1e-4)
