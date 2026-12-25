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

    def fake(cfg, data, ids_cache=None):
        calls.append(
            {
                "steps": cfg.steps,
                "resume": cfg.resume,
                "resume_from": cfg.resume_from,
                "batch_size": cfg.batch_size,
                "extras": dict(cfg.extras),
                "ids_cache": ids_cache,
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
        # the real trainer writes metrics_<arm>.json before returning; the
        # runner must copy it under the step name before the next segment
        # overwrites it.
        (run_dir / "metrics_window.json").write_text(
            json.dumps({"arm": "window", "step": cfg.steps}), encoding="utf-8"
        )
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
    # the early safety checkpoint leads the 2,500-step grid
    assert recipe["promotion_steps"][:3] == [1_000, 2_500, 5_000]
    assert recipe["promote_every"] == 2_500
    assert recipe["early_step"] == 1_000
    trainer = recipe["pretrain"]
    assert trainer["arm"] == "window"
    assert trainer["batch_size"] == 8
    assert trainer["extras"]["val_fraction"] == 0.01
    assert trainer["extras"]["promote_every"] == 2_500
    assert trainer["extras"]["n_heads"] == 8
    assert trainer["extras"]["eval_batch"] == 16
    assert trainer["extras"]["eval_max_windows"] == 4096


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


def test_early_step_and_promotion_interval_enter_the_prereg_hash():
    corpus = {"manifest_sha256": None, "n_files": None, "total_bytes": None}
    payload = phase3.prereg_payload(phase3.Phase3Config(), corpus)
    assert payload["budget"]["promote_every"] == 2_500
    assert payload["budget"]["early_step"] == 1_000
    default = phase3.config_hash(phase3.Phase3Config(), corpus)
    assert phase3.config_hash(phase3.Phase3Config(early_step=500), corpus) != default
    assert phase3.config_hash(phase3.Phase3Config(promote_every=5_000), corpus) != default


def test_reclaim_policy_is_hash_pinned():
    corpus = {"manifest_sha256": None, "n_files": None, "total_bytes": None}
    payload = phase3.prereg_payload(phase3.Phase3Config(), corpus)
    reclaim = payload["reclaim"]
    assert reclaim["max_auto_relaunches"] == 2
    assert reclaim["allowed_only_if"] == {
        "balance_cu_gt": 42.5,
        "cumulative_phase3_spend_cu_lt": 14.0,
        "phase3_spend_already_incurred_cu": 0.79,
        "verified_hub_checkpoint_min_step": 1_000,
    }
    assert reclaim["hub_repo"] == "bakali1/tmt3-check-points"
    assert reclaim["never_restart_from_step"] == 0
    assert "never from step 0" in reclaim["policy"]
    # part of the pre-registered payload: dropping it changes the config hash
    without = {key: value for key, value in payload.items() if key != "reclaim"}
    assert hash_payload(without) != hash_payload(payload)


# ---------------------------------------------------------------------------
# torch.compile (--compile): prereg hash, trainer passthrough, artefact mode
# ---------------------------------------------------------------------------
def test_compile_enters_the_prereg_payload_and_changes_the_hash():
    corpus = {"manifest_sha256": None, "n_files": None, "total_bytes": None}
    off_cfg = phase3.Phase3Config()
    on_cfg = phase3.Phase3Config(torch_compile=True)
    off = phase3.prereg_payload(off_cfg, corpus)
    on = phase3.prereg_payload(on_cfg, corpus)
    assert off["compile"] == {"torch_compile": False, "mode": "default"}
    assert on["compile"] == {"torch_compile": True, "mode": "default"}
    assert hash_payload(off) != hash_payload(on)
    assert phase3.config_hash(off_cfg, corpus) != phase3.config_hash(on_cfg, corpus)


def test_compile_reaches_the_trainer_and_the_artifact_mode():
    off = phase3.Phase3Config()
    on = phase3.Phase3Config(torch_compile=True)
    assert phase3.pretrain_config(off, steps=10).extras["torch_compile"] is False
    assert phase3.pretrain_config(on, steps=10).extras["torch_compile"] is True
    assert phase3.scaffold_artifact(off)["mode"]["torch_compile"] is False
    assert phase3.scaffold_artifact(on)["mode"] == {
        "torch_compile": True,
        "label": "compiled",
        "compile_mode": "default",
        "note": (
            "torch.compile in the default mode (no max-autotune); off by "
            "default and part of the prereg payload/config hash"
        ),
    }


def test_compile_is_allowed_with_fp16_amp_and_off_by_default(capsys):
    phase3.Phase3Config(torch_compile=True, precision="fp16-amp").validate()
    phase3.Phase3Config().validate()  # default OFF
    with pytest.raises(phase3.Phase3Error, match="bool"):
        phase3.Phase3Config(torch_compile="yes").validate()
    assert phase3.main(["--dry-run", "--compile", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["prereg"]["compile"]["torch_compile"] is True
    assert payload["resolved"]["pretrain"]["extras"]["torch_compile"] is True
    assert phase3.main(["--dry-run"]) == 0
    assert "compile False" in capsys.readouterr().out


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


def test_resume_step_constant_derives_from_the_phase_b_measurement():
    assert phase3.RESUME_STEP_TOK_PER_S == 27_806.89
    assert phase3.RESUME_SECONDS_PER_STEP == pytest.approx(8192 / 27_806.89)
    assert phase3.RESUME_SECONDS_PER_STEP == pytest.approx(0.294603, abs=1e-6)


def test_guard_prices_only_the_remaining_steps_when_resuming_from_the_hub(
    tmp_path, hub_dir, monkeypatch
):
    """A --resume-from-hub relaunch from step 10,000 costs ~4.18 h, not 11 h."""
    monkeypatch.setenv(hub.REMOTE_ENV, "hf")
    path, manifest = _hub_checkpoint(tmp_path, 10_000)
    remote = FakeRemote([manifest], {manifest.sha256: path})
    cfg = phase3.Phase3Config(
        resume_from_hub=True,
        run_dir=tmp_path / "run",
        colab_balance_cu=54.63,  # refused as 54.63 - 14.52 < 41 before the fix
    )

    report = phase3.guard_report(cfg, remote=remote)

    assert report["resume_requested"] is True
    assert report["start_step"] == 10_000
    assert report["remaining_steps"] == 61_035 - 10_000
    assert report["projected_hours"] == pytest.approx(4.18, abs=0.01)
    assert report["projected_spend_cu"] == pytest.approx(5.51, abs=0.02)
    assert report["projected_balance_cu"] == pytest.approx(49.12, abs=0.02)
    assert report["ok"] is True
    assert phase3.check_guards(cfg, remote=remote)["ok"] is True


def test_guard_prices_a_local_resume_from_the_checkpoint_step(tmp_path, hub_dir):
    path = tmp_path / "run" / "checkpoints" / "window-step010000.npz"
    _make_checkpoint(path, 10_000)
    report = phase3.guard_report(
        phase3.Phase3Config(resume_from=str(path), colab_balance_cu=54.63)
    )
    assert report["start_step"] == 10_000
    assert report["remaining_steps"] == 61_035 - 10_000
    assert report["projected_spend_cu"] == pytest.approx(5.51, abs=0.02)


def test_guard_without_a_resume_keeps_the_full_cap_projection():
    report = phase3.guard_report(phase3.Phase3Config(colab_balance_cu=58.36))
    assert report["resume_requested"] is False
    assert report["start_step"] is None
    assert report["remaining_steps"] is None
    assert report["projected_hours"] == 11.0
    assert report["projected_spend_cu"] == pytest.approx(14.52)
    assert report["projected_balance_cu"] == pytest.approx(43.84)


def test_guard_falls_back_to_the_full_cap_when_the_resume_step_is_unresolved(
    tmp_path, hub_dir, monkeypatch
):
    monkeypatch.setenv(hub.REMOTE_ENV, "hf")

    def fallback(cfg, **kwargs):
        report = phase3.guard_report(cfg, **kwargs)
        assert report["resume_requested"] is True
        assert report["start_step"] is None
        assert report["remaining_steps"] is None
        assert report["projected_hours"] == 11.0
        assert report["projected_spend_cu"] == pytest.approx(14.52)
        return report

    # no Phase 3 tag on the remote: never assume a resume point
    fallback(
        phase3.Phase3Config(resume_from_hub=True, colab_balance_cu=58.36),
        remote=FakeRemote([]),
    )

    # a hub error is the same fallback
    class _BrokenRemote:
        def list_tags(self):
            raise hub.HubError("offline")

    fallback(
        phase3.Phase3Config(resume_from_hub=True, colab_balance_cu=58.36),
        remote=_BrokenRemote(),
    )

    # an unreadable --resume-from checkpoint is the same fallback
    bogus = tmp_path / "bogus.npz"
    bogus.write_bytes(b"not a checkpoint")
    fallback(phase3.Phase3Config(resume_from=str(bogus), colab_balance_cu=58.36))


def test_guard_still_refuses_a_resume_when_the_balance_is_below_the_floor(
    tmp_path, hub_dir
):
    path = tmp_path / "run" / "checkpoints" / "window-step010000.npz"
    _make_checkpoint(path, 10_000)
    cfg = phase3.Phase3Config(resume_from=str(path), colab_balance_cu=44.0)
    report = phase3.guard_report(cfg)
    assert report["start_step"] == 10_000
    assert report["projected_balance_cu"] == pytest.approx(38.49, abs=0.02)
    assert report["ok"] is False
    assert "abort floor" in report["reason"]
    with pytest.raises(phase3.Phase3Error, match="abort floor"):
        phase3.check_guards(cfg)
    # a balance at/below the floor itself is refused too
    assert phase3.guard_report(
        phase3.Phase3Config(resume_from=str(path), colab_balance_cu=40.0)
    )["ok"] is False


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
#: The exact default promotion boundaries for the 500M-token run (61,035 steps).
DEFAULT_PROMOTIONS = [
    1_000, 2_500, 5_000, 7_500, 10_000, 12_208, 12_500, 15_000, 17_500,
    20_000, 22_500, 25_000, 27_500, 30_000, 32_500, 35_000, 37_500, 40_000,
    42_500, 45_000, 47_500, 50_000, 52_500, 55_000, 57_500, 60_000, 61_035,
]


def test_default_promotion_schedule_is_exact():
    assert phase3.DEFAULT_PROMOTE_EVERY == 2_500
    assert phase3.DEFAULT_EARLY_STEP == 1_000
    boundaries = phase3.promotion_steps(61_035, 2_500, 12_208)
    assert boundaries == DEFAULT_PROMOTIONS
    assert len(boundaries) == 27
    assert boundaries.count(12_208) == 1  # milestone: no duplicate
    assert boundaries.count(61_035) == 1  # final: no duplicate
    assert boundaries[0] == 1_000  # early safety checkpoint


def test_milestone_and_promotion_schedule():
    assert phase3.milestone_step(100_000_000) == 12_208
    assert phase3.milestone_step(0) is None
    assert phase3.promotion_steps(10, 5, 5) == [5, 10]
    assert phase3.promotion_steps(10, 5, None, start_step=7) == [10]
    # early step is configurable and 0/None disables it
    assert phase3.promotion_steps(10_000, 2_500, None, early_step=None) == [
        2_500, 5_000, 7_500, 10_000
    ]
    assert phase3.promotion_steps(10_000, 2_500, None, early_step=0) == [
        2_500, 5_000, 7_500, 10_000
    ]
    assert phase3.promotion_steps(10_000, 2_500, None, early_step=500)[0] == 500


def test_promotion_schedule_resumes_from_any_start_step():
    for start in (0, 1_000, 2_500, 12_208, 25_001, 60_000):
        resumed = phase3.promotion_steps(61_035, 2_500, 12_208, start)
        # never re-adds a boundary at or before the resumed step
        assert all(step > start for step in resumed)
        assert resumed == [step for step in DEFAULT_PROMOTIONS if step > start]
        assert resumed[-1] == 61_035
    # a start past the milestone does not re-run it
    assert 12_208 not in phase3.promotion_steps(61_035, 2_500, 12_208, 12_208)


def test_probes_remain_milestone_and_final_only_on_the_default_schedule():
    cfg = phase3.Phase3Config(eval_probes=True)
    probed = [step for step in DEFAULT_PROMOTIONS if phase3.probe_promotion(cfg, step)]
    assert probed == [12_208, 61_035]
    # the early step-1,000 checkpoint is probe-SKIPPED like every intermediate
    assert phase3.probe_promotion(cfg, 1_000) is False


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
    # the corpus is loaded ONCE and the same uint8 ids object is reused
    assert calls[0]["ids_cache"] is calls[1]["ids_cache"]
    assert calls[0]["ids_cache"].dtype == np.uint8
    assert calls[0]["ids_cache"].size == 6600  # a.txt + b.txt, manifest excluded
    assert [record["step"] for record in artifact["promotions"]] == [2, 4]

    # per-promotion artefacts: never one overwritten file (the consolidated
    # results/phase3-window.json stays the final artefact)
    for step in (2, 4):
        per_step = json.loads(
            (tmp_path / f"phase3-window-step{step}.json").read_text()
        )
        assert per_step["step"] == step
        assert per_step["promotion"]["step"] == step
        assert per_step["trainer_metrics"]["steps"] == step
        copied = tmp_path / "run" / f"metrics_window-step{step:06d}.json"
        assert json.loads(copied.read_text()) == {"arm": "window", "step": step}
        assert artifact["promotions"][step // 2 - 1]["trainer_metrics_path"] == str(copied)
    assert out.is_file()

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
    assert first["checkpoint_bytes"] == first["manifest"]["size_bytes"] > 0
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
# memory-safe corpus load, eval schedule and per-promotion artefacts
# ---------------------------------------------------------------------------
def test_val_fraction_default_is_one_percent():
    assert phase3.DEFAULT_VAL_FRACTION == 0.01
    cfg = phase3.Phase3Config()
    assert cfg.val_fraction == 0.01
    assert phase3.pretrain_config(cfg, steps=10).extras["val_fraction"] == 0.01
    assert phase3.prereg_payload(cfg, {})["budget"]["val_fraction"] == 0.01


def test_artifact_records_which_numbers_are_in_and_out_of_domain():
    artifact = phase3.scaffold_artifact(phase3.Phase3Config())
    semantics = artifact["eval_semantics"]
    assert semantics["internal_val"]["domain"] == "IN-DOMAIN"
    assert semantics["external_probes"]["domain"] == "OUT-OF-DOMAIN"
    assert "not be compared" in semantics["comparability"]
    assert artifact["recipe"]["val_windows_note"].startswith("val_fraction 0.01")


def test_probe_schedule_is_milestone_and_final_only():
    cfg = phase3.Phase3Config(
        tokens=6 * 8192, milestone_tokens=2 * 8192, eval_probes=True
    )
    assert cfg.milestone_step == 2
    assert phase3.probe_promotion(cfg, 2) is True
    assert phase3.probe_promotion(cfg, 4) is False  # intermediate: no probes
    assert phase3.probe_promotion(cfg, 6) is True  # final
    assert phase3.probe_promotion(phase3.Phase3Config(), 61_035) is False  # off
    assert phase3.probe_promotion(phase3.Phase3Config(eval_probes=True), 61_035) is True


def test_probes_run_only_at_the_milestone_and_final(corpus, hub_dir, tmp_path, monkeypatch):
    scored: list[int] = []
    monkeypatch.setattr(phase3.pretrain, "train_arm", _fake_train_arm([]))

    def fake_eval(cfg, segment, checkpoint, probe_sets, *, data_files=()):
        scored.append(segment.steps)
        return {"status": "MEASURED", "sets": {"eval": {"bpb": 1.0}}}

    monkeypatch.setattr(phase3, "evaluate_promotion", fake_eval)
    cfg = phase3.Phase3Config(
        tokens=6 * 8192,
        promote_every=2,
        milestone_tokens=2 * 8192,
        eval_probes=True,
        data=(str(corpus),),
        run_dir=tmp_path / "run",
        out=tmp_path / "artifact.json",
    )
    artifact = phase3.run_phase3(cfg)
    statuses = {
        record["step"]: record["external_eval"]["status"]
        for record in artifact["promotions"]
    }
    assert statuses == {2: "MEASURED", 4: "SKIPPED", 6: "MEASURED"}
    assert scored == [2, 6]  # the CE ruler never runs at the intermediate promotion
    assert artifact["external_eval_schedule"]["promotion_steps"] == [2, 6]


# ---------------------------------------------------------------------------
# disk hygiene: keep-set and verified pruning
# ---------------------------------------------------------------------------
def _make_checkpoint(path, step, *, best_bpb=None, push=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {} if best_bpb is None else {"best_bpb": best_bpb}
    hub.save_checkpoint(
        path,
        params={"w": np.ones(2)},
        optimizer={"w.m": np.zeros(2)},
        rng=np.random.default_rng(step),
        stream_pos=step,
        step=step,
        extra_state=extra,
    )
    return hub.push(path, tag=path.stem) if push else None


def test_keep_set_protects_latest_milestone_best_and_final(tmp_path):
    paths = {
        step: tmp_path / "checkpoints" / f"window-step{step:06d}.npz"
        for step in (2, 4, 6, 8, 10)
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    keep = phase3.checkpoint_keep_set(
        paths.values(),
        latest=paths[10],
        best_val=paths[6],
        milestone_step=4,
        final_step=None,
    )
    assert keep == {paths[10], paths[6], paths[4]}

    plan = phase3.plan_prune(sorted(paths.values()), keep)
    assert plan["keep"] == [paths[4], paths[6], paths[10]]
    assert plan["prune"] == [paths[2], paths[8]]
    # the resume point survives even when it is the only role it carries
    assert phase3.checkpoint_keep_set(paths.values(), latest=paths[10]) == {paths[10]}


def test_best_val_checkpoint_is_the_earliest_global_minimum(tmp_path, hub_dir):
    run = tmp_path / "run"
    for step, value in ((2, 1.0), (4, 0.5), (6, 0.5), (8, 0.7)):
        _make_checkpoint(run / "checkpoints" / f"window-step{step:06d}.npz", step,
                         best_bpb=value)
    assert phase3.best_val_checkpoint(run).name == "window-step000004.npz"


def test_prune_deletes_only_hub_verified_superseded_checkpoints(tmp_path, hub_dir):
    run = tmp_path / "run"
    paths = {}
    for step in (2, 4, 6):
        path = run / "checkpoints" / f"window-step{step:06d}.npz"
        _make_checkpoint(path, step)
        paths[step] = path
    unverified = run / "checkpoints" / "window-step000008.npz"
    unverified.write_bytes(b"not a checkpoint")  # no hub manifest: never deleted
    size = paths[4].stat().st_size

    report = phase3.prune_checkpoints(run, keep={paths[2], paths[6]})

    assert [Path(item["path"]) for item in report["removed"]] == [paths[4]]
    assert report["bytes_freed"] == size
    assert not paths[4].exists()
    assert paths[2].exists() and paths[6].exists() and unverified.exists()
    assert [item["path"] for item in report["skipped"]] == [str(unverified)]

    dry = phase3.prune_checkpoints(run, keep={paths[6]}, dry_run=True)
    assert [Path(item["path"]) for item in dry["removed"]] == [paths[2]]
    assert paths[2].exists()  # dry run never deletes


def test_prune_with_sync_requires_a_synced_digest_and_local_hub_bytes(tmp_path, hub_dir):
    run = tmp_path / "run"
    paths, manifests = {}, {}
    for step in (2, 4, 6, 8):
        path = run / "checkpoints" / f"window-step{step:06d}.npz"
        manifests[step] = _make_checkpoint(path, step)
        paths[step] = path
    # 6 and 8 are SYNCED; 2 is still PENDING and 4 is HELD (their digests are
    # absent from the synced set). 8's local hub blob is gone, so even a SYNCED
    # digest must be kept until the local bytes verify.
    hub.blob_path(manifests[8].sha256).unlink()

    report = phase3.prune_checkpoints(
        run,
        keep=set(),
        require_synced=True,
        synced_sha256={manifests[6].sha256, manifests[8].sha256},
    )

    assert [Path(item["path"]) for item in report["removed"]] == [paths[6]]
    assert not paths[6].exists()
    assert paths[2].exists() and paths[4].exists() and paths[8].exists()
    reasons = {item["path"]: item["reason"] for item in report["skipped"]}
    assert "not SYNCED" in reasons[str(paths[2])]
    assert "not SYNCED" in reasons[str(paths[4])]
    assert "hub bytes" in reasons[str(paths[8])]
    assert report["require_synced"] is True


def test_prune_now_passes_the_synced_queue_digests(
    corpus, hub_dir, tmp_path, monkeypatch
):
    from tmt3.consolidate import sync
    from tmt3.train import sync_hook as hook_module

    sentinel = "ab" * 32
    calls = []
    real_prune = phase3.prune_checkpoints

    def spy(run_dir, *, keep, dry_run=False, require_synced=False, synced_sha256=None):
        calls.append(
            {
                "require_synced": require_synced,
                "synced": None if synced_sha256 is None else set(synced_sha256),
            }
        )
        return real_prune(
            run_dir,
            keep=keep,
            dry_run=dry_run,
            require_synced=require_synced,
            synced_sha256=synced_sha256,
        )

    monkeypatch.setattr(phase3, "prune_checkpoints", spy)
    monkeypatch.setattr(phase3.pretrain, "train_arm", _fake_train_arm([]))
    hook = hook_module.SyncHook(
        sync.SyncQueue(tmp_path / "queue.jsonl", policy=sync.SyncPolicy.pretraining()),
        None,
    )

    class _Synced:
        sha256 = sentinel

    monkeypatch.setattr(hook.queue, "synced", lambda: [_Synced()])
    monkeypatch.setattr(phase3, "open_phase3_sync_hook", lambda cfg: hook)
    cfg = phase3.Phase3Config(
        tokens=2 * 8192,
        promote_every=1,
        data=(str(corpus),),
        run_dir=tmp_path / "run",
        out=tmp_path / "artifact.json",
        sync=True,
    )
    phase3.run_phase3(cfg)

    assert calls
    assert all(call["require_synced"] is True for call in calls)
    assert all(call["synced"] == {sentinel} for call in calls)


# ---------------------------------------------------------------------------
# resume from the HF mirror (Phase 3 namespace only)
# ---------------------------------------------------------------------------
class FakeRemote:
    """The slice of the HF remote resume-from-hub uses, in memory."""

    def __init__(self, manifests, blobs=None, corrupt=()):
        self.manifests = {manifest.tag: manifest for manifest in manifests}
        self.blobs = dict(blobs or {})
        self.corrupt = set(corrupt)
        self.downloaded: list[str] = []

    def list_tags(self):
        return sorted(self.manifests)

    def remote_sha256(self, tag):
        manifest = self.manifests.get(tag)
        return None if manifest is None else manifest.sha256

    def download_manifest(self, sha256):
        for manifest in self.manifests.values():
            if manifest.sha256 == sha256:
                return manifest
        raise hub.ManifestNotFoundError(sha256)

    def download_blob(self, sha256, *, hub_dir=None):
        self.downloaded.append(sha256)
        if sha256 in self.corrupt:
            raise hub.HubCorruptionError(f"remote blob {sha256[:12]} is corrupt")
        dest = hub.blob_path(sha256, hub_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(Path(self.blobs[sha256]).read_bytes())
        return dest


def _hub_checkpoint(tmp_path, step, *, tag=None):
    path = tmp_path / f"ck{step}.npz"
    manifest = _make_checkpoint(path, step, push=False)
    manifest = hub.push(path, tag=tag or f"phase3-window-step{step:06d}")
    return path, manifest


def test_resume_from_hub_pulls_the_newest_phase3_checkpoint(tmp_path, hub_dir, monkeypatch):
    monkeypatch.setenv(hub.REMOTE_ENV, "hf")
    smoke_path, smoke = _hub_checkpoint(tmp_path, 99, tag="window-step000099")
    old_path, old = _hub_checkpoint(tmp_path, 2, tag="phase3-window-step000002")
    new_path, new = _hub_checkpoint(tmp_path, 4, tag="phase3-window-final-step000004")
    remote = FakeRemote(
        [smoke, old, new],
        {smoke.sha256: smoke_path, old.sha256: old_path, new.sha256: new_path},
    )
    run = tmp_path / "run"

    got = phase3.resume_from_hub(run, remote=remote)

    assert got == run / "checkpoints" / f"{new.tag}.npz"
    assert hub.verify(got, new)
    assert remote.downloaded[0] == new.sha256  # newest Phase 3 first, no smoke


def test_resume_from_hub_requires_the_hf_remote(tmp_path, hub_dir, monkeypatch):
    path, manifest = _hub_checkpoint(tmp_path, 2)
    remote = FakeRemote([manifest], {manifest.sha256: path})
    monkeypatch.setenv(hub.REMOTE_ENV, "local")
    with pytest.raises(phase3.Phase3Error, match="TMT_HUB_REMOTE"):
        phase3.resume_from_hub(tmp_path / "run", remote=remote)


def test_resume_from_hub_never_uses_smoke_tags(tmp_path, hub_dir, monkeypatch):
    monkeypatch.setenv(hub.REMOTE_ENV, "hf")
    smoke_path, smoke = _hub_checkpoint(tmp_path, 7, tag="smoke-step000007")
    remote = FakeRemote([smoke], {smoke.sha256: smoke_path})
    with pytest.raises(phase3.Phase3Error, match="no Phase 3 checkpoint"):
        phase3.resume_from_hub(tmp_path / "run", remote=remote)


def test_resume_from_hub_skips_a_corrupt_newest_and_uses_the_next(
    tmp_path, hub_dir, monkeypatch
):
    monkeypatch.setenv(hub.REMOTE_ENV, "hf")
    old_path, old = _hub_checkpoint(tmp_path, 2, tag="phase3-window-step000002")
    new_path, new = _hub_checkpoint(tmp_path, 4, tag="phase3-window-final-step000004")
    remote = FakeRemote(
        [old, new],
        {old.sha256: old_path, new.sha256: new_path},
        corrupt={new.sha256},
    )
    got = phase3.resume_from_hub(tmp_path / "run", remote=remote)
    assert got == tmp_path / "run" / "checkpoints" / f"{old.tag}.npz"
    assert hub.verify(got, old)


def test_start_checkpoint_pulls_from_hub_first(tmp_path, monkeypatch):
    pulled = tmp_path / "run" / "checkpoints" / "phase3-window-step000002.npz"
    monkeypatch.setattr(phase3, "resume_from_hub", lambda run_dir: pulled)
    cfg = phase3.Phase3Config(resume_from_hub=True, run_dir=tmp_path / "run")
    assert phase3.start_checkpoint(cfg) == pulled
    with pytest.raises(phase3.Phase3Error, match="mutually exclusive"):
        phase3.Phase3Config(
            resume_from="local.npz", resume_from_hub=True
        ).validate()
    with pytest.raises(SystemExit) as excinfo:
        phase3.main(["--dry-run", "--resume-from", "a.npz", "--resume-from-hub"])
    assert excinfo.value.code == 2


def test_promotions_enqueue_under_the_phase3_namespace(
    corpus, hub_dir, tmp_path, monkeypatch
):
    from tmt3.consolidate import sync
    from tmt3.train import sync_hook as hook_module

    monkeypatch.setattr(phase3.pretrain, "train_arm", _fake_train_arm([]))
    hook = hook_module.SyncHook(
        sync.SyncQueue(tmp_path / "queue.jsonl", policy=sync.SyncPolicy.pretraining()),
        None,
    )
    monkeypatch.setattr(phase3, "open_phase3_sync_hook", lambda cfg: hook)
    cfg = phase3.Phase3Config(
        tokens=4 * 8192,
        promote_every=2,
        data=(str(corpus),),
        run_dir=tmp_path / "run",
        out=tmp_path / "artifact.json",
        sync=True,
    )
    artifact = phase3.run_phase3(cfg)

    tags = [entry.tag for entry in hook.queue.entries()]
    assert tags == [
        "phase3-window-final-step000002",
        "phase3-window-final-step000004",
    ]
    assert all(tag.startswith(phase3.PHASE3_HUB_PREFIX) for tag in tags)
    assert artifact["promotions"][0]["sync"]["hub_tag"] == tags[0]


# ---------------------------------------------------------------------------
# bounded n-gram baseline sample (evaluation only)
# ---------------------------------------------------------------------------
def test_corpus_sample_is_bounded_deterministic_and_spans_shards(tmp_path):
    files = []
    for name, size in (("a.bin", 10_000), ("b.bin", 50), ("c.bin", 20_000)):
        path = tmp_path / name
        path.write_bytes(bytes(range(256)) * (size // 256) + bytes(size % 256))
        files.append(path)

    assert phase3.NGRAM_TRAIN_BYTES == 1_048_576
    sample = phase3.corpus_sample(files, limit_bytes=6_000)
    assert sample == phase3.corpus_sample(files, limit_bytes=6_000)  # deterministic
    assert len(sample) == 6_000  # bounded
    # every shard contributes: 2,000-byte prefixes, the short shard's 50 bytes,
    # and the shortfall filled from the first shard's later bytes (a shard's
    # sampled bytes stay contiguous)
    a, b, c = (path.read_bytes() for path in files)
    assert sample == a[:3_950] + b + c[:2_000]
    # a limit past the corpus returns the whole corpus, nothing more
    assert phase3.corpus_sample(files, limit_bytes=10**9) == b"".join(
        path.read_bytes() for path in files
    )
    assert phase3.corpus_sample([]) == b""
    assert phase3.corpus_sample(files, limit_bytes=0) == b""


def test_evaluate_probe_set_records_full_guard_and_bounded_ngram(tmp_path, monkeypatch):
    probe = tmp_path / "eval"
    probe.mkdir()
    (probe / "p.txt").write_bytes(b"probe bytes")
    corpus = [tmp_path / "c0.bin", tmp_path / "c1.bin"]
    corpus[0].write_bytes(b"a" * 700_000)
    corpus[1].write_bytes(b"b" * 700_000)
    seen: dict = {}

    class FakeDevice:
        type = "cpu"

    class FakeParam:
        device = FakeDevice()

    class FakeModel:
        def parameters(self):
            yield FakeParam()

    class FakeAdapter:
        def __init__(self, model, **kwargs):
            pass

    def fake_evaluate(adapter, slices, *, train_data=None, ngram_train=None):
        seen.update(train_data=train_data, ngram_train=ngram_train)
        return phase3.ce_ruler.CEResult(
            nats_per_byte=1.0,
            se=0.1,
            per_domain={"p.txt": 1.0},
            ngram_baseline={"p.txt": 1.0},
            n_slices=3,
            n_bytes=60_000,
        )

    monkeypatch.setattr(phase3, "ArmLogprobs", FakeAdapter)
    monkeypatch.setattr(phase3.ce_ruler, "evaluate_ce", fake_evaluate)

    result = phase3.evaluate_probe_set(
        phase3.Phase3Config(), FakeModel(), str(probe), data_files=corpus
    )
    assert result["status"] == "MEASURED"
    assert result["overlap_guard"] is True
    assert result["overlap_guard_bytes"] == 1_400_000
    assert result["ngram_train_bytes"] == phase3.NGRAM_TRAIN_BYTES
    assert len(seen["train_data"]) == 1_400_000  # the guard sees the full corpus
    assert len(seen["ngram_train"]) == phase3.NGRAM_TRAIN_BYTES  # the baseline does not

    # no corpus files: both are None and the guard is honestly off
    seen.clear()
    result = phase3.evaluate_probe_set(
        phase3.Phase3Config(), FakeModel(), str(probe)
    )
    assert result["overlap_guard"] is False
    assert result["overlap_guard_bytes"] is None
    assert result["ngram_train_bytes"] is None
    assert seen == {"train_data": None, "ngram_train": None}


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


# ---------------------------------------------------------------------------
# Path 3 backbone bake-off presets (tmt0-50m, hybrid-49m, stop/resume, hub prune)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "preset,expected_arm,expected_d,expected_ff,expected_hd,expected_kernel,expected_params",
    [
        ("window", "window", 640, 1280, 80, None, 49_362_560),
        ("tmt0-50m", "tmt0", 768, 1536, 96, None, 49_788_672),
        ("hybrid-49m", "hybrid", 640, 1280, 80, "reference", 49_431_824),
    ],
)
@requires_torch
def test_bakeoff_presets_exact_param_counts_and_isolated_paths(
    preset,
    expected_arm,
    expected_d,
    expected_ff,
    expected_hd,
    expected_kernel,
    expected_params,
    capsys,
):
    assert phase3.main(["--dry-run", "--preset", preset, "--compile", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    pt = payload["resolved"]["pretrain"]
    assert pt["arm"] == expected_arm
    assert pt["d_model"] == expected_d
    assert pt["d_ff"] == expected_ff
    assert pt["extras"]["n_heads"] == 8
    assert pt["d_model"] // pt["extras"]["n_heads"] == expected_hd
    assert pt["extras"].get("delta_kernel") == expected_kernel
    cfg = pretrain.PretrainConfig(
        arm=pt["arm"],
        d_model=pt["d_model"],
        n_layers=pt["n_layers"],
        d_ff=pt["d_ff"],
        window=pt["window"],
        chunk=pt["chunk"],
        vocab=pt["vocab"],
        seq_len=pt["seq_len"],
        extras=pt["extras"],
    )
    model = pretrain.ArmModel(cfg)
    assert sum(p.numel() for p in model.parameters()) == expected_params
    if preset != "window":
        assert "path3_bakeoff" in pt["out_dir"]
        assert preset in pt["out_dir"]
        assert payload["prereg"]["run_name"] == f"phase3-{preset}"
    else:
        assert payload["prereg"]["run_name"] == "phase3-window-8x80"
        assert "delta_kernel" not in payload["prereg"]["substrate"]


def test_hybrid_preset_rejects_fla_and_window_prereg_unchanged(corpus):
    _, prov = phase3.resolve_data([str(corpus)])
    identity = phase3.corpus_identity(prov)
    w_cfg = phase3.Phase3Config(data=(str(corpus),), torch_compile=True, eval_probes=True)
    t_spec = phase3.PRESETS["tmt0-50m"]
    t_cfg = phase3.Phase3Config(
        preset="tmt0-50m",
        **t_spec["substrate"],
        delta_kernel=t_spec["delta_kernel"],
        data=(str(corpus),),
        torch_compile=True,
        eval_probes=True,
    )
    h_spec = phase3.PRESETS["hybrid-49m"]
    h_cfg = phase3.Phase3Config(
        preset="hybrid-49m",
        **h_spec["substrate"],
        delta_kernel="reference",
        data=(str(corpus),),
        torch_compile=True,
        eval_probes=True,
    )
    w_cfg.validate()
    t_cfg.validate()
    h_cfg.validate()
    assert len({
        phase3.config_hash(w_cfg, identity),
        phase3.config_hash(t_cfg, identity),
        phase3.config_hash(h_cfg, identity),
    }) == 3
    with pytest.raises(phase3.Phase3Error, match="delta_kernel"):
        phase3.Phase3Config(
            preset="hybrid-49m",
            **h_spec["substrate"],
            delta_kernel="fla",
        ).validate()
    # window refuses fp32 unless --max-steps smoke is explicitly set
    with pytest.raises(phase3.Phase3Error, match="precision"):
        phase3.Phase3Config(precision="fp32").validate()
    phase3.Phase3Config(
        preset="tmt0-50m",
        **t_spec["substrate"],
        precision="fp32",
        batch_size=2,
        grad_accum=4,
        max_steps=1,
    ).validate()


def test_stop_at_step_and_resume_share_prereg_hash_and_prune_hub(
    corpus, hub_dir, tmp_path, monkeypatch
):
    calls: list[dict] = []
    monkeypatch.setattr(phase3.pretrain, "train_arm", _fake_train_arm(calls))
    monkeypatch.setattr(
        phase3,
        "evaluate_promotion",
        lambda cfg, seg, ckpt, probes, data_files=(): {"status": "MEASURED", "sets": {}},
    )
    run_dir = tmp_path / "run"
    out = tmp_path / "phase3-tmt0-50m.json"
    t_spec = phase3.PRESETS["tmt0-50m"]
    # Step 1: stop cleanly at milestone step 2 (target remains 6)
    cfg1 = phase3.Phase3Config(
        preset="tmt0-50m",
        **t_spec["substrate"],
        tokens=6 * 8192,
        promote_every=1,
        early_step=0,
        milestone_tokens=2 * 8192,
        stop_at_step=2,
        eval_probes=True,
        prune_hub=True,
        data=(str(corpus),),
        run_dir=run_dir,
        out=out,
    )
    art1 = phase3.run_phase3(cfg1)
    assert art1["status"] == "STOPPED_AT_STEP"
    assert art1["final"]["complete"] is False
    assert art1["final"]["stopped_at_step"] == 2
    assert [p["step"] for p in art1["promotions"]] == [1, 2]
    assert art1["promotions"][1]["external_eval"]["status"] == "MEASURED"
    # step 1 pruned from BOTH run_dir and hub; step 2 kept
    assert not (run_dir / "checkpoints" / "window-final-step000001.npz").exists()
    assert (run_dir / "checkpoints" / "window-final-step000002.npz").exists()
    assert len(list((hub_dir / "blobs").glob("*"))) == 1

    # Step 2: resume from exact step 2 checkpoint to target 6
    ckpt2 = str(run_dir / "checkpoints" / "window-final-step000002.npz")
    cfg2 = phase3.Phase3Config(
        preset="tmt0-50m",
        **t_spec["substrate"],
        tokens=6 * 8192,
        promote_every=1,
        early_step=0,
        milestone_tokens=2 * 8192,
        resume_from=ckpt2,
        eval_probes=True,
        prune_hub=True,
        data=(str(corpus),),
        run_dir=run_dir,
        out=out,
    )
    art2 = phase3.run_phase3(cfg2)
    assert art2["status"] == "COMPLETED"
    assert art2["final"]["complete"] is True
    assert art2["prereg"]["config_hash"] == art1["prereg"]["config_hash"]
    assert [p["step"] for p in art2["promotions"]] == [3, 4, 5, 6]
    assert art2["promotions"][-1]["external_eval"]["status"] == "MEASURED"
    # milestone (step 2) + final (step 6) survive; intermediates pruned from hub too
    kept_files = sorted(p.name for p in (run_dir / "checkpoints").glob("*.npz"))
    assert kept_files == [
        "window-final-step000002.npz",
        "window-final-step000006.npz",
    ]
    assert len(list((hub_dir / "blobs").glob("*"))) == 2


@pytest.mark.parametrize("arm", ["tmt0", "hybrid"])
@requires_torch
def test_arm_logprobs_matches_direct_forward_for_tmt0_and_hybrid(arm):
    cfg = pretrain.PretrainConfig(
        arm=arm,
        d_model=16,
        n_layers=4 if arm == "hybrid" else 2,
        d_ff=24,
        window=4,
        chunk=3,
        seq_len=8,
        batch_size=1,
        steps=1,
        precision="fp32",
        extras={"n_heads": 2, "delta_kernel": "reference"},
    )
    model = pretrain.ArmModel(cfg)
    model.eval()
    data = bytes(range(12))
    for block in (8, 4, 5):
        adapter = phase3.ArmLogprobs(model, block=block, device=torch.device("cpu"))
        got = adapter.logprobs(data)
        assert got.shape == (12, 256)
        assert np.isfinite(got[1:]).all()
        with torch.no_grad():
            for position in (1, 4, 5, 8, 9, 11):
                ids = torch.frombuffer(
                    bytearray(data[:position]), dtype=torch.uint8
                ).long()[None]
                expected = torch.log_softmax(
                    model(ids)[0, -1].float(), dim=-1
                ).numpy()
                np.testing.assert_allclose(got[position], expected, atol=1e-4)
