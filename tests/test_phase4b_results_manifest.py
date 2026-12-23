"""Gate tests for the tracked Phase 4b results provenance manifest.

The manifest (``docs/notes/phase4b-results-manifest.json``) is the compact,
tracked record of the frozen ``results/phase4b/`` artifacts that stay
gitignored per ADR-0018 (JSON artefacts under gitignored ``results/``) and
ADR-0016 (no corpora/weights/secrets in git).  These tests check its shape,
its ADR-0013 CE+SE discipline, and that every recorded pre-registration hash
still reproduces
from the current repo code (``tools/run_phase4b_moe.py`` + ``moe_arms``).

The real Phase 4a corpus is gitignored and usually absent, so the shared
corpus/probe identity recorded in the manifest is replayed into a
``Phase4aCorpus`` stand-in.  That isolates the data identity while still
exercising the live ``prereg_payload``/``hash_payload``/``moe_arms`` path.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT / "tools"
for _entry in (REPO_ROOT / "src", TOOLS):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import run_phase4b_moe as phase4b  # noqa: E402
from tmt3.cl import data as cl_data  # noqa: E402
from tmt3.config import hash_payload  # noqa: E402

MANIFEST_PATH = REPO_ROOT / "docs" / "notes" / "phase4b-results-manifest.json"
REFERENCE_DIR = REPO_ROOT / "runs" / "phase4b_ref"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
KINDS = {"run_result", "prereg", "prereg_hashes", "router_calibration"}
EVAL_POINTS = ("T0", "after_T1", "after_T2", "after_T3")
EVAL_SETS = (
    "T1_eval",
    "T2_eval",
    "T3_eval",
    "fw_retain_eval",
    "probes_eval",
    "probes_eval_shift",
    "synth_fact_eval",
)


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _cfg(arm: str, run_config: dict):
    argv = [
        "--arm", arm,
        "--seed", str(run_config["seed"]),
        "--device", run_config["device"],
        "--precision", run_config["precision"],
        "--batch-size", str(run_config["batch_size"]),
        "--grad-accum", str(run_config["grad_accum"]),
        "--steps-per-task", str(run_config["steps_per_task"]),
        "--max-eval-bytes", str(run_config["max_eval_bytes"]),
    ]
    if run_config["compile"]:
        argv.append("--compile")
    parser = phase4b.build_parser()
    return phase4b.config_from_args(parser.parse_args(argv), parser)


class _ReplayCorpus(cl_data.Phase4aCorpus):
    """A Phase4aCorpus whose identity/summary is the recorded frozen one."""

    def file_identity(self):
        return {
            "files": self._summary["files"],
            "manifest_sha256": self._summary["manifest_sha256"],
            "byte_counts": self._summary["byte_counts"],
        }

    def file_identity_sha256(self):
        return hash_payload(self.file_identity())

    def byte_counts(self):
        return self._summary["byte_counts"]

    def summary(self):
        return self._summary


def _replay_corpus(replay: dict) -> _ReplayCorpus:
    corpus = object.__new__(_ReplayCorpus)
    corpus._summary = replay["data_summary"]
    corpus.file_info = replay["data_summary"]["files"]
    corpus.manifest_sha256 = replay["data_summary"]["manifest_sha256"]
    corpus.tasks = {
        name: types.SimpleNamespace(
            train_docs=[b""] * replay["domain_split"][name]["train_docs"],
            eval_docs=[b""] * replay["domain_split"][name]["eval_docs"],
        )
        for name in ("T1", "T2", "T3")
    }
    return corpus


def _live_prereg_hash(replay: dict, arm: str) -> str:
    cfg = _cfg(arm, replay["run_config"])
    return hash_payload(phase4b.prereg_payload(cfg, _replay_corpus(replay), replay["probes"]))


def _assert_ce_has_se(node, where: str = "metrics") -> None:
    if isinstance(node, dict):
        if "bpb" in node:
            assert "se_bpb" in node, f"CE without SE at {where}"
            assert isinstance(node["se_bpb"], (int, float))
            assert node["se_bpb"] >= 0.0
        for key, value in node.items():
            _assert_ce_has_se(value, f"{where}.{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _assert_ce_has_se(value, f"{where}[{index}]")


def test_manifest_parses_and_lists_every_artifact(manifest):
    assert manifest["schema"] == "tmt3.phase4b.results_manifest.v1"
    assert manifest["source_host_role"] == "rima"
    assert manifest["source_git_head"] == "dd113036859af0d327479dea0ec51c84ab9a5bc0"
    assert manifest["artifact_count"] == 15
    artifacts = manifest["artifacts"]
    assert len(artifacts) == 15

    paths = [entry["path"] for entry in artifacts]
    assert len(set(paths)) == 15
    assert all(path.startswith("results/phase4b/") for path in paths)

    names = {Path(path).name for path in paths}
    assert names == {
        "B0.json", "B0_r64.json", "B1.json", "B2.json", "B2_proto.json",
        "B3.json", "B3_fixed.json", "prereg_B0_asym.json", "prereg_B0_r64.json",
        "prereg_B2_proto.json", "prereg_B2_proto_v2.json", "prereg_B3_fixed.json",
        "prereg_B3_v2.json", "prereg_hashes_v2.txt", "router_calibration.json",
    }

    kinds = [entry["kind"] for entry in artifacts]
    assert set(kinds) <= KINDS
    assert kinds.count("run_result") == 7
    assert kinds.count("prereg") == 6
    assert kinds.count("prereg_hashes") == 1
    assert kinds.count("router_calibration") == 1

    for entry in artifacts:
        assert HEX64.match(entry["sha256"]), entry["path"]
        assert isinstance(entry["bytes"], int) and entry["bytes"] > 0


def test_manifest_stays_compact_and_path_clean(manifest):
    assert MANIFEST_PATH.stat().st_size < 100 * 1024

    def longest_list(node) -> int:
        if isinstance(node, dict):
            return max([longest_list(value) for value in node.values()] or [0])
        if isinstance(node, list):
            return max([len(node)] + [longest_list(value) for value in node])
        return 0

    # No raw candidate/per-query tables: every list is a scalar tuple.
    assert longest_list(manifest) <= 16

    def strings(node):
        if isinstance(node, dict):
            for key, value in node.items():
                yield key
                yield from strings(value)
        elif isinstance(node, list):
            for value in node:
                yield from strings(value)
        elif isinstance(node, str):
            yield node

    for text in strings(manifest):
        assert "/home/" not in text
        assert "/content/" not in text


def test_run_results_carry_se_alongside_every_ce(manifest):
    runs = [entry for entry in manifest["artifacts"] if entry["kind"] == "run_result"]
    assert len(runs) == 7
    for run in runs:
        metrics = run["metrics"]
        assert set(metrics["ACQUIRE_bpb"]) == {"T1", "T2", "T3"}
        assert set(metrics["RETAIN_bpb"]) == {"T1", "T2", "T3"}
        assert isinstance(metrics["BWT_bpb"], (int, float))
        assert set(metrics["eval_bpb"]) == set(EVAL_POINTS)
        assert set(metrics["eval_bpb"]["after_T3"]) == set(EVAL_SETS)
        _assert_ce_has_se(metrics, run["path"])
        # Provenance scalars required from the frozen artifacts.
        assert HEX64.match(run["prereg_hash"])
        assert run["arm"]
        assert isinstance(run["seed"], int)
        assert run["max_eval_bytes"] > 0
        assert run["tok_per_s"] > 0
        assert run["wall_seconds"] > 0
        assert "active_experts" in run["moe"]
        assert run["moe"]["spawn_count"] == sum(run["moe"]["spawn_events"].values())
        if run["moe"]["spawn_count"] > 0:
            assert run["moe"]["spawn_enabled"] is True
        else:
            assert run["moe"]["spawn_enabled"] is False
        assert set(run["dropped_frac"]) == {"T1", "T2", "T3"}
        assert run["peak_vram_mib"] is None  # never recorded -> never fabricated


def test_recorded_prereg_hashes_match_live_repo_dry_run(manifest):
    replay = manifest["prereg_replay"]
    entries = [entry for entry in manifest["artifacts"] if "prereg_hash" in entry]
    assert len(entries) == 13
    for entry in entries:
        assert HEX64.match(entry["prereg_hash"]), entry["path"]
        assert _live_prereg_hash(replay, entry["arm"]) == entry["prereg_hash"], entry["path"]

    # rep1/rep2 parity from prereg_hashes_v2.txt, and agreement with the files.
    hashes = next(e for e in manifest["artifacts"] if e["kind"] == "prereg_hashes")
    assert set(hashes["entries"]) == {"B2_proto_v2", "B3_v2", "B0_asym"}
    by_arm = {e["arm"].upper(): e["prereg_hash"] for e in entries if e["kind"] == "prereg"}
    for arm, record in hashes["entries"].items():
        assert HEX64.match(record["rep1"])
        assert record["rep1"] == record["rep2"]
        assert record["rep1_rep2_parity"] is True
        assert by_arm[arm.upper()] == record["rep1"]


def test_artifact_bytes_and_sha256_match_frozen_files(manifest):
    # rima's primary checkout keeps the artifacts under results/phase4b; a
    # worktree gets a frozen read-only copy under runs/phase4b_ref.  Verify
    # against whichever exists, and skip cleanly when neither does (CI).
    candidates = (REPO_ROOT / manifest["artifact_root"], REFERENCE_DIR)
    first_name = Path(manifest["artifacts"][0]["path"]).name
    root = next((candidate for candidate in candidates if (candidate / first_name).is_file()), None)
    if root is None:
        pytest.skip("frozen Phase 4b artifacts are not present in this checkout")
    for entry in manifest["artifacts"]:
        path = root / Path(entry["path"]).name
        raw = path.read_bytes()
        assert len(raw) == entry["bytes"], entry["path"]
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"], entry["path"]
