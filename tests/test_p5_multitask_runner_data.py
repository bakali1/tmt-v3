"""Regression fixtures from 707168b7 and CPU-only Phase 5 checks."""

import hashlib
import math
import random

import numpy as np
import pytest

from test_phase35_upcycle import _make_fake_cl_dirs, p35, requires_torch
from tmt3.cl import data
from tmt3.cl.multitask_data import assert_disjoint


def test_three_task_baseline(tmp_path):
    c = data.load_corpus(_make_fake_cl_dirs(tmp_path)[0])
    assert c.file_identity_sha256() == "ce4769afbf84a70f221cdeea68a7165994e07096023c3a388e3db982f9ddbb02"
    s = data.StageStream(c, stage_index=2, steps=10, batch_size=3, grad_accum=1,
                         seq_len=32, seed=12, replay_ratio=.25, prior_replay_ratio=.1)
    blob = b"".join(s.window_for_slot(i) for i in range(30))
    assert hashlib.sha256(blob).hexdigest() == "446bb36368ac69fdf4f04b041a8583c72c411799e8aff20923aebf6082079d90"
    for extra in ([], ["--n-tasks", "3"]):
        args = p35.build_parser().parse_args(["--mode", "cl_eval", "--cl-arm", "B2_PROTO", "--tiny-model", *extra])
        prereg = p35._prereg_dict(args, mode="cl_eval:B2_PROTO", data_identity=c.file_identity())
        assert p35.hash_payload(prereg) == "be64373d744944ff6d99fc744192102a4a74c4d3904ec67cdbade55b1e459390"
    pts = {label: {f"{k}_eval": {"bpb": i} for k in data.TASK_NAMES}
           for i, label in enumerate(p35.EVAL_POINTS)}
    assert p35.hash_payload(p35.cl_eval.compute_derived_metrics(pts)) == "d5401c985588596e733725178e32631960e0e74756d9f2c3f3a75bce426e0768"


@pytest.mark.parametrize("count,experts", [(8, 9), (5, 5)])
def test_preflight(count, experts):
    args = p35.build_parser().parse_args([
        "--mode", "cl_eval", "--cl-arm", "B2_PROTO", "--tiny-model",
        "--n-tasks", str(count), "--n-experts", str(experts), "--reserve-replay-slot",
    ])
    with pytest.raises(ValueError, match="n_tasks|insufficient n_experts"):
        p35.run_cl_eval(args)


@pytest.mark.parametrize("size", [128, 512])
def test_pairwise_overlap(size):
    shared = b"x" * size
    evals = {"T1": b"a"*900, "FW_RET": (b"" if size == 128 else b"b"*200) + shared + b"c"*200}
    training = {"T5": b"d"*900, "synth_train": b"e"*900}
    assert_disjoint(evals, training)
    training["synth_train"] = b"e"*200 + shared + b"f"*200
    with pytest.raises(ValueError, match="FW_RET.*synth_train"):
        assert_disjoint(evals, training)


@requires_torch
def test_five_task_cpu(tmp_path, monkeypatch):
    cl, ev, shift = _make_fake_cl_dirs(tmp_path)
    rng = random.Random(45)
    for i in range(1, 6):
        (cl / f"t{i}.txt").write_bytes(data.join_documents([rng.randbytes(100).hex().encode() for _ in range(20)]))
    # One adapted layer over a deeper frozen CPU core keeps all 8 ranks under ADR-0027.
    tiny = dict(p35.cl_train.TINY_SUBSTRATE, d_model=128, d_ff=256, n_layers=10)
    monkeypatch.setattr(p35.cl_train, "TINY_SUBSTRATE", tiny)
    # Short synthetic CE windows exercise the real model, cache and both routing policies.
    monkeypatch.setattr(p35.ce_ruler, "MIN_SLICE_BYTES", 64)
    monkeypatch.setattr(p35.ce_ruler, "DEFAULT_SLICE_BYTES", 64)
    monkeypatch.setattr(p35.cl_eval, "DEFAULT_SLICE_BYTES", 64)
    monkeypatch.setitem(p35.cl_eval.evaluate_ce_sets.__kwdefaults__, "slice_bytes", 64)
    stacks = []
    attach = p35.moe_experts.attach_adapter_moe

    def capture(*args, **kw):
        stacks.append(attach(*args, **kw))
        return stacks[-1]

    monkeypatch.setattr(p35.moe_experts, "attach_adapter_moe", capture)
    result = p35.run_cl_eval(p35.build_parser().parse_args([
        "--mode", "cl_eval", "--cl-arm", "B2_PROTO", "--tiny-model",
        "--device", "cpu", "--precision", "fp32", "--cl-data-dir", str(cl),
        "--eval-dir", str(ev), "--eval-shift-dir", str(shift), "--out-dir", str(tmp_path / "out"),
        "--n-tasks", "5", "--n-experts", "8", "--rank", "12", "--alpha", "24",
        "--split-layer", "9", "--steps-per-task", "2", "--batch-size", "8", "--grad-accum", "1",
        "--reserve-replay-slot", "--replay-slot", "1", "--freeze-locked-slots",
    ]))
    assert result["prereg"]["replay_slot"] == 1
    assert result["param_accounting"]["allocated_pct_of_core"] <= 15
    stack = stacks[0]
    slots = [0, 2, 3, 4, 5]
    assert stack.router.proto_locked.nonzero().flatten().tolist() == slots
    frozen = result["freeze_locked_slots"]
    assert frozen["frozen_slots_final"] == slots
    for stage in ("T2", "T3", "T4", "T5"):
        assert frozen["stage_checks"][stage]["max_abs_diff"] == 0
    for slot in (6, 7):
        assert not stack.router.proto_centroids[slot].count_nonzero()
        bs = [v for k, v in stack.export_expert_state(slot).items() if k.endswith("_B")]
        assert bs and all(not v.count_nonzero() for v in bs)
    metrics = result["derived"]
    assert len(metrics["ACQUIRE"]) == 5
    assert all(math.isfinite(v) for v in metrics["ACQUIRE"].values()), result["eval"]["T0"]
    for key in ("BWT_majority", "BWT_unpinned", "delta_pinning"):
        assert math.isfinite(metrics["unpinned_per_query"][key])


@pytest.mark.parametrize("count", [4, 5, 6, 7])
def test_task_order_and_joint_stream(tmp_path, count):
    cl = _make_fake_cl_dirs(tmp_path)[0]
    for i in range(4, count + 1):
        (cl / f"t{i}.txt").write_bytes((cl / "t1.txt").read_bytes().replace(b"t1", f"t{i}".encode()))
    corpus = data.load_corpus(cl, n_tasks=count)
    names = data.task_names(count)
    order = p35._parse_task_order(",".join(reversed(names)), count)
    assert order == names[::-1]
    with pytest.raises(ValueError, match="permutation"):
        p35._parse_task_order("T1,T2,T3", count)
    kwargs = dict(batch_size=3, grad_accum=1, seq_len=32, seed=12, replay_ratio=.25)
    s = data.StageStream(corpus, stage_index=count-1, task_order=order, steps=2, **kwargs)
    assert s.sources["task"] == corpus.tasks["T1"].train_bytes
    assert corpus.tasks[names[-1]].train_bytes in s.sources["prior"]
    joint = data.OrderFreeJointStream(corpus, steps_per_task=2, **kwargs)
    assert joint.stage_counts() == dict.fromkeys(names, 6)
    assert set(corpus.summary()["tasks"]) == set(names)
    from tmt3.cl import retrieval, t0_cache

    index = retrieval.build_retrieval_index(corpus, stage_index=0, task_order=order, force_hashing=True)
    assert any(doc.startswith(f"T{count}:") for doc in index.doc_ids)
    metrics = p35.cl_eval.compute_derived_metrics({}, n_tasks=count)
    assert tuple(metrics["synth"]["by_domain"]) == names
    assert len(metrics["NO_REGRESSION"]["eval"]["per_stage"]) == count + 1
    required = [f"{t}_eval" for t in names] + [
        "fw_retain_eval", "probes_eval", "probes_eval_shift", "synth_fact_eval"
    ]
    point = {k: {"status": "MEASURED"} for k in required}
    assert t0_cache._complete(point, names)
    del point[f"{names[-1]}_eval"]
    assert not t0_cache._complete(point, names)


_V3_REQUIRED_BYTES = 340_016
_V3_DOC_BYTES = 180_000


def _ascii_random(rng, size):
    return rng.integers(33, 126, size=size, dtype=np.uint8).tobytes()


def _write_v3_fixture(tmp_path, n_tasks, *, probe_bytes=360_000):
    rng = np.random.default_rng(0x5EED + n_tasks)
    cl = tmp_path / "cl"
    ev = tmp_path / "eval"
    shift = tmp_path / "eval_shift"
    for directory in (cl, ev, shift):
        directory.mkdir(parents=True, exist_ok=True)
    for i in range(1, n_tasks + 1):
        docs = [_ascii_random(rng, _V3_DOC_BYTES) for _ in range(20)]
        (cl / f"t{i}.txt").write_bytes(data.join_documents(docs))
    (cl / "fw_replay.txt").write_bytes(_ascii_random(rng, 360_000))
    (cl / "fw_retain_eval.txt").write_bytes(_ascii_random(rng, 360_000))
    train_cards = "\n".join(
        f"card|t{i}|dom{i % 2}|The port of Keln{i} is Varu{i}." for i in range(6)
    )
    eval_cards = "\n".join(
        f"card|f{i}|dom{i % 2}|The capital of Zorg{i} is Blorp{i}." for i in range(4)
    )
    queries = "\n".join(
        f"query|q{i}|f{i}|exact_span|What is the capital of Zorg{i}?|Blorp{i}"
        for i in range(4)
    )
    (cl / "synth_train.txt").write_text(train_cards + "\n", encoding="utf-8")
    (cl / "synth_fact_eval.txt").write_text(
        eval_cards + "\n" + queries + "\n", encoding="utf-8"
    )
    (ev / "probe_a.txt").write_bytes(_ascii_random(rng, probe_bytes))
    (shift / "probe_s.txt").write_bytes(_ascii_random(rng, probe_bytes))
    return cl, ev, shift


def _inject_task_leak(cl, task, *, offset=150_000):
    path = cl / f"{task.lower()}.txt"
    docs = data.parse_documents(path.read_bytes())
    payload = docs[0][:512]
    target = docs[-1]
    docs[-1] = target[:offset] + payload + target[offset + 512:]
    path.write_bytes(data.join_documents(docs))


def _inject_probe_leak(cl, probe_path, *, offset=350_000):
    payload = data.parse_documents((cl / "t1.txt").read_bytes())[0][:512]
    raw = bytearray(probe_path.read_bytes())
    raw[offset:offset + 512] = payload
    probe_path.write_bytes(bytes(raw))


def _cl_args(cl, ev, shift, *extra):
    return p35.build_parser().parse_args([
        "--mode", "cl_eval", "--cl-arm", "B2_PROTO", "--tiny-model",
        "--cl-data-dir", str(cl), "--eval-dir", str(ev),
        "--eval-shift-dir", str(shift), *extra,
    ])


def _assert_prereg_hash(value):
    assert isinstance(value, str)
    assert len(value) == 64
    assert all(ch in "0123456789abcdef" for ch in value)


def test_v3_preflight_rejects_t5_interior_leak_and_allows_clean_and_v2(tmp_path):
    cl, ev, shift = _write_v3_fixture(tmp_path, 5)
    v3 = [
        "--n-tasks", "5", "--n-experts", "8", "--rank", "12", "--alpha", "24",
        "--reserve-replay-slot", "--replay-slot", "1", "--ce-ruler-version", "3",
        "--ce-slices", "16", "--max-eval-bytes", "340016", "--dry-run",
    ]
    clean = p35.run_cl_eval(_cl_args(cl, ev, shift, *v3))
    _assert_prereg_hash(clean["prereg_hash"])
    _inject_task_leak(cl, "T5")
    with pytest.raises(ValueError, match="overlap"):
        p35.run_cl_eval(_cl_args(cl, ev, shift, *v3))
    v2 = p35.run_cl_eval(_cl_args(cl, ev, shift, *[
        "--n-tasks", "5", "--n-experts", "8", "--rank", "12", "--alpha", "24",
        "--reserve-replay-slot", "--replay-slot", "1", "--ce-ruler-version", "2",
        "--max-eval-bytes", "128000", "--dry-run",
    ]))
    _assert_prereg_hash(v2["prereg_hash"])
    assert v2["prereg_hash"] != clean["prereg_hash"]


def test_v3_preflight_rejects_t6_and_t7_leaks(tmp_path):
    for n_tasks, leak_task in ((6, "T6"), (7, "T7")):
        cl, ev, shift = _write_v3_fixture(tmp_path / f"n{n_tasks}", n_tasks)
        _inject_task_leak(cl, leak_task)
        args = _cl_args(cl, ev, shift, *[
            "--n-tasks", str(n_tasks), "--n-experts", "8",
            "--reserve-replay-slot", "--replay-slot", "1",
            "--ce-ruler-version", "3", "--ce-slices", "16",
            "--max-eval-bytes", "340016", "--dry-run",
        ])
        with pytest.raises(ValueError, match="overlap"):
            p35.run_cl_eval(args)


def test_v3_preflight_rejects_probe_leak_above_required(tmp_path):
    cl, ev, shift = _write_v3_fixture(tmp_path, 5, probe_bytes=410_000)
    _inject_probe_leak(cl, ev / "probe_a.txt")
    raw = [
        "--n-tasks", "5", "--n-experts", "8", "--rank", "12", "--alpha", "24",
        "--reserve-replay-slot", "--replay-slot", "1", "--ce-ruler-version", "3",
        "--ce-slices", "16", "--max-eval-bytes", "400000", "--dry-run",
    ]
    with pytest.raises(ValueError, match="overlap"):
        p35.run_cl_eval(_cl_args(cl, ev, shift, *raw))
    args = _cl_args(cl, ev, shift, *raw)
    args.max_eval_bytes = None
    with pytest.raises(ValueError, match="overlap"):
        p35.run_cl_eval(args)


def test_legacy_3task_n_experts_2_compat_and_multitask_capacity_guard(tmp_path):
    cl, ev, shift = _make_fake_cl_dirs(tmp_path)
    legacy = p35.run_cl_eval(_cl_args(
        cl, ev, shift, "--n-experts", "2", "--dry-run",
    ))
    assert legacy["prereg_hash"] == (
        "7b6943ab9d575a98ba90d02fcf679e177578f965133c1c9a5594b12249cb1615"
    )
    for extra in (
        ["--n-tasks", "5", "--n-experts", "4", "--dry-run"],
        [
            "--n-tasks", "5", "--n-experts", "5", "--reserve-replay-slot",
            "--replay-slot", "1", "--dry-run",
        ],
    ):
        with pytest.raises(ValueError, match="insufficient n_experts"):
            p35.run_cl_eval(_cl_args(cl, ev, shift, *extra))
