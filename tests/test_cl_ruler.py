"""Gate tests for the CL ruler (src/tmt3/eval/cl_ruler.py).

Every control test is built around a DELIBERATELY LEAKED probe: a readout
that cheats in exactly the way the control exists to catch, so the test
fails if the control is removed or turned into a no-op.
"""

import math

import numpy as np
import pytest

from tmt3.eval.cl_ruler import (
    DEFAULT_THRESHOLDS,
    FACT_LEN,
    HORIZON_B,
    KEY_LEN,
    PAYLOAD_LEN,
    CLProbes,
    CLResult,
    CLThresholds,
    FactStream,
    _split,
    alphabet_symbols,
    build_sequences,
    evaluate_cl,
    fact_split,
    fit_ridge_readout,
    gen_fact_stream,
    make_fitted_cell,
    no_regression_verdict,
)

D = 8       # gap
F = 4       # facts per stream
N = 256     # samples per cell


# ---------------------------------------------------------------------------
# duck-typed arms: the protocol is encode(sequences) -> states and
# recall(states) -> predictions, nothing else
# ---------------------------------------------------------------------------
class StateMemoryArm:
    """A correct state read: the newest fact is in the sequence, the arm
    carries its payload through the state and reads it with its head."""

    def __init__(self, gap=D):
        self.gap = gap

    def encode(self, sequences):
        cue = sequences[:, -KEY_LEN:]
        start = -KEY_LEN - self.gap - PAYLOAD_LEN
        stop = -KEY_LEN - self.gap
        payload = sequences[:, start:stop]
        return np.concatenate([cue, payload], axis=1).astype(np.float64)

    def recall(self, states):
        return states[:, KEY_LEN:].astype(np.int64)


class TableArm:
    """Answers from memorised weights (a key -> payload table), ignoring the
    stream.  This is the leak the COPY control exists to catch."""

    def __init__(self, stream, fallback=0):
        self.table = {}
        for key, pay in zip(stream.keys.reshape(-1, KEY_LEN),
                            stream.payloads.reshape(-1, PAYLOAD_LEN)):
            self.table[bytes(key)] = np.asarray(pay, dtype=np.int64)
        self.fallback = np.full(PAYLOAD_LEN, fallback, dtype=np.int64)

    def encode(self, sequences):
        return sequences[:, -KEY_LEN:].astype(np.int64)

    def recall(self, states):
        rows = [self.table.get(bytes(row.astype(np.uint8)), self.fallback)
                for row in states]
        return np.stack(rows).astype(np.int64)


class LabelLeakArm:
    """A deliberately leaked probe: ignores the state and returns the
    targets.  The NUISANCE control exists to catch this."""

    def __init__(self, targets):
        self.targets = np.asarray(targets, dtype=np.int64)

    def encode(self, sequences):
        return np.zeros((len(sequences), 1), dtype=np.float64)

    def recall(self, states):
        return self.targets[: len(states)]


class PriorArm:
    """Always predicts one byte: it cannot beat its matched null."""

    def __init__(self, byte=0):
        self.byte = byte

    def encode(self, sequences):
        return np.zeros((len(sequences), 1), dtype=np.float64)

    def recall(self, states):
        return np.full((len(states), PAYLOAD_LEN), self.byte, dtype=np.int64)


class InformativeStateArm:
    """The state carries the answer (one-hot payload), the head does not read
    it.  A refitted probe on these states would score ~1.0; the ruler must
    not refit."""

    def __init__(self, gap=D):
        self.gap = gap

    def encode(self, sequences):
        start = -KEY_LEN - self.gap - PAYLOAD_LEN
        stop = -KEY_LEN - self.gap
        payload = sequences[:, start:stop].astype(np.int64)
        out = np.zeros((len(payload), PAYLOAD_LEN * 256), dtype=np.float64)
        for j in range(PAYLOAD_LEN):
            out[np.arange(len(payload)), j * 256 + payload[:, j]] = 1.0
        return out

    def recall(self, states):
        return np.zeros((len(states), PAYLOAD_LEN), dtype=np.int64)


class DegradedArm(StateMemoryArm):
    """A partial read path: half the rows are corrupted."""

    def recall(self, states):
        pred = states[:, KEY_LEN:].astype(np.int64).copy()
        flip = np.random.default_rng(0).random(len(pred)) >= 0.5
        pred[flip] = (pred[flip] + 1) % 16
        return pred


class OneByteOffArm(StateMemoryArm):
    """Per-byte accuracy 0.75, exact-4 0.0: SIGNAL but ACQUIRE must FAIL."""

    def recall(self, states):
        pred = super().recall(states).copy()
        pred[:, 0] = (pred[:, 0] + 1) % 16
        return pred


class Arms:
    """A model family: arm name -> arm."""

    def __init__(self, arms):
        self.arms = arms


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def alphabet(size=16):
    return alphabet_symbols(size)


def make_probes(seed=0, n=N, facts=F, gap=D, alphabet_size=16, replay=True,
                pre_model=None, store=None, surprise_buffer=None,
                ce_pre=None, ce_post=None, pilot_se=None, thresholds=None):
    alpha = alphabet(alphabet_size) if alphabet_size else None
    rng = np.random.default_rng(seed)
    stream = gen_fact_stream(facts, n, rng, alpha)
    replay_stream = gen_fact_stream(facts, n, rng, alpha) if replay else None
    kwargs = dict(stream=stream, replay=replay_stream, pre_model=pre_model,
                  gap=gap, seed=seed, alphabet=alpha, store=store,
                  surprise_buffer=surprise_buffer, ce_pre=ce_pre,
                  ce_post=ce_post, pilot_se=pilot_se)
    if thresholds is not None:
        kwargs["thresholds"] = thresholds
    return CLProbes(**kwargs)


# ---------------------------------------------------------------------------
# the sequences
# ---------------------------------------------------------------------------
def test_sequences_are_fixed_length_and_end_at_the_cue():
    stream = gen_fact_stream(F, N, np.random.default_rng(0), alphabet())
    rng = np.random.default_rng(1)
    expected = FACT_LEN * F + D + KEY_LEN
    for kind in ("stream", "stream_nuis1", "stream_nuis2"):
        seq = build_sequences(kind, stream, D, rng, alphabet())
        assert seq.shape == (N, expected)
        assert seq.dtype == np.uint8
    seq = build_sequences("stream", stream, D, rng, alphabet())
    # the sequence ENDS with the newest key: the state at the last byte is
    # the state at the cue, so no zero padding is ever needed
    np.testing.assert_array_equal(seq[:, -KEY_LEN:], stream.keys[:, -1])
    # the newest fact sits right before the gap
    np.testing.assert_array_equal(
        seq[:, FACT_LEN * (F - 1):FACT_LEN * F], stream.facts[:, -1])


# ---------------------------------------------------------------------------
# ACQUIRE: the trained head is the headline
# ---------------------------------------------------------------------------
def test_acquire_passes_on_a_correct_state_read():
    res = evaluate_cl(StateMemoryArm(), make_probes())
    assert isinstance(res, CLResult)
    assert res.acquire == pytest.approx(1.0)
    summary = res.controls["acquire"]["per_arm"]["core"]
    assert summary["status"] == "PASS"
    assert summary["verdict"] == "SIGNAL"
    assert summary["nuisance_verdict"] == "NULL"
    assert summary["copy_control_verdict"] == "NULL"
    assert summary["copy_control_flagged"] is False


def test_acquire_never_refits_a_probe_as_the_headline():
    arm = InformativeStateArm()
    probes = make_probes()
    # the state is informative: a REFITTED probe would "acquire" perfectly
    seq = build_sequences("stream", probes.stream, D,
                          np.random.default_rng(0), alphabet())
    states = arm.encode(seq)
    Y = probes.stream.payloads[:, -1].astype(np.int64)
    tr, te = _split(len(Y), 0)
    fitted = fit_ridge_readout(states, Y, tr, te, seed=0)
    assert fitted["per_byte"] > 0.9
    # the ruler reports the model's own head, which does not read it
    res = evaluate_cl(arm, probes)
    summary = res.controls["acquire"]["per_arm"]["core"]
    assert summary["status"] == "NULL"
    # the head's exact-4 is reported, but a NULL is never a PASS
    assert res.acquire == pytest.approx(summary["exact4"])


def test_acquire_is_exact4_not_per_byte():
    res = evaluate_cl(OneByteOffArm(), make_probes())
    summary = res.controls["acquire"]["per_arm"]["core"]
    assert summary["verdict"] == "SIGNAL"          # beats the null per byte
    assert summary["exact4"] == 0.0
    assert summary["status"] == "FAIL"             # but never exact-4
    assert res.acquire == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# the matched null
# ---------------------------------------------------------------------------
def test_matched_null_reports_null_never_pass():
    res = evaluate_cl(PriorArm(), make_probes())
    summary = res.controls["acquire"]["per_arm"]["core"]
    assert summary["verdict"] == "NULL"
    assert summary["status"] == "NULL"
    assert summary["per_byte"] == pytest.approx(summary["null_per_byte"])
    # a run that cannot be judged is NULL / UNMEASURED, never a PASS
    assert res.controls["no_regression"]["status"] == "UNMEASURED"
    assert res.no_regression is False


# ---------------------------------------------------------------------------
# the nuisance control
# ---------------------------------------------------------------------------
def test_nuisance_control_catches_a_label_leak():
    probes = make_probes()
    leak = LabelLeakArm(probes.stream.payloads[:, -1])
    res = evaluate_cl(leak, probes)
    summary = res.controls["acquire"]["per_arm"]["core"]
    assert summary["verdict"] == "SIGNAL"           # the raw cell looks perfect
    assert summary["nuisance_verdict"] == "SIGNAL"  # the control catches it
    assert summary["status"] == "LEAK"
    assert np.isnan(res.acquire)


# ---------------------------------------------------------------------------
# the copy control
# ---------------------------------------------------------------------------
def test_copy_control_catches_weight_memorisation():
    probes = make_probes()
    table = evaluate_cl(TableArm(probes.stream), probes)
    summary = table.controls["acquire"]["per_arm"]["core"]
    assert summary["verdict"] == "SIGNAL"
    assert summary["nuisance_verdict"] == "NULL"
    assert summary["copy_control_verdict"] == "SIGNAL"
    assert summary["copy_control_flagged"] is True
    # a genuine state read is not flagged
    clean = evaluate_cl(StateMemoryArm(), probes)
    assert clean.controls["acquire"]["per_arm"]["core"][
        "copy_control_flagged"] is False


# ---------------------------------------------------------------------------
# coverage
# ---------------------------------------------------------------------------
def test_coverage_control_unpowers_a_low_coverage_cell():
    rng = np.random.default_rng(0)
    keys = rng.integers(0, 256, size=(N, F, KEY_LEN)).astype(np.uint8)
    payloads = np.zeros((N, F, PAYLOAD_LEN), dtype=np.uint8)  # one class only
    stream = FactStream(keys=keys, payloads=payloads)
    probes = CLProbes(stream=stream, gap=D, seed=0, alphabet=alphabet())
    res = evaluate_cl(StateMemoryArm(), probes)
    summary = res.controls["acquire"]["per_arm"]["core"]
    assert summary["verdict"] == "UNPOWERED"     # even at 100% raw accuracy
    assert summary["status"] == "UNPOWERED"
    assert np.isnan(res.acquire)


# ---------------------------------------------------------------------------
# RETAIN: through the model's own parameters, per arm
# ---------------------------------------------------------------------------
def test_retain_unmeasured_without_pre_snapshot():
    res = evaluate_cl(StateMemoryArm(), make_probes())
    assert np.isnan(res.retain_core)
    summary = res.controls["retain"]["per_arm"]["core"]
    assert summary["status"] == "UNMEASURED"
    assert "pre-stream snapshot" in summary["why"]


def test_retain_reported_per_arm_core_store_experts():
    probes = make_probes(pre_model=StateMemoryArm())
    model = Arms({"core": StateMemoryArm(),
                  "store": DegradedArm(),
                  "experts": PriorArm()})
    res = evaluate_cl(model, probes)
    assert res.retain_core == pytest.approx(1.0)
    assert 0.0 < res.retain_store < 0.9
    assert math.isnan(res.retain_experts)          # null readout -> UNMEASURED
    per_arm = res.controls["retain"]["per_arm"]
    assert per_arm["store"]["status"] == "FAIL"
    assert per_arm["experts"]["status"] == "UNMEASURED"


def test_retain_beyond_horizon_is_unmeasured():
    probes = make_probes(gap=200, pre_model=StateMemoryArm(gap=200))
    res = evaluate_cl(StateMemoryArm(gap=200), probes)
    assert np.isnan(res.retain_core)
    assert res.controls["retain"]["per_arm"]["core"]["in_horizon"] is False
    assert "horizon" in res.controls["retain"]["per_arm"]["core"]["why"]
    # ACQUIRE is bounded by the same horizon
    assert res.controls["acquire"]["per_arm"]["core"]["status"] == "UNMEASURED"
    assert HORIZON_B == 128


def test_retain_nuisance_control_catches_a_leak():
    probes = make_probes(pre_model=StateMemoryArm())
    leak = LabelLeakArm(probes.replay.payloads[:, -1])
    res = evaluate_cl(leak, probes)
    summary = res.controls["retain"]["per_arm"]["core"]
    assert summary["post_verdict"] == "SIGNAL"
    assert summary["nuisance_verdict"] == "SIGNAL"
    assert summary["status"] == "UNMEASURED"
    assert np.isnan(res.retain_core)


# ---------------------------------------------------------------------------
# quarantine
# ---------------------------------------------------------------------------
def test_quarantine_catches_probe_facts_in_store_and_surprise_buffer():
    probes = make_probes()
    leaked_fact = probes.stream.facts[0, 0][None, :]
    res = evaluate_cl(StateMemoryArm(), make_probes(store=leaked_fact.copy()))
    assert res.controls["quarantine"]["status"] == "LEAK"
    assert np.isnan(res.acquire) and np.isnan(res.retain_core)
    assert res.no_regression is False
    res = evaluate_cl(StateMemoryArm(), make_probes(surprise_buffer=leaked_fact))
    assert res.controls["quarantine"]["status"] == "LEAK"
    # a clean, present container is checked and clean -- not merely absent
    res = evaluate_cl(StateMemoryArm(),
                      make_probes(store=np.zeros((0, FACT_LEN), np.uint8)))
    assert res.controls["quarantine"]["status"] == "CLEAN"
    assert res.controls["quarantine"]["before"]["checked"] == 1


def test_quarantine_not_applicable_without_containers():
    res = evaluate_cl(StateMemoryArm(), make_probes())
    # nothing to check is not a pass
    assert res.controls["quarantine"]["status"] == "NOT_APPLICABLE"


def test_ruler_never_writes_to_store_or_surprise_buffer():
    class Spy:
        def __init__(self):
            self.writes = []

        def facts(self):
            return np.zeros((0, FACT_LEN), np.uint8)

        def write(self, *args, **kwargs):
            self.writes.append((args, kwargs))
            raise AssertionError("the ruler wrote to the store")

        def add(self, *args, **kwargs):
            self.writes.append((args, kwargs))
            raise AssertionError("the ruler wrote to the surprise buffer")

    store, buffer = Spy(), Spy()
    res = evaluate_cl(StateMemoryArm(),
                      make_probes(store=store, surprise_buffer=buffer))
    assert store.writes == [] and buffer.writes == []
    assert res.controls["quarantine"]["status"] == "CLEAN"


# ---------------------------------------------------------------------------
# the fact-level split of the fitted component
# ---------------------------------------------------------------------------
def test_fact_level_split_catches_a_row_split_leak():
    rng = np.random.default_rng(0)
    board_size = 64
    alpha = alphabet(8)
    board = (rng.integers(0, 256, size=(board_size, KEY_LEN)).astype(np.uint8),
             alpha[rng.integers(0, 8, size=(board_size, PAYLOAD_LEN))])
    stream = gen_fact_stream(2, 512, rng, alpha, board=board)
    fact_idx = stream.fact_idx[:, 1]
    Y = stream.payloads[:, 1].astype(np.int64)
    # the state identifies the fact: a readout can memorise the board table
    states = np.zeros((512, board_size))
    states[np.arange(512), fact_idx] = 1.0
    row_tr, row_te = _split(512, 0)
    row = fit_ridge_readout(states, Y, row_tr, row_te, seed=0)
    tr, te = fact_split(fact_idx, board_size)
    fact = fit_ridge_readout(states, Y, tr, te, seed=0)
    assert row["per_byte"] > 0.5        # the row split leaks the shared table
    assert fact["per_byte"] < 0.25      # the fact split does not (chance 1/8)
    cell = make_fitted_cell("ridge", states, Y, fact_idx, board_size, seed=0,
                           alphabet_size=8)
    assert cell["split_type"] == "fact_level"
    assert cell["verdict"] == "NULL"    # a fitted probe is never a headline
    assert cell["null_per_byte"] is not None
    assert cell["coverage"]["coverage_pos"]


def test_every_cell_carries_its_controls():
    probes = make_probes(pre_model=StateMemoryArm())
    res = evaluate_cl(StateMemoryArm(), probes)
    acq = res.controls["acquire"]["per_arm"]["core"]
    for key in ("coverage", "null_per_byte", "null_exact4", "verdict",
                "nuisance_verdict", "copy_control_verdict"):
        assert key in acq
    ret = res.controls["retain"]["per_arm"]["core"]
    for key in ("pre_coverage", "post_coverage", "pre_null_per_byte",
                "post_null_per_byte", "pre_verdict", "post_verdict",
                "nuisance_verdict", "copy_control_verdict"):
        assert key in ret


# ---------------------------------------------------------------------------
# NO-REGRESSION: the inequality on both sides of the boundary
# ---------------------------------------------------------------------------
def test_no_regression_inequality_boundary_both_sides():
    t = DEFAULT_THRESHOLDS
    # bound = the +0.02 floor when 2 SE is smaller
    r = no_regression_verdict(0.02, pilot_se=0.001, thresholds=t)
    assert r["status"] == "PASS" and r["bound"] == pytest.approx(0.02)
    r = no_regression_verdict(0.02 + 1e-6, pilot_se=0.001, thresholds=t)
    assert r["status"] == "FAIL" and r["flagged"] is True
    # bound = 2 SE when it is larger
    r = no_regression_verdict(0.04, pilot_se=0.02, thresholds=t)
    assert r["status"] == "PASS" and r["bound"] == pytest.approx(0.04)
    r = no_regression_verdict(0.04 + 1e-6, pilot_se=0.02, thresholds=t)
    assert r["status"] == "FAIL" and r["flagged"] is True
    # above the floor but below 2 SE: not flagged
    r = no_regression_verdict(0.03, pilot_se=0.02, thresholds=t)
    assert r["status"] == "PASS" and r["flagged"] is False
    # above 2 SE but below the floor: not flagged
    r = no_regression_verdict(0.015, pilot_se=0.005, thresholds=t)
    assert r["status"] == "PASS" and r["flagged"] is False


def test_no_regression_formulations_agree_on_a_grid():
    for delta in np.linspace(0.0, 0.06, 61):
        for se in (0.0, 0.001, 0.005, 0.01, 0.02, 0.03):
            r = no_regression_verdict(float(delta), pilot_se=se)
            pass_form = delta <= max(0.02, 2.0 * se)
            flag_form = delta > 0.02 and delta > 2.0 * se
            assert (r["status"] == "PASS") == pass_form
            assert r["flagged"] == flag_form
            assert (r["status"] == "PASS") != flag_form  # the forms partition


def test_no_regression_unmeasured_without_pilot_se_above_floor():
    r = no_regression_verdict(0.05, pilot_se=None)
    assert r["status"] == "UNMEASURED"
    assert r["flagged"] is False
    # at or below the floor the max() is at least the floor: sound PASS
    r = no_regression_verdict(0.01, pilot_se=None)
    assert r["status"] == "PASS"
    r = no_regression_verdict(None, pilot_se=0.01)
    assert r["status"] == "UNMEASURED"


def test_thresholds_are_re_lockable_from_pilot_variance():
    t = CLThresholds(max_delta_nats_per_byte=0.05)
    r = no_regression_verdict(0.03, pilot_se=0.001, thresholds=t)
    assert r["status"] == "PASS" and r["bound"] == pytest.approx(0.05)
    t = CLThresholds(pilot_se_multiplier=3.0)
    r = no_regression_verdict(0.05, pilot_se=0.02, thresholds=t)
    assert r["status"] == "PASS" and r["bound"] == pytest.approx(0.06)
    assert t.no_regression_bound(0.02) == pytest.approx(0.06)
    # the ruler consumes the threshold object, not a module constant
    probes = make_probes(ce_pre=1.00, ce_post=1.04, pilot_se=0.001,
                         thresholds=CLThresholds(max_delta_nats_per_byte=0.05))
    res = evaluate_cl(StateMemoryArm(), probes)
    assert res.controls["no_regression"]["status"] == "PASS"
    assert res.no_regression is True


def test_cl_result_defaults():
    res = CLResult(0.1, 0.2, 0.3, 0.4, False)
    assert res.controls == {}
