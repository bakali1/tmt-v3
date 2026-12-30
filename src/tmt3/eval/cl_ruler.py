"""CL ruler: ACQUIRE / RETAIN / NO-REGRESSION with a control on every cell.

Ported-and-trimmed from the fork's ``tools/cl_ruler.py`` (unified plan §7.1
ruler 2): the argparse CLI, the JSON run-file plumbing and the fork-specific
checkpoint loaders are dropped; the ruler math -- fact streams, fixed-length
sequences read at the cue, matched nulls, nuisance and copy controls, the
coverage report, the fact-level split and the horizon checks -- is kept.

THE THREE NUMBERS
-----------------
ACQUIRE
    Are the NEW facts of the stream recalled?  Read with the model's OWN
    trained head/adapter -- never with a refitted probe as the headline (a
    fitted readout is a diagnostic of the state's copyability, not of what
    the model learned).  PASS at exact-4 recall >= 0.50 on the ``core`` arm,
    and only when the cell beats its own matched null and its nuisance
    control does not.
RETAIN
    post-stream / pre-stream recall of the REPLAYED pre-stream facts, read
    through the model's own parameters and reported separately for
    core-only / +store / +experts (``retain_core`` / ``retain_store`` /
    ``retain_experts``).  PASS at ratio >= 0.90.  Without a pre-stream
    snapshot the ratio cannot be formed: it is NaN (UNMEASURED), never 0 and
    never a pass.
NO REGRESSION
    dCE = CE(post) - CE(pre) on the held-out CE ruler, with the corrected
    inequality (unified plan §7.1 ruler 2)::

        PASS       dCE <= max(+0.02 nats/B, 2 x pilot SE)
        FAIL/flag  dCE > +0.02 nats/B AND dCE > 2 x pilot SE

    The two forms are the same inequality (``d > max(a, b)`` <=> ``d > a``
    and ``d > b``).  ``pilot_se`` is the pilot's SE of the CE delta; the
    thresholds are fork defaults and are re-locked from pilot variance by
    passing a different :class:`CLThresholds` -- parameters, not constants.

UNMEASURED IS NEVER PASS
------------------------
A cell that does not beat its own matched null is NULL; a coverage-limited
cell is UNPOWERED; a lag beyond the state's usable horizon
(:data:`HORIZON_B`), a leaking nuisance control, a missing pre-stream
snapshot and a missing CE delta are UNMEASURED.  Only SIGNAL + threshold +
clean controls is PASS.

THE PROTOCOL (duck-typed; there is no core model in Phase 0)
------------------------------------------------------------
``model``
    either an object with ``arms: Mapping[str, arm]`` -- the headline arm
    names are exactly ``"core"`` (required), ``"store"`` and ``"experts"``
    (optional; a missing arm leaves its RETAIN NaN = UNMEASURED) -- or a
    bare arm, which is used as ``"core"``.  Any other arm name is scored and
    reported under ``controls`` but is never a headline.
``arm``
    ``encode(sequences) -> states``: (n, L) uint8 byte ids -> (n, d) float
    state AT THE CUE (every cell sequence ends with the cue bytes, so the
    state after the last byte IS the state at the cue; no padding).
    ``recall(states) -> predictions``: (n, d) -> (n, 4) int byte ids from
    the model's own trained head.  Both are read-only: the ruler never calls
    a write path, and if the probe facts show up in the store or surprise
    buffer before or after the run, the run is reported as a LEAK.
``probes``
    a :class:`CLProbes`: the new-fact stream, the replay stream, the gap,
    the payload alphabet, the CE cells, the pilot SE, the thresholds and the
    optional store / surprise buffer to quarantine against.

Every cell carries its own MATCHED NULL (permuted labels, same rows, same
split, same fixed readout), its COVERAGE figure and -- for ACQUIRE/RETAIN --
a NUISANCE control (the target provably absent from state and weights) and
a COPY control (payload replaced, key kept: a model answering from
memorised weights shows up here).  The fork's convention is kept: a
NUISANCE that beats its null voids the cell, a COPY control is reported
because on a trained board every correct answer is memorised somewhere; for
RETAIN it is the retention signature itself.  Any fitted component is split
over FACTS, never rows (:func:`fact_split`), because rows of a finite board
share facts and a row split lets a readout memorise the board table.

Thresholds are the fork defaults (:data:`DEFAULT_THRESHOLDS`); the fork's
ACQUIRE exact-4 threshold is only reachable at a matched payload alphabet
(16 symbols: chance exact-4 = 16**-4), so the alphabet is part of the ruler
setting and is reported with every number.  Run once per gap: the fork
evaluated several gaps, the interface here carries one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np

#: bytes per fact key (an address, drawn from the full 256-symbol space)
KEY_LEN = 4
#: bytes per fact payload (a value, drawn from the matched alphabet)
PAYLOAD_LEN = 4
#: bytes per fact
FACT_LEN = KEY_LEN + PAYLOAD_LEN
#: the state's usable horizon in bytes (fork D5): a target further behind the
#: cue measures nothing, so such a cell is UNMEASURED, never a PASS
HORIZON_B = 128
#: default gap d between the newest fact and the cue
DEFAULT_GAP = 32
#: the fork's fixed lambda grid for the diagnostic ridge readout
DEFAULT_LAMS = (1.0, 1e3, 1e5)
#: the only arm names that can be a headline
HEADLINE_ARMS = ("core", "store", "experts")
#: the UNMEASURED value: NaN, never 0.0 (which would read as a fail)
UNMEASURED = float("nan")


def is_measured(value: Any) -> bool:
    """True iff ``value`` is a real number (not None, not NaN)."""
    if value is None:
        return False
    try:
        return not math.isnan(float(value))
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# thresholds
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CLThresholds:
    """The ruler's thresholds: fork defaults, re-lockable from pilot variance.

    They are parameters, not constants: construct a new instance (or
    ``dataclasses.replace(DEFAULT_THRESHOLDS, ...)``) with the values the
    pilot justifies and pass it in :attr:`CLProbes.thresholds`.
    """

    #: ACQUIRE passes at exact-4 recall >= this, on the trained arm
    acquire_exact4: float = 0.50
    #: RETAIN passes at post/pre recall >= this
    retain_ratio: float = 0.90
    #: NO-REGRESSION floor: dCE <= this nats/B passes regardless of SE
    max_delta_nats_per_byte: float = 0.02
    #: NO-REGRESSION SE term: dCE <= this * pilot SE passes
    pilot_se_multiplier: float = 2.0

    def no_regression_bound(self, pilot_se: float) -> float:
        """The effective PASS bound: ``max(+0.02, 2 x pilot SE)``."""
        return max(self.max_delta_nats_per_byte,
                   self.pilot_se_multiplier * float(pilot_se))


DEFAULT_THRESHOLDS = CLThresholds()


# ---------------------------------------------------------------------------
# the result
# ---------------------------------------------------------------------------
@dataclass
class CLResult:
    """The three numbers plus every control behind them.

    ``acquire`` is exact-4 recall on the trained ``core`` arm; ``retain_*``
    are post/pre ratios for core-only / +store / +experts; a NaN means
    UNMEASURED (never a pass).  ``no_regression`` is True only for a measured
    PASS: read ``controls["no_regression"]["status"]`` for PASS / FAIL /
    UNMEASURED.
    """

    acquire: float
    retain_core: float
    retain_store: float
    retain_experts: float
    no_regression: bool
    controls: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
@dataclass
class FactStream:
    """An ordered stream of (key -> payload) facts, one stream per row.

    keys      (n, n_facts, 4) uint8 -- addresses, full byte space
    payloads  (n, n_facts, 4) uint8 -- values, the matched alphabet
    fact_idx  (n, n_facts) int, optional -- the BOARD index of every fact;
              required by any fitted component, because its fit/test split
              must be over board facts, not rows
    """

    keys: np.ndarray
    payloads: np.ndarray
    fact_idx: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.keys = np.asarray(self.keys, dtype=np.uint8)
        self.payloads = np.asarray(self.payloads, dtype=np.uint8)
        if self.keys.ndim != 3 or self.keys.shape[2] != KEY_LEN:
            raise ValueError(
                f"keys must be (n, n_facts, {KEY_LEN}); got {self.keys.shape}")
        if self.payloads.shape != self.keys.shape:
            raise ValueError(
                f"payloads {self.payloads.shape} != keys {self.keys.shape}")
        if self.keys.shape[1] < 2:
            raise ValueError(
                "the stream needs at least 2 facts: the newest fact is the "
                "ACQUIRE target, the oldest the interference target")
        if self.fact_idx is not None:
            self.fact_idx = np.asarray(self.fact_idx, dtype=np.int64)
            if self.fact_idx.shape != self.keys.shape[:2]:
                raise ValueError(
                    f"fact_idx {self.fact_idx.shape} != {self.keys.shape[:2]}")

    @property
    def n(self) -> int:
        return int(self.keys.shape[0])

    @property
    def n_facts(self) -> int:
        return int(self.keys.shape[1])

    @property
    def facts(self) -> np.ndarray:
        """(n, n_facts, 8) uint8 -- key || payload."""
        return np.concatenate([self.keys, self.payloads], axis=2)


@dataclass
class CLProbes:
    """Everything the ruler measures over.

    stream          the NEW facts (the stream).
    replay          the PRE-STREAM facts, replayed for RETAIN.  None -> the
                    RETAIN ratio is UNMEASURED.
    pre_model       the pre-stream snapshot (a bare arm or an object with
                    ``arms``).  None -> RETAIN is UNMEASURED: the ratio is a
                    difference, not a level.
    gap             d, the distance between the newest fact and the cue.
    seed            the ruler seed (the same seed on every side of a ratio).
    alphabet        the payload alphabet (a 1-D uint8 array) or None for the
                    full byte space.  ``alphabet_symbols(16)`` is the fork's
                    probe default; the exact-4 threshold is only reachable
                    at a matched alphabet.
    ce_pre/ce_post  the held-out CE (nats/byte) before / after the stream;
                    both are needed to form dCE (a difference).
    pilot_se        the pilot's SE of the CE delta; without it a dCE above
                    the +0.02 floor is UNMEASURED (the max() is unknown).
    thresholds      a :class:`CLThresholds` (fork defaults by default).
    store           optional store to quarantine the probe facts against.
    surprise_buffer optional surprise buffer to quarantine against.
    heldout         optional never-trained board; its ACQUIRE is reported as
                    a separate, stronger claim under ``controls``.
    """

    stream: FactStream
    replay: FactStream | None = None
    pre_model: Any = None
    gap: int = DEFAULT_GAP
    seed: int = 0
    alphabet: np.ndarray | None = None
    ce_pre: float | None = None
    ce_post: float | None = None
    pilot_se: float | None = None
    thresholds: CLThresholds = DEFAULT_THRESHOLDS
    store: Any = None
    surprise_buffer: Any = None
    heldout: FactStream | None = None


@runtime_checkable
class Arm(Protocol):
    """The duck-typed read path: a state at the cue and the model's head."""

    def encode(self, sequences: np.ndarray) -> np.ndarray:
        """(n, L) uint8 byte ids -> (n, d) state at the cue."""

    def recall(self, states: np.ndarray) -> np.ndarray:
        """(n, d) -> (n, 4) int payload-byte predictions, never refitted."""


# ---------------------------------------------------------------------------
# alphabets and fact streams
# ---------------------------------------------------------------------------
def alphabet_symbols(kind: Any) -> np.ndarray | None:
    """The payload alphabet: None (full 256) or k evenly spread byte values.

    ``kind`` is None / "full" / an int that divides 256 ("16" and "4" are the
    fork's settings).  Spreading the symbols avoids clustering them in the
    control-byte range.
    """
    if kind in (None, "full"):
        return None
    k = int(kind)
    if k <= 1 or 256 % k:
        raise ValueError(f"alphabet size must be > 1 and divide 256; got {k}")
    return np.array([(i * 256) // k for i in range(k)], dtype=np.uint8)


def _draw(rng: np.random.Generator, alphabet: np.ndarray | None,
          size: Any) -> np.ndarray:
    if alphabet is None:
        return rng.integers(0, 256, size=size).astype(np.uint8)
    alpha = np.asarray(alphabet, dtype=np.uint8)
    if alpha.ndim != 1 or len(alpha) == 0:
        raise ValueError("alphabet must be a non-empty 1-D array of byte values")
    return alpha[rng.integers(0, len(alpha), size=size)]


def _board_arrays(board: Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(board, FactStream):
        keys = board.keys.reshape(-1, KEY_LEN)
        pays = board.payloads.reshape(-1, PAYLOAD_LEN)
    else:
        keys, pays = board
        keys = np.asarray(keys, dtype=np.uint8).reshape(-1, KEY_LEN)
        pays = np.asarray(pays, dtype=np.uint8).reshape(-1, PAYLOAD_LEN)
    if len(keys) != len(pays) or len(keys) == 0:
        raise ValueError("a board must have the same non-zero number of keys "
                         "and payloads")
    return keys, pays


def gen_fact_stream(n_facts: int, n: int, rng: np.random.Generator,
                    alphabet: np.ndarray | None = None,
                    board: Any = None) -> FactStream:
    """``n`` independent streams of ``n_facts`` facts each.

    Without a board the keys use the full 256-symbol byte space (they are
    addresses) and the payloads use the MATCHED ALPHABET, so the null is
    1/|alphabet| per byte and the exact-4 metric is not hopeless.  With a
    board (a FactStream or ``(keys, payloads)``) the facts are drawn from it
    with replacement and ``fact_idx`` records the board index -- the key a
    fact-level split needs.
    """
    n_facts, n = int(n_facts), int(n)
    if n_facts < 2:
        raise ValueError("the stream needs at least 2 facts")
    if board is None:
        keys = rng.integers(0, 256, size=(n, n_facts, KEY_LEN)).astype(np.uint8)
        payloads = _draw(rng, alphabet, (n, n_facts, PAYLOAD_LEN))
        return FactStream(keys=keys, payloads=payloads)
    board_keys, board_pays = _board_arrays(board)
    idx = rng.integers(0, len(board_keys), size=(n, n_facts))
    return FactStream(keys=board_keys[idx], payloads=board_pays[idx],
                      fact_idx=idx)


def build_sequences(kind: str, stream: FactStream, gap: int,
                    rng: np.random.Generator,
                    alphabet: np.ndarray | None = None,
                    gap_bytes: np.ndarray | None = None) -> np.ndarray:
    """The fixed-length byte sequences of one cell: (n, L), L = 8F + d + 4.

    kind
      ``"stream"``        [F_1..F_N][d gap bytes][CUE=KEY_N]
      ``"stream_nuis2"``  the same with the newest fact's KEY and PAYLOAD
                          replaced and the cue replaced with the new key: the
                          target is provably absent from state AND weights
                          (the readout's nuisance control)
      ``"stream_nuis1"``  the same with the newest PAYLOAD replaced but its
                          KEY (and the cue) kept: a model that memorised the
                          fact can still answer from its weights (the COPY
                          control)

    Every row is exactly L bytes: the sequence ends with the cue, so the
    state read at t == L-1 IS the state at the cue and no zero padding is
    ever inserted.  ``gap_bytes`` (n, d) replaces the random gap so a cell
    and its control can share the exact same gap content and differ in
    exactly one thing.
    """
    keys = np.asarray(stream.keys)
    payloads = np.asarray(stream.payloads)
    n, n_facts = keys.shape[0], keys.shape[1]
    d = int(gap)
    if d < 0:
        raise ValueError(f"gap must be >= 0; got {d}")
    L = FACT_LEN * n_facts + d + KEY_LEN

    pay = payloads.copy()
    if kind == "stream":
        pass
    elif kind in ("stream_nuis1", "stream_nuis2"):
        pay[:, n_facts - 1] = _draw(rng, alphabet, (n, PAYLOAD_LEN))
    else:
        raise ValueError(f"unknown sequence kind {kind!r}")
    facts = np.concatenate([keys, pay], axis=2)
    if kind == "stream_nuis2":
        new_keys = _draw(rng, None, (n, KEY_LEN))
        facts[:, n_facts - 1, :KEY_LEN] = new_keys
        cue = new_keys
    else:
        cue = keys[:, n_facts - 1]

    seq = np.empty((n, L), dtype=np.uint8)
    seq[:, :FACT_LEN * (n_facts - 1)] = facts[:, :n_facts - 1].reshape(n, -1)
    seq[:, FACT_LEN * (n_facts - 1):FACT_LEN * n_facts] = facts[:, n_facts - 1]
    if gap_bytes is None:
        seq[:, FACT_LEN * n_facts:FACT_LEN * n_facts + d] = rng.integers(
            0, 256, size=(n, d)).astype(np.uint8)
    else:
        g = np.asarray(gap_bytes, dtype=np.uint8)
        if g.shape != (n, d):
            raise ValueError(f"gap_bytes {g.shape} != {(n, d)}")
        seq[:, FACT_LEN * n_facts:FACT_LEN * n_facts + d] = g
    seq[:, FACT_LEN * n_facts + d:] = cue
    assert seq.shape == (n, L), (seq.shape, (n, L))
    return seq


# ---------------------------------------------------------------------------
# readout cells: matched null, coverage, verdict
# ---------------------------------------------------------------------------
def _split(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The split every readout's coverage report refers to: permutation by
    seed, first half fit, remainder test (the fork's ``d5._split``)."""
    idx = np.random.default_rng(seed).permutation(n)
    n_train = max(4, n // 2)
    return idx[:n_train], idx[n_train:]


def _se_per_byte(p: float, n: int, *, n_test: int | None = None) -> float:
    """SE of a per-byte rate over the test half."""
    denom = max(1, int(n_test)) if n_test is not None else max(1, n - max(4, n // 2))
    return float(math.sqrt(max(p * (1.0 - p), 0.0) / denom))


def coverage_report(targets: np.ndarray, train_rows: np.ndarray,
                    test_rows: np.ndarray, alphabet_size: int) -> dict[str, Any]:
    """Class coverage of a cell: can the test half's labels even be produced?

    coverage            fraction of TEST-half label values that also occur
                        in the training half (pooled over byte positions)
    coverage_pos        the same, per byte position
    train_distinct      how many distinct label values the training half has
    train_distinct_frac the same, as a fraction of the EFFECTIVE alphabet
    train_distinct_frac256  the same, as a fraction of the 256 byte values
    """
    y = np.asarray(targets)
    if y.ndim == 1:
        y = y[:, None]
    cov_pos: list[float] = []
    all_train: set[int] = set()
    pooled_hits = pooled_n = 0
    for j in range(y.shape[1]):
        vals = np.unique(y[train_rows, j])
        all_train.update(int(v) for v in vals)
        hits = np.isin(y[test_rows, j], vals)
        cov_pos.append(float(hits.mean()))
        pooled_hits += int(hits.sum())
        pooled_n += int(len(test_rows))
    return {
        "coverage": float(pooled_hits / max(pooled_n, 1)),
        "coverage_pos": cov_pos,
        "train_distinct": len(all_train),
        "train_distinct_frac": float(len(all_train) / max(int(alphabet_size), 1)),
        "train_distinct_frac256": float(len(all_train) / 256.0),
    }


def cell_verdict(cell: Mapping[str, Any],
                 coverage: Mapping[str, Any]) -> str:
    """SIGNAL / NULL / UNPOWERED for one cell (the fork's ``d5.verdict``).

    UNPOWERED  the training half does not cover the effective alphabet (or
               the test half's values are largely unseen): the cell cannot
               be interpreted either way.
    SIGNAL     the cell beats its own MATCHED NULL by more than 2 SE.
    NULL       the cell does not beat its own matched null.
    """
    if cell.get("per_byte") is None:
        return "UNPOWERED"
    if (coverage["coverage"] < 0.9 or
            coverage["train_distinct_frac"] < 0.9):
        return "UNPOWERED"
    if cell["per_byte"] > cell["null_per_byte"] + 2.0 * cell["se_per_byte"]:
        return "SIGNAL"
    return "NULL"


def make_cell(name: str, predictions: np.ndarray, targets: np.ndarray,
              seed: int, alphabet_size: int,
              note: str | None = None,
              expect_signal: bool = True) -> dict[str, Any]:
    """One cell from a FIXED readout's predictions + its MATCHED NULL.

    The null is the same predictions against PERMUTED labels (same rows,
    same split, the same fixed readout -- a fixed readout is never refit on
    the null).  A cell that does not beat its own null is NULL, whatever its
    raw accuracy; a coverage-limited cell is UNPOWERED.
    """
    Y = np.asarray(targets, dtype=np.int64)
    P = np.asarray(predictions, dtype=np.int64)
    if P.shape != Y.shape:
        raise ValueError(f"{name}: predictions {P.shape} != targets {Y.shape}")
    n = int(Y.shape[0])
    per_byte = float((P == Y).mean())
    axes = tuple(range(1, Y.ndim)) if Y.ndim > 1 else None
    exact = float((P == Y).all(axis=axes).mean()) if axes else per_byte
    perm = np.random.default_rng(seed + 7919).permutation(n)
    null_per_byte = float((P == Y[perm]).mean())
    null_exact = (float((P == Y[perm]).all(axis=axes).mean())
                  if axes else null_per_byte)
    tr, te = _split(n, seed)
    cov = coverage_report(Y, tr, te, alphabet_size)
    out: dict[str, Any] = {
        "cell": name,
        "n": n,
        "per_byte": per_byte,
        "exact4": exact,
        "se_per_byte": _se_per_byte(per_byte, n),
        "null_per_byte": null_per_byte,
        "null_exact4": null_exact,
        "null_method": ("permuted labels, same rows, same split, the same "
                        "fixed readout (never refit on the null)"),
        "coverage": cov,
        "label_alphabet_size": int(alphabet_size),
        "chance_per_byte": 1.0 / alphabet_size,
        "chance_exact4": (1.0 / alphabet_size) ** (Y.shape[1] if Y.ndim > 1 else 1),
    }
    if note:
        out["note"] = note
    out["verdict"] = cell_verdict(out, cov)
    if not expect_signal:
        out["expected"] = "NULL (this is a control; SIGNAL here is a leak)"
    return out


# ---------------------------------------------------------------------------
# the fitted component: FACT-LEVEL split, DIAGNOSTIC ONLY
# ---------------------------------------------------------------------------
def fact_split(fact_idx: np.ndarray,
               board_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit/test rows for a fitted component: the target fact's BOARD index
    in the first half of the board fits, the rest tests.

    Rows of a finite board SHARE facts; a row-level split would let the fit
    half teach the readout the (key -> payload) table of the very facts the
    test half asks about.
    """
    idx = np.asarray(fact_idx)
    half = int(board_size) // 2
    return np.where(idx < half)[0], np.where(idx >= half)[0]


def _standardize(Xa: np.ndarray, Xb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = Xa.mean(axis=0, keepdims=True)
    sd = Xa.std(axis=0, keepdims=True) + 1e-8
    return (Xa - mu) / sd, (Xb - mu) / sd


def _one_hot(y: np.ndarray, k: int = 256) -> np.ndarray:
    out = np.zeros((len(y), k), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out


def _ridge_predict(Xa: np.ndarray, ya: np.ndarray, Xb: np.ndarray,
                   lam: float) -> np.ndarray:
    Za, Zb = _standardize(np.asarray(Xa, np.float64), np.asarray(Xb, np.float64))
    ya = np.asarray(ya, np.int64)
    if ya.ndim == 1:
        ya = ya[:, None]
    G = Za @ Za.T
    reg = float(lam) * np.eye(len(Za))
    preds = []
    for j in range(ya.shape[1]):
        alpha = np.linalg.solve(G + reg, _one_hot(ya[:, j]))
        preds.append((Zb @ Za.T @ alpha).argmax(axis=1))
    return np.stack(preds, axis=1)


def fit_ridge_readout(states: np.ndarray, targets: np.ndarray,
                      fit_rows: np.ndarray, test_rows: np.ndarray,
                      lams: tuple[float, ...] = DEFAULT_LAMS,
                      seed: int = 0) -> dict[str, Any]:
    """DIAGNOSTIC ONLY: a dual-form ridge readout (the fork's readout
    convention) on an explicit fit/test row set.

    The lambda is chosen on an inner hold-out carved out of the fit rows
    (never on the test rows), then refit on all fit rows.  Never a headline:
    a refitted probe measures the state's copyability, not what the model
    learned.
    """
    X = np.asarray(states, dtype=np.float64)
    Y = np.asarray(targets, dtype=np.int64)
    if Y.ndim == 1:
        Y = Y[:, None]
    fit_rows = np.asarray(fit_rows)
    test_rows = np.asarray(test_rows)
    if len(fit_rows) < 8 or len(test_rows) < 8:
        raise ValueError("a fitted cell needs >= 8 fit and >= 8 test rows")
    inner = np.random.default_rng(seed).permutation(len(fit_rows))
    half = max(4, len(fit_rows) // 2)
    ia, ib = fit_rows[inner[:half]], fit_rows[inner[half:]]
    best_acc, best_lam = -1.0, float(lams[0])
    for lam in lams:
        acc = float((_ridge_predict(X[ia], Y[ia], X[ib], lam) == Y[ib]).mean())
        if acc > best_acc:
            best_acc, best_lam = acc, float(lam)
    pred = _ridge_predict(X[fit_rows], Y[fit_rows], X[test_rows], best_lam)
    truth = Y[test_rows]
    per_byte = float((pred == truth).mean())
    exact = float((pred == truth).all(axis=1).mean())
    return {"predictions": pred, "per_byte": per_byte, "exact4": exact,
            "lam": best_lam, "inner_accuracy": best_acc,
            "n_fit": int(len(fit_rows)), "n_test": int(len(test_rows))}


def make_fitted_cell(name: str, states: np.ndarray, targets: np.ndarray,
                     fact_idx: np.ndarray, board_size: int, seed: int = 0,
                     alphabet_size: int = 16,
                     lams: tuple[float, ...] = DEFAULT_LAMS
                     ) -> dict[str, Any] | None:
    """A FITTED readout cell -- DIAGNOSTIC ONLY, never a headline -- split
    over BOARD FACTS (:func:`fact_split`), with its own matched null (labels
    permuted, the same fact-level split, refit on the same rows).

    Returns None when the board is too small for both halves.
    """
    tr, te = fact_split(fact_idx, board_size)
    if len(tr) < 8 or len(te) < 8:
        return None
    Y = np.asarray(targets, dtype=np.int64)
    if Y.ndim == 1:
        Y = Y[:, None]
    fit = fit_ridge_readout(states, Y, tr, te, lams=lams, seed=seed)
    perm = np.random.default_rng(seed + 7919).permutation(len(Y))
    null = fit_ridge_readout(states, Y[perm], tr, te, lams=lams, seed=seed)
    cov = coverage_report(Y, tr, te, alphabet_size)
    out: dict[str, Any] = {
        "cell": name,
        "n": int(len(Y)),
        "readout": "fitted ridge -- DIAGNOSTIC ONLY, never a headline",
        "split": ("FACT-LEVEL (disjoint over board facts): fit rows = the "
                  "target fact's board index < board_size//2; test rows = "
                  ">= half"),
        "split_type": "fact_level",
        "split_over": "board_facts",
        "per_byte": fit["per_byte"],
        "exact4": fit["exact4"],
        "se_per_byte": _se_per_byte(fit["per_byte"], len(Y), n_test=fit["n_test"]),
        "lam": fit["lam"],
        "null_per_byte": null["per_byte"],
        "null_exact4": null["exact4"],
        "null_method": ("permuted labels, the SAME fact-level split, refit "
                        "on the same rows"),
        "coverage": cov,
        "label_alphabet_size": int(alphabet_size),
        "chance_per_byte": 1.0 / alphabet_size,
        "chance_exact4": (1.0 / alphabet_size) ** Y.shape[1],
    }
    out["verdict"] = cell_verdict(out, cov)
    return out


# ---------------------------------------------------------------------------
# NO-REGRESSION: the corrected inequality
# ---------------------------------------------------------------------------
def no_regression_verdict(delta_ce: float | None,
                          pilot_se: float | None = None,
                          thresholds: CLThresholds = DEFAULT_THRESHOLDS
                          ) -> dict[str, Any]:
    """The unified inequality on dCE = CE(post) - CE(pre).

        PASS       dCE <= max(+0.02 nats/B, 2 x pilot SE)
        FAIL/flag  dCE > +0.02 nats/B AND dCE > 2 x pilot SE

    Without ``pilot_se`` the ``max()`` cannot be formed: a dCE at or below
    the +0.02 floor still PASSes (the bound is at least the floor), anything
    above it is UNMEASURED -- never PASS.
    """
    t = thresholds
    if delta_ce is None:
        return {"status": "UNMEASURED", "flagged": False, "delta_ce": None,
                "pilot_se": pilot_se, "bound": None,
                "why": "no CE delta (both CE cells are needed: dCE is a "
                       "difference, not a level)"}
    delta = float(delta_ce)
    if not math.isfinite(delta):
        return {"status": "UNMEASURED", "flagged": False, "delta_ce": delta,
                "pilot_se": pilot_se, "bound": None,
                "why": f"non-finite dCE ({delta}): cannot evaluate regression bound"}
    if not (
        math.isfinite(t.max_delta_nats_per_byte)
        and math.isfinite(t.pilot_se_multiplier)
    ):
        return {"status": "UNMEASURED", "flagged": False, "delta_ce": delta,
                "pilot_se": pilot_se, "bound": None,
                "why": "non-finite no-regression threshold(s): cannot evaluate regression bound"}
    if pilot_se is None:
        if delta <= t.max_delta_nats_per_byte:
            return {"status": "PASS", "flagged": False, "delta_ce": delta,
                    "pilot_se": None,
                    "bound": t.max_delta_nats_per_byte,
                    "why": (f"dCE = {delta:.4f} <= the +0.02 floor: inside "
                            "max(+0.02, 2 x SE) for any SE")}
        return {"status": "UNMEASURED", "flagged": False, "delta_ce": delta,
                "pilot_se": None, "bound": None,
                "why": ("dCE is above the +0.02 floor and no pilot SE was "
                        "given: max(+0.02, 2 x SE) is unknown, so the "
                        "inequality cannot be evaluated")}
    se = float(pilot_se)
    if not math.isfinite(se):
        return {"status": "UNMEASURED", "flagged": False, "delta_ce": delta,
                "pilot_se": se, "bound": None,
                "why": f"non-finite pilot_se ({se}): cannot evaluate regression bound"}
    bound = t.no_regression_bound(se)
    if not math.isfinite(bound):
        return {"status": "UNMEASURED", "flagged": False, "delta_ce": delta,
                "pilot_se": se, "bound": None,
                "why": f"non-finite bound ({bound}): cannot evaluate regression bound"}
    passed = delta <= bound
    flagged = (delta > t.max_delta_nats_per_byte and
               delta > t.pilot_se_multiplier * se)
    return {
        "status": "PASS" if passed else "FAIL",
        "flagged": bool(flagged),
        "delta_ce": delta,
        "pilot_se": se,
        "bound": bound,
        "max_delta_nats_per_byte": t.max_delta_nats_per_byte,
        "pilot_se_multiplier": t.pilot_se_multiplier,
        "why": (f"dCE = {delta:.6f} vs the bound max({t.max_delta_nats_per_byte}, "
                f"{t.pilot_se_multiplier} x {se}) = {bound:.6f}"),
    }


# ---------------------------------------------------------------------------
# quarantine: probe facts never reach the store or the surprise buffer
# ---------------------------------------------------------------------------
def _stream_facts(stream: FactStream) -> np.ndarray:
    return stream.facts.reshape(-1, FACT_LEN)


def _container_facts(container: Any) -> np.ndarray | None:
    """Read a container's stored facts as (m, 8) uint8, generically.

    Supported: None (nothing to check), an object with ``facts()``, an object
    with ``keys``/``payloads``, or an array-like of fact rows.
    """
    if container is None:
        return None
    if hasattr(container, "facts") and callable(container.facts):
        arr = np.asarray(container.facts(), dtype=np.uint8)
    elif hasattr(container, "keys") and hasattr(container, "payloads"):
        keys = np.asarray(container.keys, dtype=np.uint8).reshape(-1, KEY_LEN)
        pays = np.asarray(container.payloads, dtype=np.uint8).reshape(
            -1, PAYLOAD_LEN)
        if len(keys) != len(pays):
            raise ValueError("a container's keys and payloads must align")
        arr = np.concatenate([keys, pays], axis=1)
    else:
        arr = np.asarray(container, dtype=np.uint8)
    if arr.size == 0:
        return np.zeros((0, FACT_LEN), dtype=np.uint8)
    return arr.reshape(-1, FACT_LEN)


def quarantine_check(probe_facts: np.ndarray,
                     containers: Mapping[str, Any] | None = None
                     ) -> dict[str, Any]:
    """Are any probe facts present in the given containers?

    ``clean`` is only established over the containers actually supplied;
    ``checked`` counts them, so a call with nothing to check is not a pass
    (the caller decides -- :func:`evaluate_cl` reports NOT_APPLICABLE).
    """
    probe = np.asarray(probe_facts, dtype=np.uint8).reshape(-1, FACT_LEN)
    probe_rows = {bytes(row) for row in probe}
    report: dict[str, Any] = {"probe_facts": len(probe_rows), "containers": {},
                              "checked": 0, "leaked": 0}
    for name, container in (containers or {}).items():
        rows = _container_facts(container)
        if rows is None:
            continue
        report["checked"] += 1
        overlap = probe_rows & {bytes(row) for row in rows}
        report["containers"][name] = {"rows": int(len(rows)),
                                      "leaked": len(overlap)}
        report["leaked"] += len(overlap)
    report["clean"] = report["leaked"] == 0
    return report


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def _arms_of(model: Any) -> dict[str, Any]:
    """The model's arms: a mapping, or a bare arm used as ``"core"``."""
    if model is None:
        return {}
    arms = getattr(model, "arms", None)
    if arms is None:
        if isinstance(model, Arm):
            return {"core": model}
        raise TypeError("model must be an arm (encode/recall) or expose .arms")
    arms = dict(arms)
    for name, arm in arms.items():
        if not isinstance(arm, Arm):
            raise TypeError(f"arm {name!r} does not implement encode/recall")
    return arms


def _predict(arm: Any, sequences: np.ndarray) -> np.ndarray:
    states = np.asarray(arm.encode(sequences), dtype=np.float64)
    if states.ndim != 2 or states.shape[0] != len(sequences):
        raise ValueError(
            f"encode must return (n, d) for n={len(sequences)}; "
            f"got {states.shape}")
    pred = np.asarray(arm.recall(states), dtype=np.int64)
    if pred.ndim == 1:
        pred = pred[:, None]
    if pred.shape[0] != len(sequences):
        raise ValueError(
            f"recall must return n={len(sequences)} rows; got {pred.shape}")
    return pred


def _cell_sequences(stream: FactStream, gap: int,
                    rng: np.random.Generator,
                    alphabet: np.ndarray | None) -> dict[str, np.ndarray]:
    return {
        "stream": build_sequences("stream", stream, gap, rng, alphabet),
        "nuisance": build_sequences("stream_nuis2", stream, gap, rng, alphabet),
        "copy_control": build_sequences("stream_nuis1", stream, gap, rng,
                                        alphabet),
    }


def _acquire_summary(arm: Any, seqs: Mapping[str, np.ndarray],
                     stream: FactStream, seed: int, alphabet_size: int,
                     gap: int, thresholds: CLThresholds) -> dict[str, Any]:
    Y = stream.payloads[:, -1].astype(np.int64)
    lag_cue = int(gap) + PAYLOAD_LEN
    cell = make_cell(
        "acquire", _predict(arm, seqs["stream"]), Y, seed, alphabet_size,
        note=("the NEWEST fact of the stream, read at the cue with the "
              "model's own head"))
    nuisance = make_cell(
        "acquire_nuisance", _predict(arm, seqs["nuisance"]), Y, seed,
        alphabet_size, expect_signal=False,
        note=("NUISANCE: the target fact's KEY and PAYLOAD are both replaced "
              "and the cue with them, so the target is absent from the state "
              "AND from the weights.  SIGNAL here = the readout invents."))
    copy = make_cell(
        "acquire_copy_control", _predict(arm, seqs["copy_control"]), Y, seed,
        alphabet_size, expect_signal=False,
        note=("COPY CONTROL (reported, not a void): the target's PAYLOAD is "
              "replaced but its KEY is kept, so a model that memorised the "
              "fact can still answer from its weights."))
    if lag_cue > HORIZON_B:
        status, why = "UNMEASURED", (
            f"the target sits {lag_cue} B behind the cue, beyond the "
            f"{HORIZON_B} B horizon: the cell measures nothing")
    elif cell["verdict"] == "UNPOWERED":
        status, why = "UNPOWERED", "the cell is coverage-limited"
    elif cell["verdict"] != "SIGNAL":
        status, why = "NULL", "the cell does not beat its own matched null"
    elif nuisance["verdict"] == "SIGNAL":
        status, why = "LEAK", (
            "the nuisance control beats its own null: the readout invents "
            "signal, so the cell cannot be trusted")
    elif cell["exact4"] < thresholds.acquire_exact4:
        status, why = "FAIL", (
            f"exact-4 {cell['exact4']:.4f} < the threshold "
            f"{thresholds.acquire_exact4}")
    else:
        status, why = "PASS", (
            f"exact-4 {cell['exact4']:.4f} >= {thresholds.acquire_exact4}, "
            "matched null and nuisance clean")
    return {
        "status": status, "why": why,
        "exact4": cell["exact4"], "per_byte": cell["per_byte"],
        "se_per_byte": cell["se_per_byte"],
        "null_per_byte": cell["null_per_byte"],
        "null_exact4": cell["null_exact4"],
        "coverage": cell["coverage"], "verdict": cell["verdict"],
        "nuisance_verdict": nuisance["verdict"],
        "copy_control_verdict": copy["verdict"],
        "copy_control_flagged": copy["verdict"] == "SIGNAL",
        "lag_bytes_cue": lag_cue, "in_horizon": lag_cue <= HORIZON_B,
        "threshold": thresholds.acquire_exact4,
        "readout": ("the model's own trained head/adapter (never a refitted "
                    "probe)"),
        "cells": {"acquire": cell, "nuisance": nuisance,
                  "copy_control": copy},
    }


def _retain_summary(post_arm: Any, pre_arm: Any,
                    seqs: Mapping[str, np.ndarray] | None,
                    replay: FactStream | None, seed: int, alphabet_size: int,
                    gap: int, thresholds: CLThresholds) -> dict[str, Any]:
    lag_cue = int(gap) + PAYLOAD_LEN
    base: dict[str, Any] = {
        "threshold": thresholds.retain_ratio,
        "lag_bytes_cue": lag_cue, "in_horizon": lag_cue <= HORIZON_B,
        "ratio_per_byte": None, "ratio_se": None,
        "pre_per_byte": None, "post_per_byte": None,
        "pre_verdict": None, "post_verdict": None,
        "nuisance_verdict": None, "copy_control_verdict": None,
        "pre_coverage": None, "post_coverage": None,
        "pre_null_per_byte": None, "post_null_per_byte": None,
    }
    if replay is None:
        return dict(base, status="UNMEASURED",
                    why="no replay stream was given")
    if seqs is None:
        return dict(base, status="UNMEASURED",
                    why="no replay sequences were built")
    if pre_arm is None:
        return dict(base, status="UNMEASURED",
                    why=("no pre-stream snapshot: the RETAIN ratio is a "
                         "difference (post/pre) and cannot be formed from one "
                         "checkpoint"))
    Y = replay.payloads[:, -1].astype(np.int64)
    post = make_cell("retain_post", _predict(post_arm, seqs["stream"]), Y,
                     seed, alphabet_size,
                     note="the replayed pre-stream fact, after the stream")
    pre = make_cell("retain_pre", _predict(pre_arm, seqs["stream"]), Y,
                    seed, alphabet_size,
                    note="the same replayed fact, before the stream")
    nuisance = make_cell("retain_nuisance", _predict(post_arm, seqs["nuisance"]),
                         Y, seed, alphabet_size, expect_signal=False,
                         note=("NUISANCE: the target fact's KEY and PAYLOAD "
                               "are both replaced, so the target is absent "
                               "from state and weights."))
    copy = make_cell("retain_copy_control",
                     _predict(post_arm, seqs["copy_control"]), Y, seed,
                     alphabet_size, expect_signal=False,
                     note=("COPY CONTROL: payload replaced, key kept.  For "
                           "RETAIN this is the retention signature (a model "
                           "answering from its weights IS retaining), "
                           "reported, not a void."))
    ratio = ratio_se = None
    if pre["per_byte"] > 0:
        ratio = post["per_byte"] / pre["per_byte"]
        ratio_se = ratio * math.sqrt(
            (pre["se_per_byte"] / pre["per_byte"]) ** 2 +
            (post["se_per_byte"] / post["per_byte"]) ** 2)
    out = dict(base, post_per_byte=post["per_byte"],
               pre_per_byte=pre["per_byte"],
               post_verdict=post["verdict"], pre_verdict=pre["verdict"],
               post_null_per_byte=post["null_per_byte"],
               pre_null_per_byte=pre["null_per_byte"],
               post_coverage=post["coverage"], pre_coverage=pre["coverage"],
               nuisance_verdict=nuisance["verdict"],
               copy_control_verdict=copy["verdict"],
               ratio_per_byte=ratio, ratio_se=ratio_se,
               cells={"post": post, "pre": pre, "nuisance": nuisance,
                      "copy_control": copy})
    if not out["in_horizon"]:
        out.update(status="UNMEASURED",
                   why=(f"the target sits {lag_cue} B behind the cue, beyond "
                        f"the {HORIZON_B} B horizon: the cell measures "
                        "nothing"))
    elif post["verdict"] != "SIGNAL" or pre["verdict"] != "SIGNAL":
        out.update(status="UNMEASURED",
                   why=(f"one side does not beat its own matched null "
                        f"(pre={pre['verdict']}, post={post['verdict']}): the "
                        "ratio would be a ratio of two nulls"))
    elif ratio is None:
        out.update(status="UNMEASURED",
                   why="the pre-stream recall is zero; the ratio is undefined")
    elif nuisance["verdict"] == "SIGNAL":
        out.update(status="UNMEASURED",
                   why=("the nuisance control beats its own null: the readout "
                        "invents signal, so the ratio cannot be trusted"))
    else:
        out.update(status=("PASS" if ratio >= thresholds.retain_ratio
                           else "FAIL"),
                   why=(f"post/pre = {ratio:.4f} vs the threshold "
                        f"{thresholds.retain_ratio}"))
    return out


# ---------------------------------------------------------------------------
# the ruler
# ---------------------------------------------------------------------------
def evaluate_cl(model: Any, probes: CLProbes) -> CLResult:
    """Score one model (or model family) on one probe set.

    Read-only: only ``encode``/``recall`` are ever called.  If a probe fact is
    found in the store or the surprise buffer before or after the run, the
    run is a LEAK and every headline number is UNMEASURED.
    """
    if not isinstance(probes, CLProbes):
        raise TypeError("probes must be a CLProbes")
    if not isinstance(probes.stream, FactStream):
        raise TypeError("probes.stream must be a FactStream")
    thresholds = probes.thresholds
    d = int(probes.gap)
    alphabet = (None if probes.alphabet is None
                else np.asarray(probes.alphabet, dtype=np.uint8))
    alphabet_size = 256 if alphabet is None else int(len(alphabet))
    seed = int(probes.seed)

    probe_facts = _stream_facts(probes.stream)
    if probes.replay is not None:
        if not isinstance(probes.replay, FactStream):
            raise TypeError("probes.replay must be a FactStream")
        probe_facts = np.concatenate([probe_facts, _stream_facts(probes.replay)])
    containers = {"store": probes.store,
                  "surprise_buffer": probes.surprise_buffer}

    controls: dict[str, Any] = {
        "setting": {
            "gap": d, "seed": seed,
            "facts": probes.stream.n_facts,
            "n": probes.stream.n,
            "alphabet_size": alphabet_size,
            "chance_per_byte": 1.0 / alphabet_size,
            "chance_exact4": (1.0 / alphabet_size) ** PAYLOAD_LEN,
            "horizon_B": HORIZON_B,
            "thresholds": {
                "acquire_exact4": thresholds.acquire_exact4,
                "retain_ratio": thresholds.retain_ratio,
                "max_delta_nats_per_byte": thresholds.max_delta_nats_per_byte,
                "pilot_se_multiplier": thresholds.pilot_se_multiplier,
            },
            "note": ("thresholds are fork defaults, re-lockable from pilot "
                     "variance via CLProbes.thresholds"),
        },
    }

    quarantine_before = quarantine_check(probe_facts, containers)
    controls["quarantine"] = {"before": quarantine_before}
    if quarantine_before["checked"] == 0:
        controls["quarantine"]["status"] = "NOT_APPLICABLE"
    elif not quarantine_before["clean"]:
        controls["quarantine"]["status"] = "LEAK"
        controls["quarantine"]["why"] = (
            "probe facts were already in the store or the surprise buffer "
            "before the run")
        return CLResult(UNMEASURED, UNMEASURED, UNMEASURED, UNMEASURED,
                        False, controls)

    arms = _arms_of(model)
    if "core" not in arms:
        raise ValueError("the model must expose a 'core' arm")
    pre_arms = _arms_of(probes.pre_model)

    rng = np.random.default_rng(seed)
    stream_seqs = _cell_sequences(probes.stream, d, rng, alphabet)
    replay_seqs = (None if probes.replay is None
                   else _cell_sequences(probes.replay, d, rng, alphabet))

    per_arm: dict[str, dict[str, Any]] = {}
    for name, arm in arms.items():
        pre_arm = pre_arms.get(name, pre_arms.get("core"))
        per_arm[name] = {
            "acquire": _acquire_summary(arm, stream_seqs, probes.stream, seed,
                                        alphabet_size, d, thresholds),
            "retain": _retain_summary(arm, pre_arm, replay_seqs, probes.replay,
                                      seed, alphabet_size, d, thresholds),
        }

    if probes.heldout is not None:
        if not isinstance(probes.heldout, FactStream):
            raise TypeError("probes.heldout must be a FactStream")
        heldout_seqs = _cell_sequences(probes.heldout, d, rng, alphabet)
        for name, arm in arms.items():
            per_arm[name]["acquire_heldout"] = _acquire_summary(
                arm, heldout_seqs, probes.heldout, seed, alphabet_size, d,
                thresholds)

    quarantine_after = quarantine_check(probe_facts, containers)
    controls["quarantine"]["after"] = quarantine_after
    if "status" not in controls["quarantine"]:
        if quarantine_after["checked"] == 0:
            controls["quarantine"]["status"] = "NOT_APPLICABLE"
        else:
            controls["quarantine"]["status"] = (
                "CLEAN" if quarantine_after["clean"] else "LEAK")
    leak = controls["quarantine"]["status"] == "LEAK"
    if leak:
        controls["quarantine"]["why"] = (
            "probe facts appeared in the store or the surprise buffer "
            "during the run: the ruler is not read-only")

    core = per_arm["core"]
    acquire = (core["acquire"]["exact4"]
               if core["acquire"]["status"] in ("PASS", "FAIL", "NULL")
               else UNMEASURED)

    def retain_value(name: str) -> float:
        summary = per_arm.get(name, {}).get("retain")
        if summary is None or summary["status"] not in ("PASS", "FAIL"):
            return UNMEASURED
        return float(summary["ratio_per_byte"])

    retain_core = retain_value("core")
    retain_store = retain_value("store")
    retain_experts = retain_value("experts")

    delta = (float(probes.ce_post) - float(probes.ce_pre)
             if probes.ce_pre is not None and probes.ce_post is not None
             else None)
    nr = no_regression_verdict(delta, probes.pilot_se, thresholds)

    controls["acquire"] = {
        "headline_arm": "core",
        "status": core["acquire"]["status"],
        "why": core["acquire"]["why"],
        "per_arm": {name: arm["acquire"] for name, arm in per_arm.items()},
    }
    if any("acquire_heldout" in arm for arm in per_arm.values()):
        controls["acquire"]["per_arm_heldout"] = {
            name: arm["acquire_heldout"] for name, arm in per_arm.items()
            if "acquire_heldout" in arm}
        controls["acquire"]["heldout_note"] = (
            "a never-trained board: a memorisation of the stream cannot pass "
            "it (the stronger claim)")
    controls["retain"] = {
        "status": "UNMEASURED",
        "per_arm": {name: arm["retain"] for name, arm in per_arm.items()},
        "note": ("post/pre ratio of the replayed pre-stream facts, each side "
                 "against its own matched null and nuisance control; "
                 "core-only / +store / +experts are separate arms"),
    }
    if retain_core == retain_core:  # measured (not NaN)
        controls["retain"]["status"] = per_arm["core"]["retain"]["status"]
    controls["no_regression"] = nr

    if leak:
        acquire = retain_core = retain_store = retain_experts = UNMEASURED
        controls["acquire"]["status"] = "LEAK"
        controls["retain"]["status"] = "LEAK"
        controls["no_regression"] = dict(nr, status="UNMEASURED")
        nr = controls["no_regression"]

    return CLResult(
        acquire=acquire,
        retain_core=retain_core,
        retain_store=retain_store,
        retain_experts=retain_experts,
        no_regression=bool(nr["status"] == "PASS"),
        controls=controls,
    )
