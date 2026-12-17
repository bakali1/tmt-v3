# ADR-0014: Instruments slim-first - and the recorded n-gram port deviation

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §3.8
- **Gate that locks it:** binding plan principle - Phase 0 exit gate (`make gates` on CPU)

## Context

F12: the fork ran 14 plans, 13 proxy verdicts and 0 goal verdicts - instrument
polish consumed the budget. Phase 0 therefore includes only the instruments
needed to judge: CE ruler, CL ruler, run_card, kernel microbenchmark, hub port.
Speed-ruler polish is deferred.

The order-8 byte n-gram is a permanent baseline (F1: beating it is a floor, not
a goal). Its port is trimmed, not rewritten - but one deliberate behaviour
change is recorded here rather than hidden.

## Decision

Instruments slim-first: CE ruler + CL ruler + run_card + kernel microbenchmark +
hub port in Phase 0; speed-ruler polish deferred.

**Recorded n-gram port deviation.** The fork's `score_sequence` interpolates
with the lower-order probability shifted one position (`back[t] = f[j-1][t-1]`);
this port uses the standard same-target backoff `P_{j-1}(w | c')`, which is a
proper predictive distribution. Keying and counting are ported exactly and
gated (`gram_key` against a pure-Python count), the Jelinek-Mercer weight keeps
the fork default `r = 0.7`, and the byte-matched two-table protocol is
preserved.

## Alternatives considered (rejected)

- **Port the shifted-backoff behaviour bit-for-bit.** Rejected: it preserves a
  known flaw and yields a distribution that does not sum to one over the next
  byte - a bad ruler is worse than a different ruler.
- **Rewrite the n-gram from scratch.** Rejected: keying/counting were correct in
  the fork and are exactly what the gate checks.
- **Polish the speed ruler in Phase 0.** Rejected by the F12 guard.

## Consequences

Fork n-gram numbers are **not bit-comparable** with tmt3's: any comparison against
a fork-quoted baseline must be re-baselined in tmt3. The deviation is
intentional, documented and visible in `src/tmt3/eval/ngram.py`.

## Evidence

`tests/test_ce_ruler.py` and `tests/test_retrieval.py` (another worker's paths)
gate the CE/retrieval instruments; the n-gram gate is part of them.
