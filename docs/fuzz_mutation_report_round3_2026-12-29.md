# Round 3 AST mutation report — 2026-12-29

The campaign ran on CPU against isolated copies of `src/` under `/tmp`, using
15 mutants per module and a 30 second per-mutant timeout. The baseline used the
existing module test files. The post-hardening run added
`tests/test_mutation_hardening_r3.py` to every module's test selection.

| Module | Total | Killed (base → post) | Survived (base → post) | Timeout (base → post) | Syntax error (base → post) | Invalid (base → post) | Baseline kill rate | Post-hardening kill rate | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cl/lora.py` | 15 | 9 → 15 | 6 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 60.00% | 100.00% | +40.00 pp |
| `eval/cl_ruler.py` | 15 | 10 → 15 | 5 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 66.67% | 100.00% | +33.33 pp |
| `eval/retrieval.py` | 15 | 13 → 15 | 2 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 86.67% | 100.00% | +13.33 pp |
| `data/contamination.py` | 15 | 15 → 15 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 100.00% | 100.00% | +0.00 pp |
| **Total** | **60** | **47 → 60** | **13 → 0** | **0 → 0** | **0 → 0** | **0 → 0** | **78.33%** | **100.00%** | **+21.67 pp** |

## Baseline survivor classification

All 13 baseline survivors were non-equivalent, reachable validation mutations
that existing coverage did not exercise. The added focused tests kill all 13:

- `cl/lora.py` (6): positive-rank type and lower-bound checks, positive-alpha
  checks, and inferred LoRA dimension preservation.
- `eval/cl_ruler.py` (5): `None`, NaN, nonnumeric and finite numeric measurement
  classification, plus malformed `FactStream` key dimensions.
- `eval/retrieval.py` (2): accepting a one-shot iterable of `Slot` instances
  and rejecting an iterable containing a non-`Slot` value.
- `data/contamination.py` (0 survivors).

Equivalent survivors: 0. Unreachable survivors: 0. Uncovered survivors after
hardening: 0.

## Findings and hygiene

0 real `src/` bugs found. The baseline and post-hardening reports both have
`invalid=0`, `timeout=0`, and `syntax_error=0`. The focused test file passed all
18 cases on the clean source tree. `git diff -- src/` was empty after both
mutation campaigns. The Bash 3.2-compatible temporary copy of
`tools/check_secrets.sh` passed with `check_secrets: OK`.

## Mac M4 verification — 2026-12-29

Using Python 3.12.16 and pytest 9.2.0, `tests/test_fuzz_train_eval_contam.py`
passed **58/58** and `tests/test_mutation_hardening_r3.py` passed **18/18**
(76 passed total). One test-only fix was needed: the malformed LoRA tensor in
`test_lora_adapters_export_and_hotswap` now overrides the prefixed key already
present in the state dict, so the intended shape validation is reached.
**0 real `src/` bugs found.** Cross-model review verdict: assertions check
observable behavior and shape bounds; the LoRA mock is minimal for constructor
shape discovery, with no material tautological assertions or bad mocks found.
