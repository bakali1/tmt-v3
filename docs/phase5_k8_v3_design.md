# Phase 5 K=8 sequential design and CE ruler v3

**UNLAUNCHED / AWAITING MORNING GO · 0.00 paid Colab CU**

Use the first 5, 6 or 7 stages of the following sequence. Reserve slot 1 for
FW replay and synth throughout. Lock each task centroid and freeze its adapter
at stage end. Reject stages beyond the preregistered count before routing,
including T8 at full capacity.

| Task | T1 | T2 | T3 | T4 | T5 | T6 | T7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Expected slot | 0 | 2 | 3 | 4 | 5 | 6 | 7 |

All eight adapters use rank 12 and alpha 24.0. At split layer 6 each costs
783,360 parameters. Including replay, 5/6/7 tasks occupy 4,700,160 / 5,483,520 /
6,266,880 parameters. ADR-0027 counts all resident slots, including spares,
so every design uses 6,266,880 / 49,362,560 = 12.70% (cap 15%).

CPU checks use orthogonal synthetic keys and AdamW updates. Require zero
routing flips on prior probes, frozen max absolute difference 0.0 and zero
unused adapter deltas (initialized A, zero B). These checks cover the prep
contract only. The runner retains the historical three-task default.

## Measurement

Preregister 16–32 disjoint v3 slices per domain, each with one context byte
and 20,000 scored bytes. Require at least N × 20,001 + 20,000 bytes per
domain. Report CE with standard error and the order-8 baseline. Check full
training bytes for overlap (#82). Reject boundary matches of at least 128 B
and interior matches of at least 512 B. For T0 reuse (#75), import no cached
NLLs if `per_slice_nll_sha256` is absent, invalid or mismatched, including
within-domain swaps that preserve the mean.

## Hypothesis ledger

Read-only audit of `experiments.sqlite` on 2026-12-31 found I-07, I-08 and
I-08v2 **KILLED / DO NOT RERUN**. Both surviving candidates remain unproven
at 50M and await morning approval.

- I-21+I-16 — rare-byte anchoring and upweighting.
- I-18 — short 64 B / 1024 B prefix routing.

## Five-task data receipt and launch blocker

#89 and `Phase5Prereg` did not pin T4/T5 sources, file selection, or a
training policy to guarantee slot order under non-orthogonal keys. This draft
chooses the following sources. See [the manifest](notes/phase5-data-manifest.json)
for archive and split digests. All files remain local under ignored `data/phase5/`.

| Domain | Source | License | Documents | File bytes | Eval bytes |
| --- | --- | --- | ---: | ---: | ---: |
| T4 Python code | python/cpython v3.12.7, Lib/**/*.py excluding test paths | PSF-2.0 | 200 | 4,246,241 | 457,886 |
| T5 locale names | unicode-org/cldr release-46, common/main/*.xml, localeDisplayNames | Unicode-3.0 | 170 | 5,275,063 | 491,419 |

Run `python tools/build_phase5_data.py --cache /tmp/phase5-archives` with the
historical Phase 4a files present. The builder verifies archive digests, removes
blank lines from Python files, and emits locale, category, code and display name
as tab-separated fields for CLDR. It orders files of 10,000–50,000 normalized
bytes by SHA-256 of their relative paths, fixes the first 90% of the requested
document count as training, then skips entire candidate files that overlap
training under #82. Each retained file forms one document. The sources exclude
T1's Doc/**/*.rst, Wikipedia, Gutenberg, FineWeb and probe inputs by construction.
The original seven files and manifest are linked unchanged.

**Full-blob #82 fails on historical T1.** A 567-byte interior match spans
aligned offsets 61,952 in eval and 1,807,210 in training. The builder checks all
42 eval/train pairs, writes the receipt and exits nonzero on failure. Do not
treat this dataset as cleared for a full-blob run. For historical comparison use v2 only, with the exact command
`--ce-ruler-version 2 --max-eval-bytes 128000` (note the CLI default is 120000),
and the receipt's v2 128,000-byte window checks cover 128,000 B windows only,
not other window caps. T1/T2/T3 have 240,937 / 234,051 / 174,985
held-out bytes, each below the 340,016 required by v3 with 16 slices. T4 and
T5 individually meet that minimum. Formal v3 needs new disjoint historical
splits and a new preregistration.

For `B2_PROTO --n-tasks 5 --n-experts 8 --rank 12 --alpha 24 --reserve-replay-slot
--replay-slot 1 --freeze-locked-slots`, stage order determines slot order.
During training only the current stage slot and replay slot are eligible.
Evaluation restores the full bank for similarity routing. The same sequence
extends to six or seven tasks with additional local files. This supervised
stage allocation differs from the historical similarity-based admission policy.
The default three-task path retains that historical policy. The CPU smoke uses
short synthetic scoring windows and a deeper test core so all eight adapters
fit the resident budget. It makes no quality claim.
