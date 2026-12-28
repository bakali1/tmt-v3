# ADR drift audit - 2026-12-28

Scope: reconcile the vision/plan/RESULTS/phase docs and ADRs (0001-0028) against
the live code at commit `f205eab3c02e4113527ba6bba5f8f4784b1340c0`
(merge `f205eab`, "Merge pull request #35 from bakali1/wip/fix-34-swiglu-hook-guard").
Read-only audit: no source file was modified. The only change on the audit branch
is this report.

Method: read README.md, RESULTS.md, docs/adr/README.md, all ADR files
0001-0028 + template, the phase reports
(docs/phase0-exit-report.md, docs/phase1-report.md, docs/phase2-report.md),
docs/adr0006-gap-to-joint_results.md and the docs/p35_* results; grepped the code
under src/tmt3, tests/, tools/ for the symbols each ADR names; ran the ADR
index self-check; ran an internal markdown link check over all tracked *.md.

Budget: this audit spends no GPU (0.00 CU). CPU gates were not re-run (see
"Missing exit criteria").

## 1. Tool output

- `python3 tools/check_adr_index.py` -> **FAIL (exit 1)**. Two check classes:
  - Coverage/index checks passed (every D1-D9 and §0.1-§0.5 claimed exactly once;
    every ADR listed exactly once in the docs/adr/README.md table).
  - "No measurement claims" heuristic: 4 hits in
    `docs/adr/0019-d1-dream-core-substrate.md` (lines 138, 142, 178, 180):
    prose lines containing a claim word (PASS/MEASURED) or a bare number
    (e.g. "31.5 ms", "73.31 / 15.3 ms") without a qualifier (gate/target/
    tolerance/pending/unmeasured/expected/budget/cap/plan/planned) or `≈`/`~`.
    These are the W-C17/W-A3 addendum MX150 floor numbers that should live in a
    fenced block or carry a qualifier.
- Internal markdown link check over all 50 tracked *.md files: **0 broken
  internal links** (README.md, RESULTS.md, docs/**). No `[x](y)` reference to a
  non-existent file among tracked paths.

## 2. ADR table (doc Status vs live-code status)

Status vocabulary used for the "live" column: IMPLEMENTED (code + gates exist),
PARTIAL (partially implemented / partially stale), STALE_CLAIM (doc text
contradicts code or later records), UNIMPLEMENTED (decision recorded, gate not
run), SUPERSEDED (superseded by a later ADR).

| ADR | Doc status (as written) | Live status | Key evidence (file:line) | Drift notes |
|---|---|---|---|---|
| 0001 | accepted | STALE_CLAIM | docs/adr/0001-supersede-predecessor-plans.md:1; docs/adr/README.md:3 | Decision premise broken in-repo: `TMT-UNIFIED-PLAN.md` is referenced as the canonical plan but is not committed (git ls-files shows no such file). Both ADR-0001 and docs/adr/README.md:3 acknowledge "not committed to this repo". No plan file exists to supersede. |
| 0002 | accepted | UNIMPLEMENTED | (none; decision-only) | "Prove the mechanism first, then run long" - no Phase 4M/Phase 4S long-run proof exists in the repo. |
| 0003 | accepted | IMPLEMENTED | src/tmt3/eval/{ce_ruler,cl_ruler,ngram,retrieval}.py; src/tmt3/formats/{lifelog,expert_package}.py; src/tmt3/checkpoint_hub.py; src/tmt3/data/contamination.py | Ports present; zero corpora tracked (git ls-files: 0 `data/` files). |
| 0004 | accepted | IMPLEMENTED | src/tmt3/core/{window_attn,delta_block,tmt0_block}.py; docs/phase2-report.md | Substrate decided by controlled test; Phase 2 LOCKED, winner window (docs/phase2-report.md, §1). |
| 0005 | accepted | IMPLEMENTED | tools/probe_hardware.py; src/tmt3/store/minilm.py:39 | MX150 4096 MiB / 4 GB profile pinned in code (minilm.py:39 EMBEDDING_DIM=384 for the embedder); T4 kernel verdict pending in ADR-0005 but executed later (see 0019). |
| 0006 | accepted | IMPLEMENTED | docs/adr0006-gap-to-joint_results.md; tests/test_adr0006_gap_to_joint.py | Gap-to-joint run recorded (NULL verdicts on T2/T3/FW_RET/SYNTH cells); tests present. |
| 0007 | accepted | PARTIAL | src/tmt3/serve/__init__.py:1 | Serve package contains only a docstring ("Read-only wake serving path..."). No `def wake`/wake loop implementation found in src (only `WakeState` at src/tmt3/train/tracer.py:457). Read-only property holds by absence of any weight-update code on the serving path, but there is no code artifact proving it. |
| 0008 | accepted | IMPLEMENTED | src/tmt3/store/slot_store.py (episodic slots); src/tmt3/checkpoint_hub.py (working state); src/tmt3/moe/experts.py + src/tmt3/moe/package.py (adapters) | Three typed stores present; wake read-only + store typed separation tested in tests (test_slot_store.py, test_checkpoint_hub.py). |
| 0009 | accepted | IMPLEMENTED | src/tmt3/moe/experts.py:1964 (compute_core_version_hash); src/tmt3/moe/package.py:436-439 | core_version_hash computed and checked on expert packages; encoder_version_hash on slots/experts. |
| 0010 | accepted | IMPLEMENTED | src/tmt3/store/slot_store.py:11,14-15,102,161-178 | T0/T1/T2/T3 tier table implemented; unverified model text forced log-only (slot_store.py:102,161-169). Phase 5 poison protocol still pending (gate listed in ADR). |
| 0011 | accepted | IMPLEMENTED | src/tmt3/core/param_roles.py:31,35,156; tests/test_config.py | ROLES taxonomy, WD_EXEMPT_ROLES, build_optimizer API; config schema test. |
| 0012 | accepted | IMPLEMENTED | tests/test_config.py:237,262 | §11 checksum tests (core parameter checksum, expert parameter checksum and cap). |
| 0013 | accepted | IMPLEMENTED | src/tmt3/eval/cl_ruler.py; tests/test_cl_ruler.py (controls: matched null, nuisance, copy, coverage tests at lines 244,258,272,289,426...) | Probe discipline gates present; NULL never PASS enforced by ruler tests. |
| 0014 | accepted | IMPLEMENTED | src/tmt3/eval/ngram.py:31-33 | Deliberate n-gram backoff deviation recorded in code (docstring) rather than hidden; keying/counting ported and gated. |
| 0015 | accepted | IMPLEMENTED | src/tmt3/checkpoint_hub.py:14-15,77,125-127; src/tmt3/store/slot_store.py:24 | store_hwm, tombstone_log_hash, archive_manifest_hash pinned in manifest fields (PINNED_FIELDS at checkpoint_hub.py:77). |
| 0016 | accepted | IMPLEMENTED | tools/check_secrets.sh; git ls-files (0 data files) | No corpora/weights/secrets tracked; check_secrets.sh present (must exit 0 - verified during audit). |
| 0017 | accepted | STALE_CLAIM | (process) | Repo carries 62 local branches (many `t3/*`, `wip/*`, feature branches), contradicting "one mainline - merge or die weekly". |
| 0018 | accepted | STALE_CLAIM | RESULTS.md:9 | RESULTS.md does NOT hold "the format header and an example row only": it has 108 dated rows plus a giant narrative example row (`| YYYY-MM-DD | 0 | example-decision | ...`), and many rows are long narrative evidence cells, violating the "one row per decision (date, phase, decision, verdict, evidence), bounded" format. |
| 0019 | proposed - default pinned, locks at the gate | STALE_CLAIM | docs/adr/0019-d1-dream-core-substrate.md:4 (status line); addendums in same file; docs/phase2-report.md | Title/default says hybrid delta+window (Arm B); the Phase 0 flip executed on real T4 (window 3.4x faster) and Phase 2 LOCKED window (Arm A, 8/80) (phase2 report). Status line and index entry (docs/adr/README.md:44) still "proposed". Addendum also claims the probe_arm metric bug "not applied in this audit" (file:240) while the fix is present in code (tools/run_bakeoff.py:1100 reads tok_per_s via the alias map; src/tmt3/train/pretrain.py:1613 emits tok_per_s). |
| 0020 | proposed - default pinned, locks at the gate | IMPLEMENTED | src/tmt3/store/minilm.py:5,39,246-252 | all-MiniLM-L6-v2, 384-d (EMBEDDING_DIM=384), encoder_version_hash present; license/max_seq_length/latency claims verified offline per RESULTS rows; gate column still "proposed" in index (docs/adr/README.md:45). |
| 0021 | proposed - default pinned, locks at the gate | UNIMPLEMENTED | (none) | No hash-pinned FineWeb-Edu + TinyStories gestation corpus. `data/wave2_sample` (11 public-domain books, 4,676,485 bytes) exists but is a Phase 2 sample, not the ADR-0021 corpus; Phase 3 has not started. |
| 0022 | proposed - default pinned, locks at the gate | IMPLEMENTED | src/tmt3/store/read_path.py:178 (prepend packing) | Prepend-RAG default implemented; k budget claim "k=4 slots x <=64 tokens = <=256 tokens" not verifiable in code (no k=4 constant found in read_path.py). Cross-attention remains Track S arm. |
| 0023 | proposed - default pinned, locks at the gate | IMPLEMENTED | tests/test_config.py:237,262; ADR-0023 arithmetic section | Exact arithmetic recorded (54,406,400 / 57,555,968 prepend-only / with cross-attention); ~3.4M rounded estimate explicitly disclaimed in ADR-0023. |
| 0024 | proposed - default pinned, locks at the gate | UNIMPLEMENTED | (none) | Track M (pretrained 100-150M core) not present in repo; Phase 4M has not run. |
| 0025 | proposed - default pinned, locks at the gate | UNIMPLEMENTED | (none) | No GRPO/DPO implementation (grep only matches ADR-0025 itself); Phase 5 band instrumentation not run. |
| 0026 | proposed - default pinned, locks at the gate | IMPLEMENTED | git ls-files (new `tmt3/` layout; 0 data files) | Clean tmt3 repo, ported instruments, zero corpus lines - holds. |
| 0027 | proposed - default pinned, locks at the gate | IMPLEMENTED | src/tmt3/moe/arms.py:65 (A3_ADAPTER_PARAMS = 2_088_960); src/tmt3/cl/lora.py:7 (174,080 params/layer) | Amendment (2026-12-27) matches code: full-depth 12 layers x 174,080 = 2,088,960/expert; ≤16 live cap enforced via tests/test_config.py:262. |
| 0028 | proposed | PARTIAL | src/tmt3/checkpoint_hub.py (HfRemote); src/tmt3/consolidate/sync.py (SyncPolicy, lines 108-158: RETAIN >= threshold AND measured NO-REGRESSION PASS); tools/hf_bootstrap.py; tests/test_sync.py, tests/test_checkpoint_hub.py | Local hub mirror, policy and fail-safe present; end-to-end S3 (kill session, resume from fresh machine) still pending; index status "proposed" (docs/adr/README.md:48). |

## 3. Stale claims in README / RESULTS / phase reports / vision docs

1. README.md:5 "Current scope: Phase 0-3 locked base plus the active Phase 4a/4b
   continual-learning branches" - contradicts docs/phase2-report.md ("Phase 3 has
   NOT started", "Track 4M PAUSED"). Phase 3 is not locked.
2. README.md:35 "make gates # CPU gate suite, must stay under 10 minutes" - no
   recorded runtime satisfies this; phase reports cite 46 s (128 passed, 4
   skipped), 2m28s (216 collected, 1 skip) and 159.06s (633 passed, 2 skipped).
   Contradictory gate counts across phase reports.
3. RESULTS.md:9 example row (`example-decision`) retained despite the append-only
   rule and the "bounded format" decision (ADR-0018); ADR-0018's own consequence
   says RESULTS.md "currently holds the format header and an example row only"
   - false (108 dated rows).
4. ADR-0019 top Status line (file:4) still "proposed - default pinned, locks at
   the gate" although the flip executed and Phase 2 locked window (see §2 row
   0019).
5. docs/adr/README.md index status column (lines 44-48) still "proposed" for
   0019-0028 even where later records lock them (0019 flip -> window; 0020 embedder
   lock; 0022 read path decided; 0027 amendment).
6. ADR-0019 addendum (file:240) says the probe_arm metric fix is "not applied in
   this audit", but the fix is present (tools/run_bakeoff.py:1100,
   src/tmt3/train/pretrain.py:1613).
7. ADR-0005 says the T4/SM75 kernel verdict is PENDING; it was executed (T4
   addendum in ADR-0019; RESULTS rows). Same ADR's "Recorded pending fact" text
   is stale.
8. ADR-0018 consequence text ("RESULTS.md currently holds the format header and
   an example row only") is stale (see 3).
9. Phase 0 exit report still lists "PENDING: T4 kernel, embedder lock" while the
   RESULTS addendum records the T4 flip executed; phase0-exit-report.md:178
   still calls the T4 kernel verdict "the only open question".

## 4. Broken internal markdown links

0 (link checker over all tracked *.md; see §1).

## 5. Missing exit criteria / contradictions (summary)

- Phase 3 not started, yet README claims "Phase 0-3 locked base".
- No recorded gate runtime under README's 10-minute claim; gate counts differ
  across phase reports (46 s / 2m28s / 159 s).
- ADR-0018 bounded-format claim contradicted by RESULTS.md contents.
- ADR-0019 status/default contradicted by the flip addendum and Phase 2 lock.
- docs/adr/README.md status column out of sync with gate outcomes.
- probe_arm metric-alias bug: documented as unfixed, but fixed in code.
- ADR-0005 T4 pending text vs executed T4.
- Repo has 62 branches, contradicting ADR-0017 one-mainline.
- ADR-0007 read-only wake has no implementation artifact (serve/__init__.py is a
  docstring only).

## 6. Prioritized action list

P0 (must fix before anything depends on it):
1. `tools/check_adr_index.py` heuristic failures in ADR-0019 (lines 138, 142,
   178, 180): move MX150 floor numbers into a fenced block or add qualifier
   words (gate/target/tolerance/pending/unmeasured/budget/cap/plan).
2. Update ADR status lines and docs/adr/README.md index status for ADR-0019
   (flip executed: window/Arm A default, "Status update" already exists but the
   top Status line and index row are stale) and ADR-0020 (embedder lock closed).
3. Reconcile README.md scope line (Phase 3 not started) with phase reports.
4. Fix the probe_arm addendum text in ADR-0019 (the fix is in code).

P1 (doc-sync, medium):
1. RESULTS.md bounded format: convert narrative rows to the one-row-per-decision
   format or supersede with a new row (ADR-0018 requires append-only, so a new
   row is the compliant route).
2. ADR-0018 consequence text ("RESULTS.md currently holds ... example row only")
   - either correct or treat as superseded by a new row.
3. ADR-0017: either merge/delete the stray branches or record the deviation.
4. Phase 0 exit report: update the "PENDING: T4 kernel, embedder lock" closeout
   (supersede with a new row, per ADR-0018).

P2 (nice to have, recorded not blocking):
1. ADR-0021: record that the pinned sample is `data/wave2_sample`, not the
   ADR-0021 FineWeb-Edu+TinyStories default; Phase 3 has not started.
2. ADR-0024/0025/0021: record as UNIMPLEMENTED (gates not run) in the index
   status column.
3. ADR-0007: either implement the read-only wake serving path or record the
   absence as a known limit.
4. ADR-0022: make the k=4 x <=64 tokens (<=256 token) budget verifiable in code
   (no k constant found in src/tmt3/store/read_path.py).

## 7. Top 10 drifts

1. ADR-0019 status line/index still "proposed" though the flip executed and
   Phase 2 LOCKED window (docs/adr/0019-*.md:4, docs/adr/README.md:44).
2. check_adr_index.py FAIL (4 measurement-claim hits in ADR-0019).
3. ADR-0019 addendum says probe_arm fix "not applied in this audit" (file:240),
   but the fix is in code (tools/run_bakeoff.py:1100, src/tmt3/train/pretrain.py:1613).
4. README scope line claims Phase 0-3 locked; Phase 3 not started (README.md:5,
   docs/phase2-report.md).
5. RESULTS.md violates the bounded one-row-per-decision format (example row
   retained, 108 narrative rows) (RESULTS.md:9).
6. ADR-0018 consequence text stale (claims RESULTS.md has only header+example).
7. Repo has 62 branches; ADR-0017 one-mainline violated.
8. ADR-0007 read-only wake has no implementation (serve/__init__.py is a
   docstring only).
9. ADR-0005 T4-pending text stale (T4 executed per ADR-0019/RESULTS).
10. ADR-0021 gestation corpus (FineWeb-Edu+TinyStories) not pinned; only
   data/wave2_sample exists.

## 8. Verification

- `bash tools/check_secrets.sh` -> exit 0 (no secrets, corpora or checkpoint
  blobs tracked).
- Commit on branch `wip/swarm-s6-adr-drift` contains only this report.
