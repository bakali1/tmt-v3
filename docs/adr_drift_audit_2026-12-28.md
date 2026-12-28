# ADR drift audit - 2026-12-28

Scope: reconcile the vision/plan/RESULTS/phase docs and ADRs (0001-0028) against
the live code at commit `f205eab3c02e4113527ba6bba5f8f4784b1340c0`
(merge `f205eab`, "Merge pull request #35 from bakali1/wip/fix-34-swiglu-hook-guard").
Read-only audit of `f205eab3`: no source file or existing doc was modified; the
only file changed by this task is this report.

Method: read README.md, RESULTS.md, docs/adr/README.md, all ADR files
0001-0028 + template, the phase reports
(docs/phase0-exit-report.md, docs/phase1-report.md, docs/phase2-report.md),
docs/adr0006-gap-to-joint_results.md and the docs/p35_* results; grepped the code
under src/tmt3, tests/, tools/ for the symbols each ADR names; ran the ADR
index self-check; ran an internal markdown link check over all 48 tracked `*.md`
files at `f205eab3`.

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
- Internal markdown link check over all **48** tracked `*.md` files at
  `f205eab3`: **0 broken internal links** (README.md, RESULTS.md, docs/**).
  No `[x](y)` reference to a non-existent file among tracked paths.
- Repo state at audit time: **64 local branches**; **48** tracked `*.md` files
  at `f205eab3`.

## 2. ADR table (doc Status vs live-code status)

Status vocabulary used for the "live" column: IMPLEMENTED (code + gates exist),
PARTIAL (partially implemented / partially stale), STALE_CLAIM (doc text
contradicts code or later records), UNIMPLEMENTED (decision recorded, gate not
run), SUPERSEDED (superseded by a later ADR), ACKNOWLEDGED (limitation expressly
recorded by design, not drift).

| ADR | Doc status (as written) | Live status | Key evidence (file:line) | Drift notes |
|---|---|---|---|---|
| 0001 | accepted | ACKNOWLEDGED | docs/adr/0001-supersede-predecessor-plans.md:1,19-22; docs/adr/README.md:3-4 | **Not drift**: the canonical plan `TMT-UNIFIED-PLAN.md` is not committed to this repo, and both `docs/adr/README.md:3-4` and ADR-0001 (`docs/adr/0001-supersede-predecessor-plans.md:19-22`) explicitly acknowledge that by design. ADR-0001 records the supersede decision only. |
| 0002 | accepted | UNIMPLEMENTED | (none; decision-only) | "Prove the mechanism first, then run long" - no Phase 4M/Phase 4S long-run proof exists in the repo. |
| 0003 | accepted | IMPLEMENTED | src/tmt3/eval/{ce_ruler,cl_ruler,ngram,retrieval}.py; src/tmt3/formats/{lifelog,expert_package}.py; src/tmt3/checkpoint_hub.py; src/tmt3/data/contamination.py | Ports present; zero corpora tracked (git ls-files: 0 `data/` files). |
| 0004 | accepted | IMPLEMENTED | src/tmt3/core/{window_attn,delta_block,tmt0_block}.py; docs/phase2-report.md | Substrate decided by controlled test; Phase 2 LOCKED, winner window (docs/phase2-report.md, §1). |
| 0005 | accepted | STALE_CLAIM | docs/adr/0005-hardware-envelope.md:28-31,48-49,53-55; tools/probe_hardware.py; src/tmt3/store/minilm.py:39 | MX150 4096 MiB / 4 GB profile pinned in code (minilm.py:39 EMBEDDING_DIM=384 for the embedder). ADR-0005 still records the T4/SM75 kernel verdict as PENDING, but it was executed later (ADR-0019 addendum; RESULTS.md:11). |
| 0006 | accepted | IMPLEMENTED | docs/adr0006-gap-to-joint_results.md; tests/test_adr0006_gap_to_joint.py | Gap-to-joint run recorded (NULL verdicts on T2/T3/FW_RET/SYNTH cells); tests present. |
| 0007 | accepted | IMPLEMENTED | src/tmt3/train/tracer.py:456-466,550-605; tests/test_tracer.py:221,231-279; src/tmt3/moe/router.py:419-433,520-524; src/tmt3/moe/serving.py:1-21,90-174 | **Read-only wake IS implemented**: `run_wake` writes only append-only T1 external slots / T0 quarantined logs / surprise entries (no weight update); wake/sleep split tests present; read-only routing (`proto_assign(update=False)` never claims/updates the bank); serving merge folds adapters into a scratch copy while the frozen base is only read. Real conflict: `docs/notes/phase4b-adapter-moe-draft.md:232-234` (amended) states the Phase 4b harness trains during wake and runs the spawner there (`tools/run_phase4b_moe.py:1234` `spawner.observe`, `:1297` `optimizer.step`), contradicting ADR-0007. ADR-0007 Evidence line 37 still says "None yet". |
| 0008 | accepted | IMPLEMENTED | src/tmt3/store/slot_store.py (episodic slots); src/tmt3/checkpoint_hub.py (working state); src/tmt3/moe/experts.py + src/tmt3/moe/package.py (adapters) | Three typed stores present; wake read-only + store typed separation tested in tests (test_slot_store.py, test_checkpoint_hub.py). |
| 0009 | accepted | IMPLEMENTED | src/tmt3/moe/experts.py:1964 (compute_core_version_hash); src/tmt3/moe/package.py:436-439 | core_version_hash computed and checked on expert packages; encoder_version_hash on slots/experts. |
| 0010 | accepted | IMPLEMENTED | src/tmt3/store/slot_store.py:11,14-15,102,161-178 | T0/T1/T2/T3 tier table implemented; unverified model text forced log-only (slot_store.py:102,161-169). Phase 5 poison protocol still pending (gate listed in ADR). |
| 0011 | accepted | IMPLEMENTED | src/tmt3/core/param_roles.py:31,35,156; tests/test_config.py | ROLES taxonomy, WD_EXEMPT_ROLES, build_optimizer API; config schema test. |
| 0012 | accepted | IMPLEMENTED | tests/test_config.py:237,262 | §11 checksum tests (core parameter checksum, expert parameter checksum and cap). |
| 0013 | accepted | IMPLEMENTED | src/tmt3/eval/cl_ruler.py; tests/test_cl_ruler.py:244,258,272,289,426 | Probe discipline gates present; NULL never PASS enforced by ruler tests. |
| 0014 | accepted | IMPLEMENTED | src/tmt3/eval/ngram.py:31-33 | Deliberate n-gram backoff deviation recorded in code (docstring) rather than hidden; keying/counting ported and gated. |
| 0015 | accepted | IMPLEMENTED | src/tmt3/checkpoint_hub.py:14-15,77,125-127; src/tmt3/store/slot_store.py:24 | store_hwm, tombstone_log_hash, archive_manifest_hash pinned in manifest fields (PINNED_FIELDS at checkpoint_hub.py:77). |
| 0016 | accepted | IMPLEMENTED | tools/check_secrets.sh; git ls-files (0 data files) | No corpora/weights/secrets tracked; check_secrets.sh present (must exit 0 - verified during audit). |
| 0017 | accepted | STALE_CLAIM | (process) | Repo carries **64** local branches (many `t3/*`, `wip/*`, feature branches), contradicting "one mainline - merge or die weekly". |
| 0018 | accepted | STALE_CLAIM | docs/adr/0018-append-only-results.md:36-37; RESULTS.md:1-154 | ADR-0018 consequence says `RESULTS.md` "currently holds the format header and an example row only" - false: RESULTS.md has **108** total dated rows, **29** exceed 2,000 chars (max **5,103** chars), and a duplicate table header at line 138. The example row at line 9 is retained intentionally per docs/phase0-exit-report.md:173-174 (append-only). |
| 0019 | proposed - default pinned, locks at the gate | STALE_CLAIM | docs/adr/0019-d1-dream-core-substrate.md:4,138,142,178,180,211-213,239-240; docs/adr/README.md:44; docs/phase2-report.md | Title/default says hybrid delta+window (Arm B); the Phase 0 flip executed on real T4 (window 3.4x faster) and Phase 2 LOCKED window (Arm A, 8/80). The top Status line (`docs/adr/0019-d1-dream-core-substrate.md:4`) is intentionally left unchanged for append-only reasons (`docs/adr/0019-d1-dream-core-substrate.md:211-213`); the genuinely stale record is the index row `docs/adr/README.md:44` still saying "proposed". Addendum (`docs/adr/0019-d1-dream-core-substrate.md:239-240`) also claims the probe_arm metric bug "not applied in this audit" while the fix is present in code (tools/run_bakeoff.py:1100 reads tok_per_s via the alias map; src/tmt3/train/pretrain.py:1613 emits tok_per_s). |
| 0020 | proposed - default pinned, locks at the gate | IMPLEMENTED | src/tmt3/store/minilm.py:5,39,246-252 | all-MiniLM-L6-v2, 384-d (EMBEDDING_DIM=384), encoder_version_hash present; license/max_seq_length/latency claims verified offline per RESULTS rows; gate column still "proposed" in index (docs/adr/README.md:45). |
| 0021 | proposed - default pinned, locks at the gate | PARTIAL - pinned FineWeb-Edu only | RESULTS.md:78; tools/build_phase4a_data.py:75-79,106-109; docs/notes/phase4a-data-manifest.json:34-42 | **Corpus IS pinned**: `HuggingFaceFW/fineweb-edu` config `sample-10BT`, resolved revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, shard `sample/10BT/000_00000.parquet` rows 0-124524 (124,525 docs, 600,007,188 B), GATE A1 PASS. Narrow drift: the pin is FineWeb-Edu-only and explicitly excludes TinyStories/wikistories/wave2_sample, so the TinyStories slice in ADR-0021's default was not pinned. ADR-0021 Evidence line 29 still says "None yet". |
| 0022 | proposed - default pinned, locks at the gate | IMPLEMENTED | src/tmt3/store/read_path.py:178 (prepend packing) | Prepend-RAG default implemented; k budget claim "k=4 slots x <=64 tokens = <=256 tokens" not verifiable in code (no k=4 constant found in read_path.py). Cross-attention remains Track S arm. |
| 0023 | proposed - default pinned, locks at the gate | IMPLEMENTED | tests/test_config.py:237,262; ADR-0023 arithmetic section | Exact arithmetic recorded (54,406,400 / 57,555,968 prepend-only / with cross-attention); ~3.4M rounded estimate explicitly disclaimed in ADR-0023. |
| 0024 | proposed - default pinned, locks at the gate | UNIMPLEMENTED | (none) | Track M (pretrained 100-150M core) not present in repo; Phase 4M has not run. |
| 0025 | proposed - default pinned, locks at the gate | UNIMPLEMENTED | (none) | No GRPO/DPO implementation (grep only matches ADR-0025 itself); Phase 5 band instrumentation not run. |
| 0026 | proposed - default pinned, locks at the gate | IMPLEMENTED | git ls-files (new `tmt3/` layout; 0 data files) | Clean tmt3 repo, ported instruments, zero corpus lines - holds. |
| 0027 | proposed - default pinned, locks at the gate | IMPLEMENTED | src/tmt3/moe/arms.py:65 (A3_ADAPTER_PARAMS = 2_088_960); src/tmt3/cl/lora.py:7 (174,080 params/layer) | Amendment (2026-12-27) matches code: full-depth 12 layers x 174,080 = 2,088,960/expert; ≤16 live cap enforced via tests/test_config.py:262. |
| 0028 | proposed | PARTIAL | src/tmt3/checkpoint_hub.py (HfRemote); src/tmt3/consolidate/sync.py (SyncPolicy, lines 108-158: RETAIN >= threshold AND measured NO-REGRESSION PASS); tools/hf_bootstrap.py; tests/test_sync.py, tests/test_checkpoint_hub.py | Local hub mirror, policy and fail-safe present; end-to-end S3 (kill session, resume from fresh machine) still pending; index status "proposed" (docs/adr/README.md:53). |

## 3. Stale claims in README / RESULTS / phase reports / vision docs

1. **README.md:5-11 is TRUE**: Phase 3 trained and froze
   `phase3-window-final-step061035` (RESULTS.md:83,87-88;
   docs/notes/phase3-base-anchor.md:12-16). README is only incomplete in
   omitting the Phase 3.5 LoRA-upcycling work (RESULTS.md:148-154) and Phase 5
   work. The stale "Phase 3 has NOT started" text is
   `docs/phase2-report.md:8,232-233` (the dated Phase-2 addendum in
   `docs/adr/0019-d1-dream-core-substrate.md:244-245` also retains the same
   2026-12-18 "Phase 3 has NOT started" sentence; line 233 of the phase report
   also says only `wave2_sample` is pinned, superseded by RESULTS.md:78).
2. README.md:35 "make gates # CPU gate suite, must stay under 10 minutes": all
   recorded runtimes satisfy the cap (46 s / 128 passed, 4 skipped; 2m28s /
   216 collected, 1 skip; 159.06 s / 633 passed, 2 skipped); the gate counts
   differ across phase reports.
3. RESULTS.md:9 example row (`example-decision`) is retained intentionally per
   `docs/phase0-exit-report.md:173-174` (append-only); it is not itself a
   violation. Real drift: RESULTS.md has **108 total dated rows**, **29** exceed
   2,000 chars (max **5,103** chars), and there is a **duplicate table header at
   line 138**, which contradicts ADR-0018's bounded one-row-per-decision format
   and makes ADR-0018's consequence "RESULTS.md currently holds the format
   header and an example row only" (docs/adr/0018-append-only-results.md:36-37)
   false.
4. ADR-0019 top Status line (`docs/adr/0019-d1-dream-core-substrate.md:4`) is
   intentionally left unchanged for append-only reasons
   (`docs/adr/0019-d1-dream-core-substrate.md:211-213`), so it
   is not drift by itself. The genuinely stale record is the index row
   `docs/adr/README.md:44` still "proposed" although the flip executed and
   Phase 2 locked window.
5. docs/adr/README.md index status column (lines 44-53) still says "proposed"
   for 0019-0028 even where later records lock them (0019 flip -> window; 0020
   embedder lock; 0021 corpus pinned FineWeb-Edu-only; 0022 read path decided;
   0027 amendment).
6. ADR-0019 addendum (`docs/adr/0019-d1-dream-core-substrate.md:239-240`) says
   the probe_arm metric fix is "not applied in this audit", but the fix is
   present (tools/run_bakeoff.py:1100, src/tmt3/train/pretrain.py:1613).
7. ADR-0005 says the T4/SM75 kernel verdict is PENDING
   (`docs/adr/0005-hardware-envelope.md:28-31,48-49,53-55`); it was executed
   (T4 addendum in ADR-0019; RESULTS.md:11). Same ADR's "Recorded pending fact"
   text is stale. By contrast, `docs/phase0-exit-report.md:181-203` already
   carries an appended addendum explicitly superseding the T4-pending rows
   above it (original text left visible per append-only), so that report needs
   no drift fix.
8. ADR-0018 consequence text ("RESULTS.md currently holds the format header and
   an example row only", docs/adr/0018-append-only-results.md:36-37) is stale (see 3).
9. ADR-0007 read-only wake IS implemented (src/tmt3/train/tracer.py:456-466,
   550-605; tests/test_tracer.py:221,231-279; src/tmt3/moe/router.py:419-433,
   520-524; src/tmt3/moe/serving.py:1-21,90-174). The real conflict is
   `docs/notes/phase4b-adapter-moe-draft.md:232-234`: the Phase 4b harness
   trains during wake and runs the spawner there
   (`tools/run_phase4b_moe.py:1234,1297`); ADR-0007 Evidence line 37 is also
   stale ("None yet").
10. ADR-0021 gestation corpus IS pinned: `HuggingFaceFW/fineweb-edu`
    `sample-10BT` rev `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`
    (RESULTS.md:78; tools/build_phase4a_data.py:75-79,106-109;
    docs/notes/phase4a-data-manifest.json:34-42). Narrow drift: FineWeb-Edu-only
    (TinyStories slice omitted); ADR-0021 Evidence line 29 ("None yet") is
    stale.
11. ADR-0001: the absence of `TMT-UNIFIED-PLAN.md` from the repo is explicitly
    acknowledged by design (`docs/adr/README.md:3-4`,
    `docs/adr/0001-supersede-predecessor-plans.md:19-22`); not drift.

## 4. Broken internal markdown links

0 (link checker over all 48 tracked `*.md` files at `f205eab3`; see §1).

## 5. Missing exit criteria / contradictions (summary)

- README.md:5-11 is accurate about Phase 3; stale "Phase 3 has NOT started" is
  in docs/phase2-report.md:8,232-233. README is only incomplete in omitting
  Phase 3.5 / Phase 5 work.
- No recorded gate runtime violates README's 10-minute cap; gate counts differ
  across phase reports (46 s / 128 passed, 4 skipped; 2m28s / 216 collected,
  1 skip; 159.06 s / 633 passed, 2 skipped).
- ADR-0018 bounded-format claim contradicted by RESULTS.md: 108 total dated
  rows, 29 exceed 2,000 chars (max 5,103 chars), duplicate table header at line
  138; example row at line 9 retained intentionally per
  docs/phase0-exit-report.md:173-174.
- ADR-0019 index row (docs/adr/README.md:44) is stale; top Status line is
  intentionally unchanged per append-only (docs/adr/0019-d1-dream-core-substrate.md:211-213).
- docs/adr/README.md status column out of sync with gate outcomes.
- probe_arm metric-alias bug: documented as unfixed, but fixed in code
  (tools/run_bakeoff.py:1100, src/tmt3/train/pretrain.py:1613).
- ADR-0005 T4 pending text vs executed T4. docs/phase0-exit-report.md:181-203
  already carries an appended addendum superseding its T4-pending rows.
- Repo has 64 local branches, contradicting ADR-0017 one-mainline.
- ADR-0007 read-only wake is implemented, but Phase 4b harness conflict
  (docs/notes/phase4b-adapter-moe-draft.md:232-234, tools/run_phase4b_moe.py).
- ADR-0021 gestation corpus pinned FineWeb-Edu-only; narrow drift is omitted
  TinyStories slice (RESULTS.md:78).
- ADR-0001 `TMT-UNIFIED-PLAN.md` absence is acknowledged by design
  (docs/adr/README.md:3-4, docs/adr/0001-supersede-predecessor-plans.md:19-22); not a contradiction.

## 6. Prioritized action list

P0 (must fix before anything depends on it):
1. `tools/check_adr_index.py` heuristic failures in ADR-0019 (lines 138, 142,
   178, 180): move MX150 floor numbers into a fenced block or add qualifier
   words (gate/target/tolerance/pending/unmeasured/budget/cap/plan).
2. Update docs/adr/README.md index status for ADR-0019 (line 44; the top Status
   line of ADR-0019 itself is intentionally left unchanged per
   docs/adr/0019-d1-dream-core-substrate.md:211-213)
   and ADR-0020 (embedder lock closed), plus ADR-0021/0022/0027 rows as their
   later records lock them.
3. Fix the probe_arm addendum text in ADR-0019
   (docs/adr/0019-d1-dream-core-substrate.md:239-240): the fix is in
   code (tools/run_bakeoff.py:1100, src/tmt3/train/pretrain.py:1613).
4. Append a superseding note to docs/phase2-report.md:8,232-233 ("Phase 3 has
   NOT started" / corpus pending) pointing to RESULTS.md:78,87-88; do NOT
   change README.md:5-11 (accurate on Phase 3; only add Phase 3.5 / Phase 5
   coverage).

P1 (doc-sync, medium):
1. RESULTS.md bounded format: 108 total dated rows, 29 exceed 2,000 chars (max
   5,103 chars), duplicate header at line 138; convert narrative rows via new
   superseding rows (ADR-0018 requires append-only). Leave the example row at
   line 9 in place per docs/phase0-exit-report.md:173-174.
2. ADR-0018 consequence text ("RESULTS.md currently holds ... example row
   only", docs/adr/0018-append-only-results.md:36-37) - correct or treat as
   superseded by a new row.
3. ADR-0017: either merge/delete the stray branches (64 local branches) or
   record the deviation.
4. ADR-0007 / Phase 4b conflict: reconcile the read-only wake decision with the
   Phase 4b harness that trains during wake and runs the spawner
   (docs/notes/phase4b-adapter-moe-draft.md:232-234,
   tools/run_phase4b_moe.py:1234,1297).
5. ADR-0005: supersede the T4-pending text (lines 28-31,48-49,53-55) with an
   addendum pointing at the executed T4 verdict (ADR-0019 addendum,
   RESULTS.md:11). docs/phase0-exit-report.md:181-203 already does this for its
   own T4-PENDING rows - no action needed there.

P2 (nice to have, recorded not blocking):
1. ADR-0021: record the narrow drift (FineWeb-Edu-only pin; TinyStories slice
   omitted; RESULTS.md:78) and update Evidence line 29/index status.
2. ADR-0024/0025: record as UNIMPLEMENTED (gates not run) in the index status
   column.
3. ADR-0022: make the k=4 x <=64 tokens (<=256 token) budget verifiable in code
   (no k constant found in src/tmt3/store/read_path.py).
4. ADR-0001: no action - uncommitted `TMT-UNIFIED-PLAN.md` is acknowledged by
   design (docs/adr/README.md:3-4, docs/adr/0001-supersede-predecessor-plans.md:19-22).

## 7. Top 10 drifts

1. check_adr_index.py FAIL (4 measurement-claim hits in ADR-0019 lines
   138,142,178,180).
2. docs/adr/README.md index row 44 still "proposed" though the flip executed
   and Phase 2 LOCKED window (top Status line in ADR-0019:4 intentionally left
   unchanged for append-only per 0019:211-213).
3. ADR-0019 addendum says probe_arm fix "not applied in this audit"
   (docs/adr/0019-d1-dream-core-substrate.md:240),
   but the fix is in code (tools/run_bakeoff.py:1100,
   src/tmt3/train/pretrain.py:1613).
4. docs/phase2-report.md:8,232-233 stale ("Phase 3 has NOT started", corpus
   pending); README.md:5-11 is accurate on Phase 3 and only omits Phase 3.5 /
   Phase 5 work.
5. RESULTS.md bounded-format drift: 108 dated rows, 29 exceed 2,000 chars (max
   5,103 chars), duplicate header at line 138 (example row line 9 retained
   intentionally per docs/phase0-exit-report.md:173-174).
6. ADR-0018 consequence text stale (docs/adr/0018-append-only-results.md:36-37).
7. Repo has 64 local branches; ADR-0017 one-mainline violated.
8. ADR-0007 read-only wake is implemented, but Phase 4b harness trains during
   wake and runs the spawner there
   (docs/notes/phase4b-adapter-moe-draft.md:232-234,
   tools/run_phase4b_moe.py:1234,1297).
9. ADR-0005 T4-pending text stale (T4 executed per ADR-0019/RESULTS.md:11);
   docs/phase0-exit-report.md:181-203 already carries an appended addendum
   superseding its T4-pending rows.
10. ADR-0021 corpus IS pinned FineWeb-Edu-only (RESULTS.md:78); narrow drift is
    the omitted TinyStories slice.

Not drifts: ADR-0001's uncommitted `TMT-UNIFIED-PLAN.md` is acknowledged by
design (docs/adr/README.md:3-4, docs/adr/0001-supersede-predecessor-plans.md:19-22);
docs/phase0-exit-report.md T4-pending rows are superseded by its appended
addendum (181-203); RESULTS.md example row is intentionally retained
(docs/phase0-exit-report.md:173-174).

## 8. Verification

- `python3 tools/check_adr_index.py` -> FAIL (exit 1), 4 heuristic hits in
  docs/adr/0019-d1-dream-core-substrate.md lines 138, 142, 178, 180.
- `bash tools/check_secrets.sh` -> exit 0 (no secrets, corpora or checkpoint
  blobs tracked).
- Commit on branch `wip/swarm-s6-adr-drift-v2` contains only this report.
- Key counts verified: 48 tracked `*.md` files at `f205eab3`; 64 local branches
  at audit time; 108 dated RESULTS rows (29 > 2,000 chars, max 5,103 chars,
  duplicate header line 138).
