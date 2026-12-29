# ADR drift audit - 2026-12-29

Scope: reconcile the vision/plan/RESULTS/phase docs and ADRs (0001-0028) against
the live code at commit `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2`
(merge `90d1e1b`, "Merge pull request #47 from bakali1/wip/opt-t0-eval-cache").
Read-only audit of `90d1e1b9`: no source file or existing doc was modified; the
only file written by this task is this report. No deletions, no commits, no
pushes. `docs/cleanup_plan_2026-12-29.md` (untracked, today's cross-host
cleanup plan) is read for context only and is not part of the tracked doc set.

Method: read README.md, RESULTS.md, docs/adr/README.md, all ADR files
0001-0028 + template, the phase reports, the two docs added in the #41-#47
delta (docs/p5-o1-reserve-het_results.md, docs/phase5_overhead_and_scaling_plan.md),
and grepped the code under src/tmt3, tests/, tools/ for the symbols each ADR
names; ran the ADR index self-check; ran an internal markdown link check over all
50 tracked `*.md` files at `90d1e1b9`.

Budget: this audit spends no GPU (0.00 CU). CPU gates were not re-run (see
"Missing exit criteria").

## 1. Tool output

- `python3 tools/check_adr_index.py` -> **FAIL (exit 1)**. Two check classes:
  - Coverage/index checks passed (every D1-D9 and §0.1-§0.5 claimed exactly once;
    every ADR 0001-0028 listed exactly once in docs/adr/README.md; 28 ADRs on
    disk, unchanged from the 2026-12-28 audit - the #41-#47 delta added no ADRs).
  - "No measurement claims" heuristic: **4 hits, all in**
    `docs/adr/0019-d1-dream-core-substrate.md` **(lines 138, 142, 178, 180)**:
    prose lines containing a claim word (PASS/MEASURED/pass) or a bare number
    (e.g. "31.5 ms", "73.31 / 15.3 ms") without a qualifier or `≈`/`~`. These
    are the W-C17/W-A3 addendum MX150 floor numbers. **Unchanged from the
    2026-12-28 audit; no new hits, no new measurement claims elsewhere.**
- Internal markdown link check over all **50** tracked `*.md` files at
  `90d1e1b9` (48 at f205eab3 + 2 added): **0 broken internal links**. The only
  relative `[text](url)` links are three in
  `docs/phase5_overhead_and_scaling_plan.md:83-84`
  (`adr/0006-...`, `adr/0015-...`, `adr/0027-...` under `docs/`), all resolving
  to existing files. (`docs/adr/README.md` is 53 lines and contains no markdown
  links.) No `[x](y)` reference to a non-existent tracked path.
  - Note: `docs/cleanup_plan_2026-12-29.md` is UNTRACKED in the `s6-hygiene`
    worktree (not present on `origin/main`) and was excluded from the 50-file
    link scan.
  - Caveat: `docs/phase5_overhead_and_scaling_plan.md:82` names
    `TMT-3-MASTER-PLAN.md` as plain text (not a markdown link), so the link
    checker cannot see it; that file does not exist (see §4).
- Tracked `*.md` count: **50** at `90d1e1b9` (was 48 at f205eab3).
  - Added in the #41-#47 delta: `docs/p5-o1-reserve-het_results.md` (207 lines,
    commit c9ef7d7, PR #41) and `docs/phase5_overhead_and_scaling_plan.md`
    (111 lines, commit 94ddb55, PR #42/PR #44 area).
- Repo state at audit snapshot (`docs/cleanup_plan_2026-12-29.md`):
  **64 worktrees** (up from 50 on 2026-12-28), **88 local branches** (up from 67),
  and **41 remote branches** excl. `origin/HEAD` (up from 27). Note: live swarm
  execution continued creating worktrees/branches during this audit
  (post-audit snapshot: 75 worktrees, 104 local branches, 51 remote branches
  excl. `origin/HEAD`). `origin/main` is at `90d1e1b9`.

## 2. Delta since 2026-12-28 (`f205eab3..90d1e1b9`, PRs #41-#47)

`git log --oneline f205eab3..90d1e1b9` = 27 commits, 7 merge commits:

| PR | Merge commit | Subject | Live-code / doc effect |
|---|---|---|---|
| #41 | b6e1162 | Merge pull request #41 from bakali1/wip/p5-o1-reserve-het | `tools/p5_o1_driver.py` (+722), `tools/verify_t4.py` (+447), new `docs/p5-o1-reserve-het_results.md` (+207); records Arm 4 + Step-0 T4 preflight gate, 3-arm reserve-replay results, HF SHAs, E49 note |
| #42 | bafb0bf | Merge pull request #42 from bakali1/wip/phase5-scale-prep | `src/tmt3/cl/eval.py`, `src/tmt3/eval/ce_ruler.py`, `src/tmt3/moe/experts.py` (+109), `src/tmt3/moe/package.py` (+42), new `docs/phase5_overhead_and_scaling_plan.md` (+111), tests; opt-in Phase 5 CE/K8 contracts, hardening |
| #43 | 7e2deb4 | Merge pull request #43 from bakali1/docs/p5-o1-arm4-results | Arm 4 mixed-rank results and training-cost documentation updates (`docs/phase5_overhead_and_scaling_plan.md` / `docs/p5-o1-reserve-het_results.md`; note `[SUPERSEDED / AMENDED 2026-12-23]` markers in `docs/notes/phase4b-adapter-moe-draft.md` predate `f205eab3`) |
| #44 | d89d406 | Merge pull request #44 from bakali1/wip/opt-stage-io-and-sync | `tools/run_phase35_upcycle.py` (+74/-... delta); avoid duplicate Phase 3.5 bundle hashing, stage-io/sync |
| #45 | be219bf | Merge pull request #45 from bakali1/wip/opt-eval-pipeline-speed | `src/tmt3/cl/eval.py`, `tools/bench_ce_ngram_cache.py` (+80), `tools/bench_eval_token_reuse.py` (+110); optimize repeated active eval work & timing benchmarks |
| #46 | 3d7d072 | Merge pull request #46 from bakali1/wip/opt-mixed-rank-dispatch | `src/tmt3/moe/experts.py`, `tools/bench_mixed_rank_dispatch.py` (+572), `tests/test_mixed_rank_dispatch.py` (+314); packed rank-group dispatch |
| #47 | 90d1e1b | Merge pull request #47 from bakali1/wip/opt-t0-eval-cache | `src/tmt3/cl/t0_cache.py` (+188), `tests/test_t0_cache.py` (+195); T0 snapshot reuse and SDPA backend invalidation |

Notable: **`RESULTS.md` is byte-identical between f205eab3 and 90d1e1b9** (not in
the diff stat). Its last row is dated 2026-12-27 (ADR-0006 gap-to-joint). A
grep for `#41`-`#47` / "pull request #4" across `RESULTS.md` returns nothing.
So PRs #41-#47 landed features/optimizations (T0 eval cache, mixed-rank
dispatch, eval-pipeline speed, stage-io/sync, p5-o1 reserve-het results, phase-5
scale prep, arm-4 results) that **RESULTS.md does not record**, and the two new
result docs are not integrated into `RESULTS.md` or the ADR index.

## 3. ADR table (doc Status vs live-code status at 90d1e1b9)

Status vocabulary: IMPLEMENTED (code + gates exist), PARTIAL (partially
implemented / partially stale), STALE_CLAIM (doc text contradicts code or later
records), UNIMPLEMENTED (decision recorded, gate not run), SUPERSEDED (superseded
by a later ADR/amendment), ACKNOWLEDGED (limitation expressly recorded by design,
not drift).

ADRs 0001-0004, 0006, 0008-0016, 0023, 0026, 0027 are unchanged from the
2026-12-28 audit (implementation still holds; see prior audit for line evidence).
ADR-0027's amendment (2026-12-27, full-depth 12x174,080 = 2,088,960 params/expert;
split-L6 6x174,080 = 1,044,480) still matches `src/tmt3/moe/arms.py:65` and the
ADR-0006 gap-to-joint results (4,177,920 = 8.46% of 49,362,560 core).

| ADR | Doc status (as written) | Live status at 90d1e1b9 | Drift notes (new/persistent since 2026-12-28) |
|---|---|---|---|
| 0001 | accepted | ACKNOWLEDGED | Unchanged: uncommitted `TMT-UNIFIED-PLAN.md` acknowledged by design (docs/adr/README.md:3-4, 0001:19-22). Not drift. |
| 0002 | accepted | UNIMPLEMENTED | Unchanged: no Phase 4M/4S long-run proof. |
| 0003 | accepted | IMPLEMENTED | Unchanged: ports present, zero corpora tracked. |
| 0004 | accepted | IMPLEMENTED | Unchanged: window substrate locked (docs/phase2-report.md). |
| 0005 | accepted | STALE_CLAIM | **PERSISTENT**: "T4/SM75 kernel verdict PENDING" (0005:28-31,48-49,53-55) contradicted by executed T4 verdict (ADR-0019 addendum, RESULTS.md 2026-12-17 row). Evidence "None yet" (0005:53) stale. docs/phase0-exit-report.md:181-203 already supersedes its own T4-pending rows. |
| 0006 | accepted | IMPLEMENTED | Unchanged; gap-to-joint run recorded, NULL verdicts. PR #47's t0_cache work does not alter the verdict. |
| 0007 | accepted | PARTIAL / ACKNOWLEDGED | Read-only wake IS implemented (tracer.py, router.py, serving.py). **PARTIALLY RESOLVED vs 2026-12-28**: `docs/notes/phase4b-adapter-moe-draft.md:157-161,232-234` now flags itself `[SUPERSEDED / AMENDED 2026-12-23]` and acknowledges the harness trains during wake and runs the spawner there (`tools/run_phase4b_moe.py`). ADR-0007 Evidence line 37 still "None yet"; ADR text itself still says read-only, so residual ADR-vs-harness drift remains documented-but-open. |
| 0008 | accepted | IMPLEMENTED | Unchanged: three typed stores present. |
| 0009 | accepted | IMPLEMENTED | Unchanged: core_version_hash present. |
| 0010 | accepted | IMPLEMENTED | Unchanged: tier table implemented; Phase 5 poison protocol still pending (gate listed in ADR). |
| 0011 | accepted | IMPLEMENTED | Unchanged: param roles + optimizer API. |
| 0012 | accepted | IMPLEMENTED | Unchanged: §11 checksum tests. |
| 0013 | accepted | IMPLEMENTED | Unchanged: CL-ruler probe-discipline gates. |
| 0014 | accepted | IMPLEMENTED | Unchanged: n-gram deviation recorded in code. |
| 0015 | accepted | IMPLEMENTED | Unchanged: PINNED_FIELDS / manifest hashes. |
| 0016 | accepted | IMPLEMENTED | Unchanged: no corpora/weights/secrets tracked; check_secrets.sh present. |
| 0017 | accepted | STALE_CLAIM | **PERSISTENT + worse**: 88 local branches / 64 worktrees at cleanup-plan snapshot (104 local / 75 wt post-audit, up from 67 local / 50 wt on 2026-12-28) contradict "one mainline - merge or die weekly". Unmerged `t3/*`, `wip/*`, feature branches abound. |
| 0018 | accepted | STALE_CLAIM | **PERSISTENT**: "RESULTS.md currently holds the format header and an example row only" (0018:36-37) false. RESULTS.md = 154 lines; bounded-format drift persists (see §5). Example row at line 9 retained intentionally per docs/phase0-exit-report.md:173-174. |
| 0019 | proposed (index row) | STALE_CLAIM | **PERSISTENT, all four from 2026-12-28 still open**: (i) index row docs/adr/README.md:44 still "proposed" though Phase 2 LOCKED window and flip executed (top Status line 0019:4 intentionally unchanged per 0019:211-213 - not itself drift); (ii) addendum 0019:239-240 says probe_arm fix "not applied in this audit" but the fix IS in code (`tools/run_bakeoff.py:267` alias map, `:1096-1100` resolves `train_tok_s`/`tok_per_s`; `src/tmt3/train/pretrain.py:1613` emits `tok_per_s`); (iii) addendum 0019:244 "Phase 3 has NOT started; Track 4M remains PAUSED" stale - RESULTS.md has Phase 3 rows dated 2026-12-25/26/27 (Path 3 bake-off, 3.5 upcycle, waves); (iv) 4 measurement-claim hits at 0019:138,142,178,180 (check_adr_index FAIL). MX150 floor was measured on rima (0019:178-180) but rima is now OFFLINE (§7). |
| 0020 | proposed | PARTIAL | **PERSISTENT**: embedder locked in code (`minilm.py:39` `EMBEDDING_DIM = 384`, `minilm.py:41` `LOCKED_ENCODER_HASH`) but index row docs/adr/README.md:45 still "proposed"; gate column "proposed" though license/max_seq_length/latency recorded in RESULTS.md. |
| 0021 | proposed | PARTIAL | **PERSISTENT + narrow**: corpus pinned FineWeb-Edu-only (`tools/build_phase4a_data.py:75-79`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, config `sample-10BT`) but ADR-0021 Evidence line "None yet" stale and default includes a TinyStories slice that was omitted (FineWeb-Edu-only pin). Index row docs/adr/README.md:47 still "proposed". |
| 0022 | proposed | PARTIAL | **PERSISTENT**: prepend-RAG default implemented (read_path.py:132 `store.query(..., k=k)`, k is a parameter); no `k=4` constant found, so "k=4 slots x <=64 tokens = <=256 tokens" budget not verifiable in code (read_path.py:7 comment cites 256-token cap). |
| 0023 | proposed | IMPLEMENTED | Unchanged: exact arithmetic recorded; 3.4M estimate disclaimed. |
| 0024 | proposed | UNIMPLEMENTED | Unchanged: Track M (100-150M pretrained core) not present; Phase 4M not run. |
| 0025 | proposed | UNIMPLEMENTED | Unchanged: no GRPO/DPO; Phase 5 band instrumentation not run. |
| 0026 | proposed | IMPLEMENTED | Unchanged: clean tmt3 layout, zero corpus lines. |
| 0027 | proposed | IMPLEMENTED | Unchanged: amendment matches code (arms.py:65, cl/lora.py:7; cap enforced via tests/test_config.py:262). |
| 0028 | proposed | PARTIAL | Unchanged: local hub mirror + SyncPolicy present; end-to-end S3 kill/resume still pending; index row docs/adr/README.md:53 still "proposed". |

## 4. TMT-3-VISION.md & TMT-3-MASTER-PLAN.md drift

Neither `TMT-3-VISION.md` nor `TMT-3-MASTER-PLAN.md` exists in the repo (not
tracked; `git ls-files | grep -iE 'vision|master.?plan|unified.?plan'` -> none).
Nor do `TMT-UNIFIED-PLAN.md`, `TMT-2-DETAILED-PLAN.md`, or `TMT-3-DETAILED-PLAN.md`.

This is **pre-existing drift, not introduced by #41-#47**, but it is directly
relevant because live docs reference these missing plans:

- `docs/adr/README.md:4`: "`TMT-UNIFIED-PLAN.md` (2026-12-17), which is not
  committed to this repo." - acknowledged by design (ADR-0001), not drift.
- `docs/adr/README.md:6-7`: `TMT-UNIFIED-PLAN.md` "supersedes `TMT-2-DETAILED-PLAN.md`,
  `TMT-3-DETAILED-PLAN.md` and all pasted review/patch drafts" - both detailed
  plans absent.
- `docs/phase5_overhead_and_scaling_plan.md:82`: "Design basis: `TMT-3-MASTER-PLAN.md`
  (Phase 5 mechanisms, expert sizing and checkpoint acceptance)" - **`TMT-3-MASTER-PLAN.md`
  is referenced as a design basis but does not exist.** This is a missing-file
  reference (not a markdown link, so the link checker does not flag it).

`TMT-3-VISION.md` and `TMT-3-MASTER-PLAN.md` are absent; the task's instruction
to reconcile them yields a finding of **absence**, not drift within them. README.md
(5-11) remains accurate on Phase 0-3 and is only incomplete in omitting Phase 3.5
/ Phase 5 coverage.

## 5. RESULTS.md drift (stale/missing #41-#47 entries, open issues #29, #36-#40)

- `RESULTS.md` is **byte-identical** to f205eab3 (154 lines). Its last row is
  dated `2026-12-27 | 3.5 | **ADR-0006 Gap-to-Joint ...`. It records Phase 0 (2026-12-17),
  Phase 1 (2026-12-17), Phase 2 (2026-12-18), Phase 4b (2026-12-22/23/24), Phase 3
  (2026-12-25/26/27), and Phase 3.5 (2026-12-25/26).
- **Missing #41-#47 entries**: a grep for `#41`-`#47` / "pull request #4" across
  `RESULTS.md` returns **nothing**. PRs #41-#47 (T0 eval cache, mixed-rank
  dispatch, eval-pipeline speed, stage-io/sync, p5-o1 reserve-het, phase-5 scale
  prep, arm-4 results) are not recorded as RESULTS rows. The two new docs added
  in the delta (`docs/p5-o1-reserve-het_results.md`, `docs/phase5_overhead_and_scaling_plan.md`)
  document PR #41/#44 work but are **not integrated into `RESULTS.md` or the ADR
  index**. This is the primary new drift introduced by #41-#47.
- Bounded-format drift (persistent from 2026-12-28): RESULTS.md has a duplicate
  table header region and narrative rows; ADR-0018's consequence text
  (0018:36-37) "RESULTS.md currently holds ... an example row only" is stale.
  Example row at line 9 retained intentionally per docs/phase0-exit-report.md:173-174.
- Open issues per docs/cleanup_plan_2026-12-29.md:8: **#29, #36, #37, #38, #39, #40**
  (6 open; #27 closed; PRs #41-#47 merged). `#29` is referenced in-repo
  (`tests/test_fix_24_29_data_sep.py:1,102`, `tests/test_fix_22_23_27_28_upcycle.py:1,499`).
  `#36`-`#40` are not found as in-repo symbols (only `#36` named in
  `docs/phase5_overhead_and_scaling_plan.md:93` "Leave #36 untouched"); they are
  tracked as open GitHub issues only, per the cleanup plan. No RESULTS.md rows
  reference #29/#36-#40.
- README.md:5-11 (Phase 0-3 locked base, Phase 3 froze `phase3-window-final-step061035`)
  remains TRUE; stale "Phase 3 has NOT started" text survives in
  `docs/phase2-report.md:8` and its §10 prerequisites table (`docs/phase2-report.md:227-238`, row "Phase 3 start | **NOT started**; no Phase 3 spend" at `:232`), and in ADR-0019:244 - contradicted by RESULTS.md Phase-3 rows
  dated 2026-12-25/26/27. Persistent from 2026-12-28.

## 6. Broken links & formatting issues

- **0 broken internal markdown links** across the 50 tracked `*.md` files (link
  check OK; see §1). The three relative links in
  `docs/phase5_overhead_and_scaling_plan.md:83-84` all resolve.
- **Formatting / missing-file references (not caught by the link checker):**
  1. `docs/phase5_overhead_and_scaling_plan.md:82` names `TMT-3-MASTER-PLAN.md`
     as a design basis; file does not exist (§4).
  2. `docs/adr/README.md:6-7` names `TMT-2-DETAILED-PLAN.md` /
     `TMT-3-DETAILED-PLAN.md`; both absent (acknowledged by design for the
     unified plan, but the detailed plans are simply missing).
  3. `docs/cleanup_plan_2026-12-29.md` is untracked (not in the 50-file link
     scan) - out of scope for this audit's broken-link count.
- No duplicate headers or malformed tables newly introduced in #41-#47 docs;
  `docs/p5-o1-reserve-het_results.md` and `docs/phase5_overhead_and_scaling_plan.md`
  are well-formed.

## 7. Missing exit criteria & deferred rima MX150 checks

- **MX150 `sm_61` deferred while rima is offline (NEW / active):** `rima`
  (`b4d8eed4-...`, the MX150 host, NVIDIA GeForce MX150 4096 MiB, driver
  580.178.04, Pascal sm_61) is **OFFLINE as of 2026-12-29T16:21Z**.
  `swarm/PENDING_RIMA.md` queues:
  - **`RIMA-01`..`RIMA-03`**: MX150 `sm_61` CUDA/SDPA/mixed-rank parity & smoke
    (`#44–#47`), `#45`/`#46` MX150 re-check, and Issue `#36` Triton FP32
    `_forward_hooks` guard GPU smoke (`RIMA-04` reserved for TBD S2 CUDA repros).
  - **`RIMA-05`**: read-only `rima` local repo branch/worktree audit for
    `docs/cleanup_plan_2026-12-29.md` (`git branch -vv && git worktree list && git status -sb`).
  Consequences:
  - `tests/test_bench_kernel.py:165` (inside
    `test_hardware_profile_pins_exactly_one_mx150_profile`, function at `:158`):
    skips when `results/hardware_profile.json` is absent (`:160-161`) or
    `mx150["status"] != "MEASURED"` (`:164-165`:
    `pytest.skip(f"ssh MX150 data is {mx150['status']}: {mx150.get('reason')}")`).
    Gate deferred, not failed.
  - `tools/check_embedder.py:58-59`: `MX150_SSH_HOST = baku@rima`; MX150 latency is
    probed over ssh and honestly labelled `mx150-host-cpu` when no CUDA provider
    exists (check_embedder.py:420-434). A GPU MX150 number needs onnxruntime-gpu
    (not installed) - RESULTS.md embedder-lock D2 (MX150 GPU stretch) remains
    CPU-only.
  - ADR-0019:173 ("MX150 numbers stay PENDING until re-measured on rima") was
    superseded by the W-A3 addendum (0019:178-180, measured on rima at cc73b02),
    but any fresh MX150 re-measurement is now blocked by rima being offline.
- **Exit criteria not met / unverified gates:**
  - ADR-0010 Phase-5 poison protocol gate listed but not run.
  - ADR-0028 end-to-end S3 kill-session / resume-from-fresh-machine still pending
    (CPU fake-remote gates done; Colab end-to-end pending).
  - ADR-0024 Track M (100-150M core) and ADR-0025 RL v1 unimplemented; gates not run.
  - Phase 3 prerequisites (docs/phase2-report.md §10 table): checkpoint-hub sync
    to `bakali1/tmt3-check-points` with `--sync` and repo staging via `git bundle`
    are "MANDATORY before any Phase 3 Colab spend" and not yet satisfied; Track 4M
    remains PAUSED.
  - `docs/phase2-report.md:8` and ADR-0019:244 still say "Phase 3 has NOT started"
    though Phase 3 ran 2026-12-25/26/27 - exit status text is stale.

## 8. Prioritized remediation checklist (P0/P1/P2; no code edits made by this audit)

P0 (must fix before anything depends on it):
1. `docs/adr/0019-d1-dream-core-substrate.md:138,142,178,180`: move the MX150
   floor numbers into a fenced block or add qualifier words (gate/target/
   tolerance/pending/unmeasured/budget/cap/plan) so `check_adr_index.py` exits 0.
2. Record PRs #41-#47 in `RESULTS.md` as new append-only rows (verdicts/evidence
   pointing at the new docs and artefacts), since `RESULTS.md` is byte-identical
   to f205eab3 and has no #41-#47 entries. Integrate `docs/p5-o1-reserve-het_results.md`
   and `docs/phase5_overhead_and_scaling_plan.md` into the ledger or index them.
3. `docs/adr/README.md:44`: update ADR-0019 index row off "proposed" (Phase 2
   LOCKED window; flip executed). Leave the ADR-0019 top Status line (0019:4)
   unchanged per 0019:211-213 (append-only). Consider ADR-0020 (line 45),
   ADR-0021 (line 47), ADR-0022, ADR-0027, ADR-0028 index rows as later records
   lock them.
4. Fix the probe_arm addendum in `docs/adr/0019-d1-dream-core-substrate.md:239-240`:
   the fix IS in code (`run_bakeoff.py:267,1096-1100`; `pretrain.py:1613`), so
   "not applied in this audit" is stale.
5. Supersede the "Phase 3 has NOT started / Track 4M remains PAUSED" text in
   `docs/adr/0019-d1-dream-core-substrate.md:244` and `docs/phase2-report.md:8`
   and its §10 prerequisites table (`docs/phase2-report.md:227-238`, row `:232`), to reflect Phase 3 ran 2026-12-25/26/27.
   Do NOT change README.md:5-11 (accurate); only add Phase 3.5/Phase 5 coverage.

P1 (doc-sync, medium):
1. `docs/adr/0018-append-only-results.md:36-37`: correct or supersede the
   "example row only" consequence text (RESULTS.md has dated rows beyond the
   example). Convert narrative rows via new superseding rows (ADR-0018 append-only).
2. `docs/adr/0005-hardware-envelope.md:28-31,48-49,53-55`: supersede the T4/SM75
   PENDING text with an addendum pointing at the executed T4 verdict (ADR-0019
   addendum, RESULTS.md 2026-12-17 row); update Evidence "None yet" (0005:53).
3. `docs/adr/0017-one-mainline.md`: reconcile with 88 local branches / 64 worktrees at snapshot (104 local / 75 wt post-audit; cleanup_plan:17)
   - merge/delete stray branches or record the deviation.
4. `docs/adr/0007-wake-read-only.md`: Evidence line 37 "None yet" stale; resolve
   residual ADR-vs-harness drift now that phase4b-adapter-moe-draft.md marks the
   wake-training conflict `[SUPERSEDED / AMENDED 2026-12-23]`.
5. Address missing-file references: `TMT-3-MASTER-PLAN.md`
   (`docs/phase5_overhead_and_scaling_plan.md:82`) and `TMT-2/3-DETAILED-PLAN.md`
   (`docs/adr/README.md:6-7`) are absent; either commit them or de-reference.

P2 (nice to have; recorded, not blocking):
1. `docs/adr/0021-d3-gestation-corpus.md`: record the narrow drift (FineWeb-Edu-only
   pin, TinyStories slice omitted, `build_phase4a_data.py:75-79`); update Evidence
   line "None yet" and index row docs/adr/README.md:47.
2. `docs/adr/0022-d4-store-read-path.md`: make the k=4 x <=64 tokens (<=256)
   budget verifiable (no k=4 constant; k is a parameter, read_path.py:132,187).
3. `docs/adr/0024`/`0025`: record UNIMPLEMENTED (gates not run) in the index status
   column.
4. `docs/adr/0001`: no action - uncommitted `TMT-UNIFIED-PLAN.md` acknowledged by
   design.
5. Re-run `check_adr_index.py` and `bash tools/check_secrets.sh` after any doc
   edits; confirm link check stays at 0 broken over 50 tracked `*.md`.
6. When rima returns (`RIMA-01`..`RIMA-03` for MX150 `sm_61` CUDA/parity/smoke; `RIMA-05` for branch/worktree audit), complete the deferred MX150 `sm_61` re-measurement
   and un-skip `tests/test_bench_kernel.py` MX150 gates.

## Verification

- `python3 tools/check_adr_index.py` -> FAIL (exit 1), 4 hits in
  `docs/adr/0019-d1-dream-core-substrate.md` lines 138, 142, 178, 180 (unchanged
  from 2026-12-28; no new hits).
- Internal markdown link check: 0 broken internal links over 50 tracked `*.md`.
- `git diff f205eab3..90d1e1b9 -- RESULTS.md` empty (byte-identical); no #41-#47
  entries in RESULTS.md.
- `docs/cleanup_plan_2026-12-29.md` is untracked, read for context only; not part
  of the 50-file link scan.
- Cross-checked independently by `s6-01-xcheck` (`opencode/flint-v1.1-free`) against live `90d1e1b9` and `swarm/PENDING_RIMA.md`; all 11 factual/line-number fixes applied prior to commit.
