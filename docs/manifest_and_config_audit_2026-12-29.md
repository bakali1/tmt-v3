# Manifest and Config Audit — 2026-12-29

- **Date:** 2026-12-29
- **Host:** `archlinux`
- **Base:** audited anchor `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2` (`origin/main` tip is `3ff68a86ffc682acd41fef19f2c1dc71016c7e23`; audited paths identical)
- **Branch:** `wip/swarm-s6-hygiene`
- **Cost:** `0.00 CU`
- **Mode:** read-only advisory audit (no edits to tracked files, no remote downloads)

> **Anchor note / ambiguity for critic:** the local `origin/main` ref in this
> worktree currently resolves to `3ff68a86ffc682acd41fef19f2c1dc71016c7e23`
> (Merge PR #57), while the task anchor `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2`
> exists locally and is an ancestor. `git diff --stat 90d1e1b9 origin/main --`
> over every audited path (`docs/notes`, `configs`, `src/tmt3/config.py`,
> `tools/check_adr_index.py`, `docs/adr`, `RESULTS.md`,
> `docs/p5-o1-reserve-het_results.md`) was empty, so every finding below applies
> identically to both commits. All blobs were read with
> `git show 90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2:<path>`.

---

## §1 `docs/notes/*manifest*.json` validation

Two tracked manifests were found at the anchor:
`docs/notes/phase4a-data-manifest.json` and
`docs/notes/phase4b-results-manifest.json`. Both parse as JSON; both were
validated with Python for schema/keys, hash format, byte/count arithmetic,
duplicate paths/SHAs, and local git-reference existence.

### 1.1 Schema / top-level keys

| File | Top-level keys | Result |
|---|---|---|
| `docs/notes/phase4a-data-manifest.json` | `budgets_bytes`, `builder`, `built_utc`, `disjointness`, `domains`, `files`, `gate_a1`, `name`, `probes`, `schema_version`, `synthetic` | PASS (`schema_version: 1`, `name: phase4a-dataset`, `built_utc: 2026-12-19T22:38:39Z`) |
| `docs/notes/phase4b-results-manifest.json` | `artifact_count`, `artifact_root`, `artifacts`, `hash_algorithm`, `metrics_note`, `prereg_replay`, `retention`, `schema`, `source_artifacts`, `source_git_head`, `source_host_role`, `unrecorded` | PASS (`schema: tmt3.phase4b.results_manifest.v1`, `hash_algorithm: sha256`, `source_host_role: rima`) |

### 1.2 Confirmed defects

| # | File | Finding | Status |
|---|---|---|---|
| — | — | **None found.** No malformed JSON, bad SHA-256 hex, byte/count mismatch, NaN/Inf, negative SE, duplicate artifact path/SHA, or broken internal cross-reference was found in either manifest. | PASS |

### 1.3 Internal-consistency checks (all passing)

| Manifest | Check | Observed | Result |
|---|---|---|---|
| phase4a | `files` table vs `domains[*]` bytes/sha256 | 7/7 entries match (`fw_replay.txt`, `fw_retain_eval.txt`, `t1.txt`, `t2.txt`, `t3.txt`, `synth_train.txt`, `synth_fact_eval.txt`) | PASS |
| phase4a | Domain byte budgets (`bytes <= budget_bytes`) | fw_replay 3,498,824 <= 3,500,000; fw_retain_eval 1,796,003 <= 1,800,000; t1 2,599,980 <= 2,600,000; t2 2,147,622 <= 2,500,000; t3 2,499,903 <= 2,500,000 | PASS |
| phase4a | `t1.files` list vs `files_used` and total bytes | 136 listed files = `files_used: 136`; 0 duplicate paths; listed bytes 2,599,709 + 135 `\n\n` separators + trailing newline = 2,599,980 = `t1.bytes` | PASS |
| phase4a | `t3.books` bytes sum vs `t3.bytes` | books `bytes_used` sum 2,499,898 + 2 `\n\n` joins + trailing newline = 2,499,903 = `t3.bytes`; 3 books, Great Expectations `truncated: true` (403,783 of 1,018,008 source bytes) | PASS |
| phase4a | `synthetic.files` vs top-level `files` | `synth_fact_eval.txt` (36,485 B, 323 lines, sha `42bf8b2a…`) and `synth_train.txt` (223,820 B, 1,081 lines, sha `61549de1…`) match; all seeds are `0`; synthetic counts: eval 64 cards / 256 queries (4 per fact), train 1,080 cards / 360 per domain | PASS |
| phase4a | `disjointness` row ranges | fw_replay shard `001_00000.parquet` rows `[0, 672]`; fw_retain_eval shard `002_00000.parquet` rows `[0, 405]`; phase3_fineweb shard `000_00000.parquet` rows `[0, 124524]`; three distinct shards | PASS (with notation note below) |
| phase4a | `gate_a1` internal fields | `status: PASS`, `pairs_checked: 40`, `failed_pairs: 0`, `max_exact_hits: 0`, `max_ngram_overlap: 0.0003097151238046932`, `ngram_overlap_max_exclusive: 0.005`, `result_bytes: 24482`; thresholds internally coherent | PASS (result file unavailable locally) |
| phase4a | Hash-format scan | All `*sha256*` values are 64 lowercase hex; `tag_object_sha` is a 40-hex git SHA as expected | PASS |
| phase4b | `artifact_count` vs `len(artifacts)` | `15 == 15` (7 `run_result`, 6 `prereg`, 1 `prereg_hashes`, 1 `router_calibration`) | PASS |
| phase4b | Artifact paths / top-level SHA-256 uniqueness | 15/15 unique paths; 15/15 unique artifact sha256; 21/21 unique checkpoint sha256; 0 duplicate paths | PASS |
| phase4b | Arm labels | Duplicate arm labels are expected: `B0_R64`, `B2_PROTO`, `B3_FIXED` each have one `run_result` + one `prereg`; the two non-arm artifacts have no `arm` key | BENIGN |
| phase4b | Run-result `prereg_hash` vs matching `prereg` artifact | Match for `B0_R64` (`f64aa7f1…`), `B2_PROTO` (`8108f29c…`), `B3_FIXED` (`aeef7fda…`); legacy `B0` (`aa9d7455…`), `B1` (`5007ee30…`), `B2` (`40e29201…`), `B3` (`1e4b3ddc…`) have no prereg artifact entry in this manifest | BENIGN (legacy preregs not bundled) |
| phase4b | `prereg_replay` file table vs phase4a `files` | 7/7 file names/bytes/sha256 match; `data_identity.files == data_summary.files`; `data_identity.byte_counts == data_summary.byte_counts` | PASS |
| phase4b | `phase4a_manifest.json` identity | Recorded bytes 23,471 and sha256 `a3d3d14b9ccf820ce0f4f8f373666028ecc0ebe7d63e0be036815f051c1a8211` match the actual tracked blob of `docs/notes/phase4a-data-manifest.json` (23,471 B, same sha256) | PASS |
| phase4b | Numeric sanity | 0 NaN/Inf floats; 0 non-positive `se_bpb` values; all eval points present for each run arm | PASS |
| phase4b | Per-task split sums vs `byte_counts` | `t1`: 2,358,953 + 240,937 = 2,599,890 (`t1_file`); `t2`: 1,913,569 + 234,051 = 2,147,620 (`t2_file`); `t3`: 2,324,604 + 174,985 = 2,499,589 (`t3_file`) | PASS (note below) |
| phase4b | Local git references | `source_git_head: dd113036859af0d327479dea0ec51c84ab9a5bc0` exists locally (`git cat-file -e` exit 0) | PASS |
| phase4b | Hash-format scan | All `*sha256*`, `prereg_hash`, and checkpoint hashes are 64 lowercase hex | PASS |

### 1.4 Benign notes (no change required)

| File | Note |
|---|---|
| `phase4a-data-manifest.json` | Mixed row-range endpoint convention: `row_range_used` / `disjointness.rows` appear inclusive (`[0, 672]` = 673 docs) while `row_range_read` appears half-open (`[0, 673]` = 673 rows read); same pattern for fw_retain_eval (`[0, 405]` used / `[0, 406]` read, 407 rows scanned). Counts (`row_count` 673 / 406, `doc_count` 673 / 406) are consistent; only the notation is ambiguous. |
| `phase4a-data-manifest.json` | `t1.tag_object_sha` (`c30085b0…`, 40 hex) is a git commit/tag object id, not a SHA-256; `t1.revision` (`0b05ead8…`) is the cpython commit behind tag `v3.12.7`. External repo IDs are absent from this repo by design. |
| `phase4a-data-manifest.json` | `probes` values are path/description strings only (no hashes); probe file hashes are recorded instead in phase4b `prereg_replay.probes`. |
| `phase4b-results-manifest.json` | `prereg_replay.data_identity.byte_counts.{t1,t2,t3}_file` are the sum of train+eval split bytes, differing from raw `files` bytes by 90 / 2 / 314 bytes respectively (trailing-newline/separator handling in the splitter). Internal task sums agree; no explicit note in the manifest. |
| `phase4b-results-manifest.json` | `router_calibration.summary.ranking_caveat` explicitly discloses that policy ranking used held-out `T1_eval` until re-calibrated on train/val-only splits; this is a documented caveat, not a manifest defect. |
| `phase4b-results-manifest.json` | All run artifacts record `git_commit: "unknown"` and `peak_vram_mib: null`; `unrecorded.derived_se` and `unrecorded.peak_vram_mib` document these omissions honestly rather than fabricating values. |
| `phase4b-results-manifest.json` | `artifact_root: results/phase4b` and `source_artifacts: runs/phase4b_ref` are gitignored/untracked by design per `retention`. |

### 1.5 Unavailable remote / gitignored artifacts (not verifiable offline)

| Artifact | Reference | Status |
|---|---|---|
| Gate A1 result JSON | `results/phase4a/gate_a1.json` (sha256 `3f1cf33f…`, 24,482 B) | UNAVAILABLE (gitignored `results/`); internal manifest fields only |
| Phase 4a corpus/probe files | `data/phase4a/*`, Phase 3 probe dirs, `synth_train.txt`, `synth_fact_eval.txt` | UNAVAILABLE locally; hashes recorded only |
| Phase 4b run/prereg artifacts | `results/phase4b/{B0,B1,B2,B3,B0_r64,B2_proto,B3_fixed}.json`, `prereg_*.json`, `prereg_hashes_v2.txt`, `router_calibration.json` | UNAVAILABLE (gitignored); manifest-only provenance |
| Frozen Phase 4b source copy | `runs/phase4b_ref` | UNAVAILABLE locally |
| HF corpora / probes | FineWeb-Edu rev `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, Salesforce/wikitext rev `b08601e04326c79dfdd32d625aee71d232d685c3`, python/cpython tag `v3.12.7` (`tag_object_sha c30085b0…`, revision `0b05ead8…`), Gutenberg URLs, probe files | UNVERIFIED (no downloads; external repo SHAs return `git cat-file -e` exit 1 locally as expected) |
| Source tarballs | `t1.source_url` `codeload.github.com/.../v3.12.7` and `source_sha256` | UNAVAILABLE offline |

---

## §2 `configs/*.yaml` validation

Only one tracked config exists at the anchor: `configs/example.yaml`.
It was loaded with the anchor validator (`src/tmt3/config.py` via
`/home/baku/programing/opensource/new-llm/tmt3/.venv/bin/python`, `PYTHONPATH=src`)
using `loads_config` / `load_config` and field-level schema comparison.

| Check | Result / detail |
|---|---|
| `load_config` / `validate_config` | **PASS** — no `ConfigError` |
| Config hash (`Config.hash()`) | `6169bceff947b69d9fa9344953d4fe4421534fc421f053353c66a58beff0de9b` |
| YAML round-trip (`loads_config(cfg.to_yaml())`) | **PASS** — same hash |
| Top-level keys | exact match to `SECTIONS` (`version`, `run`, `model`, `hardware`, `ruler`, `store`, `experts`, `param_roles`, `budget`, `paths`); 0 missing, 0 extra |
| Section fields | 0 missing / 0 extra in `run`, `model`, `model.embedder`, `hardware`, `ruler`, `ruler.ce`, `ruler.cl`, `ruler.speed`, `store`, `experts`, `param_roles`, `budget`, `paths` |
| Hardware profiles | `cpu` omits optional `fp32_master_weights`/`fp32_params`/`vram_gb` (allowed for fp32); `t4` has full `fp16-amp` fields (`fp32_master_weights: true`, 9 `fp32_params`, `vram_gb: 16`); `mx150-4gb` and `mx150-2gb` omit `fp32_master_weights`/`fp32_params` (allowed for fp32), carry `vram_gb: 4` / `2`; selected `profile: cpu` exists and `cpu` FP32 profile is present |
| Missing/unknown-key rejection (negative tests) | unknown top-level key rejected (`config: unknown field(s): foo`); missing `run` rejected; `max_fraction_of_core: 0.2` rejected (`must be in (0, 0.15]`) |
| Model arithmetic | `core_param_count` = 54,406,400 (prepend-only) / 57,555,968 (with cross-attention), matching comments (~54M / ~58M); `expert_param_count(model, 16)` = 430,080 = declared `params_per_expert`; `max_live=16` -> 6,881,280 params = 12.648% of 54,406,400 (11.956% of 57,555,968) <= 0.15 cap |
| Store arithmetic | `read_k * payload_tokens = 4 * 64 = 256 <= prepend_tokens_max 256 <= window_tokens 512`; `key_dim 384 == model.embedder.dim 384`; `resident_keys 50,000 <= max_slots 200,000` |
| Ruler consistency | `min_slices 3 >= 3`, `min_slice_bytes 20,000 >= 20,000`, `require_se: true`, `gen_p99_ms 200 > gen_p50_ms 65`, `retrieval_overhead_pct 10 in (0,100]` |
| Param roles | `roles` exactly `(weight, decay, gate, memory, router)`; `weight_decay_exempt` exactly `(decay, gate, memory, router)`; all LR multipliers positive (1.0) |
| Budget arithmetic | phase hours `2+5+15+20+15+10 = 67 == total_t4_hours 67` |
| Defaults / unused keys | No implicit defaults exist in the validator (every required field is mandated); all required fields are present. No unused/unknown keys. Optional profile fields absent for CPU/MX150 are schema-valid, not mismatches. |
| Minor note (not a validation failure) | `hardware.profiles.t4.vram_gb: 16` is the plan profile value; RESULTS.md records the measured T4 as 15,360 MiB (15 GB). Schema accepts it; example-only stale/simplified comment value. |

---

## §3 `tools/check_adr_index.py`

Run at the anchor tree (`git archive 90d1e1b9 docs/adr tools/check_adr_index.py`
extracted to `/tmp/opencode/s6check`, then `python3 tools/check_adr_index.py`):

- **Exit status:** `1`
- **Verbatim output:**

```text
check_adr_index: FAIL
  0019-d1-dream-core-substrate.md:138: possible measurement claim: - **Why.**  measured the MX150 inference floor with a
  0019-d1-dream-core-substrate.md:142: possible measurement claim: constraint (>= 15 tok/s, p99 <= 200 ms), so it must be measured on the decode
  0019-d1-dream-core-substrate.md:178: possible measurement claim: measured on rima with the repo synced to  (, 96
  0019-d1-dream-core-substrate.md:180: possible measurement claim: 31.5 ms, tmt0 73.31 / 15.3 ms - all three arms pass the floor (>= 15 tok/s,
```

Confirmed: exactly 4 hits, all in `docs/adr/0019-d1-dream-core-substrate.md` at
lines `138, 142, 178, 180` (line numbers after stripping inline code spans; note
line 178 and 180 spans are one logical bullet wrapping across lines).

### Source lines behind the 4 hits

| Line | Verbatim anchor line |
|---:|---|
| 138 | `- **Why.** \`--measure-inference\` measured the MX150 inference floor with a` |
| 142 | `  constraint (>= 15 tok/s, p99 <= 200 ms), so it must be measured on the decode` |
| 178 | `  measured on rima with the repo synced to \`cc73b02\` (\`stateful_cache\`, 96` |
| 180 | `  31.5 ms, tmt0 73.31 / 15.3 ms - all three arms pass the floor (>= 15 tok/s,` |

### Lines 130–190 and 230–250 inspected

- Lines 136–173: `### Addendum 2026-12-18 (W-C17)` stateful KV-cached greedy
  decode; lines 138/142 are inside the Why/What prose; line 173 says MX150
  numbers stay PENDING (later superseded by append-only addendum at 175).
- Lines 175–195: `### Addendum 2026-12-18 (W-A3 audit)` states MX150 floor is
  no longer pending with cached results (window 34.85 tok/s / p99 74.5 ms,
  hybrid 37.66 / 31.5 ms, tmt0 73.31 / 15.3 ms); lines 178/180 are the hit
  lines; line 183 notes rima lacks `fla` and Pascal `sm_61` is FP32-only.
- Lines 231–240: tmt0 probe-metric bug analysis; lines 239–240 say the fix
  belongs in `probe_arm` and "(not applied in this audit)".
- Lines 241–245: Phase 3 substrate/prerequisites; line 244 says "Phase 3 has
  NOT started; Track 4M remains PAUSED."
- Line 203–213 records the Phase 2 closeout substrate LOCKED (window Arm A
  8/80) and explicitly says the top status line is left as written
  (append-only).

### Adjacent index/status notes (not checker failures)

| Location | Note |
|---|---|
| `docs/adr/README.md:44` | Index row still reads `ADR-0019 | D1 Dream-core substrate: hybrid delta+window (Arm B) | proposed | ...` while ADR-0019's append-only addendum at lines 203–213 records the Phase 2 closeout winner `window` (Arm A, 8/80) and README lines 15–17 say a gate verdict flips status to `accepted`/`supersedes`. This is a status/index drift note; no checker hit because `proposed` is intentional in that column until a later ADR/status update. |
| `docs/adr/0019-d1-dream-core-substrate.md:239-240` | Historical "fix belongs in `probe_arm` (not applied in this audit)" — stale relative to later work; append-only rule forbids editing, so record the resolution in a new addendum/superseding ADR if desired. |
| `docs/adr/0019-d1-dream-core-substrate.md:244` | Historical "Phase 3 has NOT started; Track 4M remains PAUSED" — superseded by later Phase 3/3.5/4b/5 results; same append-only note (do not edit in place). |
| `docs/adr/README.md:6-9` and `0019:211-213` | Explicit append-only/supersede-by-reference convention: past ADR lines are never silently edited. This directly conflicts with fixing the 4 hits by editing ADR-0019; see remediation options in `docs/proposed_results_and_adr0019_sync_2026-12-29.md` §2. |

---

## §4 Summary action items

| Priority | Target file | Finding | Status / action |
|---|---|---|---|
| P1 | `docs/adr/0019-d1-dream-core-substrate.md` / `tools/check_adr_index.py` | `check_adr_index.py` exits `1` with 4 pre-existing measurement-claim heuristic hits at lines 138, 142, 178, 180; editing ADR-0019 in place conflicts with its append-only rule. | OPEN — proposed remediation (script exemption preserving ADR-0019 byte-identical, plus exact 4-line qualifier snippets if maintainer waives append-only) in `docs/proposed_results_and_adr0019_sync_2026-12-29.md` §2. |
| P2 | `docs/adr/README.md:44` | ADR-0019 index status remains `proposed` despite Phase 2 closeout window lock recorded in ADR-0019 addendum (203–213). | OPEN — note for index/status sync; do not silently edit historical ADR body. |
| P3 | `docs/adr/0019-d1-dream-core-substrate.md:239-240,244` | Historical stale statements (`probe_arm` fix not applied; Phase 3 not started / Track 4M paused) remain visible by append-only design. | NOTE — supersede via new addendum/ADR if authoritative correction needed. |
| P3 | `RESULTS.md` / ADR-0019 sync | `RESULTS.md` at anchor has no rows for `p5-o1` reserve-replay/Arm 4/forensics or `#44–#47` CPU parity; ADR caveat wording in README:44 and forensics anomaly resolutions need append-only sync. | OPEN — proposed candidate rows in `docs/proposed_results_and_adr0019_sync_2026-12-29.md` §1. |
| P3 | `docs/notes/phase4a-data-manifest.json` | Mixed inclusive/half-open row-range notation (`row_range_used`/`disjointness.rows` vs `row_range_read`); no numeric inconsistency. | NOTE — optional future schema clarification only. |
| P3 | `docs/notes/phase4b-results-manifest.json` | `prereg_replay` `*_file` byte_counts differ from raw file bytes (split train+eval sums); legacy arms lack bundled prereg artifacts; legacy `source_git_head` okay; `router_calibration` caveat documented. | NOTE — no defect; remote artifacts and result JSONs unverifiable offline. |
| P3 | `configs/example.yaml` | `load_config` PASS; no unknown/missing keys or arithmetic/default issues; example `t4.vram_gb: 16` vs measured 15 GB is comment/profile-only. | PASS — no action. |
| P4 | MX150 `sm_61` / `RIMA-01..RIMA-03` | Pending *at snapshot* (`rima` offline at `2026-12-29T16:21Z`); `rima` is now online (`hub_lock.py status` reports `offline: False`, active worker `s1-rima-batch1-luna`). MX150 CUDA/SDPA/mixed-rank parity & smoke (`#44–#47`, incl. `#45/#46` re-check and Issue `#36` `_forward_hooks` guard) is unblocked by host status. | PENDING (unblocked by host status) — `tests/test_bench_kernel.py` MX150 gate remains deferred, not failed; do not mark PASS until re-run. |
