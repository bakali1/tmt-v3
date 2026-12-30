# Adversarial Audit: Draft PR `#63` (`6cd2c8a2`) & Draft PR `#67` (`2ca9838f`)

**Domain:** `D1-V1` (`issue-verifier`, task `V1-PR63-67`)  
**Verifier:** `codex/gpt-6.3-astra` (medium, `archlinux` ONLY; zero `Mac M4` / `rima` / `flint` / `unorouter/*` / `Helium low`)  
**Base:** `origin/main` = `3ff68a86` (merged PR `#57`), merge-base = `90d1e1b9`  
**Mode:** Strictly read-only (`0.00 CU`, `0` PR/issue mutations, `0` edits to `main` or `src/`).

## Verdict Summary

| PR | Branch @ Head SHA | Verdict | Blocking Defects | Non-Blocking Findings | Merge vs `3ff68a86` | `src/` Diff vs `90d1e1b9` |
|---|---|---|---|---|---|---|
| `#63` | `wip/phase5-package-prep` @ `6cd2c8a2` | **`NEEDS_FIX`** | **3** | **3** | `CLEAN` | `+471/-2` (2 files) |
| `#67` | `wip/swarm-s3-fuzz-evals` @ `2ca9838f` | **`NEEDS_FIX`** | **4** | **3** | `CLEAN` (`7/7` pairwise) | **`0` bytes** |

---

## Target 1 — Draft PR `#63` (`origin/wip/phase5-package-prep` @ `6cd2c8a2`) — **`NEEDS_FIX`**

### Checks Table

| Check | File:Line (`6cd2c8a2`) | Verdict | Evidence (repro → output) |
|---|---|---|---|
| Full diff & merge | `src/tmt3/moe/package.py:668-980` | PASS | `git diff 90d1e1b9..6cd2c8a2` -> 2 files, `+471/-2`; `git merge --no-commit --no-ff 6cd2c8a2` -> clean; `git diff --cached --check` clean. |
| PR `#57` overlap | `tools/run_phase35_upcycle.py:3033-3044,3161-3178` | PASS | Changed file sets disjoint; explicit `--replay-slot 1` and `7` produced preregistration values `1` and `7`. |
| Replay defaults | `src/tmt3/moe/package.py:889` | WARN | Preflight defaults to `7`; B2_PROTO with reservation enabled defaults to `1`; explicit `reserved_replay_slot=1` passes. |
| Default behavior | `src/tmt3/moe/package.py:53-91` | PASS | Mock-corpus `run_cl_eval --dry-run` with omitted K vs explicit `--n-experts 4` -> identical hash prefix `70213575d0`; weights-only contract unchanged. |
| Budget formula | `src/tmt3/moe/package.py:919-930` | PASS | `8 x 12 x 6 x (4x1280 + 3x1920) = 6,266,880` -> `12.69561384% <= 15%` (`7,404,384` cap). |
| 15% boundary | `src/tmt3/moe/package.py:925-930` | PASS | `core_params=41779200` -> `True` (cap `6266880`); `41779199` -> `False` (cap `6266879`). |
| Other budget boundaries | `src/tmt3/moe/package.py:925` | FAIL | `core_params=1600, budget_fraction=0.29, targets=['o'], d_model=1, n_layers=1, split_layer=0, ranks=29` -> `464` params, cap `463`, `ok=False` despite exact 29%. |
| Invalid inputs | `src/tmt3/moe/package.py:906-925` | FAIL | `targets=[]` -> `ok=True`; `n_layers=0, split_layer=-1` -> `True`; `NaN` -> `ValueError`, `+/-Inf` -> `OverflowError`; `bool` budget accepted. |
| Manifest persistence | `src/tmt3/moe/package.py:697-795` | **FAIL** | No manifest reader/writer, temp file, `fsync`, or `os.replace`. `validate_resumable_manifest(json.loads(json.dumps(m)))` -> `PackageError: expert_uids slot must be an integer`. |
| Manifest integrity | `src/tmt3/moe/package.py:750-795` | **FAIL** | Duplicate UIDs rejected, **but** 8 experts with `weights_sha256={'../x':'a'*64}` accepted as resumable (missing weight coverage & arbitrary keys accepted). |
| AdamW numeric parity | `src/tmt3/moe/package.py:826-870` | PASS | Matching NaN/Inf accepted; moved NaN, opposite Inf, finite substitution, dtype & shape mismatches rejected. |
| AdamW keys | `src/tmt3/moe/package.py:804-816,834-848` | PARTIAL | Asymmetric missing/extra keys rejected; `verify_adamw_moment_parity({(1,'p'):{}},{(1,'p'):{}})` -> `True`; malformed `(1,)` export key -> `IndexError`. |
| AdamW scalar export | `src/tmt3/moe/package.py:819` | **FAIL** | `step=np.array(1)` exports shape `(1,)` instead of `()`; original vs exported -> `AdamW shape mismatch`. |
| AdamW digest | `src/tmt3/moe/package.py:821-823` | **FAIL** | `(1,'p')` and `('1','p')` collide; changing first step `1 -> 42` leaves digest unchanged; reshaping/reinterpreting identical bytes preserves digest. |

### Blocking Defects (PR `#63`)
1. **Manifest persistence & JSON round-trip (`src/tmt3/moe/package.py:697-795`):** Implement canonical slot serialization, strict JSON loading with duplicate-key detection, complete UID/weight coverage, safe identifiers, and a same-directory temp writer (`flush` + file `fsync` + `os.replace` + dir `fsync`). Add interrupted-write and corrupt-JSON tests.
2. **Scalar AdamW corruption (`src/tmt3/moe/package.py:819`):** Preserve 0-D arrays with `np.array(value, copy=True, order="C")` and test original-vs-exported parity.
3. **Optimizer digest collisions (`src/tmt3/moe/package.py:821`):** Hash canonical structured records containing typed UID, param name, field, dtype, shape, and tensor digest (no delimiter-based key concatenation).

### Non-Blocking Findings (PR `#63`)
- `package.py:906-925`: Validate positive `n_layers`, nonnegative `split_layer`, nonempty `targets`, and finite non-boolean `budget_fraction`; use Decimal/Fraction for exact boundaries.
- `package.py:804,834-848`: Validate keys before sorting and share required/allowed-field validation between export and parity.
- `package.py:889`: Document replay-slot default difference (`7` vs B2_PROTO `1`) or require callers to pass it explicitly.

### Execution Coverage (PR `#63`)
- Focused tests: `pytest -o addopts= -q tests/test_phase5_package_contract.py tests/test_p5_o1_reserve_het.py` -> **`38 passed, 2 skipped`**.
- Full merged suite (`archlinux` `.venv`, no `torch`): **`628 passed, 344 skipped, 6 failed`** (same 6 Torch-dependent bakeoff failures reproduced on baseline archive `609 passed, 346 skipped, 7 failed`; extra baseline failure needed Git provenance unavailable in archive).
- Torch-only paths audited statically: `tools/run_phase35_upcycle.py:3161-3193` and `tests/test_p5_o1_reserve_het.py:164-249,369-524`.

---

## Target 2 — Draft PR `#67` (`origin/wip/swarm-s3-fuzz-evals` @ `2ca9838f`) — **`NEEDS_FIX`**

### Checks Table

| Check | File:Line (`2ca9838f`) | Verdict | Evidence (repro → output) |
|---|---|---|---|
| Source preservation | PR diff vs `90d1e1b9` | PASS | `git diff 90d1e1b9..2ca9838f -- src/ \| wc -c` -> **`0`**. |
| Added JSONL files | PR diff vs `90d1e1b9` | PASS | `git diff --diff-filter=A --name-only 90d1e1b9..2ca9838f -- '*.jsonl' \| wc -l` -> **`0`**. |
| Main merge | `3ff68a86` | PASS | `git merge --no-commit --no-ff 3ff68a86` -> clean. |
| Pairwise merges | `#61–#66, #74` | PASS | **`7/7` clean** (`6b88d192`, `d8b8e8b0`, `6cd2c8a2`, `adc680c0`, `e69af8a1`, `0f55efc9`, `77105d66`). |
| Import shadowing | `tools/run_ast_mutants.py:346-381` | PASS | `python tools/run_ast_mutants.py --self-test` -> `2 killed, 1 survived`, shadowing PASS. |
| Mutation discovery | `tools/run_ast_mutants.py:697-708` | PASS | `python tools/run_ast_mutants.py --dry-run` -> `60 mutants across 4 module(s)`. |
| Source isolation | `tools/run_ast_mutants.py:411-422,723-728` | **FAIL** | Synthetic repo + absolute module path + injected `KeyboardInterrupt` during hook install -> original `return x > 0` remained mutated as `return x >= 0`. |
| Workdir safety | `tools/run_ast_mutants.py:104-120,710-715` | **FAIL** | `_validate_workdir(root, root/'nested')` accepted the repo's ancestor, which is subsequently deleted recursively. |
| Output safety | `tools/run_ast_mutants.py:674-676,764-767` | **FAIL** | Synthetic `--output <fake-repo>/src/x.py` overwrote Python source with JSON. |
| Kill classification | `tools/run_ast_mutants.py:448-451` | **FAIL** | `--extra-tests missing.py` -> pytest exit `4` (`no tests ran`) reported **`killed`**, rate `1.0`. |
| Five test suites | All added tests | PASS (with caveats) | `pytest -o addopts= -p no:cacheprovider -q -rs tests/test_{eval_v2plus,fuzz_*,mutation_hardening}.py` -> **`45 passed in 13.57s`**. |
| Report arithmetic | `docs/fuzz_mutation_report_2026-12-29.md:20-28` | PASS | Every percentage and delta independently recomputed cleanly (`45/60 = 75%` -> `59/60 = 98.33%`, `+23.33 pp`). |
| Survivor equivalence | `docs/fuzz_mutation_report_2026-12-29.md:30` | **FAIL** | Selected `n == 0 -> n == 1` mutant: `TableByteModel.logprobs(b'a')` -> original `(1, 256)`, mutant `(0, 256)` (**NOT equivalent**). |

### Blocking Defects (PR `#67`)
1. **Mutation path escape & interrupted restoration (`tools/run_ast_mutants.py:411-422,689,723-728`):** Reject absolute/traversal paths, enforce containment under both source roots, and wrap the entire mutation lifecycle in `try/finally`.
2. **Destructive workdir & unrestricted output (`tools/run_ast_mutants.py:104-120,710-715,764-767`):** Create a unique owned temporary directory instead of recursively deleting a caller-selected path; reject `--output` resolving inside repo `src/` and enforce `.json`.
3. **False mutation kills (`tools/run_ast_mutants.py:448-451`):** Classify pytest exit `0` = survived, `1` = killed, all other exits = invalid; require a passing unmutated baseline.
4. **Incorrect equivalent-mutant claim (`docs/fuzz_mutation_report_2026-12-29.md:30`):** `n == 0 -> n == 1` breaks 1-byte input. Add a 1-byte regression assertion in `tests/test_mutation_hardening.py:82-90`, rerun mutation analysis, and update the report.

### Non-Blocking Findings (PR `#67`)
- `tests/test_eval_v2plus.py:302-306`: Compares two builds with the **same seed** while claiming seed-independent offsets; compare across different seeds.
- `tools/build_eval_v2plus.py:465-484`: Accepts empty training blobs (`zero_overlap=True`) and has a redundant type check after `bytes` conversion.
- `tests/test_mutation_hardening.py:161-186`: Tests excluded MoE buffers without a positive control for included buffers.

### Report Arithmetic Reconciliation (`docs/fuzz_mutation_report_2026-12-29.md:20-28`)

| Module | Baseline | Post-hardening | Delta |
|---|---:|---:|---:|
| Router | `13/15 = 86.67%` | `15/15 = 100%` | `+13.33 pp` |
| Package | `10/15 = 66.67%` | `15/15 = 100%` | `+33.33 pp` |
| CE ruler | `10/15 = 66.67%` | `14/15 = 93.33%` | `+26.67 pp` |
| T0 cache | `12/15 = 80%` | `15/15 = 100%` | `+20.00 pp` |
| **Total** | **`45/60 = 75%`** | **`59/60 = 98.33%`** | **`+23.33 pp`** |

*(Historical kill counts could not be independently re-authenticated because original mutation JSON artifacts were unavailable.)*

## Cleanup Verification
- All temporary worktrees and `/tmp/v1_pr63_*` / `/tmp/v1_pr67_*` scratch dirs removed cleanly.
- All `V1` hub locks (`v1-pr63-astra`, `v1-pr67-astra`) released cleanly.

## Round-2 Re-Verification: Draft PR `#63` (`V1-PR63-R2` @ `2cc2b970`) — **`NEEDS_FIX`**

**Scope:** PR `#63` (`origin/wip/phase5-package-prep` @ `2cc2b970115dacf60c741c9088d208b50d43191a`, delta vs R1 `6cd2c8a2`: `2 files, +670/-38`).  
**Verifier:** `codex/gpt-6.3-astra` (medium, `archlinux`). `rima` torch suite previously verified `174 passed in 475.39s, 0 failures` at `2cc2b970`.  
**Merge-tree check (`git merge-tree --write-tree`):** **`8/8 CLEAN`** vs `origin/main` (`3ff68a86`) and `#61, #62, #64, #65, #66, #67, #74`.

| Check | File:Line (`2cc2b970`) | Prior R1 | R2 Verdict | Evidence (exact repro & output) |
|---|---|---|---|---|
| B1 — Atomic persistence | `package.py:906-957` | Missing | **PASS** | Partial write + `OSError` and `os.replace` failure both preserve original bytes, zero temp files. |
| B1 — Strict JSON | `package.py:893-957` | Missing | **PASS** | Duplicate `step`, nested duplicate `a`, `NaN`, `Infinity`, `-Infinity` -> `PackageError`. |
| B1 — Canonical slots | `package.py:728-735,828-841` | Broken round-trip | **PASS** | `validate_resumable_manifest(json.loads(json.dumps(m))) == m` -> `True`; `"01"`, `"+0"`, `"-1"`, `False`, `{0:"a","0":"b"}` -> `PackageError`. |
| B1 — Weight paths | `package.py:705-725` | Unchecked | **PASS** | `../x`, `/x`, `a\b`, NUL, `.`, `a//b` -> `PackageError`. |
| B1 — Weight coverage | `package.py:846-862` | Unchecked | **FAIL** | 2 experts with weight keys `["0","2"]`, `["0","01"]`, `["0","1","2"]`, `["experts/0/a","experts/0/b"]` -> ALL accepted. |
| B2 — Scalar AdamW | `package.py:1044-1046` | `(1,)` failure | **PASS** | `step=np.array(1)` -> export `()`, NPZ reload `()`, parity succeeds. |
| B3 — Optimizer digest | `package.py:1006-1048` | Collisions | **PASS** | UID `1->"1"`, step `1->42`, reshape `(4,)->(2,2)`, reinterpret `float32->int32` -> digest changed `[True, True, True, True]`. |
| B3 — Invalid moment mappings | `package.py:960-980,1028-1036,1059-1066` | `{}` / `IndexError` | **PASS** | Export and parity with `{}` or `{(1,):entry}` -> `PackageError`. |
| NB1 — Exact budget | `package.py:1162-1169,1189` | `464 463 False` | **PASS** | `core_params=1600, budget_fraction=0.29` -> `464 464 True`. |
| NB2 — Invalid inputs | `package.py:1137-1179` | Partial | **PASS** | Empty targets, layers `0/-1`, split `-1/12`, bool ranks/fraction, NaN/Inf -> 9/9 `PackageError`. |
| NB3 — Compat & replay | `package.py:60-98,1122-1136` | Ambiguous default | **PASS** | R1/R2 default outputs identical; `resumable=False`, adapters `6266880`, budget `7404384`, replay default `7`, explicit B2_PROTO `1` documented & honored. |
| Additional — Allocation safety | `package.py:839-841` | — | **FAIL** | `n_experts=10**8`, 1 UID, 32 MiB limit -> `MemoryError` from `set(range(n_experts))`. |
| Additional — Unicode & oversized keys | `package.py:734,738-751,911` | — | **WARN** | UID `"\ud800"` validates then fails `UnicodeEncodeError` on save; slot `"1"*5000` raises raw `ValueError`. |

### Remaining Blocking Defects (`2cc2b970`)
1. **Weight coverage is count-only (`package.py:849-862`):** Enforce exact canonical slot-to-weight coverage; reject out-of-range, noncanonical, and unexpected keys.
2. **Unbounded allocation (`package.py:839`):** Replace `set(range(n_experts))` with `len(normalized_uids) != n_experts`.

### Non-Blocking Findings (`2cc2b970`)
- `package.py:734`: Convert oversized integer parsing failures into `PackageError`.
- `package.py:705-725,738-751`: Reject non-UTF-8-encodable strings (lone surrogates) during validation.
- `package.py:876-890`: Document or reject unknown top-level fields.

- **Non-torch pytest:** `111 passed, 1 skipped in 1.53s` (`tests/test_phase5_package_contract.py tests/test_p5_o1_reserve_het.py`).
- **Cleanup:** `v1-pr63-r2-astra` released; all `/tmp/v1_pr63_r2_*` scratch dirs removed cleanly.

## Round-3 Final Certification: Draft PR `#63` (`V1-PR63-R3` @ `94d9d620`) — **`CERTIFIED`**

**Scope:** PR `#63` (`origin/wip/phase5-package-prep` @ `94d9d620c08d11b71f8dc559419ffebf96886d63`, delta vs R2 `2cc2b970`: `2 files, +136/-37`).  
**Verifier:** `codex/gpt-6.3-astra` (medium, `archlinux`).  
**Merge-tree check (`git merge-tree --write-tree`):** **`8/8 CLEAN`** vs `origin/main` (`3ff68a86`) and `#61, #62, #64, #65, #66, #67, #74`.

| Check | File:Line (`94d9d620`) | Prior R2 | R3 Verdict | Evidence |
|---|---|---|---|---|
| Exact weight slot coverage | `package.py:865-884` | FAIL | **PASS** | All 4 invalid mappings (`["0","2"]`, `["0","01"]`, `["0","1","2"]`, `["experts/0/a","experts/0/b"]`) raised `PackageError`. |
| Duplicate, missing, noncanonical & bool keys | `package.py:751-763,870-884` | Partial | **PASS** | Independent adversarial probes rejected every case. |
| JSON round-trip | `package.py:899-912` | PASS | **PASS** | Validated round-trip equals original. |
| Bounded-memory rejection | `package.py:841-860` | FAIL | **PASS** | `10**8` experts, 1 UID, 4 MiB address-space limit -> `PackageError` in **`21.35 µs`**. |
| Oversized digits | `package.py:751-762` | FAIL | **PASS** | 5,000-digit keys rejected with `PackageError`. |
| Lone surrogates | `package.py:720-725,771` | FAIL | **PASS** | UID and weight-key `"\ud800"` probes rejected with `PackageError`. |
| Unknown fields | `package.py:816-820` | FAIL | **PASS** | Extra top-level field rejected with `PackageError`. |
| Manifest save/load | `package.py:928-981` | PASS | **PASS** | Atomic round-trip, corruption, and interrupted-write tests passed. |
| Scalar AdamW | `package.py:1063-1068` | PASS | **PASS** | Zero-dimensional `()` shape preserved. |
| Moment digest | `package.py:1023-1070` | PASS | **PASS** | Collision and content-completeness regression tests passed. |
| Exact Fraction budget | `package.py:1185,1211` | PASS | **PASS** | Rational boundary regression passed. |

- **Non-torch pytest:** **`120 passed, 1 skipped in 1.61s`** (`tests/test_phase5_package_contract.py tests/test_p5_o1_reserve_het.py`; skip is `test_p5_o1_reserve_het.py:165` needing PyTorch).
- **Cleanup:** `v1-pr63-r3-astra` released; temporary archive removed cleanly.

## Round-2 Re-Verification: Draft PR `#67` (`V1-PR67-R2` @ `87f7e864`) — **`NEEDS_FIX`**

**Scope:** PR `#67` (`origin/wip/swarm-s3-fuzz-evals` @ `87f7e86410d0546bf9283cb922f33943d3ac3bb6`, delta vs R1 `2ca9838f`: `6 files, +408/-101`; `src/` diff vs `90d1e1b9`: **`0` bytes**).  
**Verifier:** `codex/gpt-6.3-astra` (medium, `archlinux`).  
**Merge-tree check (`git merge-tree --write-tree`):** **`CLEAN`** vs `origin/main` (`3ff68a86`).

| Check | File:Line (`87f7e864`) | Prior R1 | R2 Verdict | Evidence |
|---|---|---|---|---|
| B1 | `tools/run_ast_mutants.py:124-154,447-455,473-546` | Blocking | **PASS** | Absolute, traversal, and escaping symlink paths rejected; exact bytes restored after `KeyboardInterrupt`, `SystemExit`, and `BaseException`. |
| B2 | `tools/run_ast_mutants.py:104-121,157-172,788-796,850-852` | Blocking | **FAIL** | Workdir ancestry & ordinary output guards pass; caller-owned sentinel survives. **Hard-linked bypass:** external `report.json` hard-linked to `repo/src/m.py` passes `_validate_output_path`; `write_text()` truncates shared inode and overwrites Python source with JSON. |
| B3 | `tools/run_ast_mutants.py:512-519` | Blocking | **PASS** | Injected exits `0–5` classified correctly; missing test produces `invalid=1`, `killed=0`. |
| B4 | `tests/test_mutation_hardening.py:95-96`, `docs/fuzz_mutation_report_2026-12-29.md:20-30` | Blocking | **PASS** | Actual `ce_ruler:L235:C16:int_plus_one:15` killed with exit `1`; report arithmetic exact (`55/60 = 91.67%`, `0` survived, `5` timeouts, `0` invalid, `+16.67 pp` vs `75%`). |
| NB1 | `tests/test_eval_v2plus.py:294-321` | Non-blocking | **PASS** | Seeds `0`, `1`, and `7` compared with distinct probe hashes. |
| NB2 | `tools/build_eval_v2plus.py:483-484`, `tests/test_eval_v2plus.py:182-186` | Non-blocking | **PASS** | Empty training blob raises `ValueError`. |
| NB3 | `tests/test_mutation_hardening.py:200-211` | Non-blocking | **PASS** | Included model and stack buffer changes invalidate fingerprints independently. |

### Remaining Defects (`87f7e864`)
- **Blocking — B2 hard-link bypass (`tools/run_ast_mutants.py:157-172,850-852`):** Use atomic replacement from a fresh sibling temp file (never truncating an existing inode via `write_text()`) and add a hard-link regression test.
- **Non-blocking:** `docs/fuzz_mutation_report_2026-12-29.md:47` states 6 files produced 24 passes (3 focused = `24`, all 6 = `51`; 13 eval tests rather than 12). Uniquely allocated `run-*` dirs are retained.

- **Exact pytest output:** focused **`24 passed in 2.50s`**; fuzz **`27 passed in 3.11s`**; combined 6-file **`51 passed in 14.08s`**.
- **Cleanup:** `v1-pr67-r2-astra` released; scratch files removed cleanly.

## Round-3 Re-Verification: Draft PR `#67` (`V1-PR67-R3` @ `b0c84772`) — **`NEEDS_FIX`**

**Scope:** PR `#67` (`origin/wip/swarm-s3-fuzz-evals` @ `b0c84772a7c567bd74432bbe5cb5decb03950443`, delta vs R2 `87f7e864`: `3 files, +59/-4`; `src/` diff vs `90d1e1b9`: **`0` bytes**; `merge-tree` vs `3ff68a86`: **`CLEAN`**).  
**Verifier:** `codex/gpt-6.3-astra` (medium, `archlinux`).

| Check | File:Line (`b0c84772`) | Prior R2 | R3 Verdict | Evidence |
|---|---|---|---|---|
| Hard-link protection | `tools/run_ast_mutants.py:739-767,882` | Vulnerable | **PASS** | Source bytes unchanged, inode `123001` preserved; valid JSON written to new inode `123009`. |
| Atomic failure cleanup | `tools/run_ast_mutants.py:762-767` | Missing | **PASS** | Injected `fsync` and `os.replace` failures left zero temporary files. |
| Safety tests | `tests/test_run_ast_mutants_safety.py:179-201` | 5 tests | **PASS** | All **`6 passed in 0.78s`**. |
| Report counts | `docs/fuzz_mutation_report_2026-12-29.md:9-14,41,47` | Incorrect | **FAIL** | Actual inventory is **`25` focused / `27` fuzz / `52` combined** (including `13` eval tests, not `12`). |
| Fuzz execution | `tests/test_fuzz_caches_dispatch.py:183` | Unchanged | **FAIL** | `test_fuzz_packed_mixed_rank_dispatch_parity_and_grads` failed gradient parity **3/3 times** (`ranks=[16,24,32,32], batch=1, seq_len=4, target='gate', zero_weights=False, seed=1551`, PyTorch `2.14.0+cpu`). |

- **Exact pytest output:** safety **`6 passed in 0.78s`**; focused **`25 passed in 4.94s`**; combined **`1 failed, 51 passed in 14.99s`**.
- **Cleanup:** `v1-pr67-r3-astra` released; scratch dirs removed cleanly.

## Round-4 Final Certification: Draft PR `#67` (`V1-PR67-R4` @ `69cb907b`) — **`CERTIFIED`**

**Scope:** PR `#67` (`origin/wip/swarm-s3-fuzz-evals` @ `69cb907bfee33c920603ab97988a2f1dbaa74aa8`, delta vs R3 `b0c84772`: `2 files, +7/-6`; `src/` diff vs `90d1e1b9`: **`0` bytes**; `merge-tree` vs `3ff68a86`: **`CLEAN`**).  
**Verifier:** `codex/gpt-6.3-astra` (medium, `archlinux`).

| Check | Evidence |
|---|---|
| R3 -> R4 diff | Only gradient tolerances (`tests/test_fuzz_caches_dispatch.py`) and report counts (`docs/fuzz_mutation_report_2026-12-29.md`). |
| Seed `1551` repro | **`3/3 PASS`** on PyTorch `2.16.0+cpu` with `atol=rtol=1e-5`. Max abs grad diff: **`1.9073486328125e-06`** (`gate_B_r24`); max rel diff: `8.106445602606982e-05` (input grad). |
| Original `1e-6` tol | Confirmed failure on `gate_B_r24` at `1e-6` (fp32 associativity). |
| Full 6-file pytest | **`52 passed, 0 failed, 0 skipped in 14.49s`** (independently confirmed via JUnit XML). |
| Report counts | Correct: `25` focused (`13` eval + `6` hardening + `6` safety), `27` fuzz, `52` combined. *(Minor non-blocking note: intro pytest command omits safety file.)* |
| Cleanup | `v1-pr67-r4-astra` released; all `/tmp/v1_pr67_r4_*` scratch dirs removed cleanly. |
