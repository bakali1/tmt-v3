# S2-02 Core / Eval / Train Audit — `core/`, `train/`, `store/`, `serve/`, `consolidate/`, `formats/`, `eval/`, `config.py`, `checkpoint_hub.py`

Audit commit: `f205eab3c02e4113527ba6bba5f8f4784b1340c0`.
Method: full read of the in-scope modules, targeted greps for slice/indexing, reductions, seeds, silent exceptions, hook bypasses and numeric boundaries. Every rolling/numpy finding below was reproduced under `.venv/bin/python` with `PYTHONPATH=src`; findings requiring torch/CUDA/Triton are static traces (torch and Triton are not installed in the audit worktree) and are marked `MED` confidence where execution could differ. `src/` was not modified.

Scope excluded `moe/` and `cl/` (S2-01 scope). Issues `#1`–`#40` and S2-01's B1–B10/S1–S7 were reviewed before writing; each entry is marked `NOT_DUP` or `DUP_OF_#36` below. The one duplicate is a grouped verification/addendum for open issue `#36` and is excluded from the unique-finding counts.

## Summary

| Unique NOT_DUP findings | Count |
|---|---:|
| P1 | 1 |
| P2 | 9 |
| P3 | 7 |
| NIT | 2 |
| **Total** | **19** |

Separately, open issue `#36` is confirmed and has one additional site/addendum: `DUP_OF_#36` (P3, HIGH, static). It is not counted in the table.

### Top 8 HIGH-confidence findings

1. **F1 (P1, HIGH)** — CE overlap guard misses partial held-out/train overlap (`eval/ce_ruler.py:552-557`).
2. **F2 (P2, HIGH)** — CL per-byte SE denominator does not match the rows/positions being reduced (`eval/cl_ruler.py:417-420,491-506,637`).
3. **F3 (P2, HIGH)** — `no_regression_verdict` treats NaN/negative/infinite SE or delta as measured PASS/FAIL (`eval/cl_ruler.py:655-702`).
4. **F4 (P2, HIGH)** — config `_as_number` accepts NaN/Inf, and order-based validators pass them into thresholds/optimizer learning rates (`config.py:292-295,483-486,505-529,618-642`).
5. **F5 (P2, HIGH)** — `fit_context_to_window` omits the separator before the tail, overflowing by one byte and causing left-clipping in `TinyByteCore.answers` (`train/tracer.py:807-853`).
6. **F6 (P2, HIGH)** — `no_store` control prompt omits the fact-id prefix used by both training and normal eval contexts (`train/tracer.py:950` vs `:692,:941`).
7. **F7 (P2, HIGH)** — `split_slots` can emit chunks over the token cap, which `SlotRecord.validate` rejects during `run_wake` (`train/tracer.py:469-496`).
8. **F8 (P2, HIGH)** — single validation window yields a fabricated `SE = 0.0`; with one packed window train and val are the same window (`train/pretrain.py:923-938,1395-1435`).

---

## Unique findings

### F1 — CE overlap guard misses partial overlap between a held-out slice and training bytes

- **Location:** `src/tmt3/eval/ce_ruler.py:552-557` (`_overlap_guard`); partial helper is `:522-532`, but it is only called for held-out/held-out pairs at `:594-618`.
- **Severity:** P1
- **Confidence:** HIGH
- **Duplicate status:** `NOT_DUP` — closed `#20` fixed disjoint held-out slices and held-out/held-out partial overlap; the training check here is still full containment only (`data in train`).
- **Evidence / minimal repro:** With three disjoint 20,001-byte slices from a 90,000-byte stream, let `train = slice0[1:]` (20,000 of 20,001 held-out bytes are in training). `slice0 in train` is `False`, so `_overlap_guard` raises nothing:
  ```python
  from tmt3.eval.ce_ruler import CESlice, _overlap_guard, _split_slices_with_spans
  rng = np.random.default_rng(1)
  raw = rng.bytes(90000)
  spans = _split_slices_with_spans(raw, 3, 20000)
  sl = [CESlice(domain="d", data=data, start=s, end=e)
        for s, e, data in spans]
  train = spans[0][2][1:]          # 20000/20001 bytes of slice 0
  assert spans[0][2] not in train
  _overlap_guard(sl, train)        # returns without OverlapError
  ```
  The existing `_has_partial_byte_overlap(data, train)` would catch this case, but is never applied against training data.
- **Impact:** Near-complete training overlap is accepted as held-out data, so memorization is reported as generalization.

### F2 — CL per-byte SE denominator is inconsistent with the measured rows/positions

- **Location:** `src/tmt3/eval/cl_ruler.py:417-420` (`_se_per_byte`, docstring "over the test half"), `:491-506` (`make_cell`), `:635-637` (`make_fitted_cell`).
- **Severity:** P2
- **Confidence:** HIGH
- **Duplicate status:** `NOT_DUP`
- **Evidence / minimal repro:**
  1. `make_cell` reduces `per_byte` over all `n` rows (`(P == Y).mean()` at `:492`), but computes the SE with denominator `n_test = n - max(4, n // 2)`. For `n = 100` with all training rows wrong and all test rows right:
     ```python
     tr, te = _split(100, 0)
     P = np.zeros(100, dtype=np.int64); Y = np.zeros(100, dtype=np.int64)
     P[tr] = 1                                    # train wrong, test right
     cell = make_cell("demo", P, Y, seed=0, alphabet_size=256)
     # cell["per_byte"] == 0.5 (all rows), test-half accuracy == 1.0,
     # cell["se_per_byte"] == 0.070710678..., while test-half SE is 0.0.
     ```
     For a 2-D target with four byte positions, `per_byte` averages `n * 4` positions while `_se_per_byte` still divides by `n_test` rows; observed `0.0707` versus `0.0354` for the all-position denominator.
  2. `make_fitted_cell` passes `len(Y)` at `:637`, so `_se_per_byte` always assumes a balanced `n_test = n/2`, ignoring both the actual fact-split row count and multi-byte target dimensionality. With a 20-fit/80-test unbalanced fact split, reported SE was `0.0399609` versus `0.0315919` using the actual 80 test rows; with four target bytes it was `0.0279194` versus `0.01099` using 320 positions.
  `cell_verdict` at `:471` compares `per_byte - null` against `2 * se_per_byte`, so this can flip SIGNAL/NULL near a 2 SE boundary.
- **Impact:** Both the point estimate and uncertainty are mismatched to the reduction; verdicts are not calibrated under either interpretation.

### F3 — `no_regression_verdict` mishandles NaN, negative and infinite values

- **Location:** `src/tmt3/eval/cl_ruler.py:655-702`; `CLThresholds.no_regression_bound` at `:142-145`; `evaluate_cl` delta construction at `:1073-1076`; headline boolean at `:1114`.
- **Severity:** P2
- **Confidence:** HIGH
- **Duplicate status:** `NOT_DUP`
- **Evidence / minimal repro:** Module invariant says "UNMEASURED IS NEVER PASS" (`:37`) and "NaN means UNMEASURED (never a pass)" (`:159-162`), and coefficients are not checked for finiteness/non-negativity. Repro:
  ```python
  for delta, se in [(0.01, float("nan")), (0.05, float("nan")),
                    (float("nan"), 0.1), (0.01, -0.5),
                    (0.05, float("inf")), (0.05, float("-inf"))]:
      print(no_regression_verdict(delta, se)["status"],
            no_regression_verdict(delta, se)["flagged"])
  # (0.01, nan)  -> PASS, False   (max(0.02, nan) collapses to 0.02)
  # (0.05, nan)  -> FAIL, False
  # (nan, 0.1)   -> FAIL, False   (not UNMEASURED)
  # (0.01, -0.5) -> PASS, False
  # (0.05, inf)  -> PASS, bound inf
  # (0.05, -inf) -> FAIL, flagged True
  ```
  `evaluate_cl` computes `delta` as the direct subtraction of `probes.ce_post` and `probes.ce_pre` without checking either value, then stores `CLResult.no_regression = (status == "PASS")` at `:1114`.
- **Impact:** Unmeasured/undefined CE delta or pilot SE can report a clean no-regression PASS (or an unmeasured FAIL), violating the ruler's own gate invariant.

### F4 — Config numeric validation accepts NaN/Inf and passes them to consumers

- **Location:** `src/tmt3/config.py:292-295` (`_as_number`), with order-comparison validators at `:483-486` (`vram_gb`), `:505-529` (`ruler.cl`/`ruler.speed`), `:618-642` (`param_roles.lr_multiplier`, `budget`); consumers include `src/tmt3/core/param_roles.py:169-172,193-201`.
- **Severity:** P2
- **Confidence:** HIGH
- **Duplicate status:** `NOT_DUP`
- **Evidence / minimal repro:** `_as_number` checks only Python type and casts to `float`, never `math.isfinite`. With `configs/example.yaml` loaded as a dict, each of these mutations is accepted by `Config.from_dict`:
  ```python
  ruler.cl.pass_delta_nats_per_byte = float("nan")      # `delta <= 0` is False
  ruler.speed.gen_p99_ms = float("inf")                 # `p99 <= p50` is False
  budget.total_t4_hours = float("nan"); phase = float("nan")
  hardware.profiles["mx150-4gb"].vram_gb = float("nan") # `vram <= 0` is False
  param_roles.lr_multiplier.weight = float("nan")       # `value <= 0` is False
  ```
  (`ruler.cl.retain_min = nan` is rejected only because `not 0 <= nan <= 1` is `True`.) In `build_optimizer`, `float(lr) <= 0` and `mult <= 0` also let NaN through, producing a NaN group lr at `:200`.
- **Impact:** Invalid run cards and optimizer settings pass validation instead of raising `ConfigError`; NaN thresholds/lr poison training/eval silently.

### F5 — `fit_context_to_window` omits the separator before the tail and overflows the budget by one byte

- **Location:** `src/tmt3/train/tracer.py:807-853`, specifically `:844` (counts newline only between slots) and `:851-852` (`f"{prefix}\n{tail}"`); consumer clipping at `:284-290`.
- **Severity:** P2
- **Confidence:** HIGH
- **Duplicate status:** `NOT_DUP`
- **Evidence / minimal repro:** A single slot at the exact remaining budget passes the loop, then gains a newline before the tail:
  ```python
  # max_len=20, tail="recall F1:\n" (11 B), reserve=4, single slot len=5:
  # room = 20 - 11 - 4 = 5; fit keeps the 5-byte slot and returns
  # len(context) == 17 > max_len - reserve == 16  (over by 1 byte)
  ```
  The executed repro returned `len(ctx.encode()) == 17` for budget `16`. Since `TinyByteCore.answers` then reserves the full gold length and left-clips `ctx` to `room = max_len - len(gold)`, it drops the first byte of the retained prefix.
- **Impact:** A fully budgeted eval query loses its first context byte, corrupting retrieval/answer measurement at an exact budget boundary.

### F6 — `no_store` control prompt does not match the trained/eval prompt shape

- **Location:** `src/tmt3/train/tracer.py:950` (`lambda q: _query_prompt(q.fact_id)`); compare training prompt construction at `:692` and normal eval tail at `:938-943`; prompt constant at `:116`.
- **Severity:** P2
- **Confidence:** HIGH
- **Duplicate status:** `NOT_DUP`
- **Evidence / minimal repro:** `QUERY_PROMPT = "recall {fact_id}:\n"`.
  - `copy_example:692` and the normal eval tail (`f"{query.fact_id}{_query_prompt(...)}"` at `:941`) both produce `"F1recall F1:\n"`.
  - `run_trace:950` supplies `_query_prompt("F1")` = `"recall F1:\n"` — the leading fact id is missing.
  Thus the `no_store` control is evaluated on a prompt shape never seen in copy training and not used by the non-`no_store` arms.
- **Impact:** The control comparison mixes retrieval effect with prompt distribution shift; `no_store_recall` is not directly comparable to `end_to_end_recall`.

### F7 — `split_slots` can emit chunks above the token cap

- **Location:** `src/tmt3/train/tracer.py:469-496`, especially `:485` (`room = max(1, cap * 4)` used as a Python-character slice); validation/rejection path at `:583-588` and `src/tmt3/formats/lifelog.py:224-230`.
- **Severity:** P2
- **Confidence:** HIGH
- **Duplicate status:** `NOT_DUP`
- **Evidence / minimal repro:** The comment assumes four characters per token and one-to-one byte/token behavior, which is false for multibyte UTF-8 and punctuation-token splits:
  ```python
  split_slots("中" * 300, cap=64)
  # -> 2 chunks with token counts [192, 33]  (both exceed cap 64)
  split_slots("a" * 255 + "!", cap=64)
  # -> 1 chunk with token count [65]          (> 64)
  ```
  `run_wake:583-588` passes these chunks to `_slot_record` and `store.append`; `SlotRecord.validate` then raises `SlotValidationError` because the payload exceeds `MAX_PAYLOAD_TOKENS`.
- **Impact:** Wake processing crashes on valid long or non-ASCII fact/distractor text instead of splitting it into cap-sized slots.

### F8 — `pretrain` reports `SE = 0.0` for one validation window and trains on val for a single-window corpus

- **Location:** `src/tmt3/train/pretrain.py:923-938` (`_split_windows`), `:1380-1390` (`eval_indices`), `:1395-1435` (`eval_metrics`); `eval_max_windows >= 1` is accepted at `:1261-1262`.
- **Severity:** P2
- **Confidence:** HIGH
- **Duplicate status:** `NOT_DUP` — related in symptom to closed `#22` (Phase 3.5 short/small blobs producing 1-slice `SE=0.0`), but this is a separate path and site in `train/pretrain.py`; `#22` did not audit this trainer.
- **Evidence / minimal repro:** `_split_windows` has `n_val = min(max(1, round(n*0.1)), n-1)`, which returns `n_val=1` for `n_windows` 2 through 14; for `n_windows == 1` it explicitly returns `(inputs, targets, inputs, targets)`. Executed without torch:
  ```python
  _split_windows(np.zeros((3, 4, 2)), np.zeros((3, 4, 2)), 0.1)
  # train (2, 4, 2), val (1, 4, 2)
  _split_windows(np.zeros((1, 4, 2)), np.zeros((1, 4, 2)), 0.1)
  # val_x is the same array object as train_x
  ```
  With one val window (or with `eval_max_windows == 1`), `eval_metrics` collects one loss and sets `spread = 0.0` at `:1421-1425`, returning `bpb_se = 0.0`; `eval_history` records `windows_used: 1` but no unmeasured/degenerate flag. For `n_windows == 1`, the model also trains on the window later scored for validation/promotion.
- **Impact:** Small/edge runs publish a seemingly measured `bpb ± 0.0` uncertainty and, with one packed window, a leakage-like validation score on training data.

### F9 — `SlotStore` aliases mutable caller/record state, allowing role-split and index invariants to be broken after append

- **Location:** `src/tmt3/store/slot_store.py:189` (stores caller `record` reference), `:283-288` (`get_record` returns the same internal object), `:256-267` (`query` returns records from `_records` without re-validating).
- **Severity:** P2
- **Confidence:** HIGH
- **Duplicate status:** `NOT_DUP`
- **Evidence / minimal repro:** After appending a normal T1 active record, mutate the caller's object (or the object returned by `get_record`):
  ```python
  rec = SlotRecord(... trust_tier="T1", role="external", status="active", ...)
  store.append(rec)
  rec.trust_tier, rec.status, rec.payload_raw_text = "T0", "quarantined", "EVIL"
  store.query(key, k=1)        # returns (slot_id=1, payload='EVIL', T0, quarantined)
  list(store.iter_payloads())  # [] (skips it) -- query/iter_payloads disagree
  store.get_record(1).slot_id = 999
  # query now returns a record with slot_id=999; get_record(999) raises StoreError;
  # is_quarantined(999) is False.
  ```
  `append` validates and indexes once (`:180-195`); later mutation is never checked, while the dense index and lookup table retain the old key.
- **Impact:** A public read method (`get_record`) hands out the live internal object, so normal mutation can leak T0/unverified text through the default read path, desynchronize `query`/`iter_payloads`, and corrupt slot-id/quarantine accounting.

### F10 — Optimizer Triton fallback can double-apply updates after a partial failure and creates CPU step state

- **Location:** `src/tmt3/train/pretrain.py:1033-1053` (`_apply_optimizer_step` catches every exception and then runs the PyTorch fallback); `src/tmt3/core/_triton_tmt0.py:745-833` (mutates optimizer state inside the loop, creates CPU `state["step"]` at `:816,821`); `src/tmt3/core/param_roles.py:206-210` (`fused=True` for all-CUDA); `src/tmt3/train/pretrain.py:1130-1150` (restore expects fused step on `param.device`).
- **Severity:** P2
- **Confidence:** MED (static trace; torch/Triton unavailable in audit environment)
- **Duplicate status:** `NOT_DUP` — distinct from closed `#14`, which fixed the checkpoint restore device path.
- **Evidence / reasoning:** `clipped_adamw_step` updates parameters/state group-by-group. If a kernel raises after one group/parameter has been updated (or after `state["step"]`/moments are initialized), the caller catches `Exception: pass` and unconditionally runs `clip_grad_norm_` plus `optimizer.step()`. Already-updated parameters are then stepped a second time and their Adam moments/step counters advance twice. Additionally, the Triton path writes `torch.tensor(0.0, ...)` with no device (CPU) into `state["step"]`; if execution later falls back to the `fused=True` AdamW chosen by `build_optimizer`, fused AdamW expects that scalar on the parameter device (the same invariant `_restore_resume_checkpoint` implements explicitly).
- **Impact:** A partial Triton failure silently corrupts optimizer step/state instead of failing cleanly; the bare `except Exception: pass` hides the original failure.

### F11 — `TinyByteCore.answers` / `continuation_ce` silently truncate gold continuations

- **Location:** `src/tmt3/train/tracer.py:272-299` (`answers` clipping at `:284-288`), `:301-325` (`continuation_ce` clipping at `:311-315`).
- **Severity:** P3
- **Confidence:** HIGH (static trace; torch not installed)
- **Duplicate status:** `NOT_DUP`
- **Evidence / reasoning:** If `len(gold.encode()) >= max_len`, the code replaces `gold` with `gold[:max_len - 1]` and proceeds. With `max_len=10`, a 20-byte gold becomes the first 9 bytes:
  - `answers` returns `True` whenever those 9 prefix bytes match, despite its docstring "reproduces every byte of `continuation`".
  - `continuation_ce` computes and returns CE over only that 9-byte prefix.
  The eval path normally reserves the full gold length so `fit_context_to_window` raises instead, but direct callers and tests using `answers`/`continuation_ce` receive a falsely positive/optimistic result.
- **Impact:** Silent truncation turns truncated-prefix matches into full-continuation recalls and misreports CE for long continuations.

### F12 — `_as_unit_vector` overflows to a zero vector for large-but-finite components

- **Location:** `src/tmt3/store/slot_store.py:79-91`; finite-component validation at `src/tmt3/formats/lifelog.py:141-150`.
- **Severity:** P3
- **Confidence:** HIGH
- **Duplicate status:** `NOT_DUP`
- **Evidence / minimal repro:** `[1e308] + [0.0] * 383` passes `_check_vector` (every component finite), but `np.linalg.norm` overflows to `inf` (RuntimeWarning), `norm == 0.0` is false, and `arr / inf` becomes all zeros:
  ```python
  v = [1e308] + [0.0] * 383
  _as_unit_vector(v, 384, "key")   # array of 384 zeros, no StoreError
  store.append(record_with_key(v)) # succeeds, scores 0.0 against normal queries
  store.query(v, k=1)              # scores a normal record 0.0 instead of rejecting v
  ```
- **Impact:** An invalid cosine embedding silently becomes a zero-norm index row (and query), producing arbitrary zero-score retrievals rather than a validation error.

### F13 — Checkpoint hub manifest loading/upload does not enforce manifest consistency or validation

- **Location:** `src/tmt3/checkpoint_hub.py:592-607` (`load_manifest` trusts `refs/<tag>` digest but returns `Manifest.from_dict(raw)` without checking `raw.sha256 == digest` or `_validate_manifest`), `:132-141` (`Manifest.from_dict`), `:487-493` (`_validate_manifest`), `:700-723` (`_checked_manifest_payload` checks only `parsed.sha256`, not tag/size/pinned fields); remote analogues at `:905-924` (`latest`) and `:1033-1049` (`download_manifest`).
- **Severity:** P3
- **Confidence:** HIGH
- **Duplicate status:** `NOT_DUP`
- **Evidence / minimal repro:** After a normal `push` (manifest digest `A` written to `refs/latest` and `manifests/A.json`), overwrite `manifests/A.json` with `sha256="0"*64, tag="evil"`. `load_manifest("latest")` returns sha `0000...`, tag `evil`, with the ref still digest `A`. Separately:
  ```python
  m = Manifest(tag="expected", sha256=digest, size_bytes=2172)
  bad = dict(m.to_dict(), tag="other", size_bytes=3171)
  _checked_manifest_payload(json.dumps(bad).encode(), m)
  # accepted and returned unchanged (other tag, size 3171)
  ```
  `Manifest.from_dict` also accepts out-of-range/unsafe fields until some callers happen to call `_validate_manifest`.
- **Impact:** A corrupted/tampered/mismatched manifest record is returned as authoritative; remote upload can publish a manifest whose tag/size/pinned store fields do not describe the manifest argument.

### F14 — `write_checkpoint` silently changes a path without `.npz`

- **Location:** `src/tmt3/eval/ce_ruler.py:250-262` (`np.savez(path, ...)` at `:260-261`).
- **Severity:** P3
- **Confidence:** HIGH
- **Duplicate status:** `NOT_DUP`
- **Evidence / minimal repro:**
  ```python
  p = Path(tmp) / "ckpt"
  write_checkpoint(p, ctx, lp)   # returns digest
  p.exists()                     # False
  Path(str(p) + ".npz").exists() # True (numpy appended .npz)
  ```
  The function documents "Write and validate a checkpoint" and returns only the digest, not the actual output path. A caller that later opens the path it passed gets `FileNotFoundError`.
- **Impact:** Silent wrong-path write; easy to lose or misread the checkpoint in tests/tools using extensionless paths.

### F15 — `copy_example` can exceed `max_len` or drop the target when the target line alone does not fit

- **Location:** `src/tmt3/train/tracer.py:662-708` (budget loop at `:693-706`); training filter at `:413-417`.
- **Severity:** P3
- **Confidence:** HIGH
- **Duplicate status:** `NOT_DUP`
- **Evidence / minimal repro:** With `pool=[("F1", "x"*100)]`, `max_slots=1`, `max_len=20`, no non-target slot is removable, the loop breaks, `room = 20 - len(context)` is negative, `target=""` is returned, but the context is not trimmed:
  ```python
  ctx, tgt = copy_example([("F1", "x"*100)], random.Random(0),
                          max_slots=1, max_len=20)
  len(ctx.encode()), len(tgt.encode())   # 118, 0
  ```
  This contradicts the docstring's window budget. In default training `_copy_step:415` filters out empty targets, so the example becomes a silent no-op rather than an immediate model overflow; direct callers receive an over-window context.
- **Impact:** Long fact payloads can never contribute a training example and direct API users can feed paths longer than the core window.

### F16 — Retrieval ruler `_normalize_rows` only checks zero norms, not finite/overflowing vectors

- **Location:** `src/tmt3/eval/retrieval.py:188-193` (`_normalize_rows`), called at `:226,240`; `SlotIndex` validation at `:91-103` checks shapes/uniqueness only.
- **Severity:** P3
- **Confidence:** HIGH
- **Duplicate status:** `NOT_DUP`
- **Evidence / minimal repro:** A finite huge slot key overflows the norm to `inf`, producing a zero unit row instead of raising; NaN vectors produce NaN scores because `norms == 0` is false:
  ```python
  idx = SlotIndex([
      Slot("gold", np.array([0.0, 1.0]), "gold"),
      Slot("huge", np.array([1e308, 0.0]), "huge"),
  ])
  q = Query(np.array([1.0, 0.0]), "q", "gold")
  recall_at_k(idx, [q], k=1).per_arm["dense"][1]  # 1.0 (wrong; gold is orthogonal)
  _normalize_rows(np.array([[np.nan, 1.0]]), "x")  # [[nan, nan]]
  ```
  Without overflow, the huge slot aligns with the query and the gold slot should miss at k=1; instead both dense scores collapse to 0 and stable ordering returns the gold first. The same class affects `SlotIndex` with NaN query/slot vectors, contrary to the ruler's promise to raise on a broken fixture.
- **Impact:** Broken/overflowing key fixtures can silently change dense recall@k instead of failing validation.

### F17 — Temp filename uses only PID, so same-process concurrent hub writes can collide

- **Location:** `src/tmt3/checkpoint_hub.py:215-239` (`_atomic_copy:217`, `_atomic_write_bytes:227`), `:340-348` (`save_checkpoint`).
- **Severity:** P3
- **Confidence:** MED (static; requires concurrent threads in one process)
- **Duplicate status:** `NOT_DUP`
- **Evidence / reasoning:** Each writer creates `dst.with_name(f"{dst.name}.tmp.{os.getpid()}")`. Two threads in the same process writing the same destination (for example concurrent promotion push/drain of the same blob or manifest, or two checkpoints with the same tag) open/truncate the same temp filename; one can replace it while the other is still writing, or one `os.replace` can consume the file before the other and raise `FileNotFoundError`. Atomicity against concurrent same-process writers is not guaranteed despite the atomic-write claim.
- **Impact:** Rare but real same-process races can produce failed syncs or wrong intermediate content; using `tempfile.NamedTemporaryFile`/unique per-write suffix would remove the collision.

---

## Issue `#36` verification (duplicate + addendum, excluded from counts)

**Duplicate status:** `DUP_OF_#36` · **Severity:** P3 · **Confidence:** HIGH (static CUDA/Triton trace; torch/Triton not installed)

Open issue `#36` asks to audit remaining FP32 Triton fast paths for `_forward_hooks` guards. All three named sites are present at `f205eab3`:

- **`src/tmt3/core/frontend.py:113-128`** — `FrontEnd.logits` enters `FusedLinearNN.apply(hidden, self.embedding.weight)` when grad/FP32/CUDA conditions hold, but never checks `self.head._forward_hooks`; hooks attached to `self.head` (the tied linear module) are bypassed. `SwiGLU` is already fixed (`pretrain.py:659-688`), confirming the expected guard pattern.
- **`src/tmt3/core/delta_block.py:528-572`** — `DeltaBlock._linear` enters `FusedLinearNN.apply` at `:569` without checking `lin._forward_hooks` for `q_proj`/`k_proj`/`v_proj`/`o_proj`.
- **`src/tmt3/train/pretrain.py:623-647`** — `RMSNorm.forward` fast path has no hook guard. **Addendum (stronger site):** in `ArmModel.forward` fused branch at `:824-852`, `self.norms[index]` for `index >= 1`, `self.mlp_norms[*]`, and `self.final_norm` are never invoked as modules — only their `.weight`/`.eps` are read for `FusedAddRMSNorm`/`FusedAddSiLURMSNorm`. Thus forward hooks attached to those `RMSNorm` modules are bypassed entirely, not merely by the norm's internal fast path. `norms[0]` is called only in the first block.
- **Additional pre-hook gap:** `src/tmt3/core/window_attn.py:614-642` (`_linear`) and `:710-754` (fused layout) check `_forward_hooks` on `qkv`/`o` but not `_forward_pre_hooks`; `F.linear` at `:764` / `_FusedLinearBias.apply` bypass pre-hooks on those projections.

Recommendation: retain the Triton paths when no hooks are attached, but guard `_forward_hooks` (and `_forward_pre_hooks` for the projection modules) consistently, including the `ArmModel` direct weight accesses, and add hook-observing tests.

---

## Minor / NIT observations

### N1 — `SurpriseBuffer.mark_quarantined` leaves stale heap entries

- **Location:** `src/tmt3/store/slot_store.py:346-349` (`_scores.pop`, no `_heap` cleanup); `_evict` at `:382-387`.
- **Severity:** NIT
- **Confidence:** HIGH
- **Duplicate status:** `NOT_DUP`
- **Evidence:** After `add(1, 5.0)` and `mark_quarantined(1)`, `_scores` is empty and `len(buffer) == 0`, but `_heap` still contains `(5.0, -1)`. The heap only shrinks when new entries trigger `_evict`, so repeated quarantine churn retains stale entries. `items()` filters via `_scores`, so visible results are correct.

### N2 — `_split` / coverage edge cases for `n <= 4`

- **Location:** `src/tmt3/eval/cl_ruler.py:409-420` (`n_train = max(4, n//2)` makes the test split empty for `n <= 4`), `:423-446` (`hits.mean()` on empty test rows), `:417-420` (`_se_per_byte` clamps `n_test` to 1).
- **Severity:** NIT
- **Confidence:** HIGH
- **Duplicate status:** `NOT_DUP`
- **Evidence:** `n=2` gives `tr=idx[:4]` (all rows) and `te=[]`; `coverage_report` warns/returns `NaN` from `hits.mean()` on the empty test side, while `_se_per_byte` still computes a numerical SE using `n_test=1`. `make_cell` can therefore emit NaN coverage metadata for tiny direct-use inputs. `make_fitted_cell` separately requires `>= 8` fit and test rows (returns `None`), so this is an API-edge issue.

---

## Confirmed false positives / cleared areas (not reported)

- **`FusedAddSiLURMSNorm` backward (`dz = dx * dsilu`) is correct.** Both the residual branch and the SiLU activation feed the same `xnew` input/derivative relationship; the gradient is not missing a term.
- **`store/read_path.py` token budget does not overflow under the current counting proxy.** `count_core_tokens` ignores `"\n"` separators via `_TOKEN_PIECE_RE`, so separator bytes do not add hidden tokens; the off-by-one found in `fit_context_to_window` is in `tracer.py` byte budgeting (F5), not this token budget.
- **`SwiGLU.forward` hook guard is fixed** at `train/pretrain.py:659-688` (closed `#34`).
- **No high-confidence bug found** in `formats/lifelog.py` validation/serialization, `formats/expert_package.py`, `consolidate/sync.py` queue/policy/resume, `train/sync_hook.py`, `eval/ngram.py`, `core/_triton_window_attn.py` backward/`with_gbias` paths, `_qkv_rope_layout_bwd_kernel` fallback, or the AdamW math/state-key layout of `clipped_adamw_step` after tracing callers (the fallback risk is F10).
- **`eval/retrieval.py` BM25/RRF and recall accounting** were cleared except for the non-finite/overflow normalization gap in F16.
- **No duplicate of S2-01 findings** (`moe/`/`cl/` B1–B10, S1–S7) was found in the audited scope; `eval/cl_ruler.py` is distinct from `cl/` and no `moe/` findings were duplicated.
- `S2-01`'s `FusedAddSiLURMSNorm` gradient concern, `sync.py` queue/policy suspicion, and `read_path` budget-overflow suspicion were explicitly checked and not emitted.
