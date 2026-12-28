# S2-01 Bug & AI-Slop Audit — `src/tmt3/moe/` + `src/tmt3/cl/` (commit f205eab3)

Scope: every file in `src/tmt3/moe/` (`__init__.py`, `arms.py`, `experts.py`, `package.py`, `router.py`, `serving.py`, `sleep.py`, `spawn.py`, `upload.py`) and `src/tmt3/cl/` (`__init__.py`, `data.py`, `eval.py`, `lora.py`, `retrieval.py`, `train.py`, `upload.py`).

Known Issues `#1`–`#36` were listed first (`gh issue list --state all --limit 200`) and cross-referenced. Entries below are NOT duplicates of the closed issues unless explicitly marked.

Method: full read of all in-scope files plus targeted greps for silent catches, slice/`range` off-by-ones, seed/slice indexing, hook/proto state, resume paths and reduction helpers. No services, no `.venv`, no pytest, no edits to `src/`.

---

## Bug hunt

### B1 — SlotManager snapshots the wrong expert when evicting / flushing (HIGH, P1)

- Location: `src/tmt3/moe/experts.py:1856` (`SlotManager._free_or_evict`) and `src/tmt3/moe/experts.py:1892` (`SlotManager.flush`)
- Evidence:
  - `_free_or_evict`: `self.host[occupant] = self.stack.export_expert_state(slot)` — `slot` is the physical slot index, but `export_expert_state(expert_id)` is keyed by expert id. `host` is keyed by expert id.
  - `flush`: `for slot, expert in enumerate(self.assignment): if expert is not None: self.host[expert] = self.stack.export_expert_state(slot)` — same slot/expert mix-up.
- Repro spec:
  1. Build a slot-mode stack (`stack.enable_slot_mode(slots=2)`), route a batch so expert `1` lands in slot `0` (assignment `[1, None]`).
  2. Route a batch needing a 3rd distinct expert so `_free_or_evict` must evict occupant `1` from slot `0`.
  3. Assert `slots.host[1]` equals `stack.export_expert_state(1)` (the state of expert 1).
- Actual: `host[1]` is set to expert `0`'s state (or wrong expert's state) whenever `slot != occupant`.
- Consequence: after eviction, re-`ensure([1])` swaps the wrong weights into expert 1; package save/load (`collect_package_state` reads `slots.host[expert]`) and `flush()` (used before package save) write corrupted expert tensors.
- Confidence: HIGH. Severity: P1. NOT_DUP.

### B2 — Early-exit parity cache is keyed without `ids` (HIGH, P1)

- Location: `src/tmt3/moe/experts.py:1174` (`AdapterExtractor._check_early_exit_parity`)
- Evidence:
  ```
  1174  key = (id(model), int(layer))
  1176      if key in self._early_exit_parity:
  1177          return self._early_exit_parity[key]
  ```
  The cached `diff` depends on the input ids, but the key does not include them.
- Repro spec:
  1. Create an `AdapterExtractor` and call `stack._check_early_exit_parity(model, ids_a, layer=8)` (parity holds for `ids_a`, diff stored).
  2. Call `stack._check_early_exit_parity(model, ids_b, layer=8)` where the early-exit implementation is actually wrong for `ids_b` (e.g., monkeypatch/perturb so the first block's early exit diverges for `ids_b`).
- Expected: RuntimeError for `ids_b` (diff > 1e-6). Actual: the cached diff for `ids_a` is returned; the parity violation for `ids_b` is never detected.
- Also: `extract_keys` only invokes the parity check when there are cache misses; a model whose early exit is wrong for a repeated window never gets checked.
- Confidence: HIGH. Severity: P1. NOT_DUP.

### B3 — Router silently drops a mismatched `labels` tensor (MED, P2)

- Location: `src/tmt3/moe/router.py:781-782` (`_route_cosine`) and `src/tmt3/moe/router.py:863-864` (`route`)
- Evidence:
  ```
  781            if int(labels.numel()) != int(probs.shape[0]):
  782                labels = None
  ```
- Repro spec: `router.route(pooled, labels=torch.tensor([0]))` with `pooled` of batch size 2.
- Expected: raise (IndexError/ValueError) — the label vector length must match the batch. Actual: `labels` is silently set to `None`, so the call silently routes freely (label-forced routing silently disabled).
- Confidence: MED. Severity: P2. NOT_DUP.

### B4 — Proto router fallback assigns slot 0 even when no slot is valid (MED, P2)

- Location: `src/tmt3/moe/router.py:500-510` (`MoERouter.proto_assign`)
- Evidence:
  ```
  500                        else:
  501                            if rslot is not None and update:
  502                                raise ValueError(...)
  503                            slot = 0
  ```
  When there is no active slot and no free slot, `slot = 0` is appended unconditionally.
- Repro spec: proto router configuration with all `active_mask` entries False and all `proto_filled` False; call `router.proto_assign(keys)` for one key. Expected: raise (no active slot). Actual: the doc is routed to slot 0 (invalid).
- Confidence: MED. Severity: P2. NOT_DUP.

### B5 — `SurpriseSpawner._parent` picks the lowest index, not the most recent (MED, P2)

- Location: `src/tmt3/moe/spawn.py:112-116`
- Evidence: module docstring line 10: "parent = the most recently routed active expert (ties: lowest index)"; code: `return min(selected)`.
- Repro spec: stack whose last routing decision selected experts `{1, 3}`; `SurpriseSpawner._spawn(...)` must choose parent 3 (most recent); actual parent is 1.
- Confidence: MED. Severity: P2. NOT_DUP.

### B6 — `_sanitize_slot_state` lets `slot_of` exceed `slots` (MED, P2)

- Location: `src/tmt3/moe/package.py:118` and `src/tmt3/moe/package.py:125-133`
- Evidence:
  ```
  118  slots = int(slot_state.get("slots") or len(slot_state.get("assignment") or []))
  125  slot_of = [-1] * max(slots, len(slot_state.get("slot_of") or []), (max(keep) + 1) if keep else 0)
  ```
  The result is never validated against `slots`; a longer `slot_of` survives sanitization.
- Repro spec: `_sanitize_slot_state({"slots": 2, "assignment": [0, None], "slot_of": [-1, 0, 9]}, expert_ids=[0])` → returns `slot_of` of length 3.
- Consequence: later `SlotManager.restore_mapping_` (`src/tmt3/moe/experts.py:1826`) raises "slot_of has 3 entries != 2"; the mismatch is only discovered at apply time, and `_free_or_evict`/`restore_mapping_` contract is violated.
- Confidence: MED. Severity: P2. NOT_DUP.

### B7 — `load_optimizer_state` silently no-ops when `optimizer is None` but moments are present (MED, P2)

- Location: `src/tmt3/cl/train.py:395`
- Evidence: `if optimizer is None or not saved_optimizer: return`
- Repro spec: `load_optimizer_state(optimizer=None, model, "A3", saved_optimizer={"lora.w_A::m": np.zeros(2)}, step=5)` → returns silently; expected to raise (broken resume is silent).
- Confidence: MED. Severity: P2. NOT_DUP.

### B8 — `SleepConfig` permits `max_candidates=0`, silently disabling all candidates (MED, P2)

- Location: `src/tmt3/moe/sleep.py:212-214` (only `< 0` rejected) and `src/tmt3/moe/sleep.py:303` (`candidates = self._candidates(stage)[: int(self.config.max_candidates)]`)
- Repro spec: `SleepConfig(max_candidates=0)` is accepted; `SleepConsolidator(...).run(stage, gate_fn)` then evaluates zero candidates even though `gate_fn` would have evidence.
- Expected: reject `max_candidates < 1` (or treat 0 as unlimited). Actual: silently no candidate is evaluated.
- Confidence: MED. Severity: P2. NOT_DUP.

### B9 — qkv slice width uses floor division (LOW, P3)

- Location: `src/tmt3/moe/serving.py:148` and `src/tmt3/moe/experts.py:704`
- Evidence: `d = int(block.qkv.out_features) // 3`; slices are `[offset*d : (offset+1)*d]` for `offset in {0,1,2}`. If `out_features % 3 != 0`, the three chunks no longer cover the full output and `delta` row counts no longer match the q/k/v chunk sizes.
- Repro spec: model block whose `qkv` has `out_features=7` (custom block). `MergedServingModel._fold_at` computes `d=2` and writes rows `[0:2]`, `[2:4]`, `[4:6]`, leaving row 6 unwritten; expected a hard error (or exact 3-way split).
- Confidence: LOW. Severity: P3. NOT_DUP.

### B10 — Dead `_window_digest` helper (LOW, P3 / AI-slop)

- Location: `src/tmt3/moe/experts.py:1124-1135`
- Evidence: `grep -rn "_window_digest(" src/tmt3/moe/experts.py` matches only the definition; the equivalent `_window_digests` (line 1137) is the only caller path.
- Repro spec: `python -c "from tmt3.moe.experts import AdapterExtractor; print(hasattr(AdapterExtractor, '_window_digest'))"` → True (dead API). Expected: removed or used.
- Confidence: LOW. Severity: P3.

---

## AI-slop hunt

### S1 — Duplicated top-k weight renormalization (MED, NIT)
- `src/tmt3/moe/router.py:188-193` (`topk_deterministic`: `weights = weights / weights.sum(...).clamp_min(tiny)`) and `src/tmt3/moe/router.py:799-802` (`_route_cosine`: `norm_w = raw_w / raw_w.sum(dim=-1, keepdim=True).clamp_min(...)`). Two copies of the same selected-set renormalization can drift; one should call the other.
- Repro: none (static duplication). Confidence: MED. Severity: NIT.

### S2 — Duplicated `_norm` helpers (MED, NIT)
- `src/tmt3/moe/package.py:451` and `src/tmt3/moe/package.py:~490` (`def _norm(val)` identical in `_validate_router_config` and `_validate_package_compatibility`).
- Confidence: MED. Severity: NIT.

### S3 — Silent `labels = None` (MED, P2 — same as B3; listed here for AI-slop too)
- `src/tmt3/moe/router.py:781-782, 863-864`: a caller contract violation is swallowed.

### S4 — Repeated lazy `_torch()` boilerplate (LOW, NIT)
- `src/tmt3/moe/serving.py:36`, `src/tmt3/moe/spawn.py:32`, `src/tmt3/moe/router.py:60`, `src/tmt3/moe/experts.py:53`, `src/tmt3/moe/package.py:617-623` (`_torch_module`): five copies of the same "torch not installed" shim.

### S5 — Dead attribute `served_slot` (LOW, NIT)
- `src/tmt3/moe/serving.py:121` (`self.served_slot: int | None = None`) is assigned at line 134 (`self.served_slot = int(index)`) but never read anywhere in the package.

### S6 — `SlotManager._free_or_evict` eviction path contradicts its own docstring
- Docstring: "evict the lowest-slot expert not in keep/pinned"; the loop also overwrites `host[occupant]` with the wrong expert (see B1).

### S7 — `SleepReport.counts` / `status_counts` redundancy
- `src/tmt3/moe/sleep.py:230-243` computes `promoted`/`rolled_back`/`quarantined`/`deferred` counts from verdict decisions and separately `status_counts` from candidate statuses; two parallel aggregations of the same information (can drift).
- Confidence: LOW. Severity: NIT.

---

## Severity counts

- P0: 0
- P1: 2 (B1, B2)
- P2: 6 (B3, B4, B5, B6, B7, B8) + 1 silent-label-drop (S3, same as B3)
- P3: 2 (B9, B10)
- NIT: S1, S2, S4, S5, S7

Top HIGH-confidence findings (top 8):
1. B1 (P1): SlotManager host snapshots corrupted on evict/flush (wrong expert id).
2. B2 (P1): early-exit parity cache keyed without ids → parity silently skipped.
3. B3 (P2): mismatched label length silently ignored.
4. B4 (P2): proto router fallback routes to slot 0 when no slot is valid.
5. B5 (P2): spawn parent selection contradicts "most recently routed".
6. B6 (P2): `_sanitize_slot_state` allows slot_of longer than slots.
7. B7 (P2): optimizer restore silently skipped when optimizer is None.
8. B8 (P2): max_candidates=0 silently disables all sleep candidates.
