# `eval_v2+` 0-CU Evaluation Suite Specification (2026-12-28)

- **Status:** specification + executable manifest builder (0 CU, CPU-only, no
  `torch`).
- **Builder:** `tools/build_eval_v2plus.py` (pure Python 3 stdlib).
- **Tests:** `tests/test_eval_v2plus.py`.
- **Scope:** additive evaluation slices and diagnostics. Existing
  `src/tmt3/eval/ce_ruler.py`, `src/tmt3/cl/eval.py`, and default eval paths
  are **unchanged**.

---

## 1. Reference Conventions

`eval_v2+` reuses the frozen conventions already enforced by
`src/tmt3/eval/ce_ruler.py` and recorded in `docs/p5-prereq-0cu_results.md`
and `docs/adr0006-gap-to-joint_results.md`:

| Convention | Value | Source of truth |
|---|---|---|
| Scored bytes per CE slice (`S`) | `20,000` | `ce_ruler.MIN_SLICE_BYTES` |
| Context bytes per window | `1` leading byte (scored targets are `data[1:]`) | `ce_ruler.min_disjoint_bytes` |
| Window bytes (`W = S + 1`) | `20,001` | `ce_ruler._split_slices_with_spans` |
| Default legacy slice count | `n = 3` per domain (`60,000` scored bytes) | `cl_eval.DEFAULT_N_SLICES` |
| Strict disjoint minimum blob | `n * (S + 1) + S` | `ce_ruler.min_disjoint_bytes` |
| Partial-overlap anchor | `128` bytes (boundary prefix/suffix) | `ce_ruler.OVERLAP_ANCHOR_BYTES` |
| Current eval blob bound | `120,000` bytes (`max_eval_bytes`) | `cl_eval.DEFAULT_MAX_EVAL_BYTES` |
| Current routing prefix | `prefix_len = 1024` | `run_phase35_upcycle.py` / ADR-0006 |
| E49 rare target bytes | `0x7b` (`{`), `0x09` (`\t`), `0x0d` (`\r`) | `p5-prereq-0cu_results.md` Task (d) |
| Manifest format | JSON only (`.json`; never `.jsonl`) | `tools/check_secrets.sh` rejects `.jsonl` |

The E49 cluster context from `p5-prereq-0cu_results.md`: the tied
embedding/head has a `58`-byte `> 0.90` cosine component including printable
`0x7b` (`{`) plus controls `0x00-0x09`, `0x0b-0x1f`, and `0x7f`; active bytes
`0x7b` (`125,175` corpus hits), `0x09` (`1,886` hits), and `0x0d` (`34` hits)
are the actionable active bytes; those three are the tracked rare set.

---

## 2. Larger Disjoint CE Slices (`n = 16` and `n = 32`)

### 2.1 Exact byte math

With `S = 20,000` and `W = S + 1 = 20,001`, each slice is a window
`[start, start + 20,001)` whose first byte is context and whose remaining
`20,000` bytes are scored targets. For a standalone domain blob of length `L`
in `ce_ruler` disjoint mode:

```
stride = floor((L - S) / n)
require stride >= S + 1 = 20,001
=> L >= n * (S + 1) + S = min_disjoint_bytes(n, S)
slice i span = [i * stride, i * stride + W)
```

At the minimum blob length `stride = W = 20,001`. The builder materialises one
minimum-size region per suite (`stride = W`) and leaves the final `S = 20,000`
bytes of each CE region unused, exactly matching the `ce_ruler` formula:

| `n` slices | Minimum blob/domain | Window bytes (`n * 20,001`) | Scored bytes (`n * 20,000`) | Context bytes | Unused stride tail |
|---:|---:|---:|---:|---:|---:|
| `3` (legacy) | `80,003` | `60,003` | `60,000` | `3` | `20,000` |
| `6` | `140,006` | `120,006` | `120,000` | `6` | `20,000` |
| `8` | `180,008` | `160,008` | `160,000` | `8` | `20,000` |
| **`16` (`v2+` primary)** | **`340,016`** | **`320,016`** | **`320,000`** | **`16`** | `20,000` |
| **`32` (`v2+` confirmation)** | **`660,032`** | **`640,032`** | **`640,000`** | **`32`** | `20,000` |

Per-domain blob layout (deterministic, strictly non-overlapping; one source
blob must hold all regions):

| Region | Base offset | Region bytes | Slice offsets | Unused tail |
|---|---:|---:|---|---|
| CE `n=16` | `0` | `340,016` | `i * 20,001` for `i=0..15` | `[320,016, 340,016)` |
| CE `n=32` | `340,016` | `660,032` | `340,016 + i * 20,001` for `i=0..31` | `[980,048, 1,000,048)` |
| Routing stress | `1,000,048` | `400,020` | `1,000,048 + j * 20,001` for `j=0..19` | none |
| **Total** | | **`1,400,068`** | | |

The builder rejects a domain blob shorter than `1,400,068` bytes with a
`LayoutError` naming the required byte count. `n=16` and `n=32` occupy
distinct byte ranges, so the `n=32` suite is an independent-sample
confirmation, not a nested superset of the `n=16` slices.

### 2.2 Expected SE reduction

For slice CE values `c_1..c_n`, the ruler reports

```
mean = (1/n) * sum_i c_i
se   = std(c_1..c_n, ddof=1) / sqrt(n)
```

Under the working i.i.d. slice-variance approximation,
`se(n) ∝ 1 / sqrt(n)`, so the expected ratio against a baseline `n0` is
`sqrt(n0 / n)`. Relative to the `n=6` and `n=8` sets:

| `v2+` suite | vs `n=6` SE ratio | vs `n=6` reduction | vs `n=8` SE ratio | vs `n=8` reduction |
|---|---:|---:|---:|---:|
| `n=16` | `0.6124` | **`-38.8%`** | `0.7071` | **`-29.3%`** |
| `n=32` | `0.4330` | **`-56.7%`** | `0.5000` | **`-50.0%`** |

For reference, vs legacy `n=3`: `n=16` ratio `0.4330` (`-56.7%`) and `n=32`
ratio `0.3062` (`-69.4%`). These are expected *same-σ ratios*, not a promise
of measured variance reduction: serial correlation inside corpus windows and
domain heterogeneity can make the realized reduction smaller. All comparisons
must be paired on the same fixed slices; report per-domain `mean ± SE`
(`ddof=1`) and pooled `se = sqrt(sum_d se_d^2) / n_domains` exactly as in
`ce_ruler._aggregate`. `n=16`/`n=32` can be scored with explicit
`CESlice(domain, data, start=start, end=end, source_id=domain)` objects from
the manifest; no change to `ce_ruler` defaults is required.

### 2.3 Disjointness rules for CE suites

1. Within a domain blob every half-open span `[start, end)` (including the
   leading context byte) is pairwise disjoint from every other span in every
   suite (`n=16`, `n=32`, routing stress) — no shared byte at region borders.
2. `n=16` and `n=32` use distinct byte regions; bytes are never reused across
   suite sizes.
3. No exact or 128-byte boundary-anchor partial overlap against any training
   blob, between held-out slices, or between slices and training blobs (§5).
4. Each manifest slice pins its half-open byte offsets plus the SHA-256 of the
   full `20,001`-byte window.

---

## 3. Short-Prefix Routing-Stress Slices

The ADR-0006 diagnostic exposed routing sensitivity to the causal prefix used
for label-free slot assignment (default `prefix_len = 1024`). `v2+` adds a
routing-stress suite across

```
prefix_len ∈ [64, 128, 256, 512, 1024]
```

with `4` disjoint routing slices per prefix length per domain (`20` units per
domain; `20 * 20,001 = 400,020` bytes). Each unit is a full `20,001`-byte
held-out window (`20,000` scored bytes), identical to the CE slice size, and
its routing prefix is exactly `slice_bytes[:prefix_len]`. Scoring is always
over the full `20,000` scored targets; only the causal routing context changes.

### 3.1 Unit layout and disjointness rules

- Base offset per domain blob: `routing_start = sum_n min_disjoint_bytes(n,S)`
  (with default `n=16,32`: `1,000,048`).
- Ordering: `prefix_index = 0..4` (ascending prefix length), then
  `copy_index = 0..3`; `unit_index = prefix_index * 4 + copy_index`;
  `start = routing_start + unit_index * 20,001`, `end = start + 20,001`.
- Disjointness:
  1. All routing unit spans `[start, end)` are disjoint from each other and
     from all CE spans in the same blob (global span audit).
  2. The same underlying bytes are **never** reused across different
     `prefix_len` values; each `(prefix_len, copy_index)` pair has its own
     disjoint byte region.
  3. Every unit's full slice and its `prefix_sha256 = SHA256(data[:prefix_len])`
     are pinned in the manifest, so a prefix change is detectable even if the
     full-slice hash is unchanged.
  4. Full slices obey the global threshold: no exact/partial overlap with
     train blobs or other held-out slices.
  5. `prefix_len <= len(slice)` always holds; the manifest declares
     `window_bytes = 20,001` so all five prefixes (`64..1024`) fit in every
     window.

### 3.2 Exact confusion-matrix and abstention metrics

For a routing run with `K` expert slots and `N` units, each unit `u` has an
expected slot `e_u ∈ {0..K-1}` or is marked unlabelled, and a raw model
prediction `r_u`. Normalize predictions deterministically:

| Raw prediction `r_u` | Normalized outcome | Counter |
|---|---|---|
| `None` or integer `-1` | `abstain` | `n_explicit_abstain` |
| integer `0 <= r_u < K` | predicted slot `r_u` | — |
| any other value (non-int, `< -1`, `>= K`, bool) | `abstain` | `n_invalid_prediction` |

The confusion matrix `M` has rows = expected slot `0..K-1` plus `"unlabelled"`,
columns = predicted slot `0..K-1` plus `"abstain"`. Every cell is emitted
(including zeros) as `slot_confusion[str(row)][str(col)]`.

Exact metrics per bucket (`per_prefix_len["64"]..["1024"]`, `pooled`,
`by_domain`, `by_domain_prefix_len`):

```
n_units             = N
n_labelled          = #{u : e_u valid slot}
n_abstain           = n_explicit_abstain + n_invalid_prediction
abstention_rate     = n_abstain / N
coverage            = (N - n_abstain) / N
n_correct           = sum_{s=0..K-1} M[str(s)][str(s)]
accuracy            = n_correct / N
selective_accuracy  = n_correct / (N - n_abstain)   if N - n_abstain > 0 else null
purity_non_abstain  = max_{c=0..K-1} col_count[c] / (N - n_abstain)
                      if N - n_abstain > 0 else null
per_expected_recall[s] = M[str(s)][str(s)] / R_s   if R_s > 0 else null,
                         where R_s = sum_col M[str(s)][col]
predicted_histogram[c] = col_count[c]  for c in 0..K-1 and "abstain"
```

`accuracy` counts abstentions as incorrect (conservative); `coverage` and
`abstention_rate` are reported beside it, and `selective_accuracy` is
conditioned on non-abstained units. All rates are `null` when their
denominator is zero. Report every `prefix_len` bucket separately so a drop
between `64` and `1024` is visible rather than averaged away.

---

## 4. Code-Heavy `E49` Rare-Byte Diagnostic Probe

### 4.1 Tracked bytes and roles

| Role | Bytes | Notes |
|---|---|---|
| Rare targets | `0x7b` (`{`), `0x09` (`\t`), `0x0d` (`\r`) | E49 collapsed-cluster bytes with real corpus activity |
| Frequent anchors | `0x0a` (LF), `0x20` (SPACE), `0x65` (`e`), `0x74` (`t`) | Normal-distribution comparison bytes; LF is the frequent ASCII control |
| Tracked set | all `7` bytes above | every tracked byte is counted and reported |

### 4.2 Probe construction, frequency floor and zero train overlap

The probe generator is
`tools/build_eval_v2plus.py:generate_e49_probe(seed, slice_count=4, slice_len=20001)`
(`deterministic_code_heavy_v1`). It deterministically emits **4 disjoint
synthetic code-heavy slices** of `20,001` bytes each:

- raw probe bytes: `4 * 20,001 = 80,004`; scored positions: `4 * 20,000 = 80,000`;
- every slice starts with a unique `// e49-v1 ... hdr=<sha256>` header and ends
  with a unique footer (both `> 128` bytes) and every body line carries a
  unique 16-hex token; body lines use braces (`{`), tabs (`\t`), CRLF line
  endings (`\r\n`), spaces and common ASCII letters;
- the manifest pins: generator name, seed, `slice_count`, `window_bytes`,
  `probe_sha256 = SHA256(concat(slices))`, and each slice's relative
  `start`/`end`/`sha256`/per-byte counts. The probe is reproducible from the
  seed and must be verified against `probe_sha256` before use.

**Frequency floor (hard builder check, applied to every tracked byte; rare
targets are mandatory):**

```
count >= 200                 (E49_FREQUENCY_FLOOR_COUNT)
density = count / 80,000 >= 0.0025   (0.25%, E49_FREQUENCY_FLOOR_DENSITY)
```

Counts are over scored positions only (`data[1:]` of each slice, so the
leading context byte of each slice is excluded). The builder fails with
`EvalV2PlusError` if any tracked byte misses the floor. For reference, the
default seed-0 probe yields `1,384` braces, `2,769` tabs and `2,073` CRs
(`~1.7%`, `~3.5%`, `~2.6%` of scored positions), well above the floor.

**Zero train overlap:** the E49 slices are included in the same global overlap
audit as all other held-out slices; exact containment and 128-byte
boundary-anchor partial overlap against every train blob, and between all
held-out slices, are hard failures.

### 4.3 Exact per-byte NLL / bpb reporting

Use the `ce_ruler` model protocol: `logprobs(data) -> (len(data), 256)` with
row `t = log P(data[t] | data[:t])`, or one of the single-step callbacks
(`next_byte_logprobs` / callable). Within each slice `s`, positions
`t = 1..20,000` are scored (the leading byte at `t = 0` is context and is never
scored). For each tracked byte `b`:

```
C_b      = total count of scored positions with data[t] == b (all slices)
density  = C_b / 80,000
C_{b,s}  = count of scored positions with data[t] == b in slice s
L_{b,s}  = -(1 / C_{b,s}) * sum_{t: data_s[t] == b} log P(data_s[t] | data_s[:t])
           (null when C_{b,s} == 0)
L_b      = (sum_s C_{b,s} * L_{b,s}) / C_b
bpb_b    = L_b / ln(2)
se_nats  = std({L_{b,s} for s with C_{b,s} > 0}, ddof=1) / sqrt(m),  m = #non-empty slices
se_bpb   = se_nats / ln(2)        (null when m < 2)
```

Any non-finite `log P` for a tracked target is a hard error (no CE result),
matching `ce_ruler._slice_ce`. Aggregates:

```
rare_mean_bpb        = mean(bpb[0x7b], bpb[0x09], bpb[0x0d])   # equal byte weights
frequent_anchor_bpb  = mean(bpb[0x0a], bpb[0x20], bpb[0x65], bpb[0x74])
rare_minus_anchor    = rare_mean_bpb - frequent_anchor_bpb
excess[rare b]       = bpb[b] - frequent_anchor_bpb
```

Emitted report shape per run:

```json
{
  "e49_report": {
    "probe_sha256": "<pin>",
    "seed": 0,
    "per_byte": {
      "0x7b": {"role": "rare_target", "count": 1384, "density": 0.0173,
               "nats_per_byte": 0.0, "bpb": 0.0, "se_nats": 0.0, "se_bpb": 0.0},
      "0x09": {}, "0x0d": {}, "0x0a": {}, "0x20": {}, "0x65": {}, "0x74": {}
    },
    "rare_mean_bpb": 0.0,
    "frequent_anchor_bpb": 0.0,
    "rare_minus_anchor_bpb": 0.0,
    "excess_bpb": {"0x7b": 0.0, "0x09": 0.0, "0x0d": 0.0}
  }
}
```

This is a diagnostic, not a pass/fail gate: a high `rare_minus_anchor_bpb`
localised to `0x7b`/`0x09`/`0x0d` is the E49 coding-heavy signature; it must
be quoted beside the frequency counts and `probe_sha256`.

---

## 5. Overlap Audit Contract

The builder runs `audit_overlaps(held_out_slices, train_blobs, anchor=128)`
across **all** suites (CE `n=16`, CE `n=32`, routing stress, E49) and raises
`OverlapError` on the first violation:

1. **Span disjointness:** every held-out record satisfies
   `0 <= start < end = start + len(data)`; within each `source_id` sorted
   `[start, end)` intervals do not overlap (even by 1 byte). All domain slices
   share `source_id = "domain:<name>"`; E49 slices share `source_id = "e49:<seed>"`.
2. **Exact held-out duplicates:** no two held-out slices have identical bytes.
3. **Exact train containment:** no held-out slice `data` occurs contiguously in
   any train blob (`data in train_blob`).
4. **Partial between slices:** for every pair, no boundary anchor of
   `min(128, len(a), len(b))` bytes (prefix or suffix of either) occurs
   anywhere in the other. This global check is intentionally stricter than
   `ce_ruler`'s same-source-only cross-domain allowance.
5. **Partial against train:** for every held-out slice and train blob, the same
   symmetric boundary-anchor check must be false.

The manifest embeds the audit proof:

```json
"overlap_audit": {
  "anchor_bytes": 128,
  "n_held_out_slices": 140,
  "n_train_blobs": 1,
  "span_checks": 137,
  "slice_pair_checks": 9730,
  "slice_train_exact_checks": 140,
  "slice_train_partial_checks": 140,
  "span_overlaps": 0,
  "exact_between_slices": 0,
  "partial_between_slices": 0,
  "exact_against_train": 0,
  "partial_against_train": 0,
  "zero_overlap": true,
  "rules": ["..."]
}
```

---

## 6. JSON Manifest Schema

Output is a single deterministic **`.json`** file (the builder rejects any
other suffix, especially `.jsonl`). It contains no absolute filesystem paths;
sources are identified by logical labels and SHA-256. Top-level keys:

| Key | Content |
|---|---|
| `schema_version` | `"tmt3.eval_v2plus.v1"` |
| `suite` / `generated_by` | `"eval_v2plus"` / `"tools/build_eval_v2plus.py"` |
| `seed` | deterministic seed (`int`, drives E49 probe bytes) |
| `sources.train[label]` | `{bytes, sha256}` for every train blob |
| `sources.domains[name]` | `{bytes, sha256}` for every domain blob |
| `conventions` | slice/context/window bytes, overlap anchor, formula, E49 byte lists |
| `layout.domain` | exact CE region offsets/lengths, routing offset/length, `total_bytes_required` |
| `suites.ce.n16` / `n32` | `n_slices`, `slice_bytes`, `window_bytes`, `scored_bytes_per_domain`, `min_blob_bytes_per_domain`, `expected_se_reduction`, `per_domain[name].slices[]` with `slice_index`, `unit_id`, `start`, `end`, `length`, `context_bytes`, `scored_bytes`, `sha256` |
| `suites.routing_stress` | `prefix_lens`, `slices_per_prefix`, `window_bytes`, `abstention_sentinels`, `confusion_matrix` contract, `per_domain[name].units[]` with `unit_id`, `prefix_index`, `copy_index`, `prefix_len`, `start`, `end`, `length`, `scored_bytes`, `prefix_sha256`, `slice_sha256` |
| `suites.e49` | `probe_id`, `generator`, `probe_sha256`, `raw_bytes`, `scored_bytes`, `rare_bytes`, `frequent_anchor_bytes`, `tracked_bytes`, `frequency_floor`, `frequency_floor_pass`, `per_byte` counts/densities/flags, `slices[]` with offsets/hashes/per-byte counts |
| `overlap_audit` | zero-overlap proof (§5) |
| `content_sha256` | `SHA256` of canonical JSON (`sort_keys=True`, `separators=(",", ":")`, `ensure_ascii=True`) of the manifest **excluding** `content_sha256` itself |

Pin verification recipe: recompute `content_sha256` over the parsed object
without the field; verify every source blob SHA-256; verify each slice's
`data[start:end]` SHA-256 and each routing `prefix_sha256`; regenerate the E49
probe from `generator` and check `probe_sha256`.

### 6.1 CLI

```bash
# Build a pinned manifest from local blobs (pure stdlib, 0 CU)
python3 tools/build_eval_v2plus.py \
  --train train_a=/path/to/train_blob.bin \
  --train /path/to/other_train_blob.bin \
  --domain T1=/path/to/heldout_domain_blob.bin \
  --domain T2=/path/to/heldout_domain_T2_blob.bin \
  --seed 0 \
  --out results/eval_v2plus_manifest.json

# Deterministic synthetic self-test (in-memory/tmp, never writes repo blobs)
python3 tools/build_eval_v2plus.py --self-test

# Tests (no torch required)
python3 -m pytest tests/test_eval_v2plus.py -q
```

Domain blobs must be at least `1,400,068` bytes for the default layout. Each
domain is self-contained; `n=16`, `n=32`, and routing stress slices are carved
from disjoint regions of that domain blob, and the overlap audit runs against
every `--train` blob before any manifest is written.
