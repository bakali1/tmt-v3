# Phase 5 overhead and scaling plan

Track B preparation only. Times below are planning ranges, not Arm 4 results.
At the quoted rate, 1 CU/hour = 3,600 s, so **1.32 CU/hour = 0.0003667 CU/s**.
Savings are zero unless a safe change is measured and accepted; this plan does
not claim a speedup. Replace the ranges with Arm 4 wall-clock timings.

## Non-training work in `run_phase35_upcycle.py`

| Order | Work | Source | Estimate / likely opportunity |
|---:|---|---|---|
| 1 | CLI parsing, prereg payload, config/data identity hashes | `build_parser`, `_prereg_dict`, `_phase35_data_identity`, `_cl_train_source_identity` | Seconds. Avoid repeated hashing only if identity is provably cached; likely <1 s / <0.0004 CU per run. |
| 2 | Resolve/download checkpoint and tokenizer; load base state | `_build_base_model`, checkpoint hub/base resolver | Tens of seconds to minutes, network/cache dependent. Reuse a verified local artifact; measure before changing. |
| 3 | Build CL corpora and deterministic stream, load package/router/prototypes | `run_cl_eval`, data helpers around T0 setup | Seconds to minutes. Avoid duplicate reads only when byte hashes and overlap guard remain identical. |
| 4 | Device transfer, attach hooks, compute version hash, optional `torch.compile` | `model.to`, `attach_adapter_moe`, `torch.compile` | Transfer seconds; compile can cost tens of seconds/minutes and can be amortized only within the same process and shapes. Compile is not a default optimization. |
| 5 | T0 evaluation | `run_cl_eval` T0 block | Full evaluation cost; repeated T0s are candidate duplication. Reuse only a byte-identical model/router/data state and preserve per-run artifact provenance. |
| 6 | Stage bookkeeping, replay/synthetic prep, routing and sleep reports | stage loop around `_train_stage_moe`, evaluation and slot diagnostics | Seconds to minutes. Small relative to optimization; do not coarsen validation or routing diagnostics without an accuracy check. |
| 7 | Majority and unpinned evaluation at T0/T1/T2/T3 | `evaluate_stage_moe`, `_evaluate_unpinned_per_query`, `_majority_slot_for_blob` | Dominant eval overhead. v3 with 16–32 slices intentionally scores 5.3–10.7x as many bytes as v2 n=3 at fixed 20k bytes/slice. This is a precision cost, not a saving. Keep v2 default. |
| 8 | Package serialization and artifact JSON | `save_checkpoint`, artifact `json.dumps` / `write_text` | Seconds to minutes depending on package size. Profile serialization separately; integrity hashes must remain. |
| 9 | Optional guarded uploads and response serialization | `upload_adapter_bundle_to_hf`, final artifact write | Network dependent, potentially minutes. No upload in CPU smoke. Keep opt-in and report bytes/time. |

### Cost conversion and measurement template

For a measured non-training operation lasting `s` seconds, its estimated cost
at the quoted rate is `s × 1.32 / 3600 CU`. A future safe saving of 60 seconds
would therefore be 0.022 CU; 5 minutes would be 0.11 CU. These are conversions,
not predicted savings. Record each phase's wall time, input bytes, artifact
bytes, device, cache state, and whether compilation was warm or cold.

| Candidate | Current time (Arm 4) | Proposed time | Seconds saved | CU saved |
|---|---:|---:|---:|---:|
| T0 repeated evaluation | TBD | TBD | TBD | TBD |
| Cold compile | TBD | TBD | TBD | TBD |
| Model/data synchronization | TBD | TBD | TBD | TBD |
| Package serialization/upload | TBD | TBD | TBD | TBD |

## CE ruler v3 and K>4 contract

The production CE API keeps v2 at n=3 by default. Opt-in v3 accepts n=16–32,
requires disjoint windows, and retains the existing 20,000 scored-byte floor
per slice. A domain must provide at least
`n × (20,000 + 1) + 20,000` bytes: 340,016 bytes at n=16 and 660,032 bytes at
n=32. With a bounded eval blob below that floor, the evaluator errors instead
of silently reducing the sample. Majority and unpinned CL callers can request
v3 explicitly; default comparisons stay v2.

The K>4 follow-up remains an experimental contract. ADR-0025 supplies the
replay/RL background; ADR-0027's current 15% live-adapter ceiling is binding,
so K8 must be priced for the selected rank, target set, and core. The prototype
does not loosen that ceiling or grow tensors. A future K8 implementation needs
dynamic slots with one replay slot reserved, replay-safe slot selection,
stable expert UIDs while an expert is `dying()`, per-expert AdamW state across
eviction/spawn, and explicit retirement cleanup. Packages remain
`resumable: false` because optimizer moments are not serialized. The existing
automatic `core_version_hash` path (ADR-0027 / issue #27) remains the package
compatibility check. Issue #36 is untouched.

## CPU verification checklist

Run the focused CE/package contract tests under `CUDA_VISIBLE_DEVICES=''` with
the repository's requested GPU-Torch Python executable, then run the secrets
check. The smoke should exercise the pure-Python disjoint-slice arithmetic and
package contract only; no GPU or remote upload is required. Record command,
interpreter, duration, and result with the local commit.
