# Phase 5 overhead and scaling plan

## Evaluation design

The historical v2 default uses three windows of 20,000 scored bytes per domain.
At 128,000 bytes, the middle T1 window starts at byte 36,000. Its RST prose
routed to T3 in all four saved CL models. A 0.60 bpb penalty on one of three
windows contributes about 0.067 bpb to a mean over three tasks. With equal
weights and one such error that contribution falls to 0.0125 at n=16 or
0.00625 at n=32. Changing n also changes the offsets. Disjoint windows can
still be correlated within a document.

Opt in for CL evaluation with `--ce-ruler-version 3 --ce-slices 16 --max-eval-bytes 340016`.
Use 16 through 32 slices. Each domain needs at least that much actual held-out
data, including each probe domain. Raising a byte cap cannot lengthen a file.
Keep the current 128k data on v2. For v3 collect longer, provenance-checked
held-out sets, retain the train overlap check, and report coverage and SE.

For bounded blob length L, scored bytes B and count n, starts are
`i * floor((L-B)/n)`. Each slice includes a leading context byte, so stride
must be at least B+1. Thus `L >= n*(B+1)+B`, or 340,016 and 660,032 bytes
at the two endpoints. This follows `ce_ruler.min_disjoint_bytes` and the
prototype in `51f4eb3:tools/benchmark_causal_router.py`. The prior 48-window
diagnostic used 4,096-byte slices with 1,024-byte routing prefixes. Its 0/48
collision count per model measures routing only. Formal v3 increases CE bytes
by 5.33–10.67× per domain relative to v2. Keep the synthetic query set fixed.

## Where the time goes

The accounting boundary is `run_cl_eval` in `tools/run_phase35_upcycle.py`
at `b6e1162a`. The earlier 1,541 s estimate was wall minus training on the
120k frozen baseline. It included several operations outside evaluation.

| Phase | Work and timing boundary |
|---|---|
| Before the run clock | VM startup, environment setup, verified anchor and input downloads, CLI parsing. The supervisor's arm subprocess clock starts after setup. |
| Before T0 | Validate flags and inputs, hash data and core, load base weights and CL corpus, attach adapters, build optimizer and stream state, compute centered L6 mean on training windows. Construct the compiled callable. |
| T0 and each actual stage end | `evaluate_stage_moe` loads probes, routes by majority, scores tasks, retention, synth and probes including FW-slot diagnostics. Then `_record_proto_eval_routing` and `_record_unpinned_eval_point` collect routing and per-query scores. The stage timer covers this whole block. T0 runs once per invocation. A copied stage records zero. |
| Training | First-use compilation and possible recompiles, forward/backward, gradient scaling, optimizer steps, loss and dropped-fraction host reads occur inside training. Host reads can synchronize CUDA. Keep graph counters separate from timing. |
| Between timed blocks | Stream setup, freeze snapshots, equality checks, lock accounting, routing reports, metric reduction and artifact assembly. The residual also includes initialization. |
| After internal elapsed time | Save adapter arrays and manifest, hash and upload the package, write run JSON. The outer arm script then uploads JSON/logs and verifies remote hashes. VM teardown and billing settlement are separate. |

## Arm 4 measurements and ranked savings

Paid T4 at 1.32 CU/hour, forward order, seed 0, mixed ranks 32/16/16/16,
v2 at 128,000 bytes. Source: `phase5_o1_reserve_het/arm4_het_r32_s0/CL_rsv_het_r32_s0.json`
in `bakali1/p4b-verify-scratch`.

| Stage | Training seconds | Evaluation seconds |
|---|---:|---:|
| T0 | — | 408.559 |
| T1 | 367.116 | 420.584 |
| T2 | 285.055 | 400.893 |
| T3 | 288.888 | 412.341 |
| Total | 941.059 | 1,642.377 |

The internal clock recorded 2,622.122 s. Of 1,681.063 s outside training,
1,642.377 s (97.7%) was evaluation, leaving 38.686 s unallocated.
The outer subprocess took 2,637.277 s, another 15.155 s including startup
and output work. Zero graph breaks, recompiles and overflow skips were logged.
The earlier 1,541 s estimate used a different bound and model.

| Rank | Candidate | Estimated s/arm | Estimated CU/arm |
|---|---|---:|---:|
| 1 | Reuse identical majority or FW-slot CE for matching unpinned slices | 629 | 0.231 |
| 2 | Reuse T0 across repeated runs with identical initial state | 409 | 0.150 |
| 3 | Reuse primary probe CE for identical FW-slot diagnostics | 217 | 0.080 |

These are optimistic, overlapping scenarios, not measured speedups. For ranks
1 and 3, allocate each stage's eval time evenly over 51 CE windows (21 primary,
21 unpinned, 9 FW probe windows). The logs show 21/21/16/20 matching unpinned
windows and 9/9/9/0 matching FW probe windows, respectively. Multiply each
count by that stage's seconds divided by 51, then sum and convert at 1.32/3600.
Real savings will be smaller because routing, synth queries, guards and I/O
still run. Rank 2 applies only on a cache hit, never assume parity across ranks
or seeds. Retain every routing decision and metric. Require identical core,
adapters, router state, slot, bytes, context, precision and scoring configuration,
then compare all outputs with uncached execution. No speedup is enabled here.

## K > 4 and resumability

Design basis: `TMT-3-MASTER-PLAN.md` (Phase 5 mechanisms, expert sizing and
checkpoint acceptance), ADRs [0006](adr/0006-goal-continual-learning-gap.md),
[0015](adr/0015-snapshots-rollback.md) and [0027](adr/0027-d9-expert-configuration.md).
The following are proposed gates for a future training implementation.

| Area | Current behavior | Required change or acceptance test |
|---|---|---|
| K=8 growth | `ExpertStack` allocates capacity up front. `router.proto_assign` masks the reserved slot for task updates. Evaluation can still select it. | Reserve s1 before admission. At most seven task slots remain. Activate an eligible free slot in place. Never evict reserved, frozen or pinned occupants. Defer if full. Verify routing masks, stable tensor addresses and replay after growth. |
| Birth and retirement | A slot index can be reused. Serving `SlotManager` manages pins and mapping snapshots. | Require persistent surprise, coherent frozen embeddings and shadow utility. Cap births at one per 500 episodes. Key `dying()` by immutable expert UID and generation. Drain readers before recycling, ignore stale callbacks and give each new birth a fresh UID. |
| AdamW and rollback | `package.py` exports weights with `resumable: false`. Serving hot-swap does not transfer optimizer history. | Snapshot moments, step, rank, parameter names and UID before eviction. Restore only to the same compatible UID. Zero new expert state, including any reused rows. Restore RNG, stream position, masks, centroids, UID map and store manifest atomically. Require bit-identical next-step replay after interruption. |
| Compatibility | PR #31 added package compatibility checks and protected serving mappings. | Preserve router, LoRA, split and core checks before mutation. Test rollback on incompatible rank, stale UID and digest mismatch. |
| Issue #27 | The stack can compute a core digest, but package compatibility compares only when both digests exist. | Compute the canonical `compute_core_version_hash` once after loading the frozen base and bind it to stack and export. Replace dummy hashes in fixtures with computed hashes. Version legacy missing-hash handling explicitly. Leave #36 untouched. |

The opt-in `k8_package_contract` is a validation prototype only. It does not
grow the router, serialize optimizer state or change package loading.

For the measured 49,362,560-parameter core, 15% allows 7,404,384 live adapter
parameters including replay. Count all allocated slots conservatively before
launch and separately track the live sum. Different target sets have different costs.

| Eight slots including replay | Parameters | Core share | Decision |
|---|---:|---:|---|
| Phase 5 upper-block targets, rank 16 | 8,355,840 | 16.93% | Reject |
| Same targets, rank 32 on s0 and rank 16 elsewhere | 9,400,320 | 19.04% | Reject |
| Same targets, uniform rank 12 | 6,266,880 | 12.70% | Candidate, recheck actual shapes |
| ADR-0027 down and window output targets, rank 16 | 3,440,640 | 6.97% | Fits arithmetically, different architecture |

PR #31's serving fixes do not establish safe training-time eviction. Test the
contract and rollback before any growth experiment. Compare with a
parameter-matched joint baseline before considering merge or pruning.
