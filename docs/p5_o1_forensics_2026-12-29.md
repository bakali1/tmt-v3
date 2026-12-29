# `p5-o1` Four-Anomaly Forensics — 2026-12-29

- **Anchor:** `origin/main` at `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2`
- **Prior draft:** `origin/wip/swarm-s1-forensics` at `243cffe96f77c7e8610391301b9c8a18ed4db89e`
- **Runs:** `CL_rsv_s2`, `CL_rsv_rev_s0`, `CL_rsv_s0`, and mixed-rank `CL_rsv_het_r32_s0` (Arm 4)
- **Evidence:** the four downloaded HF JSONs under `/tmp/tmt3_swarm_wt/s1-02-hf/`; their raw-file SHA-256 values are below.

## Evidence identity

The first three hashes match the corresponding JSON rows in `docs/p5-o1-reserve-het_results.md` (lines 107–119 at the anchor); the Arm 4 hash matches its Arm 4 artifact row (line 186). These hashes identify the bytes inspected for this reconciliation.

| Run | JSON SHA-256 |
|---|---|
| `CL_rsv_s2` | `3c83c3fe614a9446b693c90c9da282e6ac01cac14dbdcd48376056423d61fcf4` |
| `CL_rsv_rev_s0` | `4cb38491b0c68e4334560aa779f892f158a2789a9089efdf95f98f002e8afc2e` |
| `CL_rsv_s0` | `c84c8a99fcd9f45dd16e89b1c5970181fe4f39b72dee0018ee008827ef2a4d07` |
| `CL_rsv_het_r32_s0` | `cb7c2d0445ebcbc3ac21f883301a55a13ea2026e7042d991e39213ba151d9c62` |

## Verdict summary

| # | Original anomaly | Resolved status | Evidence-backed resolution |
|---|---|---|---|
| (a) | `T1` drop `−0.052..−0.054 bpb` | **`RESOLVED: SLICE_OFFSET_CONFOUND_PLUS_REAL_ARM_DIFFERENCE`** | Old and new evaluation windows differ (`120000 → 128000`, stride `33333 → 36000`). The middle 20,000-byte slice starts at byte 36,000, routes to slot 3, and carries a measured 0.5908–0.6039 bpb penalty in reserve arms. Arm 4's implied slot-0 counterfactual penalty is `0.654804`. Do not attribute the entire cross-arm aggregate difference to training. |
| (b) | `BWT_unp` `+0.0657` / `+0.0671` | **`RESOLVED: ONE_SLICE_ROUTING_PENALTY`** | Exact derived values are `0.06571762422004108` (`s2`), `0.06710360617435862` (`s0`), and `0.07275595850673582` (Arm 4). One of three final T1 slices routes to slot 3; the other two route to slot 0. Majority-pinned T1 BWT is zero. Reverse-order BWT is zero because T1 is the final task. |
| (c1) | `ce_v1_legacy` duplicated/overlapped v2 | **`RESOLVED: EXACT_DUPLICATE_REMOVED`** | For each of `s2`, reverse `s0`, and forward `s0`, all `24/24` legacy entries have `legacy_overlap` and exactly match primary v2 `bpb`, `se_bpb`, and `routed_expert`. Arm 4 has no legacy field. The pass was removed in `4b18cf2`; there are zero `ce_v1_legacy` references under `src/` and `tools/` at the anchor. |
| (c2) | all arms display `FW_RET = 1.3850` | **`RESOLVED: ROUNDING_COINCIDENCE_WITH_NEAR_MATCHED_S0_REPLAY`** | Full-precision values are shown below. Forward/reverse seed-0 values are near-identical at corresponding chronological replay stages but not bit-equal; seed 2 rounds to the same four decimals. Arm 4 is `1.384967834299956`. Training source routing sends `fw_replay` and `synth` only to slot 1. |
| (d) | Reserve arms take `2913.6–3021.8 s` | **`RESOLVED: LEGACY_PASS_REMOVAL_AND_EVAL_OVERHEAD_RESIDUAL`** | JSONs contain exact training-stage durations. Only Arm 4 includes `evaluation.stages`; for the other arms elapsed minus training is an inseparable evaluation-plus-overhead residual. Arm 4's measured evaluation is `1642.3767698299998 s`, leaving `38.6860942170003 s` after training and evaluation. |

## (a) T1 drop and slice-offset confound

The historical comparisons are not on the same evaluation windows. The frozen/reference runs used a `120000`-byte cap and stride `33333`; the reserve arms use `128000` and stride `36000`. Their three scored windows therefore start at `0`, `33333`, `66666` versus `0`, `36000`, `72000`. The T0 T1 score moves from `1.9794` at 120k to `1.993458624470561` at 128k, a `+0.0141` bpb harder surface. That is a confound in the old-versus-new aggregate comparison.

At 128k, the 20,000-byte slice beginning at byte `36000` contains the RST prose called out in the results document (line 65). Its prefix routes to slot 3 despite being T1. The reserve JSON values show this middle-slice slot-3 score:

| Run | `after_T3` T1 slice slots | Middle slice, slot 3 bpb | Slot-0 reference bpb | Penalty |
|---|---|---:|---:|---:|
| `CL_rsv_s2` | `[0, 3, 0]` | `1.7816553589073159` | `1.1901967409269456` | `0.5914586179803703` |
| `CL_rsv_s0` | `[0, 3, 0]` | `1.7919882470193764` | `1.188055791450149` | `0.6039324555692274` |
| Arm 4 (`CL_rsv_het_r32_s0`) | `[0, 3, 0]` | `1.7920118679989387` | `1.1372082414383156` | `0.6548036265606231` |

For the forward uniform-rank arms, the exact slot-0 reference is the middle slice's `after_T1` value. The reserve-arm middle-slice penalty is approximately `0.5908–0.6039` bpb (the two forward runs above give `0.5914586179803703` and `0.6039324555692274`; the range also includes the frozen comparison cited in the tracked results). The reverse arm is different: T1 is its final task and lives in slot 3; its final T1 middle slice routes to slot 0, not slot 3. Its per-query slots at final `after_T1` are `[3,0,3]`. This is the same slice-specific route collision with the roles reversed, so it is not incorrectly folded into the forward slot-3 penalty range. Arm 4's slot-3 score is `1.7920118679989387`, versus majority slot-0 `1.1372082414383156`, giving `0.6548036265606231` bpb.

The aggregate T1 measurements remain `1.2534022520811627` (`s2`), `1.2598801915086033` (`s0`), `1.2623839087196467` (reverse `s0`), and `1.215110955866742` (Arm 4). Arm 4 is `0.0447692356418613` bpb below uniform-reserve `s0` and `0.032797044133258` above joint `1.182313`. These are observed arm-level scores. Window offsets and the one routed slice prevent assigning the full `−0.052..−0.054` historical difference to slot isolation alone.

Matched rima FP32 deltas from the results document are `−0.000969` forced at 120k, `−0.000841` forced at 128k, and `+0.000537` unpinned at 128k (reserve s0 minus frozen s0). The matched measurements support the interpretation that most of the headline change was an evaluation-window effect; the full arm values still include training and routing differences.

## (b) Exact unpinned BWT and routing trajectory

Each list below is `slot_counts` in slot order `[0,1,2,3]`. This makes the reserved-slot transient visible: after T1, T2 evaluation selects slot 1; once T2 is trained, T2 evaluation selects slot 2 and remains there. Evaluation can select reserved slot 1 even though task training excludes it.

| Run | after T1: T1 / T2 / T3 | after T2: T1 / T2 / T3 | after T3: T1 / T2 / T3 |
|---|---|---|---|
| `CL_rsv_s2` | `[3,0,0,0]` / `[0,3,0,0]` / `[3,0,0,0]` | `[3,0,0,0]` / `[0,0,3,0]` / `[3,0,0,0]` | `[2,0,0,1]` / `[0,0,3,0]` / `[0,0,0,3]` |
| `CL_rsv_s0` | `[3,0,0,0]` / `[0,3,0,0]` / `[3,0,0,0]` | `[3,0,0,0]` / `[0,0,3,0]` / `[3,0,0,0]` | `[2,0,0,1]` / `[0,0,3,0]` / `[0,0,0,3]` |
| `CL_rsv_rev_s0` | `[1,0,0,2]` / `[0,0,3,0]` / `[3,0,0,0]` | `[3,0,0,0]` / `[0,0,3,0]` / `[3,0,0,0]` | `[3,0,0,0]` / `[0,3,0,0]` / `[3,0,0,0]` |
| `CL_rsv_het_r32_s0` | `[3,0,0,0]` / `[0,3,0,0]` / `[3,0,0,0]` | `[3,0,0,0]` / `[0,0,3,0]` / `[3,0,0,0]` | `[2,0,0,1]` / `[0,0,3,0]` / `[0,0,0,3]` |

The reverse run's `after_T1` is the final training checkpoint, as specified by its `task_order = [T3,T2,T1]`. Its final label is `after_T1`, not `after_T3`. Exact derived values are:

| Run | Final T1 `per_query` slots | Final T1 `per_query` bpb values, slice order |
|---|---|---|
| `CL_rsv_s2` (`after_T3`) | `[0,3,0]` | `[1.385336454310166, 1.7816553589073159, 1.1846735610063768]` |
| `CL_rsv_s0` (`after_T3`) | `[0,3,0]` | `[1.3960663118941403, 1.7919882470193764, 1.1955184711815205]` |
| `CL_rsv_rev_s0` (`after_T1`) | `[3,0,3]` | `[1.3957402359774616, 1.7898700550060873, 1.192328774493096]` |
| Arm 4 (`after_T3`) | `[0,3,0]` | `[1.3540017913894185, 1.7920118679989387, 1.1541228347724914]` |

The following `RETAIN_unp` values agree with the JSON field `derived.unpinned_per_query.per_task_BWT_unpinned` for each task:

| Run | `RETAIN_unp` T1 / T2 / T3 | `BWT_unpinned` | `BWT_majority` |
|---|---|---:|---:|
| `CL_rsv_s2` | `0.19715287266012327 / 0.0 / 0.0` | `0.06571762422004108` | `0.0` |
| `CL_rsv_s0` | `0.20131081852307586 / 0.0 / 0.0` | `0.06710360617435862` | `0.0` |
| `CL_rsv_rev_s0` | `0.0 / 0.0 / 0.0` | `0.0` | `0.0` |
| `CL_rsv_het_r32_s0` | `0.21826787552020743 / 0.0 / 0.0` | `0.07275595850673582` | `0.0` |

The arithmetic is exact from the JSON-derived values: for example, `s2` has T1 unpinned bpb `1.450555124741286` after T3 and `1.2534022520811627` after T1, so `RETAIN_unp(T1) = 0.19715287266012327`; division by three tasks gives `0.06571762422004108`. The T1 mean uses two slot-0 windows and one slot-3 window. Its pinned majority score remains on slot 0, which explains `BWT_majority = 0.0`. In reverse order, T1 is final and thus has zero retention by definition; no later stage changes its score.

Arm 4 makes the slice effect concrete: the unpinned T1 bpb after T3 is `1.4333788313869493`; its slice bpb values are `1.3540017913894185` (slot 0), `1.7920118679989387` (slot 3), and `1.1541228347724914` (slot 0). The slot-0 majority bpb is `1.215110955866742`.

## (c1) `ce_v1_legacy` was a duplicate and is gone

The raw JSONs contain four evaluation points times six CE sets for each original run. Every legacy entry uses `ce_slice_mode = 'legacy_overlap'`. Exact comparisons against the primary v2 result for the same stage and set give:

| Run | Exact triples (`bpb`, `se_bpb`, `routed_expert`) | Mismatch count |
|---|---:|---:|
| `CL_rsv_s2` | `24 / 24` | 0 |
| `CL_rsv_rev_s0` | `24 / 24` | 0 |
| `CL_rsv_s0` | `24 / 24` | 0 |
| Arm 4 | field absent | — |

Thus this is observed equality of all 72 entries, not merely similar rounded values. Arm 4 has no `ce_v1_legacy` field. Commit `4b18cf2` is titled `fix(p5-o1): record eval timing and remove legacy pass`; it deletes the secondary pass and both call sites. A repository search at `90d1e1b9` finds zero `ce_v1_legacy` references in `src/` or `tools/`.

## (c2) FW_RET and synth values at full Python precision

Each cell is the JSON float's Python `repr()` value. FW_RET is a routed metric; T0 is the pre-training baseline on slot 0, and each post-stage evaluation routes FW_RET to slot 1. `source_routing.fw_replay` and `.synth` in all training stages contain nonzero counts only at slot index 1.

| Run | Metric | T0 | after_T1 | after_T2 | after_T3 |
|---|---|---:|---:|---:|---:|
| `CL_rsv_s2` | FW_RET bpb | `1.3919244849518326` | `1.394543699178429` | `1.3877418595945` | `1.384972331217105` |
| `CL_rsv_s2` | FW_RET se_bpb | `0.024503550759146425` | `0.023416574726130936` | `0.023474144004661416` | `0.023365272198849395` |
| `CL_rsv_s2` | synth_fact_eval bpb | `6.8049207773954725` | `5.80149572647985` | `5.728687261094619` | `5.917651047589475` |
| `CL_rsv_rev_s0` | FW_RET bpb | `1.3919244849518326` | `1.384972514489314` | `1.387540807944803` | `1.3933406549968241` |
| `CL_rsv_rev_s0` | FW_RET se_bpb | `0.024503550759146425` | `0.023783788453145372` | `0.0234260167196352` | `0.02305284418517422` |
| `CL_rsv_rev_s0` | synth_fact_eval bpb | `6.8049207773954725` | `5.769742826361102` | `5.8791637007712545` | `5.803993050403927` |
| `CL_rsv_s0` | FW_RET bpb | `1.3919244849518326` | `1.3933377458031961` | `1.3875420159086762` | `1.384973321658668` |
| `CL_rsv_s0` | FW_RET se_bpb | `0.024503550759146425` | `0.023052480795922127` | `0.023421152268301517` | `0.02378558870747309` |
| `CL_rsv_s0` | synth_fact_eval bpb | `6.8049207773954725` | `5.803808802896498` | `5.87933307712813` | `5.769516890828747` |
| Arm 4 | FW_RET bpb | `1.3919244849518326` | `1.3933394536639252` | `1.3875383330210778` | `1.384967834299956` |
| Arm 4 | FW_RET se_bpb | `0.024503550759146425` | `0.023051238480293824` | `0.02342540137135478` | `0.023781727444900116` |
| Arm 4 | synth_fact_eval bpb | `6.8049207773954725` | `5.803810995970233` | `5.8794973288733745` | `5.769642537451404` |

Forward and reverse seed-0 are near matches when compared in chronological replay order: T0 is exactly equal; post-stage FW_RET values differ by only about `8.1e-7` to `2.9e-6`, while corresponding synth values differ by about `1.7e-4` to `2.3e-4`. They are not exact float equality. Seed 2's final `1.384972331217105` and seed 0's final `1.384973321658668` also differ, despite all rounding to `1.3850`. Arm 4 is `1.384967834299956`. The displayed match is therefore four-decimal rounding plus near-matched replay behavior, not evidence of a shared cached output. `synth_fact_eval` follows the same broad seed-0 chronological pattern but does not match exactly; Arm 4 also differs slightly from uniform-rank s0.

## (d) Wall-time accounting and remaining bottlenecks

The JSON field `elapsed_seconds` is the internal wall clock; training stage durations are `training.stages.*.elapsed_s`. Only Arm 4 has `evaluation.stages`, explicitly covering T0 and each actual stage-end evaluation. Exact values:

| Run | `elapsed_seconds` | training T1 / T2 / T3 | `training.elapsed_s` | evaluation T0 / after T1 / after T2 / after T3 | residual after training and recorded eval |
|---|---:|---|---:|---|---:|
| `CL_rsv_s2` | `3021.773440416` | `296.865135539 / 228.62520306099987 / 228.01075038100043` | `753.5010889810003` | absent | `2268.272351435` (evaluation + overhead; no stage eval field) |
| `CL_rsv_rev_s0` | `2919.8141673259997` | `229.13725490100023 / 228.30516180300037 / 235.33706436400007` | `692.7794810680007` | absent | `2227.034686257999` (evaluation + overhead; no stage eval field) |
| `CL_rsv_s0` | `2913.6275258299993` | `235.10814074099926 / 227.3749576329992 / 227.60976551299973` | `690.0928638869982` | absent | `2223.534661943001` (evaluation + overhead; no stage eval field) |
| `CL_rsv_het_r32_s0` | `2622.1219575590003` | `367.116057897 / 285.0548372840001 / 288.8881983319998` | `941.0590935129999` | `408.558986641 / 420.58355029999984 / 400.89318579300016 / 412.3410470959998` | `38.6860942170003` |

For Arm 4, evaluation sums to `1642.3767698299998 s`; training plus evaluation is `2583.4358633429997 s`. This is consistent with the rounded accounting in `docs/phase5_overhead_and_scaling_plan.md` lines 49–60. The three earlier p5-o1 JSONs do not have `evaluation.stages`, so their large residuals cannot be called pure evaluation time. Their schema does establish training duration, but there is no per-evaluation-stage timer to split the remainder.

Known post-`#44–#47` work and accounting context in the anchor plan:

- `d89d406` (PR #44 merge, containing `34f4f6f`): bundle hash deduplication, reducing repeated digest work in artifact packaging.
- `be219bf`: `ArmLogprobs._token_tensor` cache, reusing token tensors for repeated CE windows.
- `3d7d072`: packed mixed-rank `delta_for_target` path; Arm 4 still spends more T2/T3 training time than uniform rank despite those stages being rank 16. Existing plan notes that grouped projection work can remain for unmatched routes and has no isolated kernel profile, so its individual contribution is unknown.
- `90d1e1b`: `t0_cache.py` integration and recorded evaluation-stage timings. It makes Arm 4's evaluation/residual split observable; it does not retroactively add `evaluation.stages` to the three prior JSONs.

The measured Arm 4 residual is only `38.6860942170003 s` after the recorded training and evaluation stages. Setup, stream/freeze/lock accounting, metrics, artifact assembly and other un-timed operations may occupy residual time. The old `~650–830 s` claim treated the difference between separate runs as added evaluation; the available evidence now shows the measured shape of Arm 4 and leaves the three old runs' eval/overhead mixture unresolved at sub-stage granularity.

## Line references updated from the 2026-12-28 draft

The prior draft's references target `243cffe9`; source locations below target the requested `90d1e1b9` anchor. Result and plan document references are also given at the anchor. The duplicate-pass locations disappeared in `4b18cf2`.

| Topic | Draft at `243cffe9` | Anchor at `90d1e1b9` |
|---|---|---|
| Legacy pass implementation and T0/stage call sites | `tools/run_phase35_upcycle.py:2167–2240`, `:3233–3237`, `:3619–3623` | Removed by `4b18cf2`; zero `ce_v1_legacy` refs in `src/` and `tools/`. |
| Unpinned recording and derived BWT | `tools/run_phase35_upcycle.py:1922–1954`, `:2115–2163` | `:2150` (`_record_unpinned_eval_point`), `:2349` (`_add_unpinned_derived`). |
| Per-query and majority routing | `tools/run_phase35_upcycle.py:1750–1791`; `tools/run_phase4b_moe.py:1385–1417,1496–1520` | `tools/run_phase35_upcycle.py:1667` wrapper, `:2150` caller; `tools/run_phase4b_moe.py` line positions should be read at the anchor before quoting individual subranges. |
| Replay slot/task mask | `src/tmt3/moe/router.py:451–485` | `src/tmt3/moe/router.py:419–501`; replay source tuple at `:93`. |
| Training and elapsed fields | `tools/run_phase35_upcycle.py:3837–3853,3597–3598,3865` | `:4083` training elapsed, `:4107` evaluation total, `:4112` internal elapsed; per-stage eval report at `:3846`. |
| CE slice splitting | `src/tmt3/eval/ce_ruler.py:402–432` | `:466` span splitter and `:512` `_split_slices`; legacy constant is at `:89`. |
| Results tables / slice finding / Arm 4 timing | draft citations `docs/p5-o1-reserve-het_results.md:43–65,68–71` | Same anchor document: `:43–68`, `:139–163`; timing plan `docs/phase5_overhead_and_scaling_plan.md:49–60`. |

## Recommendation

No retrain is needed to resolve these four anomalies. The available JSONs settle the score, routing, duplicate-pass, replay-slot and Arm 4 timing questions. Preserve the slice-offset qualification in any comparison, and use the Arm 4 timing instrumentation for future attribution; additional runs are not required for this report.
