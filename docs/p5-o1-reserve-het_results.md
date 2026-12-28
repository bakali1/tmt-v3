# `p5-o1-stage1-run` Results — Paid T4 Preflight Gate & `--reserve-replay-slot` Validation

- **Branch:** `wip/p5-o1-reserve-het`, rebased onto `origin/main @ f205eab3c02e4113527ba6bba5f8f4784b1340c0` (PR #35)
- **Experiment Code SHA:** original run code `f2eb1d7cb52b4479d1afaa4e11aa841b4d3f1883` (rebased implementation commit `e56fea9`; driver: original `504b3a1aa187e0812de69c1d73e5d1a238c690c1`)
- **Immutable Anchor:** `phase3-window-final-step061035.npz` (`595,332,396` B, `sha256: 3003b015c73cc62e341d6933c1570c504f31b6ffa05cf34b19a9f2675e09dd7f`)
- **HF Scratch Prefix:** `bakali1/p4b-verify-scratch/phase5_o1_reserve_het/` (zero writes to `bakali1/tmt3-check-points`)
- **Config (all executed arms):** `cl_eval`, `B2_PROTO`, `split_layer=6`, `sim_threshold=0.20`, `--centered-l6-proto --proto-mean-source cl_train`, `--freeze-locked-slots --reserve-replay-slot --exclude-replay-slots-from-freeze`, `steps_per_task=600`, `batch_size=8`, `grad_accum=1`, `max_eval_bytes=128000`, `fp16-amp`, `torch.compile(mode="default")`, `rank=16`, `alpha=32.0` (`4,177,920 / 49,362,560 = 8.46%` core, ADR-0027 `PASS`).

---

## Budget, Timebox & VM Stop Proof

| Field | Value |
|---|---|
| `T0` / New-GPU Cutoff / Hard GPU Stop / Closeout | `17:39:23Z` / `20:39:23Z` / `21:39:23Z` / `22:09:23Z` (2026-12-27) |
| Supervisor | `p5-o1-driver.service` on `agroaudit` (`Linger=yes`, session `p5-o1-t4`, Tesla T4 Standard, `1.32 CU/hr`) |
| Start → Settled Balance | **`210.46 CU` → `207.05 CU`** (settled at `20:29:07Z` and re-verified at `20:32:42Z`) |
| Total Spend / Cap / Watchdog | **`3.41 CU` / `4.20 CU` cap / `4.00 CU` watchdog** (`0.59 CU` below watchdog, `0.79 CU` below cap) |
| Stop Verification | **`STOP_VERIFIED` on `archlinux` (`20:29:07Z` & `20:32:42Z`)**: `Usage rate: 0.00/hr`, `Active assignments: 0`, `No active sessions`, `0` active matching `systemd --user` units. *(`agroaudit` T3 relay was transiently `unreachable` at closeout; local `colab` queries confirmed shared account stopped & settled.)* |
| Arm 4 (`CL_rsv_het_r32_s0`) | **Cleanly skipped by per-arm safety gate**: remaining cap after Arm 3 was `~0.79 CU < 1.10 CU` required headroom (and arm duration `~49m` exceeded margin to `4.00 CU` watchdog). `r=32,16,16,16` T4 compile/grad/Adam gate **already PASSED** in Step 0 (`verify_t4.py`), ready as a `~1.1 CU` standalone follow-up. |

---

## Step 0 — Paid T4 Preflight Gate (`tools/verify_t4.py`, `~0.11 CU`)

Run on `Tesla T4` (`torch 2.14.1+cu130`, `BASE_SUBSTRATE`, `split_layer=6`, `fp16-amp`):

| Case | `ranks` / `alphas` | `qkv_o` grads (`none`/`zero`) | `mlp` grads (`none`/`zero`) | Adam nz & weight delta nz | `overflow_skips` | Result |
|---|---|---:|---:|---:|---:|---|
| `full_fp16_compile_default_r16` | `[16,16,16,16]` / `[32,32,32,32]` | **`48/48`** (`0`/`0`) | **`36/36`** (`0`/`0`) | `48/48` `qkv_o`, `36/36` `mlp` | `0` | **`PASS`** |
| `full_fp16_compile_default_mixed` (`_r32` after s0 step 3; `_r16` after s1 step 6) | `[32,16,16,16]` / `[64,32,32,32]` | **`48/48`** `_r32`, **`48/48`** `_r16` (`0`/`0`) | **`36/36`** `_r32`, **`36/36`** `_r16` (`0`/`0`) | **`96/96`** `qkv_o`, **`72/72`** `mlp` | `0` | **`PASS`** |
| `tiny_fp16_compile_fullgraph` (`fullgraph=True`) | tiny | — | — | — | — | **`PASS`** (`loss=5.5463`) |
| `full_fp16_compile_fullgraph` (`fullgraph=True`) | full | — | — | — | — | **`PASS`** (`loss=5.5687`) |

*(Note: on `BASE_SUBSTRATE` `n_layers=12, split_layer=6`, there are `6` upper blocks × `4` `qkv_q/k/v/o` × `2` (`_A/_B`) = `48` `qkv_o` tensors and `6 × 3 × 2 = 36` `gate/up/down` tensors per rank group; `0` `grad is None` across all tensors. Local CPU smoke `verify_t4.py --cpu-smoke` passed prior to VM launch.)*

---

## Arm Results (`v2` Disjoint CE, `max_eval_bytes=128000`, `3 × 20,000 B` Slices)

### 1. Final-Stage Comparison vs `B1`, `B3`, `CL_frozen_s0`, `joint_4x_s0`

| Arm | Order | `elapsed_s` | Frozen | Final `synth` / `fw` skips | `BWT_maj` / `BWT_unp` (`Δ_pin`) | `T1` | `T2` | `T3` | `FW_RET` | `SYNTH` | `probes` (`fw_slot`) | `shift` (`fw_slot`) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1` `CL_frozen_s2` (ref, `120k`) | `T1,T2,T3` | 2111.8 | `[0,1,3]` | `451` / `1,115` (`T3`) | `+0.0260` / `+0.0260` (`0.0`) | `1.3057` | `1.5235` | `1.4896` | `1.3857` | `5.8501` | `1.3189` (`1.2794`) | `1.3288` (`1.3020`) |
| **`CL_rsv_s2`** | `T1,T2,T3` | 3021.8 | **`[0,2,3]`** | **`0` / `0`** (`T3`) | **`0.0000`** / `+0.0657` (`+0.0657`) | **`1.2534 ± 0.0660`** | **`1.4290 ± 0.0486`** | **`1.4826 ± 0.0539`** | **`1.3850 ± 0.0234`** | `5.9177 ± 0.0587` | `1.3242` (**`1.2711`**) | `1.3397` (`1.3022`) |
| `B3` `CL_frozen_rev_s0` (ref, `120k`) | `T3,T2,T1` | — | `[0,1,2]` | `499` / `1,177` (`T1`) | `0.0000` / `0.0000` (`0.0`) | `1.3164` | `1.4269` | `1.4916` | `1.3953` | `6.2168` | `1.3112` (`1.2887`) | `1.3250` (`1.3102`) |
| **`CL_rsv_rev_s0`** | `T3,T2,T1` | 2919.8 | **`[0,2,3]`** | **`0` / `0`** (`T1`) | **`0.0000` / `0.0000` (`0.0`)** | **`1.2624 ± 0.0667`** | `1.4308 ± 0.0483` | `1.4839 ± 0.0519` | **`1.3850 ± 0.0238`** | **`5.7697 ± 0.0641`** | `1.3350` (**`1.2673`**) | `1.3506` (**`1.2952`**) |
| `CL_frozen_s0` (ref, `120k`) | `T1,T2,T3` | 2285.0 | `[0,2,3]` | `0` / `120` (`T3`) | `0.0000` / `0.0000` (`0.0`) | `1.3143` | `1.4240` | `1.4901` | `1.3808` | `5.8429` | `1.3240` (`1.2754`) | `1.3327` (`1.2984`) |
| **`CL_rsv_s0`** | `T1,T2,T3` | 2913.6 | **`[0,2,3]`** | **`0` / `0`** (`T3`) | **`0.0000`** / `+0.0671` (`+0.0671`) | **`1.2599 ± 0.0681`** | `1.4306 ± 0.0481` | `1.4837 ± 0.0547` | `1.3850 ± 0.0238` | **`5.7695 ± 0.0641`** | `1.3346` (**`1.2673`**) | `1.3471` (**`1.2952`**) |
| `joint_4x_s0` (ref, `120k`) | interleaved | 1347.1 | — | — | `-0.0317` / — | `1.2404` | `1.4310` | `1.4831` | `1.4015` | `5.8393` | `1.2734` | `1.2959` |

*(Stability across all 3 arms: `status=COMPLETED`, `graph_breaks=0`, `recompiles=0`, `overflow_skips=0`, `skipped_steps=0`, `dropped_fraction=0.0`, `peak_vram_mib=1509.81`, `all_locked_steps_total=0`, frozen `max_abs_diff=0.0` / `all_bit_equal=true` at every stage check.)*

### 2. Per-Stage `source_routing`, `T2_eval` Slot Check & Unpinned Routing

| Arm | Stage 1 (`task` / `fw` / `synth`) | Stage 2 (`task` / `fw` / `synth`) | Stage 3 (`task` / `fw` / `synth`) | Stage 3 `task` skips | Final `slot_counts` (unpinned `prefix_len=1024`) |
|---|---|---|---|---:|---|
| `CL_rsv_s2` (`T1,T2,T3`) | `T1`: `[3100,0,0,0]` / `[0,1230,0,0]` / `[0,470,0,0]` | `T2`: `[15,0,3141,0]` / `[0,1191,0,0]` / `[0,453,0,0]` | `T3`: `[20,0,167,2881]` / `[0,1281,0,0]` / `[0,451,0,0]` | `187` (`20→s0, 167→s2`) | `T1:{0:2,3:1}` (`pur=0.667`, `bpb_unp=1.4506`), **`T2:{2:3}` (`s1=0`)**, `T3:{3:3}`, `fw:{1:3}`, `probes:{3:6}`, `shift:{3:3}`, `synth:{1:256}` |
| `CL_rsv_rev_s0` (`T3,T2,T1`) | `T3`: `[3127,0,0,0]` / `[0,1196,0,0]` / `[0,477,0,0]` | `T2`: `[25,0,3077,0]` / `[0,1229,0,0]` / `[0,469,0,0]` | `T1`: `[6,0,20,3096]` / `[0,1179,0,0]` / `[0,499,0,0]` | `26` (`6→s0, 20→s2`) | `T1:{0:1,3:2}` (`pur=0.667`, `bpb_unp=1.4593`), **`T2:{2:3}` (`s1=0`)**, `T3:{0:3}`, `fw:{1:3}`, `probes:{0:6}`, `shift:{0:3}`, `synth:{1:256}` |
| `CL_rsv_s0` (`T1,T2,T3`) | `T1`: `[3127,0,0,0]` / `[0,1196,0,0]` / `[0,477,0,0]` | `T2`: `[16,0,3086,0]` / `[0,1229,0,0]` / `[0,469,0,0]` | `T3`: `[23,0,184,2915]` / `[0,1179,0,0]` / `[0,499,0,0]` | `207` (`23→s0, 184→s2`) | `T1:{0:2,3:1}` (`pur=0.667`, `bpb_unp=1.4612`), **`T2:{2:3}` (`s1=0`)**, `T3:{3:3}`, `fw:{1:3}`, `probes:{3:6}`, `shift:{3:3}`, `synth:{1:256}` |

### 3. Slice #1 Routing Finding and Matched FP32 Checks

- At `max_eval_bytes=128000`, T1 slice #1 starts at byte **36,000**. Its opening RST prose is `doing a ``close``). Your socket is likely to hang.` In the frozen arm and all three reserve-replay arms, this slice routes to T3. The slice-level T1 penalty is **0.5908–0.6039 bpb**. This is an observed routing/score association; it does not establish that the route alone caused the full-run T1 differences.
- Broader prefix check: **0 of 48** sampled disjoint T1 prefixes per adapter routed to T3. The evidence points to an isolated slice-specific route in this check, not a broad prefix-routing pattern. The sample is limited to these 48 prefixes and adapters.
- Matched rima FP32 T1 deltas (reserve s0 minus frozen s0) were **−0.000969** forced at 120k, **−0.000841** forced at 128k and **+0.000537** unpinned at 128k. Moving the evaluation windows accounts for nearly all of the apparent −0.0544 gain.
- The 72 paired CE values were identical at 128k. Both rulers chose the same three disjoint windows. The duplicate pass was removed. New runs record the bound in `eval_max_bytes` and wall seconds in `evaluation.stages`, including T0. Copied stages record zero.

#### Chronological replay-slot check (seed 0)

FW_RET used slot 1 after each training stage. Columns follow training time, so the reverse run ends at after_T1.

| Order and metric | T0 | Stage 1 | Stage 2 | Stage 3 |
|---|---:|---:|---:|---:|
| T1,T2,T3 FW_RET | 1.391924 | 1.393338 | 1.387542 | 1.384973 |
| T3,T2,T1 FW_RET | 1.391924 | 1.393341 | 1.387541 | 1.384973 |
| T1,T2,T3 SYNTH | 6.804921 | 5.803809 | 5.879333 | 5.7695 |
| T3,T2,T1 SYNTH | 6.804921 | 5.803993 | 5.879164 | 5.7697 |

#### Matched joint reference on rima (FP32, 128k)

All three saved joint adapters have a single expert. Forced and routed scoring both use slot 0. The same 1,024-byte prefixes and 20,000 scored bytes per slice were used at offsets 0, 36,000 and 72,000.

| Joint seed | T1 | T2 | T3 | FW_RET |
|---|---:|---:|---:|---:|
| 0 | 1.1823 | 1.4448 | 1.4750 | 1.4062 |
| 1 | 1.1867 | 1.4406 | 1.4742 | 1.4070 |
| 2 | 1.1855 | 1.4404 | 1.4793 | 1.4069 |

The matched forced T1 gap at seed 0 is about +0.0776 bpb (reserve 1.2599 vs joint 1.1823). The historical joint score 1.2404 used 120k.

- **Cross-run note (`128k` vs `120k`):** Historical `adr0006`/`B1`/`B3` runs used `max_eval_bytes=120000` (`stride=33333`). On `T0`, `128k` scored: `T1_eval=1.9935` (`+0.0141` vs `1.9794` at `120k`), `T2_eval=1.6425`, `T3_eval=1.7044`, `fw_retain_eval=1.3919`, `synth_fact_eval=6.8049`, `probes_eval=1.2852`, `probes_eval_shift=1.3078`. `ACQUIRE.T1` was **`-0.7311` to `-0.7401`** in these runs. These cross-run values are retained as historical measurements; the byte-budget offset and slice-specific route above prevent treating the comparison alone as causal evidence for a slot-isolation gain.

### 4. Key Takeaways
1. **Observed reserve-replay results (3/3 arms):** `frozen=[0,2,3]`, `0` `synth`/`fw_replay` skips (eliminating `451` / `499` `synth` skips and `1,115` / `1,177` `fw_replay` skips), `T2_eval` routes 3/3 to `s2` (`s1=0`), `BWT_maj=0.0000`, `CL_rsv_s2` `T2` is **−0.0945 bpb** vs `CL_frozen_s2` (`1.5235→1.4290`), and `CL_rsv_rev_s0` `SYNTH` is **−0.4471 bpb** vs `CL_frozen_rev_s0` (`6.2168→5.7697`). These are measured arm comparisons; the isolated T1 slice finding above limits causal attribution from aggregate comparisons.
2. **Task-order invariance to `<0.003 bpb` (`seed=0`):** `CL_rsv_s0` vs `CL_rsv_rev_s0` match within `0.0025` (`T1`), `0.0002` (`T2`), `0.0002` (`T3`), `0.000001` (`FW_RET`), and `0.0002` (`SYNTH`).
3. **Measured T1 comparison at `r=16` (`8.46%` ADR-0027):** `CL_rsv_s0` has `T1=1.2599`, `CL_frozen_s0` has `1.3143` (difference **`−0.0544`**), and `joint_4x_s0` has `1.2404`. These are arm-level observations; the slice-specific route means they do not isolate task-slot isolation as the cause.
4. **Open diagnostic for Phase 6:** Under `128k` slices, `1/3` `T1_eval` slice routes to the `T3` slot (`purity=0.667`, `BWT_unp=+0.0657/+0.0671` forward; `0.0000` reverse since `T1` is final), and `probes`/`shift` route `100%` to the `T3` slot (`fw_slot` remains `0.053–0.068 bpb` better).

---

## HF Artifact & SHA-256 Verification (`bakali1/p4b-verify-scratch/phase5_o1_reserve_het/`)

All 15 uploaded files (`3 arms × 5`: `<arm>.json`, `<arm>.log`, `adapter.npz`, `config.json`, `manifest.json`) verified after re-download (`manifest.json` internal checks `man_ok=True` on all bundles):

| Arm | `prereg_hash` | File | Bytes | SHA-256 |
|---|---|---|---:|---|
| `CL_rsv_s2` | `e840d034984638b6371d4fbb8203f342eb1363e3caa80b0e9e25fd441a160ba1` | `CL_rsv_s2.json` | 1,031,097 | `3c83c3fe614a9446b693c90c9da282e6ac01cac14dbdcd48376056423d61fcf4` |
| `CL_rsv_s2` | — | `adapter.npz` | 16,748,566 | `a7cdd06dc4db5ac1bb482bd00426391b6a7f00965b8f120d89e72f39b3973c97` |
| `CL_rsv_s2` | — | `config.json` | 822 | `1689ef939675941587efea54377445462ac0560fea87f7da097c156feddf7d09` |
| `CL_rsv_s2` | — | `manifest.json` | 366 | `467130cc17f7f1d925930123afffb5fd02c96f96798f2a896c5fbad18a1666da` |
| `CL_rsv_rev_s0` | `6b9afea08605789a059aaae887cdff548b212f70d6416555dab661e02564f483` | `CL_rsv_rev_s0.json` | 1,033,343 | `4cb38491b0c68e4334560aa779f892f158a2789a9089efdf95f98f002e8afc2e` |
| `CL_rsv_rev_s0` | — | `adapter.npz` | 16,748,566 | `42577e7f9ceaef73e52584b7637b0e289de0b92ad61344548c7e20a114fbb692` |
| `CL_rsv_rev_s0` | — | `config.json` | 822 | `796f8f1b97998c2a8de763b1f23668ef4de96f62e0f51278cbe681a8de7dbf58` |
| `CL_rsv_rev_s0` | — | `manifest.json` | 366 | `12cddefb981bf53c35eeda435f5be30e985eee823d4b846dd973bef3567107fe` |
| `CL_rsv_s0` | `0bed6cc3b84b8ba1c73145fe9c8de77a4d57384778a45ecc61e7b4fea577f165` | `CL_rsv_s0.json` | 1,031,131 | `c84c8a99fcd9f45dd16e89b1c5970181fe4f39b72dee0018ee008827ef2a4d07` |
| `CL_rsv_s0` | — | `adapter.npz` | 16,748,566 | `ace3a5d4b0f9351009bc34ec1b2c65cb9aac63872d64f78c72274cf4d6a0f656` |
| `CL_rsv_s0` | — | `config.json` | 822 | `c62cbe64f517434a32e8dab912bbaa39e28af122dac976d7f1c6db5522c1066d` |
| `CL_rsv_s0` | — | `manifest.json` | 366 | `98d0a795c83722ff4086b24a38ef382eb9929ed2f0df92ec7692af5d74610798` |

---

## `E49` Byte-ID Embedding Drift Note

Carried forward from `docs/p5-prereq-0cu_results.md` on the immutable anchor (`sha256: 3003b015…`, weight-tied `frontend.embedding.weight` / `head.weight`, `[256, 640]`):
- The high-norm collapsed cluster (`>0.90` cosine similarity, core 57-byte clique + bridge `0xd2`, L2 norm mean `4.0812` vs complement `1.6462`) is **not** purely unused-byte drift.
- Active bytes sharing the cluster include printable **`0x7b` (`{`, `125,175` hits in Phase 3.5 — mostly coding)**, **`0x09` (tab, `1,886` hits)**, and **`0x0d` (CR, `34` hits)**.
- Total corpus share stays small (`phase4a`: `0.0061%` main 58 / `0.0164%` union 68; `phase35_data`: `0.2510%` main 58 / `0.2614%` union 68; `probes_128k`: **`0%`**), so it does **not** explain `probes`/`shift` drag, but should be noted for coding-heavy workloads.

## Arm 4 follow-up · 2026-12-28

One isolated Paid T4 run of `CL_rsv_het_r32_s0` from `b6e1162a` used
seed 0, T1 → T2 → T3, 600 steps per task, centered cl_train threshold 0.20,
frozen task slots and replay slot 1 excluded from freezing. The adapter used
5,222,400 parameters (10.58% of 49,362,560). Ranks were 32/16/16/16.
All 3,127 first-stage task assignments went to slot 0.

### Matched 128k evaluation

| bpb | Arm 4 majority | Uniform reserve s0 | Joint 4x s0 |
|---|---:|---:|---:|
| T1 | 1.215111 | 1.259880 | 1.182313 |
| T2 | 1.430632 | 1.430633 | 1.444763 |
| T3 | 1.483718 | 1.483718 | 1.474986 |
| FW_RET | 1.384968 | 1.384973 | 1.406154 |
| SYNTH | 5.769643 | 5.769517 | unavailable |
| Probes | 1.334643 | 1.334629 | unavailable |
| Shift | 1.347090 | 1.347082 | unavailable |

T1 improved by 0.04477 bpb against uniform reserve and remained 0.03280
above joint. Joint was rescored on the MX150 in FP32, while reserve runs
used T4 FP16 AMP. These are single-seed comparisons. Final T2 routed 3/3
to slot 2. BWT majority was 0.000000, unpinned +0.072756, delta +0.072756.

| T1 window start | Unpinned slot | Unpinned bpb | Majority slot 0 bpb |
|---:|---:|---:|---:|
| 0 | 0 | 1.354002 | 1.354002 |
| 36,000 | 3 | 1.792012 | 1.137208 |
| 72,000 | 0 | 1.154123 | 1.154123 |

Each 20,000-byte scored window has a 1,024-byte routing prefix. The middle
RST-prose window still routed to T3. Its slot-0 score is inferred from three
times the equally weighted majority mean minus the two agreeing windows.
The implied penalty is 0.654804 bpb. No extra forced run was performed.

| Stage | Train seconds | Eval seconds |
|---|---:|---:|
| T0 | — | 408.559 |
| T1 | 367.116 | 420.584 |
| T2 | 285.055 | 400.893 |
| T3 | 288.888 | 412.341 |
| Total | 941.059 | 1,642.377 |

Internal elapsed 2,622.122 s, residual 38.686 s. The final frozen set was
[0, 2, 3]. Previously frozen slots checked after T2 and T3 were bit-identical
(max absolute difference 0). Zero synth/FW skips, graph breaks, recompiles,
overflows or skipped steps. The VM terminated at 15:32:49 UTC and the
15:33:42 settlement showed 207.05 → 206.09 CU (0.96 of 1.60 CU), no assignments.

Re-downloaded and SHA-256 verified under
`bakali1/p4b-verify-scratch/phase5_o1_reserve_het/arm4_het_r32_s0/`.

| File | SHA-256 |
|---|---|
| CL_rsv_het_r32_s0.json | `cb7c2d0445ebcbc3ac21f883301a55a13ea2026e7042d991e39213ba151d9c62` |
| adapter.npz | `82ce57b7090e45641943cf12f407aa5bb0ffb0f2d89613a1b3f97f87a9ec5d9f` |
| config.json | `3fef5491fb72a8e2cfb598c63cfde34a8ead41cfb6e34e3c466257e27bd0fa64` |
| manifest.json | `7d385dae4bd468840c633ecb1cf9130198a105b01fe068977baceadff230b14f` |

**Transient T2 routing:** after T1, before T2 training, T2_eval used the
reserved slot 1 (16/16 diagnostic windows and 3/3 unpinned slices). After T2
and after T3 it used slot 2 exclusively. The reservation masks training
assignments and does not prevent evaluation from selecting slot 1.

**Why unpinned BWT rose.** Compared with uniform-rank `CL_rsv_s0` at
128k, the rise from +0.0671 to +0.0728 comes entirely from the improved
slot-0 reference on T1 slice #1 (1.1881 → 1.1372 bpb). The misrouted
slot-3 score stayed at 1.7920. The larger penalty contributes
(1.1881 − 1.1372) / (3 slices × 3 tasks) ≈ +0.0057 to BWT.

**Training cost.** T2 took 57.7 s longer and T3 took 61.3 s longer than
the uniform-rank run, even though both used rank 16. In `experts.py`,
`delta_for_target` computes both projections for each rank group before
masking unmatched routes. Freezing slot 0 in `run_phase35_upcycle.py`
protects its weights but leaves that work in the forward pass. This is a
plausible contributor. No kernel profile isolates its share of the slowdown.
