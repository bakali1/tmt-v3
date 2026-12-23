# Phase 4b T4 launch staging (B0-B3)

Status: RUN - the free-tier seed-0 runs for Phase 4b are complete and recorded
in `RESULTS.md` (0.00 paid CU). The staging notes below are kept for provenance;
current arms on `wip/phase4b-v2` (`dd11303`) are `B2_PROTO_V2`, `B3_V2`,
`B0_ASYM`. Wall/CU figures in section 4 are **estimates** from the Phase 4a
anchor, not measurements. Date 2026-12-20 (amended 2026-12-23); originally
staged on `wip/phase4b-moe` @ `916c150`.
Spec: `docs/notes/phase4b-adapter-moe-draft.md` section C.

Staged files:

- `tools/phase4b_t4_run.sh` - single-command T4 driver (preflight, then B0 -> B1
  -> B2 -> B3 seed 0, one log per arm, `ALL_DONE` only if every arm exits 0).
- `tools/phase4b_t4_preflight.py` - resident-stack `torch.compile(fullgraph=True)`
  forward+backward check plus the window fast-path check.
- `results/phase4b/prereg_<ARM>.json` - dry-run pre-registration payloads
  (gitignored; `results/phase4b/prereg_hashes.txt` records both runs per arm).

## 1. Prerequisites on the VM

The driver stages nothing: it assumes the repo is already cloned at
`/content/tmt3` with the Phase 4a data and probes unpacked at
`/content/data/phase4a`, `/content/data/probes/eval` and
`/content/data/probes/eval_shift`, and the base checkpoint reachable as
`phase3-window-final-step061035` (pinned sha256 `3003b015...`).

## 2. Exact expected T4 command

Preflight first (the driver does this automatically unless `SKIP_PREFLIGHT=1`):

```bash
cd /content/tmt3
TMT_TORCH_SITE=/path/to/torch/site-packages \
  python tools/phase4b_t4_preflight.py --device cuda
```

Then the pilot:

```bash
cd /content/tmt3
TMT_TORCH_SITE=/path/to/torch/site-packages bash tools/phase4b_t4_run.sh
```

The driver expands each arm to (B0 shown; B1/B2/B3 differ only in `--arm`):

```bash
python tools/run_phase4b_moe.py --arm B0 --seed 0 \
  --device cuda --precision fp16-amp --compile \
  --batch-size 8 --grad-accum 1 --steps-per-task 600 \
  --max-eval-bytes 120000 \
  --base-checkpoint phase3-window-final-step061035 \
  --data-dir /content/data/phase4a \
  --eval-dir /content/data/probes/eval \
  --eval-shift-dir /content/data/probes/eval_shift \
  --run-dir /content/runs/B0 --out /content/out/B0.json
  # --upload is OFF by default (UPLOAD=1 re-enables the guarded HF upload)
```

`reset_optimizer=True` is the Phase 4b default, pinned per arm in
`tmt3.moe.arms.ARM_HYPERPARAMS` (a fresh AdamW, no Phase 3 moments); the runner
has no `--reset-optimizer` CLI flag. 8 x 1 x 1024 = 8,192 tokens/step x 1,800
steps = 14,745,600 tokens per arm.

## 3. Pre-registration hashes (dry-run, T4 config, each run twice)

Command per arm: the T4 command above plus `--dry-run --json`. Both runs use
byte-identical arguments; the payload hashes are reproducible.

| Arm | Run 1 | Run 2 | Match |
| --- | --- | --- | --- |
| B0 | `aa9d7455725434b63586cc1bb04671fb66dd5b3d074974d1a2d7310685f49967` | `aa9d7455725434b63586cc1bb04671fb66dd5b3d074974d1a2d7310685f49967` | yes |
| B1 | `5007ee304efd8931d4e1965252006adad77dbbe64cb3da456f71230e8666877f` | `5007ee304efd8931d4e1965252006adad77dbbe64cb3da456f71230e8666877f` | yes |
| B2 | `40e29201bfd28be38ab81b7a5c53f4859b83c1d33226f95eb341bd116b6bc722` | `40e29201bfd28be38ab81b7a5c53f4859b83c1d33226f95eb341bd116b6bc722` | yes |
| B3 | `1e4b3ddca050345388cd1d99695d210bb6e1bf46926bbb263e2f77b273c4cc7f` | `1e4b3ddca050345388cd1d99695d210bb6e1bf46926bbb263e2f77b273c4cc7f` | yes |

## 4. Time and CU estimates (ESTIMATES, not measurements)

The only anchor is Phase 4a: **~26 min and ~0.57 CU per arm** at 1.32 CU/h
(audited). The MoE resident stack adds gather/router work, B1 adds the 4x r64
adapter FLOPs, and B3 adds sleep gates (0 gradient steps - `src/tmt3/moe/sleep.py`
only gates, promotes, rolls back or quarantines), so section C prices each 4b arm at
**~30-40 min = ~0.7-0.9 CU**. Compile is included in the wall estimate; the
Phase 4a r16 LoRA compiled in 60.7 s, and the K=4 resident graph is larger, so
**~1-2 min per compiled graph is an assumption, not a measurement** (B3 may
compile extra graphs for its sleep gates).

| Arm | Compile (est.) | Wall (est.) | CU (est.) | Driver of the range |
| --- | --- | --- | --- | --- |
| B0 oracle_k4 | ~1-2 min | ~30-35 min | ~0.7-0.8 | K=4 gather, no router/aux loss |
| B1 single_r64 | ~1-2 min | ~32-38 min | ~0.7-0.8 | 4x A3 adapter FLOPs, no router |
| B2 learned_top1_k4 | ~1-2 min | ~30-35 min | ~0.7-0.8 | router + aux loss + capacity mask |
| B3 spawn_sleep_moe | ~1-2 min (+ sleep graphs, unmeasured) | ~35-40 min | ~0.8-0.9 | sleep gates (0 gradient steps) |

Totals (est.):

| Scope | Est. CU |
| --- | --- |
| seed 0, 4 arms | **2.8-3.6** |
| seed 0+1, 8 arm-runs | **5.6-7.2** |

## 5. Budget verdict (43.52 CU now, ~93.5 CU after the Dec 24 deposit)

Rules: abort at 41.0 CU, hard floor 40.0 CU.

- **Today (43.52 CU), full seed-0 pilot (2.8-3.6 CU): NOT affordable.** It ends
  at 40.72-39.92 CU - below the 41.0 abort line even at the low estimate, and
  below the 40.0 floor at the high estimate.
- **Today, 2 arms B0+B2 (1.4-1.8 CU): fits.** It ends at 42.12-41.72 CU, above
  the abort line. Only worth it if a 2-arm pilot answers a question you need now.
- **Today, 3 arms (2.1-2.7 CU): only the low estimate fits** (ends 41.42 CU);
  the high estimate ends at 40.82 CU, below abort.
- **After Dec 24 (~93.5 CU): the full seed-0+1 pilot (5.6-7.2 CU) fits
  comfortably.** It ends at ~87.9-86.3 CU, far above both the abort line and the
  floor.

Verdict: wait for the Dec 24 deposit and then run seed 0+1, unless a 2-arm
B0+B2 pilot is worth 1.4-1.8 CU now. Before each arm, check the live balance and
stop if it is <=41.0 CU.

## 6. Runner constraints (amended 2026-12-23)

- Short plumbing runs use **`--max-steps 1`**. Never use `--smoke-steps`:
  `--smoke-steps` flips `is_tiny=True` (`tools/run_phase4b_moe.py:261-266`),
  which swaps `BASE_SUBSTRATE` for `TINY_SUBSTRATE` and overrides
  `per_task_steps` (`:306-307`); `--max-steps` only caps the normal training
  loop.
- On rima's **MX150** (4,096 MiB, sm_61) run **`b2 x accum 4` in FP32 eager**:
  `b4 x accum 2` is not safe (B1/B3 OOM; B0/B2 peak 3,848 MiB allocated /
  3,958 MiB **reserved** of 4,034 usable). rima runs FP32 because GP108 has no
  Tensor Cores and the sm_61 window fast path is FP32-only
  (`src/tmt3/core/window_attn.py:530-565, 727-730`) - a hardware/kernel
  constraint, not a missing `--precision fp16-amp` CUDA code path in
  `tools/run_phase4b_moe.py`. T4 at 15 GB is unaffected
  (`b8 x accum 1 x 1024`).

## 7. Local verification (done, no GPU)

- `python tools/phase4b_t4_preflight.py --tiny-model` on CPU with
  `TMT_TORCH_SITE` -> PASS: compiled ok, 0 graph breaks, Pascal kernel gate off,
  B0 tiny param counts 69,632 expert / 132 router / 69,764 trainable.
- The same preflight on the full locked substrate on CPU (FP32, b2 x 1024) ->
  PASS: compiled ok, 0 graph breaks, gate off, base 49,362,560 params,
  8,355,840 expert / 2,564 router / 8,358,404 trainable, compile+step 126.9 s
  (CPU; this is not a T4 timing).
- `bash -n tools/phase4b_t4_run.sh` -> OK.
- `bash tools/check_secrets.sh` -> OK.
