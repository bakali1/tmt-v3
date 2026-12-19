# Track 4M v4 hypothesis (DRAFT - not pre-registered, not to run)

**Track 4M remains PAUSED.** This memo is a draft for later approval: it carries no
config hash, is not a pre-registration, and no run or life was executed for it.
Evidence base: `RESULTS.md` rows 47, 50-51, 58-62 and `results/4m_headroom_gate_v3b.json`.

## v3b evidence

- Core: SmolLM2-135M (134,515,008 params), frozen. Rank-16 LoRA on `down_proj` + `o_proj`
  = **1,566,720 trainable params**.
- Config: `RunnerConfig(domain_names=('synthetic','repo_docs'), headroom_steps_per_domain=240,
  lr=1e-3, seq_len=64, max_domain_bytes=65536, synthetic_steps=1024, margin_se=5.0)`;
  config hash `70e12aa7...` (`RESULTS.md` row 60); artifact sha256 `1531844...` (row 61).
- Decisions: **synthetic KEEP** (base 4.1972 -> joint 2.8638, gap +1.3334 >= 5 x 0.1001);
  **repo_docs DROP** (base 4.9317 -> joint 7.0605, gap -2.1288 < 5 x 0.0841).
- repo_docs training loss fell 3.8720 -> 1.4186 over the 240 steps (tail OLS
  -0.01133 nats/step) while held-out joint CE rose 2.13 nats **above** base.

## Failure mode, honestly

The adapter did not fail to learn - it learned the slice and damaged held-out prediction.
The repo_docs train split is ~3,387 tokens (`RESULTS.md` row 59); 240 steps x 64-token
draws = 15,360 tokens ~ **4.5 passes** over it, with 1.57M parameters, no weight decay, no
early stopping and a fixed lr 1e-3. The v1 -> v3b contrast is monotone: gap +0.1873 at
80 steps/domain (row 47) -> **-2.1288 at 240** (row 61). More optimization made held-out
CE worse, which is overfitting, not lack of content. (v2's divergence at lr 1e-2, row 51,
is a different failure - lr too high - already fixed in v3b.) The per-step loss is a
single 64-token block, so the OLS slope is weak evidence; the strong evidence is joint vs
base CE and train-vs-eval divergence.

## v4 hypothesis (draft)

**H4:** with >= 1 MB of clean, document-disjoint domain text and a 4x-11x smaller
adapter trained with early stopping and weight decay, best-checkpoint joint CE improves
on base by >= 5x pilot SE (the existing ruler-6 margin) without degrading the control
domain. If best-checkpoint joint CE is not below base CE, the domain has no headroom at
this capacity and H4 is rejected.

Concrete options (SmolLM2-135M shapes: hidden 576, intermediate 1536, 30 layers):

- **Data:** `max_domain_bytes=1048576` (16x v3b), document-level train/eval split,
  `eval_blocks=8`, `seq_len=64`; synthetic control unchanged (`synthetic_steps=1024`).
- **Capacity:** rank 4 both targets = 30 x (2112+1152) x 4 = **391,680** params (4x
  smaller than v3b); rank 8 both = 783,360 (2x smaller); rank 8 `o_proj` only = 276,480
  (5.7x smaller).
- **Optimization:** AdamW lr 3e-4 cosine to 0 over 120 steps/domain, wd 0.01, grad clip
  1.0, eval every 20 steps, keep best checkpoint.
- **Eval protocol:** base CE before adaptation on >= 8 held-out blocks; joint CE at best
  and final checkpoint; pilot SE from per-block CE exactly as ruler 6; report train CE and
  the train-eval gap for both domains.
- **Falsifiable success criterion:** best-checkpoint joint CE <= base CE - 5 x pilot SE
  on the target domain, **AND** control joint CE <= its v3b joint CE + 1 x SE (no
  interference), **AND** train-eval gap <= 1.0 nat. Any failure rejects H4 for that
  config; two consecutive rejects close the "larger clean domain + smaller adapter"
  branch.
- **Minimal bounded run (later, after approval):** one pre-registered config hash, one
  `--headroom-only` command, 2 domains, 120 steps/domain, CPU; artifact
  `results/4m_headroom_gate_v4.json`; expected ~3-6 min CPU (v3b did 480 steps plus
  16k base-eval tokens in 235.9 s).

**Track 4M remains PAUSED** - no v4 pre-registration, no runs, no lives until this draft
is approved and a config is pre-registered.
