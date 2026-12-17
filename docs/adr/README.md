# Architecture Decision Records

Dated decision records for tmt3. One decision per ADR. The canonical source is
`TMT-UNIFIED-PLAN.md` (2026-12-17), which is not committed to this repo.

**Supersede note:** `TMT-UNIFIED-PLAN.md` supersedes `TMT-2-DETAILED-PLAN.md`,
`TMT-3-DETAILED-PLAN.md` and all pasted review/patch drafts. Superseded
statements stay visible: a past ADR is never silently edited - a later ADR
supersedes it by reference (see ADR-0001).

ADRs follow `template.md`. Metadata conventions:

- `Plan items:` names the unified-plan item an ADR decides: `D1`-`D9`
  (decisions log, §11) or `§0.1`-`§0.5` (locked user decisions, §0).
- Status `proposed` means the canonical default is pinned but the listed gate
  has not locked it yet. A gate verdict flips it to `accepted` (or supersedes
  it). ADRs record decisions and gates, not results: numeric results belong in
  `RESULTS.md` and `results/*.json`.

Self-check: `python tools/check_adr_index.py` - every D1-D9 and §0 item is
claimed exactly once, the index is complete, and no ADR text trips the
measurement-claim heuristic.

| id | title | status | gate |
|---|---|---|---|
| ADR-0001 | Unified plan supersedes TMT-2/TMT-3 detailed plans and pasted drafts | accepted | none - canonical planning authority |
| ADR-0002 | §0.1 Prove the mechanism first, then run long | accepted | user-locked |
| ADR-0003 | §0.2 Clean codebase from scratch, ported instruments | accepted | user-locked |
| ADR-0004 | §0.3 Substrate and tokenization decided by controlled test | accepted | Phase 2 bake-off; read path Phase 1a/2 |
| ADR-0005 | §0.4 Hardware envelope: T4 training, CPU rulers, MX150 wake | accepted | user-locked; Phase 0 probe pins profile |
| ADR-0006 | §0.5 Goal: close more of the gap to joint training | accepted | user-locked; judged in Phase 4 |
| ADR-0007 | §3.1 Wake is read-only | accepted | review + wake/sleep tests |
| ADR-0008 | §3.2 Three typed stores | accepted | review + store/format invariants |
| ADR-0009 | §3.3 Stable core | accepted | review + core_version_hash checks |
| ADR-0010 | §3.4 Trust tiers for all learning data | accepted | Phase 5 poison protocol |
| ADR-0011 | §3.5 Parameter roles: wd-exempt decay/gate/memory/router | accepted | optimizer API + config test |
| ADR-0012 | §3.6 Capacity budgeted arithmetically before sizing | accepted | §11 checksum tests |
| ADR-0013 | §3.7 Probe discipline: splits, nulls, controls, NULL never PASS | accepted | CL-ruler gates |
| ADR-0014 | §3.8 Instruments slim-first; recorded n-gram port deviation | accepted | Phase 0 exit gate |
| ADR-0015 | §3.9 Snapshots and rollback everywhere | accepted | checkpoint-hub gates |
| ADR-0016 | §3.10 No corpora, weights or secrets in git | accepted | Phase 0 exit gate (secrets audit) |
| ADR-0017 | §3.11 One mainline; branches merge or die weekly | accepted | weekly review |
| ADR-0018 | §3.12 Append-only results, bounded format | accepted | RESULTS.md review |
| ADR-0019 | D1 Dream-core substrate: hybrid delta+window (Arm B) | proposed | Phase 2 bake-off + Phase 0 kernel gate |
| ADR-0020 | D2 Frozen embedder: MiniLM-class, 384-d, standalone | proposed | Phase 0 license/max_seq_length/latency |
| ADR-0021 | D3 Gestation corpus: hash-pinned FineWeb-Edu + TinyStories | proposed | pinned + decontaminated before Phase 3 |
| ADR-0022 | D4 Store read path: prepend-RAG default | proposed | Phase 1a recall@k + end-to-end |
| ADR-0023 | D5 Core size: ~54M prepend-only / ~58M with cross-attention | proposed | Phase 2 decision |
| ADR-0024 | D6 Mechanism-proof core: pretrained 100-150M, repeated on home core | proposed | Phase 4M (weeks 5-8) |
| ADR-0025 | D7 RL v1: calibrated RFT only | proposed | Phase 5 pass-band instrumentation |
| ADR-0026 | D8 Repo: new tmt3 codebase, ported instruments, zero corpus lines | proposed | Phase 0 |
| ADR-0027 | D9 Experts: rank-16 LoRA, ≤16 live, top-1 per episode | proposed | config checksum + Phase 2/4 |
| ADR-0028 | Checkpoint remote mirror: HuggingFace content-addressed sync | proposed | CPU fake-remote gates; Colab end-to-end pending |
