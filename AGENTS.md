# AGENTS.md — TMT-v3 contributor & routing playbook

Repository-level operating contract for humans and agents working on `tmt-v3`.
Read this before creating branches, worktrees, running GPU work, or delegating.

## Hosts and canonical aliases

Use these exact aliases in briefs, reports, commits, and PRs. Do not invent short
forms or conflate hosts; the host actually running a command is authoritative.

| Alias | Scope |
| --- | --- |
| `local-laptop` | Local workstation; light orchestration, editing, CPU checks. |
| `rima-mx150` | MX150 GPU worker host; serialized GPU/eval work and this repo's primary working copy. |
| `imac-m4` | Apple M4 host; CPU/agent work where configured. |
| `agroaudit-vps` | Thin supervisor VPS; scheduling, read-only audits, no local data/weights. |

Do not assume a GPU, `.venv`, dataset, or weights exist on a host; probe first.
Host-local data, `.npz`, checkpoints, and `.venv` stay host-local unless an ADR
explicitly allows a mirror.

## Model routing

- **Bulk implementation, tests, docs, mechanical refactors:** `opencode-go/beam-contributor`
  (preferred) or `opencode-go/iceman-contributor-free` (free fallback / parallel bulk).
- **Trivial work** (git syncs, status checks, pushes, worktree cleanup, lock
  probes, file moves): run directly in the shell. Do not spend a model/sub-agent
  turn on it.
- **Architecture, design, adversarial review, and sign-off:** route to `Astra` /
  `Helium`, choosing the family **opposite** the implementer for sign-off. Record
  the reviewer model and verdict in the PR/report.
- **Avoid** `opencode-go/deepseek-v4.1-flash*` for bulk or sub-agent work — it is
  rate-limited and stalls fan-out. Use only when explicitly requested or when no
  other model is available.

## Hard gates (non-negotiable)

1. **Paid Colab defaults to `0.00 CU`.** Do not launch paid Colab sessions/VMs or
   spend CU unless the task explicitly authorizes a cap. Prefer CPU/free/offline
   paths. Every authorized session must be stopped and **settled**:
   `Active assignments: 0`, usage rate `0.00/hr`; never leave a VM running.
2. **Rima MX150 serialization.** Wrap every GPU/torch-CUDA/training/eval run on
   `rima-mx150` in:
   ```bash
   flock -w 60 /tmp/rima_mx150_gpu.lock <command>
   ```
   If the lock times out, stop and report — never bypass or delete the lock.
3. **Protected primary checkout.** On `rima-mx150`, the primary checkout is
   `/home/baku/Projects/new-llm/tmt-v3` on `wip/phase4b-v2` @
   `1be99493f26650200e40c5345a9133f36b410ab4`. Keep it clean; never switch,
   reset, rebase, or edit files there from an agent task. Do PR work in a
   disposable worktree branched from `origin/main`.
4. **Protected active worktree.** Never read-modify, clean, prune, or remove
   `/home/baku/.t3/worktrees/tmt-v3/t3-5cda8817-190336d81bfc8b93`
   (`p35-l6fix-work`, `PROTECTED_ACTIVE`, 4 dirty files). It is not yours even if
   it looks stale.
5. **PR #17 hold.** PR `#17` is under an explicit hold: do not merge, close,
   force-push, rebase, or edit it. In general, agents never merge PRs and never
   push to `main`; open draft PRs unless the owner asks for ready-for-review.
   Do not touch open PRs/branches you were not assigned.
6. **Settle-on-done.** Before ending a task, stop background workers, release
   locks, confirm any Colab assignments are settled, and report the final state
   (`0.00 CU` default, no active jobs, clean protected paths).
7. **Worktree cleanup on merge.** When a PR you own is merged, remove its
   worktree and run `git worktree prune`. Remove disposable `/tmp/rima-*`
   worktrees immediately after pushing. Never delete branches unless asked.

## Repository rules

- **No corpora, weights, checkpoints, secrets, or tokens in git** (ADR-0016).
  Run `bash tools/check_secrets.sh` before pushing.
- **Every change ships a gate** that fails before the change and passes after
  (`tests/`), or documents why it cannot be tested. `UNMEASURED` is not `PASS`.
- Run the CPU gate suite before pushing (requires the offline torch site):
  ```bash
  TMT_TORCH_SITE=/path/to/torch/site-packages make gates
  # targeted example:
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src .venv/bin/python -m pytest -q tests/<file>.py
  ```
- Keep diffs minimal and focused; no global rewrites or unrelated cleanup.
- `RESULTS.md` and append-only results docs are append-only (ADR-0018); record
  measured numbers with context, host alias, and CU spent.
- Update `docs/adr/` for architectural decisions; keep `docs/` consistent with
  code and `tools/check_adr_index.py` green.
- Commit messages: conventional style, scoped (`perf(eval):`, `fix(moe):`,
  `test(pretrain):`, `docs:`). Include verification commands/results in the PR
  body, and note protected-path/CU invariance when touching shared hosts.
