# AGENTS.md — tmt-v3 routing & operating playbook

This file is the single source of truth for how agents and humans route work in
this repo. Read it before touching code, branches, or machines.

## 1. Host aliases (use these exact names, never ad-hoc labels)

| Alias | Machine | Role |
|---|---|---|
| `local-laptop` | developer laptop | editing, review, light tests |
| `rima-mx150` | Linux box with NVIDIA MX150 (2 GB VRAM) | GPU probe, small kernel/bench runs |
| `imac-m4` | Apple Silicon (M4) | CPU gates, cross-arch checks |
| `agroaudit-vps` | remote VPS | long-running / headless jobs only |

Never assume a machine from `hostname`; use the alias above. Cross-machine handoff
must name the alias explicitly.

## 2. Model routing

- **Bulk / routine work** (docs, small fixes, test edits, syncs): `opencode-go/beam-contributor` or `iceman-contributor-free`.
- **Trivial syncs** (git fetch, status, branch bookkeeping): direct shell, no model.
- **Architecture, design review, and opposite-family sign-off**: `Astra` / `Helium`.
- **Avoid**: `opencode-go/deepseek-v4.1-flash*` — rate-limited; do not route new work to it.
- **Never** switch the primary checkout or its branch to satisfy a model.

## 3. Hard gates (all mandatory)

1. **Paid Colab default is `0.00 CU`.** No spend without explicit user approval.
2. **MX150 GPU lock.** Any GPU work on `rima-mx150` must take
   `flock -w 60 /tmp/rima_mx150_gpu.lock` first. No concurrent GPU jobs.
3. **Protected checkouts.** Never modify, reset, or delete:
   - primary checkout on `wip/phase4b-v2` (`1be99493…`)
   - `/home/baku/.t3/worktrees/tmt-v3/t3-5cda8817-…` (`p35-l6fix-work`, 4 dirty files)
4. **PR #17 is on hold.** Do not merge or push to it without explicit release.
5. **Never push to `main` directly.** All changes land via PR.
6. **No corpora, weights, or secrets in git.** Ever.
7. **UNMEASURED is not PASS.** Every worker ships a gate that fails before its
   change and passes after.

## 4. Worktrees & cleanup

- Disposable work must live in a `/tmp/...` or named worktree, never in the
  primary checkout.
- **Settle on done:** when a PR merges, remove its worktree
  (`git worktree remove`) and run `git worktree prune --verbose`.
- Keep `git worktree list` to the minimum (primary + any explicitly protected
  worktree). Target on `rima`: exactly 2 entries.
- Do not delete branches when removing worktrees.

## 5. Secrets & auth

- API keys live in the harness config / `opencode auth login`, never in repo
  files. If a key is broken, ask the user to replace it with a working one
  before continuing.

## 6. PR conventions

- Open PRs as **draft** unless explicitly told otherwise.
- Link every PR/issue you create or take over.
- Base branch for new work: `origin/main` (`707168b7…` at time of writing).
- After pushing, report the PR URL, head SHA, and check/review state.