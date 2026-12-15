# Branching and delivery rules

## Branch model

| branch | cut from | merges into | purpose |
| --- | --- | --- | --- |
| `main` | — | — | released code; every merge is tagged |
| `dev` | `main` | `main` | integration branch for the next version |
| `feature/<slug>` | `dev` | `dev` | new capability |
| `fix/<slug>` | `dev` | `dev` | bug fix |
| `doc/<slug>` | `dev` | `dev` | documentation only |
| `chore/<slug>` | `dev` | `dev` | build, CI, dependencies |
| `hotfix/<slug>` | `main` | `main` and `dev` | release-blocking defect |

Slugs are lowercase, hyphen-separated, 2-5 words: `feature/outward-ablation`, `fix/bank-empty-class`.

## Flow

1. Branch from the current `dev`; rebase on `dev` before opening the pull request.
2. Open a pull request into `dev`. Fill the template, link the issue (`Closes #12`).
3. CI must be green: `.github/workflows/ci.yml` (format, lint, tests, acceptance) plus review approval.
4. Squash merge. Delete the branch.
5. Release: pull request `dev` into `main` titled `release: vX.Y.Z`, acceptance report attached.
6. Tag on `main`: `git tag -a vX.Y.Z -m "vX.Y.Z" && git push origin vX.Y.Z`.
7. `hotfix/<slug>` branches from `main`, merges into `main`, then is cherry-picked or merged back into `dev`.

Direct commits to `main` and `dev` are disabled in repository settings.

## Pull requests

- Title follows Conventional Commits: `feat(decoder): ...`, `fix(bank): ...`, `docs: ...`, `chore(ci): ...`.
- One topic per pull request; unrelated cleanups open their own.
- Keep the diff under 400 changed lines where the change allows it.
- State the commands run and their output; attach the acceptance report for changes that touch model, export or CLI defaults.
- A change to a CLI flag, a `config.json` field or an exported tensor contract updates `README.md`, `README.zh-CN.md` and `ACCEPTANCE.md` in the same pull request.

## Issues

Bug reports and feature requests use the templates in `.github/ISSUE_TEMPLATE`. Labels:

| label | meaning |
| --- | --- |
| `bug` | defect in released or `dev` code |
| `feature` | new capability |
| `docs` | documentation |
| `chore` | build, CI, dependencies |
| `acceptance` | acceptance gate, report or baseline |
| `release` | release tracking |

A bug report carries: version or commit, exact command, expected and actual output, and a minimal
input pair when the failure is data-dependent.

## Versioning

Semantic Versioning, `Cargo.toml` `version` as the single source of truth.

| bump | when |
| --- | --- |
| MAJOR | CLI break, `config.json` incompatible, exported tensor contract changed |
| MINOR | new flag, new feature, new ONNX input or output |
| PATCH | fixes, docs, performance without interface change |

A version is released only with an acceptance report for that version in `artifacts/acceptance/`
(see `ACCEPTANCE.md`).

## Agent contributions

AI coding agents read `AGENTS.md` in the repository root; `CLAUDE.md` defers to it. The rules are
not advisory:

| rule | local | CI |
| --- | --- | --- |
| no direct commit to `main`/`dev` | `.githooks/pre-commit` | required status checks on protected branches |
| commit format | `.githooks/commit-msg` | `policy` job |
| branch naming | `scripts/check-policy.sh` on demand | `policy` job |
| formatting, lints, tests | `.githooks/pre-commit` (format) | `checks` job |
| version acceptance | `scripts/acceptance.sh --level smoke` | `acceptance` job, full level |

`git commit --no-verify` skips the local hooks only. A pull request that a hook would have blocked
still fails `policy` or `checks`, so the merge stays blocked.

## Continuous integration limits

This repository is private on a plan without Actions minutes: every `ci` run fails before any step
(no runner is assigned, all jobs finish in one second) and branch protection cannot be configured.
Until Actions is available or the repository becomes public:

- run `scripts/acceptance.sh --level full` locally and attach the report to the pull request;
- merge with `gh pr merge --squash --admin`, which bypasses the required-check rule that the plan
  cannot enforce anyway;
- keep the rule text unchanged so protection applies as soon as the plan supports it.

## Repository settings checklist

- Protect `main` and `dev`: pull request required, 1 approval, `ci` status check required, no force push, no direct push.
- Enable squash merge only; auto-delete head branches.
- Require branches to be up to date before merge.
- Tag protection: only maintainers create `v*` tags.
