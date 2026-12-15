# AGENTS.md

Rules for AI coding agents (Codex, Claude Code, Cursor, Copilot, others) working on this
repository. Human contributors follow `CONTRIBUTING.md`; both are enforced by CI.

## Read first

1. `CONTRIBUTING.md` — setup, checks, commit format.
2. `docs/BRANCHING.md` — branch model and pull request rules.
3. `ACCEPTANCE.md` — version gates and evidence format.

## Non-negotiable rules

1. Never commit or push to `main` or `dev`. Work on `feature/*`, `fix/*`, `doc/*`, `chore/*`
   branched from `dev`, and open a pull request into `dev`.
2. Never bypass a red gate. `git commit --no-verify` skips the local hook only; CI rejects the
   same conditions. Fix the cause.
3. Never edit `vendor/burn-onnx` unless the task is that patch; it is a vendored crate tracked by
   `[patch.crates-io]` in `Cargo.toml`.
4. Never commit model weights, `runs/*`, `data/*`, `.venv` or acceptance logs. They are ignored.
5. Never change a CLI flag, a `config.json` field or the exported tensor contract without updating
   `README.md`, `README.zh-CN.md` and `ACCEPTANCE.md` in the same commit or pull request.
6. Never claim a check passed without running it. Paste the command and its output.

## Required commands

Before reporting work as done:

    cargo fmt --all
    cargo clippy --all-targets -- -D warnings
    cargo test
    scripts/acceptance.sh --level smoke      # full before a release pull request

## Review gate

Every change that touches code (`src/`, `scripts/`) is reviewed with
[open-code-review](https://github.com/alibaba/open-code-review) before the pull request merges:

    ocr review --audience agent --from origin/dev --to <branch> \
        --output /tmp/ocr-<pr>.txt --exclude "tests/*,**/*.md"

Fix every critical and high finding, then review the branch again and paste both rounds into the pull
request. Medium findings are fixed unless the reviewer is shown to be wrong, in which case the
rebuttal goes in the pull request. Documentation-only changes are exempt.

A change that touches export, the graph or `vendor/burn-onnx` also runs:

    scripts/acceptance.sh --level full

## Task loop

1. Branch: `git switch -c feature/<slug> dev`.
2. Change code, tests and docs together.
3. Run the required commands; read the failure, not the exit code alone.
4. Commit in Conventional Commits form, one topic per commit.
5. Report: what changed, the commands run, their output, and what remains open.

## Refuse and escalate instead of guessing

Stop and ask a human when a request would: rewrite `main` history, drop a gate, publish weights
or data, or break the exported tensor contract. State the conflict, the options, and the cost of
each option.

## Machine-checked

| rule | enforced by |
| --- | --- |
| commit format | `.githooks/commit-msg`, `scripts/check-policy.sh` in CI |
| no direct commit to `main`/`dev` | `.githooks/pre-commit`, branch protection |
| formatting | `.githooks/pre-commit`, CI `checks` |
| lints, tests, acceptance | CI `checks` and `acceptance` jobs |
| branch naming | `scripts/check-policy.sh --base` in CI `policy` job |
