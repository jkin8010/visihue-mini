# Contributing

## Local hooks

Once per clone:

    git config core.hooksPath .githooks

`pre-commit` rejects commits on `main`/`dev` and unformatted Rust; `commit-msg` enforces
Conventional Commits. CI runs the same rules, so `--no-verify` does not get a change merged.

## Branches and acceptance

Branch model, pull request rules and versioning: [docs/BRANCHING.md](docs/BRANCHING.md).
Version gates and evidence format: [ACCEPTANCE.md](ACCEPTANCE.md).

Before a release pull request into `main`:

    scripts/acceptance.sh --level full --version X.Y.Z

## Setup

    cargo build --release
    cargo build --release --features onnx
    python3 -m venv .venv && ./.venv/bin/pip install -r scripts/requirements.txt

## Before opening a pull request

    cargo fmt --all
    cargo clippy --all-targets --all-features -- -D warnings
    cargo test
    cargo test --features onnx

Every change keeps both test runs green. New behaviour comes with a test in `tests/smoke.rs`; a change to
the exported graph also re-runs `scripts/check_onnx.py` and stays within 1e-5 max absolute delta.

## Commit messages

Conventional Commits, imperative subject, 72 characters max:

    feat(decoder): add per-sample halting mask
    fix(bank): guard empty class rows
    docs: correct CLI defaults

## Pull requests

- One topic per pull request; unrelated cleanups go in their own.
- State the subcommand or module touched, the commands run, and the observed output.
- Update `README.md` and `README.zh-CN.md` together when a CLI flag, default or config field changes.

## Reporting bugs

Include Rust and Python versions, the exact command, expected and actual output, and a minimal
input pair when the pipeline fails on data. Do not attach model weights or private datasets.

## License

Contributions are licensed under the Apache License 2.0, see `LICENSE`.
