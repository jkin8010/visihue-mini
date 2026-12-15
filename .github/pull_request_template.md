## What

<!-- One paragraph: the change and the part of the pipeline it touches. -->

## Why the release is still safe

- [ ] No CLI flag, `config.json` field or exported tensor changed
- [ ] Or: `README.md`, `README.zh-CN.md` and `ACCEPTANCE.md` updated in this pull request

## Commands run

```
cargo test
scripts/acceptance.sh --level smoke
```

## Checklist

- [ ] Linked issue (`Closes #`)
- [ ] `cargo fmt --all --check` passes
- [ ] `cargo clippy --all-targets -- -D warnings` passes
- [ ] Tests added or updated for new behaviour
- [ ] Acceptance report attached when the change touches model, export or defaults
