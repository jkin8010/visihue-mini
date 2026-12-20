# Acceptance

Every version passes the gates below before it reaches `main`. The gate runner is
`scripts/acceptance.sh`; it writes a report that is archived as release evidence.

## Run

    scripts/acceptance.sh --level smoke                 # local pre-push
    scripts/acceptance.sh --level full --version 0.1.0  # release gate

Flags: `--level smoke|full`, `--version X.Y.Z` (default: `Cargo.toml`), `--min-miou F` (default `0`),
`--out DIR` (default `artifacts/acceptance`).

Exit code `0` means every gate passed or was skipped with a recorded reason; `1` means at least one
gate failed; `2` means bad usage.

## Gates

| gate | check | command | pass criterion |
| --- | --- | --- | --- |
| G0 | toolchain | `command -v cargo rustc python3` | all present |
| G1 | formatting | `cargo fmt --all --check` | no diff |
| G2 | lints (full) | `cargo clippy --all-targets -- -D warnings` | no warning |
| G3 | unit and smoke tests | `cargo test`; `cargo test --features onnx` (full) | exit 0 |
| G4 | training pipeline | demo data, `bank`, `train`, `eval`, `infer` on a temporary directory | every command exits 0, checkpoint and matte exist and are non-empty, `val mIoU` parses and is ≥ `--min-miou` |
| G5 | export parity (full) | `export --check` then `scripts/check_onnx.py` | 6-scale BiRef graph written; Burn and ONNX Runtime relative error ≤ `1e-4`; zero unreferenced initializers (no exemptions) |
| G6 | real-photo review | fixed set of real photos outside the training domain through the exported graph | interior core alpha >= `--min-core` (default 0.95), soft share (alpha in 0.05..0.95) <= `--max-soft` (default 0.05), and thin-structure recall >= `--min-thin` (default 0.5) against a reference matte, measured against a hand-marked subject core |

`G6` runs `scripts/real_photo_gate.py` and fails the report when a threshold is missed. It needs photos
outside the training set plus a reference matte per photo, so it is skipped with a reason unless
`VH_GATE_ONNX`, `VH_GATE_PHOTOS` and `VH_GATE_REFERENCE` are set; the thresholds come from `MIN_CORE`,
`MAX_SOFT`, `MIN_THIN` and `MIN_HOLES` (defaults above). A gate that no script enforces is a todo list, not
a gate - which is how a checkpoint that erased every whisker passed once.

`G5` compares against `onnxruntime`; when neither `.venv/bin/python` nor a system `python3` with
`numpy` and `onnxruntime` exists, the parity step is recorded as `SKIP` and the gate counts as
passed with that reason in the report.

## Evidence

    artifacts/acceptance/acceptance-<version>-<timestamp>.md     human-readable report
    artifacts/acceptance/acceptance-<version>-<timestamp>.json   machine-readable report
    artifacts/acceptance/logs/<timestamp>/*.log                  per-step logs

Report fields: project, version, commit, level, started, minMiou, failed, skipped, gates[].
`logs/*` is git-ignored; reports are committed with the release pull request.

## When CI cannot run

Private repositories on a plan without Actions minutes have no runner: the workflow fails before any
step. In that case the gate is the local run, and the report file is the only evidence — attach it to
the release pull request and keep the same gate names.

## `v0.2.0` Architecture & CLI Surface

`v0.2.0` adds opt-in `MiniConfig` / CLI flags (all defaulting to `false`/`0` so legacy `v0.1.x`
configs and the exported `[1, 3, S, S] -> (mask, alpha, class)` ONNX tensor contract remain
unchanged):

- `--spatial-prior`: bottom-up CNN `SpatialPriorEncoder` (`S:16 -> S/8:64`, ~0.33M params) with
  zero-init residual injection into `S/8..S`.
- `--half-head-bias`: apply `mask_bias` only to the first half of cross-attention heads so the
  second half keeps a global view across loops.
- `--clean-gate`: semantic-dominant `ConvSgg` (no `+1.0` open bias) and bidirectional `BoundaryRef`
  (`y * 2 * sigmoid(attn)`).
- `--global-context`: `S/32` `AsppSqueeze` `d = 6` dilation and Global Average Pooling (GAP).
- `--slots-per-class`: decoupled multi-slot `LoopedDecoder` queries pooled per class via 4D
  softmax-weighted smooth max (`4` in `v0.2.0`).
- `--bg-clean-weight`, `--poster-aug`, `--copypaste-prob`: teacher-guarded pure-background
  ghost suppression (`max(alpha_target, teacher) < 0.02`), synthetic margin overlays, and
  training-split-only secondary foreground union composites.

Full `v0.2.0` `1024²` release ONNX verification (`model.onnx`, `392.9 MB`, `98.14 M` params,
`loops = 2`): Burn vs ORT parity `rel ≤ 5.216e-6`, `dead weights: none`; official CPU G6 gate over
41 out-of-domain real photos **PASS** (`thin 0.5095 >= 0.50`, `holes 254/321 = 0.7913 >= 0.50`,
`core 0.9861 >= 0.95`, `soft 0.0227 <= 0.05`); W16A32 (`196.8 MB`, drift `1.2e-5`) and Per-Channel
W8A32 (`104.0 MB`, drift `4.3e-4`) variants also pass G6.

## Record

| version | date | commit | level | gates | report |
| --- | --- | --- | --- | --- | --- |
| 0.1.0 | 2026-12-15 | `1909eb3` | full | G0-G5 pass, G6 skipped (gate env not set), onnx parity rel ≤ 2.953e-06, 22 unit + 5 smoke tests (onnx: 23 + 5) | `acceptance-0.1.0-20261215T101242.md`, attached to the release |
| 0.1.1 | 2026-12-15 | `55e9e4c` | full | G0-G5 pass, G6 skipped (gate env not set), onnx parity rel ≤ 2.056e-06, 22 unit + 5 smoke tests (onnx: 23 + 5) | `acceptance-0.1.1-20261215T103210.md`, attached to the release |
| 0.1.2 | 2026-12-15 | `bf9bf01` | full | G0-G5 pass, G6 skipped (gate env not set), onnx parity rel ≤ 2.710e-06, 22 unit + 5 smoke tests (onnx: 23 + 5) | `acceptance-0.1.2-20261215T183237.md`, attached to the release |
| 0.1.3 | 2026-12-15 | `ff601a3` | full | G0-G5 pass, G6 skipped (gate env not set), onnx parity rel ≤ 3.193e-06, 22 unit + 5 smoke tests (onnx: 23 + 5) | `acceptance-0.1.3-20261215T192604.md`, attached to the release |
| 0.2.0 | 2026-12-20 | `9464f42` | full | G0-G5 pass (local), G6 pass on shipped `1024²` ONNX (`thin 0.5095`, `holes 254/321 = 0.7913`, `core 0.9861`, `soft 0.0227`), onnx parity rel ≤ 2.265e-06 (`1024²` ≤ 5.216e-06), 30 unit + 7 smoke tests (onnx: 31 + 7), `ocr review` 0 critical/high | `acceptance-0.2.0-20261220T235501.md` |
| 0.2.1 | 2026-12-21 | `e13a652` | full | G0-G5 pass, G6 skipped (gate env not set; weights unchanged from `v0.2.0`), onnx parity rel ≤ 1.770e-06, 30 unit + 7 smoke tests (onnx: 31 + 7) | `acceptance-0.2.1-20261221T053821.md`, attached to the release |

Fill one row per released version, with the report file name.

Reports live in `artifacts/acceptance/`, which is gitignored; the one for a release is attached to the
gitHub release as evidence. Pre-public iterations before `v0.1.0` were squashed when the repository went
public, so they have no row here — their records are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) and
[docs/DISTILL.md](docs/DISTILL.md).
