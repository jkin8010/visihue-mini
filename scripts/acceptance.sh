#!/usr/bin/env bash
# Version acceptance gate for visihue-mini. See ACCEPTANCE.md.
# Writes artifacts/acceptance/acceptance-<version>-<timestamp>.{md,json} plus per-step logs.
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
LEVEL=smoke
VERSION=""
MIN_MIOU=0
OUT="$ROOT/artifacts/acceptance"

usage() {
  sed -n '2,6p' "$0"
  cat <<'TXT'
  --level smoke|full     smoke: format, tests, pipeline; full: + lint, onnx tests, export parity
  --version X.Y.Z        defaults to the version in Cargo.toml
  --min-miou F           lower bound for val mIoU, default 0
  --out DIR              report directory, default artifacts/acceptance
TXT
}

while [ $# -gt 0 ]; do
  case "$1" in
    --level) LEVEL="$2"; shift 2 ;;
    --version) VERSION="$2"; shift 2 ;;
    --min-miou) MIN_MIOU="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$LEVEL" in
  smoke|full) ;;
  *) echo "level must be smoke or full" >&2; exit 2 ;;
esac

if [ -z "$VERSION" ]; then
  VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' "$ROOT/Cargo.toml" | head -1)
fi
SHA=$(cd "$ROOT" && git rev-parse --short HEAD 2>/dev/null)
[ -n "$SHA" ] || SHA=nogit
# The commit alone is not provenance: a run against a tree with uncommitted changes says
# nothing about the commit it names. Earlier reports this way passed with a stamp two commits behind
# the code they actually exercised.
if [ "$SHA" != nogit ] && [ -n "$(cd "$ROOT" && git status --porcelain 2>/dev/null)" ]; then
  SHA="$SHA-dirty"
fi
STAMP=$(date +%Y%m%dT%H%M%S)
LOG_DIR="$OUT/logs/$STAMP"
REPORT_MD="$OUT/acceptance-$VERSION-$STAMP.md"
REPORT_JSON="$OUT/acceptance-$VERSION-$STAMP.json"
WORK=$(mktemp -d)
mkdir -p "$LOG_DIR"
trap 'rm -rf "$WORK"' EXIT

FAILED=0
SKIPPED=0
RECORDS=""

record() { # gate name status seconds log
  RECORDS="$RECORDS$1|$2|$3|$4|$5
"
}

run_step() { # gate name logname command...
  gate=$1; name=$2; logname=$3; shift 3
  start=$SECONDS
  ( cd "$ROOT" && "$@" ) >"$LOG_DIR/$logname.log" 2>&1
  code=$?
  secs=$(( SECONDS - start ))
  if [ $code -eq 0 ]; then
    record "$gate" "$name" PASS "$secs" "$logname.log"
    printf '  PASS  %-40s %4ss\n' "$name" "$secs"
  else
    FAILED=$(( FAILED + 1 ))
    record "$gate" "$name" FAIL "$secs" "$logname.log"
    printf '  FAIL  %-40s %4ss  logs/%s.log\n' "$name" "$secs" "$logname"
  fi
  return $code
}

check_file() { # gate name path
  if [ -s "$3" ]; then
    record "$1" "$2" PASS 0 ""
    printf '  PASS  %-40s %4ss\n' "$2" 0
  else
    FAILED=$(( FAILED + 1 ))
    record "$1" "$2" FAIL 0 ""
    printf '  FAIL  %-40s   missing or empty: %s\n' "$2" "$3"
  fi
}

skip_step() { # gate name reason
  SKIPPED=$(( SKIPPED + 1 ))
  record "$1" "$2" "SKIP($3)" 0 ""
  printf '  SKIP  %-40s %s\n' "$2" "$3"
}

say() { printf '\n[%s] %s\n' "$1" "$2"; }

say G0 "toolchain"
missing=""
for bin in cargo rustc python3; do
  command -v "$bin" >/dev/null 2>&1 || missing="$missing $bin"
done
if [ -z "$missing" ]; then
  record G0 toolchain PASS 0 ""
  printf '  PASS  %-40s\n' "toolchain"
else
  FAILED=$(( FAILED + 1 ))
  record G0 toolchain FAIL 0 ""
  printf '  FAIL  %-40s missing:%s\n' "toolchain" "$missing"
fi

say G1 "formatting"
run_step G1 fmt-check g1-fmt cargo fmt --all --check

if [ "$LEVEL" = full ]; then
  say G2 "lints"
  run_step G2 clippy g2-clippy cargo clippy --all-targets -- -D warnings
else
  skip_step G2 clippy "smoke level"
fi

say G3 "tests"
run_step G3 unit-tests g3-test cargo test
if [ "$LEVEL" = full ]; then
  run_step G3 onnx-tests g3-test-onnx cargo test --features onnx
else
  skip_step G3 onnx-tests "smoke level"
fi

say G4 "training pipeline"
DATA="$WORK/data"
RUN="$WORK/run"
run_step G4 demo-data g4-data python3 scripts/make_demo_data.py "$DATA" \
  && run_step G4 bank g4-bank cargo run --quiet -- bank --data "$DATA" --out "$WORK/bank.bin" --size 96 --num-classes 4 \
  && run_step G4 train g4-train cargo run --quiet -- train --data "$DATA" --out "$RUN" --size 96 --num-classes 4 --epochs 1 --batch 1 --loops 2 --bank "$WORK/bank.bin" \
  && run_step G4 eval g4-eval cargo run --quiet -- eval --ckpt "$RUN" --data "$DATA" \
  && run_step G4 infer g4-infer cargo run --quiet -- infer --ckpt "$RUN" --image "$DATA/images/000.png" --out "$WORK/000-alpha.png"
check_file G4 checkpoint "$RUN/config.json"
check_file G4 matte "$WORK/000-alpha.png"

MIOU=$(sed -n 's/.*val mIoU \([-0-9.]*\).*/\1/p' "$LOG_DIR/g4-eval.log" 2>/dev/null | tail -1)
if [ -z "$MIOU" ]; then
  FAILED=$(( FAILED + 1 ))
  record G4 miou-parse FAIL 0 "g4-eval.log"
  printf '  FAIL  %-40s no val mIoU in eval log\n' "miou-parse"
elif awk -v a="$MIOU" -v b="$MIN_MIOU" 'BEGIN { exit !(a + 0 >= b + 0) }'; then
  record G4 "miou>=$MIN_MIOU" PASS 0 "g4-eval.log"
  printf '  PASS  %-40s %s\n' "miou>=$MIN_MIOU" "$MIOU"
else
  FAILED=$(( FAILED + 1 ))
  record G4 "miou>=$MIN_MIOU" FAIL 0 "g4-eval.log"
  printf '  FAIL  %-40s %s < %s\n' "miou>=$MIN_MIOU" "$MIOU" "$MIN_MIOU"
fi

say G5 "export parity"
if [ "$LEVEL" = full ]; then
  run_step G5 export-graph g5-export cargo run --quiet --features onnx -- export --out "$WORK/model.onnx" --size 96 --num-classes 4 --loops 2 --check
  check_file G5 graph "$WORK/model.onnx"
  PY=""
  if [ -x "$ROOT/.venv/bin/python" ] && ( cd "$ROOT" && "$ROOT/.venv/bin/python" -c "import numpy, onnxruntime, onnx" ) >/dev/null 2>&1; then
    PY="$ROOT/.venv/bin/python"
  elif python3 -c 'import numpy, onnxruntime, onnx' >/dev/null 2>&1; then
    PY=python3
  fi
  if [ -n "$PY" ]; then
    run_step G5 onnx-parity g5-parity "$PY" scripts/check_onnx.py "$WORK/model.onnx"
  else
    skip_step G5 onnx-parity "no numpy/onnxruntime/onnx"
  fi
else
  skip_step G5 export-graph "smoke level"
  skip_step G5 onnx-parity "smoke level"
fi

say G6 "real-photo review"
MIN_CORE="${MIN_CORE:-0.95}"
MAX_SOFT="${MAX_SOFT:-0.05}"
MIN_THIN="${MIN_THIN:-0.5}"
MIN_HOLES="${MIN_HOLES:-0.5}"
if [ -n "${VH_GATE_ONNX:-}${VH_GATE_PHOTOS:-}${VH_GATE_REFERENCE:-}" ] &&
  { [ -z "${VH_GATE_ONNX:-}" ] || [ -z "${VH_GATE_PHOTOS:-}" ] || [ -z "${VH_GATE_REFERENCE:-}" ]; }; then
  # A typo in one variable name must not silently turn the gate off: partially configured is a failure,
  # only an entirely unset environment is a legitimate skip.
  # One record only: skip_step already appends a row and bumps SKIPPED, so recording a FAIL here too
  # put both statuses in the report for the same check. Static reason, because operator paths can
  # contain the pipe and quote characters the report format uses as delimiters.
  FAILED=$(( FAILED + 1 ))
  record G6 real-photo FAIL 0 ""
  printf '  FAIL  %-40s %4ss\n' "partial VH_GATE_* configuration (all three or none)" 0
elif [ -n "${VH_GATE_ONNX:-}" ] && [ -n "${VH_GATE_PHOTOS:-}" ] && [ -n "${VH_GATE_REFERENCE:-}" ]; then
  # Pick the interpreter by capability, not by existence: a .venv that lacks cv2 must not disarm the
  # gate when the system python can run it.
  PYG=""
  for cand in "$ROOT/.venv/bin/python" python3; do
    if command -v "$cand" >/dev/null 2>&1 && ( cd "$ROOT" && "$cand" -c "import numpy, onnxruntime, cv2, PIL" ) >/dev/null 2>&1; then
      PYG="$cand"
      break
    fi
  done
  g6=0
  g6secs=0
  if [ -z "$PYG" ]; then
    mkdir -p "$LOG_DIR"
    echo "G6 SKIP: python lacks numpy, onnxruntime, opencv or pillow" > "$LOG_DIR/g6-real.log"
    g6=2
  else
    g6start=$SECONDS
    ( cd "$ROOT" && "$PYG" scripts/real_photo_gate.py --onnx "$VH_GATE_ONNX" \
      --images "$VH_GATE_PHOTOS" --reference "$VH_GATE_REFERENCE" --min-core "$MIN_CORE" \
      --max-soft "$MAX_SOFT" --min-thin "$MIN_THIN" --min-holes "$MIN_HOLES" ) \
      > "$LOG_DIR/g6-real.log" 2>&1
    g6=$?
    g6secs=$(( SECONDS - g6start ))
  fi
  # CPython also exits 2 on argparse errors, so only the gate printing its own marker counts as a
  # skip: a renamed flag or a missing script must not silently disarm the release gate.
  if [ $g6 -eq 2 ] && grep -q "G6 SKIP:" "$LOG_DIR/g6-real.log"; then
    # The reason embeds operator-supplied paths; a pipe would shift the awk fields of the report and a
    # double quote would break its JSON.
    skip_step G6 real-photo "$(grep -m1 "G6 SKIP:" "$LOG_DIR/g6-real.log" | cut -c10- | tr -d '|"')"
  elif [ $g6 -eq 0 ]; then
    record G6 real-photo PASS "$g6secs" g6-real.log
    printf '  PASS  %-40s %4ss\n' real-photo "$g6secs"
  else
    FAILED=$(( FAILED + 1 ))
    record G6 real-photo FAIL "$g6secs" g6-real.log
    printf '  FAIL  %-40s exit %s  logs/g6-real.log\n' real-photo "$g6"
  fi
elif [ "$LEVEL" = full ]; then
  skip_step G6 real-photo "set VH_GATE_ONNX, VH_GATE_PHOTOS and VH_GATE_REFERENCE to run it"
else
  skip_step G6 real-photo "smoke level"
fi

if [ $FAILED -eq 0 ]; then STATUS=pass; else STATUS=fail; fi

mkdir -p "$OUT"
{
  echo "# Acceptance report"
  echo
  echo "- project: visihue-mini"
  echo "- version: $VERSION"
  echo "- commit: $SHA"
  echo "- level: $LEVEL"
  echo "- started: $STAMP"
  echo "- min mIoU: $MIN_MIOU"
  echo "- result: $STATUS ($FAILED failed, $SKIPPED skipped)"
  echo
  echo "| gate | check | status | seconds |"
  echo "| --- | --- | --- | --- |"
  printf '%s' "$RECORDS" | while IFS='|' read -r gate name result secs log; do
    [ -n "$gate" ] && echo "| $gate | $name | $result | $secs |"
  done
  echo
  echo "Logs: artifacts/acceptance/logs/$STAMP/"
} >"$REPORT_MD"

{
  printf '{\n'
  printf '  "project": "visihue-mini",\n'
  printf '  "version": "%s",\n' "$VERSION"
  printf '  "commit": "%s",\n' "$SHA"
  printf '  "level": "%s",\n' "$LEVEL"
  printf '  "started": "%s",\n' "$STAMP"
  printf '  "minMiou": %s,\n' "$MIN_MIOU"
  printf '  "result": "%s",\n' "$STATUS"
  printf '  "failed": %s,\n' "$FAILED"
  printf '  "skipped": %s,\n' "$SKIPPED"
  printf '  "gates": [\n'
  printf '%s' "$RECORDS" | awk -F'|' 'NF>=4 { printf "    {\"gate\": \"%s\", \"check\": \"%s\", \"status\": \"%s\", \"seconds\": %s},\n", $1, $2, $3, $4 }' | sed '$ s/,$//'
  printf '  ]\n'
  printf '}\n'
} >"$REPORT_JSON"

printf '\n%s: %s\n' "$STATUS" "version $VERSION at $SHA"
printf 'report: %s\n' "$REPORT_MD"
printf 'json:   %s\n' "$REPORT_JSON"

if [ $FAILED -gt 0 ]; then exit 1; fi
exit 0
