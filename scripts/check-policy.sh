#!/usr/bin/env bash
# Enforce branch naming and commit format. Used by .githooks/commit-msg and CI.
set -uo pipefail

BRANCH=""
BASE=""

while [ $# -gt 0 ]; do
  case "$1" in
    --branch) BRANCH="$2"; shift 2 ;;
    --base) BASE="$2"; shift 2 ;;
    -h|--help) echo "usage: scripts/check-policy.sh [--branch NAME] [--base REF]"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

fail=0

if [ -z "$BRANCH" ]; then
  BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
fi

branch_ok() {
  case "$1" in
    main|dev) return 0 ;;
    feature/*|fix/*|doc/*|chore/*|hotfix/*|release/*) return 0 ;;
    *) return 1 ;;
  esac
}

if branch_ok "$BRANCH"; then
  echo "branch: $BRANCH ok"
else
  echo "branch: '$BRANCH' does not match main|dev|feature/*|fix/*|doc/*|chore/*|hotfix/*|release/*" >&2
  fail=1
fi

if [ -n "$BASE" ]; then
  case "$BRANCH" in
    main|dev)
      echo "branch: pull requests into dev/main come from a topic branch, got '$BRANCH'" >&2
      fail=1
      ;;
  esac

  pattern='^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\([a-z0-9./-]+\))?: .{1,72}$'
  bad=0
  total=0
  while IFS= read -r subject; do
    total=$(( total + 1 ))
    case "$subject" in
      Merge*|Revert*|fixup!*|squash!*) continue ;;
    esac
    if ! printf '%s' "$subject" | grep -Eq "$pattern"; then
      echo "commit: '$subject' is not Conventional Commits" >&2
      bad=$(( bad + 1 ))
    fi
  done <<EOF
$(git log --format=%s "$BASE"..HEAD 2>/dev/null)
EOF
  echo "commits: $total checked, $bad rejected"
  [ "$bad" -eq 0 ] || fail=1
fi

for f in AGENTS.md CONTRIBUTING.md docs/BRANCHING.md ACCEPTANCE.md README.md README.zh-CN.md; do
  if [ ! -f "$f" ]; then
    echo "docs: missing $f" >&2
    fail=1
  fi
done

if [ "$fail" -ne 0 ]; then
  echo "policy: FAIL" >&2
  exit 1
fi
echo "policy: ok"
