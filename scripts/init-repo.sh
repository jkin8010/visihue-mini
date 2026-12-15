#!/usr/bin/env bash
# One-time git initialisation: initial commit on main, dev branch, optional release tag.
# Idempotent; re-run after the initial commit is a no-op.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

if ! git rev-parse --git-dir >/dev/null 2>&1; then
  git init -b main
fi

git add -A
if git rev-parse --verify HEAD >/dev/null 2>&1; then
  echo "history present, skipping initial commit"
else
  git commit -m "chore: initial import of visihue-mini"
fi

git config core.hooksPath .githooks
git branch -M main
git rev-parse --verify dev >/dev/null 2>&1 || git branch dev
git checkout main >/dev/null 2>&1 || true

TAG=v$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
if ! git rev-parse --verify "$TAG" >/dev/null 2>&1; then
  git tag -a "$TAG" -m "$TAG"
fi

echo "branches:"
git branch -vv
echo "tags: $(git tag | tr '\n' ' ')"

cat <<'TXT'

Next, in repository settings:
  1. protect main and dev: pull request required, 1 approval, ci status check, no force push
  2. allow squash merge only, auto-delete head branches
  3. require branches to be up to date before merge
  4. protect v* tags: maintainers only

Then push: git push -u origin main dev --follow-tags
TXT
