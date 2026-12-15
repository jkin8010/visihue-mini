#!/usr/bin/env bash
# Rebuild the CUDA binary inside the training container and refuse to continue on a stale one.
#
# rsync keeps source mtimes, so cargo can decide nothing changed; the binary is then silently the
# previous one. Run this script inside a CUDA-enabled container with the repository mounted at
# /work and the home directory at /h.
set -x
export CUDA_PATH=/usr/local/cuda CARGO_HOME=/h/.cargo RUSTUP_HOME=/h/.rustup
export PATH=/h/.cargo/bin:/usr/local/cuda/bin:$PATH
cd /work
# Touching one file of the crate is enough: the crate is a single compilation unit.
find src -name "*.rs" -exec touch {} +
cargo build --release --features cuda 2>&1 | tail -3
test "${PIPESTATUS[0]}" -eq 0 || { echo BUILD_FAILED; exit 1; }
find target/release/visihue-mini -newer src/train.rs | grep -q . || { echo STALE_BINARY; exit 1; }
echo BUILD_OK
