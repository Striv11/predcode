#!/usr/bin/env bash
# Single quality gate used by CI and by build-lab before every push.
set -euo pipefail
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
# WASM build + Node parity test. Required in CI; skipped locally if the toolchain is missing.
if rustup target list --installed 2>/dev/null | grep -q wasm32-unknown-unknown && command -v node >/dev/null; then
  cargo build --target wasm32-unknown-unknown --release --lib
  node web/test/parity.mjs
  node web/test/melody.mjs
  node web/test/text.mjs
  node web/test/share.mjs
  node web/test/perf.mjs
  node web/test/e2e.mjs
elif [ -n "${CI:-}" ]; then
  echo "wasm32 target and node are required in CI" >&2
  exit 1
else
  echo "skipping WASM parity test (need wasm32-unknown-unknown target and node)"
fi
