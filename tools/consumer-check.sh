#!/usr/bin/env bash
# Builds and tests an example (consumer/ by default, or --dir apps/<name> or templates/<id>).
# Git templates are patched to this checkout's harness. Examples with path dependencies use
# the copied sibling crate. The copy is outside this repository, so its configuration is isolated.
#   tools/consumer-check.sh [--dir DIR] [cargo-command [args...]]   (default: test)
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD

dir=consumer
if [ "${1:-}" = "--dir" ]; then
  dir=${2%/}
  shift 2
fi
[ -f "$dir/Cargo.toml" ] || { echo "$dir/Cargo.toml: not found" >&2; exit 1; }

url=$(sed -n 's/^quantum-agent-harness = { git = "\([^"]*\)".*/\1/p' "$dir/Cargo.toml")
path=$(sed -n 's/^quantum-agent-harness = { path = "\([^"]*\)".*/\1/p' "$dir/Cargo.toml")
[ -n "$url" ] || [ -n "$path" ] || { echo "$dir/Cargo.toml: no harness dependency" >&2; exit 1; }

if [ "$dir" = consumer ]; then
  readme=$(awk '/^```rust$/{f=1;next}/^```$/{f=0}f' README.md)
  [ "$readme" = "$(cat consumer/src/bin/quickstart.rs)" ] || { echo "README.md's Rust block differs from consumer/src/bin/quickstart.rs" >&2; exit 1; }
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# -m: fresh mtimes, so the package is rebuilt and its env!("CARGO_MANIFEST_DIR") names this copy
tar -C "$root" --exclude=./.git --exclude=./.cargo --exclude=./target --exclude='.venv*' --exclude=__pycache__ -cf - . | tar -C "$work" -xmf -
export RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-$(sed -n 's/^channel = "\(.*\)"/\1/p' rust-toolchain.toml)}
[ $# -gt 0 ] || set -- test
cmd=$1
shift
cd "$work/$dir"
if [ -n "${CARGO_TARGET_DIR:-}" ]; then
  target=$CARGO_TARGET_DIR
else
  case "$dir" in templates/*) target=$root/target/templates ;; *) target=$root/target/$(basename "$dir") ;; esac
fi
if [ -n "$url" ] && [ -f Cargo.lock ]; then
  echo "-- $dir on the pinned harness revision, committed Cargo.lock"
  CARGO_TARGET_DIR=$target cargo "$cmd" --locked "$@"
fi
echo "-- $dir on this checkout's harness"
if [ -n "$url" ]; then
  CARGO_TARGET_DIR=$target cargo "$cmd" \
    --config "patch.\"$url\".quantum-agent-harness.path=\"$root/crates/quantum-agent-harness\"" "$@"
else
  CARGO_TARGET_DIR=$target cargo "$cmd" "$@"
fi
