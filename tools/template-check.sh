#!/usr/bin/env bash
# Builds and tests a template (templates/<id>) as a user's copy would, against this checkout's
# harness. The copy is outside this repository, so its configuration is isolated.
#   tools/template-check.sh templates/<id> [cargo-command [args...]]   (default: test)
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD

dir=${1:?usage: tools/template-check.sh templates/<id> [cargo-command [args...]]}
dir=${dir%/}
shift
[ -f "$dir/Cargo.toml" ] || { echo "$dir/Cargo.toml: not found" >&2; exit 1; }
url=$(sed -n 's/^quantum-agent-harness = { git = "\([^"]*\)".*/\1/p' "$dir/Cargo.toml")
[ -n "$url" ] || { echo "$dir/Cargo.toml: no quantum-agent-harness git dependency" >&2; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# -m: fresh mtimes, so the package is rebuilt and its env!("CARGO_MANIFEST_DIR") names this copy
tar -C "$root" --exclude=./.git --exclude=./.cargo --exclude=./target --exclude='.venv*' --exclude=__pycache__ -cf - . | tar -C "$work" -xmf -
export RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-$(sed -n 's/^channel = "\(.*\)"/\1/p' rust-toolchain.toml)}
[ $# -gt 0 ] || set -- test
cmd=$1
shift
cd "$work/$dir"
echo "-- $dir on this checkout's harness"
CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$root/target/templates} cargo "$cmd" \
  --config "patch.\"$url\".quantum-agent-harness.path=\"$root/crates/quantum-agent-harness\"" "$@"
