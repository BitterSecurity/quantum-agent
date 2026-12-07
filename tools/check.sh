#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
  echo "usage: tools/check.sh [--only step,step]"
  echo "steps: fmt build test clippy doc boundaries naming consumer templates"
}

ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --only) ONLY=",$2,"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
  shift
done
want() { [ -z "$ONLY" ] || [[ "$ONLY" == *",$1,"* ]]; }
step() { echo "== $1"; }

if want fmt; then
  step fmt
  budget=$(cat tools/fmt-lines.max)
  out=$(cargo fmt --all --check 2>&1) || true
  if grep -q '^error' <<<"$out"; then echo "$out" >&2; exit 1; fi
  count=$(grep -cE '^[+-]' <<<"$out" || true)
  echo "rustfmt changed lines: $count (budget $budget)"
  [ "$count" -le "$budget" ] || { echo "rustfmt changed lines rose above tools/fmt-lines.max" >&2; exit 1; }
fi

if want build; then
  step build
  cargo build --workspace --all-targets --all-features --locked
fi

if want test; then
  step test
  cargo test --workspace --all-features --locked --no-fail-fast
fi

if want clippy; then
  step clippy
  budget=$(cat tools/clippy-warnings.max)
  messages=$(cargo clippy --workspace --all-targets --all-features --locked --message-format=json)
  count=$(jq -c 'select(.reason == "compiler-message" and .message.level == "warning" and .message.code != null)
      | [.package_id, .message.code.code, (.message.spans[] | select(.is_primary) | .file_name, .line_start, .column_start)]' <<<"$messages" \
    | sort -u | wc -l)
  echo "clippy warnings: $count (budget $budget)"
  [ "$count" -le "$budget" ] || { echo "clippy warnings rose above tools/clippy-warnings.max" >&2; exit 1; }
fi

if want doc; then
  step doc
  for features in "" --all-features; do
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --locked --workspace $features
  done
  echo "doc: OK"
fi

if want boundaries; then
  step boundaries
  bad=0
  closure=$(cargo tree -p quantum-agent-harness -e normal,dev,build --all-features --prefix none --format '{p}' | awk '{print $1}' | sort -u)
  for f in $(cat tools/boundaries.txt); do
    if grep -qx "$f" <<<"$closure"; then echo "quantum-agent-harness depends on $f" >&2; bad=1; fi
  done
  outside=$(cargo metadata --format-version 1 --all-features | jq -r --arg root "$PWD/" '.packages[] | select(.source == null) | .manifest_path | select(startswith($root) | not)')
  if [ -n "$outside" ]; then echo "path dependencies outside the repository:" >&2; echo "$outside" >&2; bad=1; fi
  refs=$(grep -rnIE --exclude='*.md' --exclude=check.sh --exclude-dir=target --exclude-dir=.git '(\.\./|projects/)(langgraph|deepagents)-rs\b|upstream/libs|path = "/' . || true)
  if [ -n "$refs" ]; then echo "paths into other repositories:" >&2; echo "$refs" >&2; bad=1; fi
  [ "$bad" = 0 ] || exit 1
  echo "boundaries: OK"
fi

if want naming; then
  step naming
  bad=$(grep -rnIP --include='*.rs' '(?i)deep[ _-]?agents?|langgraph' crates $(ls -d consumer apps templates 2>/dev/null) \
    | grep -vP '^[^:]+:\d+:\s*//' | perl -ne '
      BEGIN { open my $f, "<", "tools/naming-allow.txt" or die; my @a = map { chomp; quotemeta } <$f>; $allow = join "|", @a }
      my ($at, $code) = /^([^:]+:\d+:)(.*)$/; $code =~ s/(?<!\w)(?:$allow)(?!\w)//g;
      print if $code =~ /(?i)deep[ _-]?agents?|langgraph/' || true)
  if [ -n "$bad" ]; then echo "deepagents or LangGraph names in code (docs/NAMING.md):" >&2; echo "$bad" >&2; exit 1; fi
  echo "naming: OK"
fi

if want consumer; then
  step consumer
  for dir in consumer apps/*/; do
    [ -f "$dir/Cargo.toml" ] || continue
    tools/consumer-check.sh --dir "$dir"
  done
fi

if want templates; then
  step templates
  ids=$(jq -r '.[].id' templates/index.json)
  dirs=$(cd templates && ls -d */ | tr -d /)
  [ "$(sort <<<"$ids")" = "$(sort <<<"$dirs")" ] || { echo "templates/index.json ids differ from the templates/ directories" >&2; exit 1; }
  rustfmt --edition 2024 --check templates/*/src/*.rs
  for id in $ids; do
    jq -e '.graphs.agent == ".:build_graph" and .env == ".env"' "templates/$id/quantum-agent.json" >/dev/null ||
      { echo "Template $id must configure the agent graph and .env" >&2; exit 1; }
    tools/consumer-check.sh --dir "templates/$id"
    tools/consumer-check.sh --dir "templates/$id" clippy --all-targets -- -D warnings
  done
fi

echo "check: OK"
