#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
  echo "usage: tools/check.sh [--services] [--only step,step]"
  echo "steps: fmt build test clippy doc features layers naming templates examples deny release audit"
  echo "--services starts disposable Postgres and Redis containers; otherwise set LG_PG_URI, LG_STORE_PG_URI, LG_PG_SHALLOW_URI, LG_REDIS_URI"
}

SERVICES=0
ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --services) SERVICES=1 ;;
    --only) ONLY=",$2,"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
  shift
done
want() { [ -z "$ONLY" ] || [[ "$ONLY" == *",$1,"* ]]; }
step() { echo "== $1"; }

members=$(cargo metadata --no-deps --format-version 1 | jq -r '.packages[].name' | sort)

if [ "$SERVICES" = 1 ] && want test; then
  run_id="qa-check-$(date +%s)-$$"
  trap 'docker ps -aq --filter "label=qa.check=$run_id" | xargs -r docker rm -f >/dev/null' EXIT
  trap 'exit 143' TERM INT
  start() {
    local kind=$1 name=$run_id-$1 port=$2 ready=$3 count=$4; shift 4
    docker run -d --name "$name" --label "qa.check=$run_id" -p "127.0.0.1::$port" "$@" >/dev/null
    # -q would exit on the first match; Postgres prints the line once for its init server
    [ "$(grep -m "$count" -c "$ready" <(docker logs -f "$name" 2>&1))" = "$count" ]
    if [ "$kind" = pg ]; then
      for attempt in $(seq 1 60); do
        if docker exec "$name" pg_isready -h 127.0.0.1 -p 5432 -U postgres -d lgtest >/dev/null 2>&1; then
          break
        fi
        sleep 1
      done
      docker exec "$name" pg_isready -h 127.0.0.1 -p 5432 -U postgres -d lgtest >/dev/null
    fi
    docker port "$name" "$port/tcp" | sed -n 's/^127\.0\.0\.1://p' | head -1
  }
  pg_port=$(start pg 5432 "ready to accept connections" 2 -e POSTGRES_HOST_AUTH_METHOD=trust -e POSTGRES_DB=lgtest pgvector/pgvector:pg18 -c max_connections=500)
  redis_port=$(start redis 6379 "Ready to accept connections" 1 redis:7)
  for db in lgstore lgshallow; do docker exec "$run_id-pg" psql -qU postgres -c "CREATE DATABASE $db" >/dev/null; done
  export LG_PG_URI=postgresql://postgres@127.0.0.1:$pg_port/lgtest
  export LG_STORE_PG_URI=postgresql://postgres@127.0.0.1:$pg_port/lgstore
  export LG_PG_SHALLOW_URI=postgresql://postgres@127.0.0.1:$pg_port/lgshallow
  export LG_REDIS_URI=redis://127.0.0.1:$redis_port/2
  echo "services: postgres 127.0.0.1:$pg_port, redis 127.0.0.1:$redis_port"
fi

if want fmt; then
  step fmt
  python3 tools/budgets.py fmt
fi

if want build; then
  step build
  cargo build --workspace --all-targets --all-features --locked
fi

if want test; then
  step test
  for v in LG_PG_URI LG_STORE_PG_URI LG_PG_SHALLOW_URI LG_REDIS_URI; do
    [ -n "${!v:-}" ] || { echo "$v is not set: the Postgres/Redis tests would skip silently; pass --services or point it at a test database" >&2; exit 1; }
  done
  cargo test --workspace --all-features --locked --no-fail-fast
fi

if want clippy; then
  step clippy
  python3 tools/budgets.py clippy
fi

if want doc; then
  step doc
  tools/doc-check.sh
fi

if want features; then
  step features
  command -v cargo-hack >/dev/null || { echo "cargo-hack is not installed: cargo install cargo-hack --locked" >&2; exit 1; }
  cargo hack check --workspace --each-feature --locked
fi

if want layers; then
  step layers
  bad=0
  python3 tools/layers.py || bad=1
  while read -r head forbidden; do
    case "$head" in ''|'#'*) continue ;; esac
    head=${head%:}
    pkg=${head%@*}
    kinds=normal
    [ "$pkg" = "$head" ] || kinds=${head#*@}
    grep -qx "$pkg" <<<"$members" || continue
    closure=$(cargo tree -p "$pkg" -e "$kinds" --all-features --prefix none --format '{p}' | awk '{print $1}' | sort -u)
    for f in $forbidden; do
      if grep -qx "$f" <<<"$closure"; then echo "$pkg depends on $f" >&2; bad=1; fi
    done
  done < tools/boundaries.txt
  outside=$(cargo metadata --format-version 1 --all-features | jq -r --arg root "$PWD/" '.packages[] | select(.source == null) | .manifest_path | select(startswith($root) | not)')
  if [ -n "$outside" ]; then echo "path dependencies outside the repository:" >&2; echo "$outside" >&2; bad=1; fi
  py=$(find . \( -path ./examples/fs-agent/python -o -path ./examples/fs-agent/tasks \
    -o -path ./tools/public-audit.py -o -path ./tools/release_policy.py -o -path ./tools/test_release_policy.py \
    -o -path ./tools/layers.py -o -path ./tools/budgets.py \
    -o -path ./benchmarks/archived-comparison/render.py -o -path ./benchmarks/paired/compare.py \
    -o -path ./benchmarks/paired/langgraph_counter.py -o -path ./benchmarks/paired/requirements.txt \
    -o -path ./benchmarks/server-load \
    -o -path ./target -o -name '.venv*' -o -name __pycache__ -o -name .git \) -prune -o \
    \( -name '*.py' -o -name 'requirements*.txt' -o -name pyproject.toml \) -print)
  if [ -n "$py" ]; then echo "Python outside the permitted tools, benchmarks, and fs-agent fixtures:" >&2; echo "$py" >&2; bad=1; fi
  refs=$(grep -rnIE --exclude='*.md' --exclude=bundle.txt --exclude=check.sh --exclude-dir=target --exclude-dir=.git --exclude-dir='.venv*' \
    '(\.\./|projects/)(langgraph|deepagents)-rs\b|upstream/[l]ibs|path = "/' . || true)
  if [ -n "$refs" ]; then echo "paths into other repositories:" >&2; echo "$refs" >&2; bad=1; fi
  [ "$bad" = 0 ] || exit 1
  echo "layers: OK"
fi

if want naming; then
  step naming
  # The harness, its examples, and the templates use Quantum Agent names; the graph runtime
  # legitimately mirrors LangGraph terms (docs/harness/NAMING.md).
  bad=$(grep -rnIP --include='*.rs' '(?i)deep[ _-]?agents?|langgraph' crates/quantum-agent-harness examples/harness examples/fs-agent templates \
    | grep -vP '^[^:]+:\d+:\s*//' | perl -ne '
      BEGIN { open my $f, "<", "tools/naming-allow.txt" or die; my @a = map { chomp; quotemeta } <$f>; $allow = join "|", @a }
      my ($at, $code) = /^([^:]+:\d+:)(.*)$/; $code =~ s/(?<!\w)(?:$allow)(?!\w)//g;
      print if $code =~ /(?i)deep[ _-]?agents?|langgraph/' || true)
  if [ -n "$bad" ]; then echo "deepagents or LangGraph names in code (docs/harness/NAMING.md):" >&2; echo "$bad" >&2; exit 1; fi
  echo "naming: OK"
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
    tools/template-check.sh "templates/$id"
    tools/template-check.sh "templates/$id" clippy --all-targets -- -D warnings
  done
fi

if want examples; then
  step examples
  cargo run --locked --quiet -p quantum-agent-examples --bin quickstart | diff -u examples/graph/expected/quickstart.txt -
  for name in notes mini_deep; do
    cargo run --locked --quiet -p quantum-agent-harness-examples --bin "$name" | diff -u "examples/harness/expected/$name.txt" -
  done
  echo "examples: OK"
fi

if want deny; then
  step deny
  command -v cargo-deny >/dev/null || { echo "cargo-deny is not installed: cargo install cargo-deny --locked" >&2; exit 1; }
  cargo deny --locked check
fi

if want release; then
  step release
  python3 -m unittest discover -s tools -p 'test_release_policy.py'
fi

if want audit; then
  step audit
  python3 tools/public-audit.py
fi

echo "check: OK"
