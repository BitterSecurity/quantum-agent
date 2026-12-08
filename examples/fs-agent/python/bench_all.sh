#!/usr/bin/env bash
# One measured round: live runs on the real model, replay of the Python recordings to both sides,
# sizes, tables. Run from examples/fs-agent:
#   python/bench_all.sh results/<run> [live runs per side] [replay runs per side]
# Needs FS_AGENT_UPSTREAM, FS_AGENT_UPSTREAM_KEY_FILE, FS_AGENT_MODEL; FS_AGENT_PY and FS_AGENT_BIN
# override the interpreter and binary. If target/rg/rg exists it goes first on PATH, so the Python
# side greps with ripgrep the way it does wherever rg is installed.
set -euo pipefail
out=${1:?usage: python/bench_all.sh <out dir> [live runs] [replay runs]}
live_runs=${2:-2}
replay_runs=${3:-5}
[ -x target/rg/rg ] && export PATH="$PWD/target/rg:$PATH"
mkdir -p "$out"
{
  echo "commit ${BENCH_COMMIT:-$(git rev-parse HEAD 2>/dev/null || echo unknown)}"
  echo "host $(hostname) nproc $(nproc)"
  uptime
  echo "rg $(command -v rg || echo none)"
  echo "python ${FS_AGENT_PY:-python/.venv/bin/python}"
  echo "model ${FS_AGENT_MODEL:-}"
} > "$out/env.txt"
python3 python/bench.py live --out "$out/live" --runs "$live_runs"
python3 python/bench.py replay --out "$out/replay" --cassettes "$out/live" --runs "$replay_runs"
python3 python/bench.py size --out "$out"
python3 python/bench.py table --out "$out/live" --out "$out/replay" > "$out/tables.md"
uptime >> "$out/env.txt"
