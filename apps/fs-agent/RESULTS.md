# File agent comparison with Deep Agents 0.7.41

This historical comparison, recorded in December 2026, used two agents over the same local directory. The Rust app used the constructor now named `create_quantum_agent_preset` and `FilesystemBackend`. The Python app used Deep Agents 0.7.41. Both received the same prompts, tools, and model responses for eight file-reading tasks.

The app was later moved into this repository and changed from manually ported file tools to `FilesystemBackend`. The timing data below predates that move. The offline request replay still compares the current app with the recorded Python requests. No new performance measurement was made after the move.

## Behavior

- The Python and Rust agents sent the same model requests when given the same recorded responses. In 80 replays, Rust introduced no request differences. Five normalized comparisons differed in both Python's self-replay and Rust because ripgrep returns a nondeterministic subset when a parallel search hits the result limit.
- The 120 recorded upstream file-tool cases matched the Rust implementation in the original comparison. `tests/golden.rs` checks them.
- Live model runs completed all 16 tasks on both sides. An earlier run had Python at 15/16 and Rust at 14/16 because the model counted grep headers as test functions. The tool output was the same, so the success difference reflected model variation.

## Method

| Component | Configuration |
|---|---|
| Fixture | python-dotenv 1.1.1 snapshot in `tasks/fixture/`; its SHA-256 is checked before and after each run |
| Tasks | Eight questions in `tasks/tasks.json`, judged by regular expressions |
| Tools | `ls`, `read_file`, `glob`, `grep`, and `write_todos`; both sides received matching descriptions and schemas |
| Paths | Virtual root, with paths outside it rejected |
| Model | OpenAI-compatible model, temperature 0, streaming; request field order matched |
| Checkpoint | SQLite WAL database, new for each run |
| Live run | Two runs of each task on each side, with starting order alternated |
| Replay run | Five runs of each task on each side, using one set of recorded Python responses and alternating starting order |

The Python environment used Python 3.12 and the pinned `python/requirements.txt`. The Rust binary used Rust 1.100 in release mode. The original live host had 16 vCPUs and a shared load of 3 to 9. The replay host had 16 vCPUs and a load of 0 to 1. These conditions limit comparisons across hosts.

The benchmark measured elapsed time from process start to exit, process CPU and peak RSS with `os.wait4`, model wait time at the proxy, and time to the first model request. Child `rg` processes are included in CPU and RSS.

## Recorded medians

| Metric | Python | Rust | Python / Rust |
|---|---:|---:|---:|
| Live successes | 16/16 | 16/16 | |
| Live elapsed time | 5.47 s | 3.18 s | 1.72 |
| Live model wait | 3.18 s | 3.02 s | 1.05 |
| Live framework time | 2.31 s | 0.151 s | 15 |
| Live time to first request | 1.80 s | 0.075 s | 24 |
| Live process CPU | 2.08 s | 0.033 s | 63 |
| Live peak RSS | 103 MB | 19.5 MB | 5.3 |
| Replay elapsed time | 2.143 s | 0.209 s | 10.2 |
| Replay time to first request | 1.663 s | 0.053 s | 31 |
| Replay process CPU | 1.941 s | 0.028 s | 69 |
| Replay peak RSS | 103.4 MB | 20.1 MB | 5.2 |
| Replay time between response and next request | 25.3 ms | 4.3 ms | 5.9 |
| Distribution size | 124.1 MB Python virtual environment | 12.8 MB Rust binary | 9.7 |

The replay medians cover 40 runs per side. Most Python time occurred before the first model request, during imports and agent construction. Rust's last response-to-exit interval was dominated by SQLite checkpoint synchronization. On the original host, moving the database to tmpfs reduced that interval from about 136 ms to 3–5 ms. One traced run had 19 Rust and 27 Python `fdatasync` calls.

An early proxy split response headers and bodies into two writes. TCP delayed acknowledgment added about 40 ms per request, so the benchmark was rerun with `TCP_NODELAY`. An early live run always started Python first, which favored Rust through prompt caching. Starting order was alternated for the reported data.

## Limits and reproduction

The live model gave different responses to identical first requests despite temperature 0. The live success rate and model-call counts therefore describe this sample, while the recorded replay isolates framework work. The historical timing values do not claim to measure the current source tree.

Upstream Deep Agents 0.7.41 can terminate a run on certain invalid virtual paths or symlinks rather than returning a tool error. The Rust comparison preserved that behavior. It did not exercise summarization, large-result offload, or parallel `write_todos` calls.

```sh
uv venv --python 3.12 apps/fs-agent/python/.venv
uv pip install --python apps/fs-agent/python/.venv/bin/python -r apps/fs-agent/python/requirements.txt
tools/consumer-check.sh --dir apps/fs-agent build --release
python3 apps/fs-agent/python/golden.py
export FS_AGENT_BIN="$PWD/target/fs-agent/release/fs-agent"
export FS_AGENT_UPSTREAM=<OpenAI-compatible-URL> FS_AGENT_UPSTREAM_KEY_FILE=<key-file> FS_AGENT_MODEL=<model>
python3 apps/fs-agent/python/bench.py live --out results/live --runs 2
python3 apps/fs-agent/python/bench.py replay --out results/replay --cassettes results/live --runs 5
```

`python/bench_all.sh <output-directory>` runs live, replay, size, and table generation on one host. The original raw benchmark outputs were retained outside this public repository. The checked-in recordings and golden cases support the offline behavior tests.
