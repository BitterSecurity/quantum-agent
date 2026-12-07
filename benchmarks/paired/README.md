# Quantum Agent vs Python LangGraph

| Item | Definition |
| --- | --- |
| Workload | One async node increments a counter and checkpoints state in memory. |
| Correctness | Check every response from 1 to 100, then read the final saved count. Abort on any failure. |
| Trials | Five fresh processes per engine by default. Alternate engine order across pairs. |
| Elapsed | 100 invocations plus the final checkpoint read. Excludes startup and graph construction. |
| Throughput | 100 divided by the measured elapsed interval. |
| CPU and RSS | GNU time measures whole-process user plus system CPU and peak RSS, including startup. CPU resolution is 10 ms. |
| Output | Median and min–max per engine, per-trial CSV, and environment metadata. |
| Scope | One graph thread with sequential invocations and in-memory persistence. Each runtime uses its default async executor. No model calls, SQLite, or server traffic. |

## Run

Use Linux, GNU time, Python 3.12 with venv support, and the repository's Rust toolchain. From the repository root:

```sh
python3.12 -m venv target/benchmark-venv
target/benchmark-venv/bin/python -m pip install -r benchmarks/paired/requirements.txt
cargo build --release --locked -p quantum-agent-examples --bin checkpoint_benchmark
target/benchmark-venv/bin/python benchmarks/paired/compare.py \
  --rust-bin target/release/checkpoint_benchmark --out target/benchmark-comparison
```

| File | Content |
| --- | --- |
| `results.md` | Comparison table |
| `samples.csv` | One row per engine and trial, including operation and error counts |
| `environment.json` | Checkout SHA, source modification status, toolchains, and platform |

Use a clean checkout, rebuild the Rust binary for each revision, and pick a fresh output directory for each run.
