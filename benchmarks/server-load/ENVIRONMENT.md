# Server load benchmark environment

## Host requirements

| Item | Requirement |
| --- | --- |
| OS | Linux on x86_64 with cgroup v2. `bench.py` reads container CPU and memory from `/sys/fs/cgroup`. |
| CPUs | 12 logical CPUs or more for a pinned run: 2 each for the API, the queue, and Redis, 4 for Postgres, and at least 2 for the load generator and the mock. The reference host had 16. On a smaller host, pass `--no-pin`. Results from an unpinned run are not comparable across hosts. |
| Memory | 32 GiB or more. The container limits add up to 28 GiB. |
| Docker | Docker Engine with BuildKit, and permission to run `docker` without `sudo`. `bench.py` reads `/proc/<pid>/cgroup` of each container's main process. |
| Tools | `taskset` from util-linux, `git`, Python 3.10 or later for `bench.py`, and Python with `venv` (or `uv`) for the LangGraph CLI |
| Rust | The toolchain in [`rust-toolchain.toml`](../../rust-toolchain.toml) (1.100) builds the load generator. The server image builds with the `rust:1.100-slim-bookworm` image. |
| Network | Access to Docker Hub, PyPI, and crates.io for the builds. Outbound HTTPS to LangSmith from the Python server containers. |
| LangSmith | An API key. The `langchain/langgraph-api` image refuses to start without a licence or a LangSmith key. It also reports executed runs and nodes to LangSmith, so a full run counts against that key's usage. |
| Ports | 127.0.0.1 ports 2690–2692, 2700–2701, 2710–2711, and 2720–2721 must be free |
| Load | A quiet host. `result.json` records the load average at start and end and the CPU steal time per point. |

## Recorded reference hardware

The November 30, 2026 results in the [benchmark overview](../README.md) come from this host.

| Item | Value |
| --- | --- |
| CPU | Intel Xeon Gold 6338 at 2.00 GHz, 16 vCPUs (8 cores with 2 threads each), AVX-512 |
| Memory | 62.8 GiB |
| Virtualization | KVM guest |
| OS | Ubuntu 24.04.4 LTS, Linux 6.8.0-106-generic, cgroup v2 |
| Docker | 29.10.0 |
| Rust | 1.100.0, Cargo's default release profile |
| Python LangGraph image | `langgraph build` on `langchain/langgraph-api:0.18.3-py3.12` with LangGraph CLI 0.4.43 |
| Python packages | langgraph 1.2.24, langgraph-prebuilt 1.1.3, langgraph-checkpoint 4.3.2, langgraph-checkpoint-postgres 3.2.1, langgraph-sdk 0.4.14, langchain-core 1.8.4, langchain 1.5.2, langchain-openai 1.8.5 |
| CPU placement | API 0–1, queue 2–3, Postgres 4–7, Redis 8–9, load generator and mock 10–15 |
| Load at start | Load average below 1.2 before the run |

## What a run records

`result.json` holds an `env` object for each run: the checkout commit and whether it has uncommitted changes, the CPU model, the logical CPU count, memory, the kernel, the OS, the cgroup version, the Docker version, `rustc --version`, the Python version, the SHA-256 of the load generator binary, the ID and repository digests of all four images, the CPU placement, and the load average. Each point adds the CPU steal share and the load average.
