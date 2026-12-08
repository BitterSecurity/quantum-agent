# Server load benchmark

This benchmark compares this repository's API server with the Python LangGraph Agent Server under the same open-loop load. Both servers run the W1 agent against a mock model that gives both sides the same latency for the same call. Run it on your own Linux host to check the published comparison or to measure a change.

| File | Content |
| --- | --- |
| [`bench.py`](bench.py) | Builds the images, runs the measurements, and writes the report |
| [`loadgen/`](loadgen/src/main.rs) | Open-loop load generator and OpenAI-compatible mock model |
| [`server/`](server/src/main.rs) | W1 on Quantum Agent, built from this checkout by [`server/Dockerfile`](server/Dockerfile) |
| [`python/`](python/agents.py) | W1 on Python LangGraph, built with `langgraph build` from pinned [requirements](python/requirements.txt) |
| [`profiles.json`](profiles.json) | Mock model latency profiles and their sources |
| [METHOD.md](METHOD.md) | Topology, procedure, metric definitions, and validity rules |
| [ENVIRONMENT.md](ENVIRONMENT.md) | Host, toolchains, and the recorded reference hardware |
| [COST.md](COST.md) | Cloud cost model applied to the throughput results |

## Run the benchmark

Check the host against [ENVIRONMENT.md](ENVIRONMENT.md) first. Run every command from the repository root.

1. Install the pinned LangGraph CLI into a virtual environment:

	```sh
	python3 -m venv target/server-load-venv
	target/server-load-venv/bin/pip install -r benchmarks/server-load/requirements.txt
	```

2. Build the load generator and both server images:

	```sh
	python3 benchmarks/server-load/bench.py build --langgraph-cli target/server-load-venv/bin/langgraph
	```

3. Run a smoke check. It proves that both servers start, answer, and get measured:

	```sh
	python3 benchmarks/server-load/bench.py run --profile smoke --langsmith-key-file /path/to/langsmith-key --out target/server-load/smoke
	```

4. Run the full measurement on a quiet host:

	```sh
	python3 benchmarks/server-load/bench.py run --langsmith-key-file /path/to/langsmith-key --out target/server-load/reference
	```

The Python server image checks its licence against LangSmith at start and reports executed runs to LangSmith. Pass a LangSmith API key in a file with `--langsmith-key-file`, or set `LANGSMITH_API_KEY`. `bench.py` passes the key to the container by name, and it removes the key from the saved server logs.

## Read the output

| Path | Content |
| --- | --- |
| `summary.md` | Tables for scenario A and scenario B, and one row per measured point |
| `result.json` | Every point, the settings read back from each container, and the host record |
| `bench.log` | One line per point as the run proceeds |
| `raw/` | Arrival schedules, HdrHistogram logs, and server logs |

Run `python3 benchmarks/server-load/bench.py report DIR` to regenerate `summary.md` from `result.json`.

A `smoke` run uses 15-second windows and one repetition. Its numbers check the tool, not the servers. Compare servers only with the `reference` profile, on a host that meets [ENVIRONMENT.md](ENVIRONMENT.md), with CPU pinning on.

## Recorded results

The [benchmark overview](../README.md) shows the November 30, 2026 reference-hardware results. That run used the same W1 workload, mock model, schedule, topology, and scenarios as this benchmark. It measured an earlier Rust runtime from which Quantum Agent was derived, not this repository's code. [METHOD.md](METHOD.md#differences-from-the-recorded-run) lists every difference between that run and this benchmark. No reference-hardware result of this benchmark against this repository has been recorded yet.

## Limits

- W1 is the only workload. The recorded run also measured W2, a deep-agent workload with a sub-agent. W2 needs a deep-agent library on both sides, and this repository does not include one.
- The scale-out measurement of the recorded run (container start to first completed run) is not part of this benchmark.
- The mock model has synthetic timing. The results describe framework cost under one model latency profile, not production behaviour.
