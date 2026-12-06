# Historical LangGraph comparison

The table below transcribes a November 30, 2026 measurement of Python LangGraph and an earlier `langgraph-rs` implementation. It does **not** measure the `quantum-agent` 0.0.1 release in this repository. The original per-run files are unavailable in this public source tree, so these figures are an archival comparison, not a reproducible current benchmark.

## Workload and conditions

The W1 ReAct agent made three calls to the same deterministic mock chat model and used the same `lookup` and `calculate` tools, prompt, request schema, and final answer. Both drivers consumed streamed model events. The mock's `realistic` profile supplied model delay. Each process had four assigned virtual CPUs. Sixteen agents ran concurrently after a 30-second warm-up, followed by a 120-second measurement window. Each target ran three times, with target order reversed between repeats. The original summary reports zero failed runs and zero model-call mismatches across its measured points.

The Python target used CPython 3.12 and LangGraph 1.2.24. It built the agent with `create_react_agent`, which LangGraph v1 had deprecated. The Rust target used a release build of the earlier `langgraph-rs` runtime. The SQLite targets used one connection per process and `journal_mode=WAL`, `synchronous=NORMAL`; those settings were chosen for the comparison and were not the libraries' defaults. Python used SQLite 3.45.1 and Rust used bundled SQLite 3.50.2.

## Results at 16 concurrent agents

Values are the median of three runs. Parentheses give the minimum and maximum. Lower values mean less CPU time, less added latency, or less process memory for this workload.

| Storage | Metric | Python LangGraph | Earlier `langgraph-rs` |
| --- | --- | ---: | ---: |
| None | Process CPU per completed run, ms | 113.0 (111.5–113.1) | 14.7 (14.7–14.8) |
| None | Model-adjusted run overhead p50, ms | 25.5 (25.3–25.5) | 2.2 (2.2–2.2) |
| None | Steady anonymous process memory, MB | 90.8 (90.8–90.9) | 6.9 (6.8–7.0) |
| SQLite, checkpoint each step | Process CPU per completed run, ms | 119.8 (119.0–121.2) | 16.1 (16.0–16.4) |
| SQLite, checkpoint each step | Model-adjusted run overhead p50, ms | 28.9 (28.9–30.5) | 2.5 (2.5–2.6) |
| SQLite, checkpoint each step | Steady anonymous process memory, MB | 93.3 (92.7–93.8) | 9.1 (9.0–9.2) |
| SQLite, checkpoint each step | Model-adjusted run overhead p99, ms | 98.9 (81.0–116.5) | 103.4 (39.3–121.8) |

For this historical W1 workload without persistence, the Rust prototype recorded about 87% less process CPU per run, 91% less median model-adjusted overhead, and 92% less steady anonymous memory. With SQLite checkpointing, the corresponding reductions were about 87%, 91%, and 90%. These are comparisons of the reported medians, not estimates for the current Quantum Agent release. The overlapping SQLite p99 ranges do not establish a tail-latency advantage.

CPU per run is process CPU time during the measurement window divided by successful runs completed in that window. Model-adjusted overhead subtracts the mock model's time from each run's wall time. Steady anonymous memory is the measured process total, not memory per agent. Model time dominated total run time; these overhead values are not end-to-end user latency.

## Provenance and limits

The figures come from the archived November 30 embedded comparison summary, `benchmarks/embed/COMPARE-RUST.md`, in the pre-release measurement project. That summary names the `embed-cmp` run and records the medians, ranges, workload gate, and conditions above. Its linked raw run directory is not available in this repository, so the individual samples cannot be independently recalculated here. The source code and versions measured then differ from the public Quantum Agent release.

An earlier fairness audit found invalid server-capacity and serialization comparisons in other benchmark families. Those results are excluded here. The audit did not certify this later embedded run. This table also uses the older Python `create_react_agent` path. It does not predict performance for LangChain's newer `create_agent` path, a deployed API server, a real model, or an application built on the current Quantum Agent release.
