# Server load benchmark method

This page defines what [`bench.py`](bench.py) runs and measures. The [README](README.md) explains how to run it.

## Servers and topology

| Item | Python LangGraph | Quantum Agent |
| --- | --- | --- |
| Image | `langgraph build` of [`python/`](python/) on `langchain/langgraph-api:0.18.3-py3.12` | [`server/Dockerfile`](server/Dockerfile): this checkout's crates by path, Rust 1.100, Cargo's default release profile, `debian:bookworm-slim` runtime |
| Workload code | [`python/agents.py`](python/agents.py), `create_react_agent` from [pinned packages](python/requirements.txt) | [`server/src/main.rs`](server/src/main.rs), the same graph built with `quantum-agent` |
| API container | Image entry point, `N_JOBS_PER_WORKER=0` | Server binary, `N_JOBS_PER_WORKER=0` |
| Queue container | `/storage/queue_entrypoint.sh` | Server binary with `worker` |

Each server runs in the split topology of the langgraph-cloud Helm chart (chart 0.3.5, [values.yaml](https://github.com/langchain-ai/helm/blob/main/charts/langgraph-cloud/values.yaml)). The API container accepts requests and executes no runs. The queue container executes runs.

| Component | CPU limit | Memory limit | Image |
| --- | ---: | ---: | --- |
| API | 2 vCPU | 4 GiB | per server |
| Queue | 2 vCPU | 4 GiB | per server |
| Postgres | 4 vCPU | 16 GiB | `pgvector/pgvector:pg18`, `max_connections=3000` |
| Redis | 2 vCPU | 4 GiB | `redis:6` |

Docker applies the limits (`--cpus`, `--memory`, `--memory-swap`). With pinning on, `bench.py` also gives each component its own whole physical cores (`--cpuset-cpus`, SMT siblings together) in the order API, queue, Postgres, Redis. The load generator and the mock model get the remaining CPUs through `taskset`. Both servers use host networking and listen on 127.0.0.1. The containers run without the image health check, as Kubernetes ignores Docker `HEALTHCHECK`. Only one server runs at a time.

## Workload

W1 is a ReAct agent with two tools, as `create_react_agent` builds it with a system prompt and no other options. One run makes three model calls. The first call returns a `lookup` tool call. The second returns a `calculate` tool call. The third returns the answer, which starts with `W1 done`.

## Mock model

The mock model ([`loadgen mock-llm`](loadgen/src/main.rs)) is an OpenAI-compatible chat completions endpoint. The `[w1]` marker in the system prompt and the number of assistant messages since the last user message select the scripted answer. The `realistic` profile in [`profiles.json`](profiles.json) sets the timing.

| Parameter | Value |
| --- | --- |
| Time to first token | Lognormal, median 1,100 ms, sigma 0.6 |
| Output speed | 85 tokens/s |
| Text answer length | 200 tokens, one token per SSE chunk |
| Tool-call answer | One chunk at the time to first token |
| Determinism | A 64-bit hash of (seed, session id, call kind, assistant turn) draws each time to first token, so both servers get the same latency for the same call |

The mock records each session's model time: for each call, from request receipt to the last chunk handed to the connection. It also records when it sent the first token of the answer. The session id comes from the `[sid=…]` text in the user message.

## Load

Each point replays one arrival schedule. Arrivals form a Poisson process from a seed derived from the point key, so both servers of a point get the same file. A dedicated dispatcher thread hands each arrival to the load generator's runtime at its scheduled instant, with no concurrency cap.

One session sends the requests that `useStream` in `@langchain/langgraph-sdk` 1.9.2 sends for a chat UI that reads `messages`:

1. `POST /threads`.
2. `POST /threads/{id}/runs/stream` with `stream_mode` `["messages-tuple", "values"]`, `on_disconnect` `cancel`, and `stream_resumable` `false`.

A session succeeds when both requests return 2xx, the stream has no `error` event, and the answer `W1 done` arrives. Latency runs from the scheduled instant to the end of the stream, so it includes thread creation and any queueing in the load generator.

## Procedure

1. Start Postgres, Redis, and the mock model.
2. For each server, start it once on an empty database, then keep that database as the server's template.
3. Run one functional check per server with `runs/wait`. Both servers must return `W1 done` and make exactly three model calls.
4. For each point, do these steps:
	1. Run Postgres `CHECKPOINT`, then wait 3 seconds.
	2. Copy the server's template to a fresh `bench` database and flush Redis.
	3. Start the API container, wait for `/ok`, then start the queue container and wait for `/ok`.
	4. Read back the applied settings. Abort if they differ from the point's settings or from the other server's limits.
	5. Measure idle CPU for 10 seconds with no load.
	6. Replay the schedule: 30 seconds of warm-up, then a 120-second window.
	7. Wait for open sessions until the timeout, then stop both containers.
5. Alternate the server order between repetitions: Python first in repetition 1, Quantum Agent first in repetition 2, and so on.

The load generator prints a marker at the start and at the end of the window. `bench.py` reads the cgroup CPU counters of every container and the database counters at those two markers.

## Scenarios

**A. Same offered rate.** Both servers get 1 run/s per API and queue pair, with the same schedule, run slots, and pools. Three repetitions.

**B. Throughput at the HPA CPU target.** The chart scales pods at 80% CPU of a 1 vCPU request. For each server, `bench.py` takes the median CPU per run of the API and of the queue from scenario A. It computes the rate at which each pod would use 0.8 vCPU, and offers the lower of the two rates. That rate is capped at 64 runs/s and at the rate whose run slots reach the connection limits. Three repetitions, alternating. If most repetitions fail the service level, one more point runs at 0.7 of the rate. The capacity is the highest rate whose repetitions mostly pass.

## Settings per point

| Setting | Value, the same for both servers |
| --- | --- |
| Queue run slots (`N_JOBS_PER_WORKER`) | max(10, ceil(rate × expected run time × 2)). Expected run time is 6.3 s for W1. At 1 run/s this gives 13. |
| Postgres pool per process | max(150, run slots) |
| Redis connections per process | max(2000, 4 × run slots) |
| Open files | 1,048,576 |
| Tracing | Off |

The run slot rule is the upstream sizing rule (queue workers = throughput × run time ÷ `N_JOBS_PER_WORKER`) solved for one queue worker, with a headroom of 2. With a headroom of 1.5, waiting for a free slot alone broke the service level at low rates on both servers.

## Metrics

| Metric | Definition |
| --- | --- |
| Server CPU per run | API plus queue cgroup CPU time between the window markers, divided by the runs that completed in the window. It includes background work during the window. |
| API or queue CPU per run | The same for one container |
| Idle CPU | API plus queue CPU cores used with the server started and no load, over 10 seconds before the load. It is not subtracted from CPU per run. |
| Anonymous memory | API plus queue cgroup `anon` memory, sampled every 0.5 s. Mean is over the window. Peak is over the whole point. It excludes page cache. |
| Framework overhead | Session latency minus the session's model time at the mock |
| Added time to first answer token | Client receive time of the answer's first token minus the time the mock sent it |
| Inter-token gap | Time between consecutive answer tokens at the client |
| End-to-end latency | Session latency, including model time |
| Completed runs/s | Successful sessions that ended inside the window, divided by the window |
| Postgres transactions, row writes, and WAL per run | `pg_stat_database` commits and tuple writes, and `pg_stat_wal.wal_bytes`, between the window markers, divided by completed runs. They include background work. A kB is 1,000 bytes. |
| Postgres or Redis CPU per run | The container's cgroup CPU time between the markers, divided by completed runs |
| Redis commands per run | `total_commands_processed` between the markers, divided by completed runs |

Latency percentiles come from HdrHistograms with 3 significant digits. The summary reports the median and the minimum and maximum over repetitions. A relative difference divides the Python median by the Quantum Agent median for lower-is-better metrics, and the reverse for throughput. Its range uses opposite extremes of the two sides. Ranges are observed bounds, not confidence intervals.

## Validity and service level

A point is invalid when any of these hold:

- The load generator and the mock together use more than 50% of the load CPUs.
- The send lag p99 exceeds 1 ms, or the load generator dropped an arrival.
- A server container exited.

Latency summaries use valid points only. CPU, memory, and database work per run use every point that completed runs.

A point passes the service level when it is valid, overhead p99 is at most 1 s, fewer than 0.1% of sessions fail, every measured session made exactly three model calls, and at least 98% of the window's arrivals completed. A model-call mismatch aborts the run.

When completions per second vary more than the schedule's own arrivals (coefficient of variation more than 0.10 above), the point runs once more with a 300-second window. The longer point replaces it, and its `first_attempt` field keeps the first point's summary.

A point with fewer than 2,000 measured runs carries `low_n`. Its p99 rests on fewer than 20 tail samples. Every scenario A point at 1 run/s is `low_n`.

## Differences from the recorded run

The [benchmark overview](../README.md) shows a run recorded on November 30, 2026, on the reference hardware in [ENVIRONMENT.md](ENVIRONMENT.md). This benchmark is a public, reduced form of the tool that produced it.

| Item | Recorded run | This benchmark |
| --- | --- | --- |
| Rust server | An earlier Rust runtime from which Quantum Agent was derived. Its source is not public. | This checkout's `quantum-agent`, `quantum-agent-llm`, and `quantum-agent-api` crates |
| Rust process isolation | A systemd scope per component with `AllowedCPUs`, `CPUQuota`, and `MemoryMax` | A Docker container per component with the same CPU and memory limits, like the Python side |
| Workloads | W1 and W2 | W1 only |
| Scale-out | Container start to first run, image size | Not included |
| Limiter of a failed point | Classified from per-thread CPU | Not classified. Per-component CPU is in `result.json`. |
| Postgres WAL per run | Not recorded in this run. A separate run on December 4, 2026 measured it. | Recorded for every point |
| Python Go core and pprof ports | Fixed ports inside the ephemeral port range, reserved with `sysctl` | Fixed ports below the ephemeral port range, so no `sysctl` change is needed |

The Python side, the workload, the mock model and its profile, the schedule, the request shape, the topology and limits, the run slot and pool rules, the scenarios, and the service level are the same.
