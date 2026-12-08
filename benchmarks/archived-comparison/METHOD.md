# Archive method and provenance

The archive holds three recorded datasets. Each CSV row is one repetition, exported from the structured run record of that measurement. [`render.py`](render.py) builds every table from the CSVs.

| Item | Server | Postgres and Redis | Embedded |
| --- | --- | --- | --- |
| Dataset | `server-2026-11-30`, [server.csv](data/server.csv) | `storage-2026-12-04`, [storage.csv](data/storage.csv) | `embedded-2026-11-30`, [embedded.csv](data/embedded.csv) |
| Python target | LangGraph API image `langchain/langgraph-api:0.18.3-py3.12`, built with LangGraph CLI 0.4.43 | Same image | CPython 3.12.3, LangGraph 1.2.24, `create_react_agent` |
| Rust target¹ | Server of the earlier Rust runtime, release build with Rust 1.100.0 | A later build of the same server with fixes to its Postgres writes | Library of the earlier Rust runtime, release build with Rust 1.100.0 |
| Host | 16 vCPU Intel Xeon Gold 6338, 62.8 GiB RAM, Ubuntu 24.04.4, KVM, Linux 6.8, cgroup v2 ([details](../server-load/ENVIRONMENT.md#recorded-reference-hardware)) | Same host class | Same host class. Each test driver assigned 4 vCPU. |
| Resources | API and queue each limited to 2 vCPU and 4 GB, pinned to their own cores. Postgres 4 vCPU and 16 GB. Redis 2 vCPU and 4 GB. | No CPU or memory limits. One API and one queue process, 10 run slots. | One process, no HTTP server. SQLite runs use WAL, synchronous NORMAL, and async checkpointing. SQLite versions Python 3.45.1, Rust 3.50.2. |
| Schedule | Open-loop Poisson arrivals. Scenario A at 1 run/s for both. Scenario B at a separate CPU target per implementation. Alternating run order. | One run started per second for 60 seconds. Two repetitions per target, alternating. | Closed loop with 16 concurrent W1 agents, alternating run order |
| Observation | Three repetitions per workload and scenario. 30 s warm-up, 120 s window, extended to 300 s for two unsteady W2 windows. | Counters over the whole 60-run window plus 11 s for Postgres statistics to flush | Three repetitions per storage and target. 30 s warm-up, 120 s window. |
| Mock model | Lognormal time to first token, median 1,100 ms, sigma 0.6, 85 tokens/s, 200 text tokens ([profile](../server-load/profiles.json)) | Same | Same timing. W1 uses three model calls. |
| Result check | Every measured session's model calls equal the workload's. Completions inside the window are counted separately. | Every run returned the answer with no stream error | The recorded work contract checks model call counts and completed execution |

¹ The Rust columns measure an earlier Rust runtime from which Quantum Agent was derived. Its source is not public. The [server load benchmark](../server-load/) runs the server method against this repository's code. [Its METHOD.md](../server-load/METHOD.md#differences-from-the-recorded-run) lists how it differs from the recorded server run.

## Server

The [server load benchmark method](../server-load/METHOD.md) defines the topology, the workload, the schedule, the request shape, the scenarios, and the metrics. The recorded run used that method, with the differences that page lists. Every server metric in the CSV comes from that run.

| Column | Definition |
| --- | --- |
| `cpu_ms_per_run`, `api_cpu_ms_per_run`, `queue_cpu_ms_per_run` | cgroup CPU of the API and queue in the window, divided by completed runs. Includes background CPU during the window. |
| `idle_cpu_cores` | API plus queue CPU cores over 10 s with the server started and no load |
| `mem_anon_mib`, `mem_anon_peak_mib`, `idle_anon_mib` | API plus queue cgroup anonymous memory: the mean over the window, the peak over the point, and the value before the load. Excludes file-backed memory. |
| `overhead_*_ms` | Per-run elapsed time less the same run's model time at the mock. Elapsed time begins at the scheduled send. |
| `ttft_added_*_ms` | Client receive time of the answer's first token less the mock's send time of that token |
| `itl_*_ms` | Gaps between consecutive answer tokens at the client |
| `run_*_ms` | Per-run elapsed time including model time |
| `achieved_rate` | Completions inside the window divided by the window length |
| `pg_xact_per_run`, `pg_tup_writes_per_run`, `pg_cpu_ms_per_run`, `redis_cmds_per_run` | Database counters in the window divided by completed runs. They include background work. |
| `target_rate`, `worker_jobs` | Configured arrivals per second and queue run slots of the point |

The CPU target sets each implementation's offered rate from the busier of the API and the queue, using its scenario A CPU per run and a target of 80% of a 1 vCPU request. Scenario B points passed overhead p99 ≤ 1 s for W1 or ≤ 3 s for W2, errors < 0.1%, and ≥ 98% completion of the window's arrivals.

## Postgres and Redis per run

These rows come from a separate tool that counts database work per run on the same split API and queue topology. After three warm-up runs, it started one W1 or W2 run per second for 60 seconds with the same `runs/stream` request and `realistic` mock model profile as the server benchmark. Before the window it reset Redis statistics and took a `pg_stat_database` snapshot. After the window it waited 11 s for idle Postgres backends to report their statistics, then took the second snapshot.

| Column | Definition |
| --- | --- |
| `pg_xact_per_run` | Committed transactions across all databases, divided by runs |
| `pg_tup_writes_per_run` | Inserted, updated, and deleted tuples across all tables, including system catalogs, divided by runs |
| `table_writes_per_run` | The same for the server's own tables and their TOAST tables only |
| `pg_wal_kb_per_run` | `pg_stat_wal.wal_bytes` divided by runs, in kB of 1,000 bytes |
| `pg_cpu_ms_per_run`, `redis_cpu_ms_per_run` | Container cgroup CPU divided by runs |
| `redis_cmds_per_run` | Redis commands processed divided by runs |
| `run_row_bytes`, `thread_row_bytes` | Stored size of one run record and one thread record after the window |
| `run_p50_s`, `run_p99_s` | Run latency at the client, including model time |

The counters cover the whole window, so they include work that the servers do on timers. The Rust server stores run and thread records in different tables from the Python server, so the row sizes compare the records, not tables of the same schema.

## Evidence limits

| Claim | Evidence limit |
| --- | --- |
| Trace each displayed result | The CSVs keep numeric summaries for all 44 repetitions. They omit per-request payloads, host identifiers, credentials, local paths, and unrelated targets. Server completions are reconstructed from the unrounded completion rate × window length. |
| Rebuild the recorded numbers | Run `render.py --check` with Python 3.10 or later. It recomputes the tables from the CSVs offline. The original Rust executables are not available. |
| Interpret tail latency | Every scenario A point has fewer than 2,000 runs. Treat p99 as descriptive. Short synthetic workloads and one reference host do not establish production behaviour. |
| Compare the two Postgres datasets | They measured different builds with different methods. The December 4 build had fixes to its Postgres writes, and its servers ran without CPU limits. |
| Measure current Quantum Agent | Use the [server load benchmark](../server-load/) and keep those results separate from this archive. |

The cost estimates use the [cost model](../server-load/COST.md).
