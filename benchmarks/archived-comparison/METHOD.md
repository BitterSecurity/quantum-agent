# Archive method and provenance

| Item | Server | Embedded |
| --- | --- | --- |
| Dataset | `server-2026-11-30` | `embedded-2026-11-30` |
| Source record | Structured per-point run export used by the final server tables | Structured per-point run export underlying the earlier W1 summary |
| Python target | LangGraph API container `langchain/langgraph-api:0.18.3-py3.12` | CPython 3.12.3, LangGraph 1.2.24, `create_react_agent` |
| Quantum Agent¹ target | Historical `langgraph-rs` server in the Quantum Agent lineage, release build with Rust 1.100.0 | Historical `langgraph-rs` library in the Quantum Agent lineage, release build with Rust 1.100.0 |
| Host | 16 vCPU Intel Xeon Gold 6338, 62.8 GiB RAM, Ubuntu 24.04.4, KVM, Linux 6.8, cgroup v2 | Same host class. Each test driver assigned 4 vCPU |
| Resources | API and queue each allocated up to 2 vCPU and 4 GB; Postgres allocated 4 vCPU and 16 GB; Redis allocated 2 vCPU and 4 GB | One process, no HTTP server. SQLite runs use WAL, synchronous NORMAL and async checkpointing. SQLite versions Python 3.45.1 / Rust 3.50.2 |
| Schedule | Open loop Poisson arrivals, paired configured conditions at 1 run/s, alternating run order; separate CPU target per implementation | Closed loop with 16 concurrent W1 agents, alternating run order |
| Observation | Three repeats per workload and target, 30 s warmup, 120 s window, extended to 300 s for two unstable W2 windows | Three repeats per storage and target, 30 s warmup, 120 s window |
| Mock model | Median first token 1,100 ms, lognormal σ 0.6, 85 tokens/s, 200 text tokens; synthetic timing | Same synthetic timing, W1 uses three model calls |
| Result check | Valid server repetitions only. Recorded output equivalence checked received runs; within-window completions counted separately | Recorded work contract checks model call counts and completed execution; within-window completions counted separately |

| Field | Definition |
| --- | --- |
| CPU per completed run | API plus queue cgroup CPU in the server window, or process CPU in the embedded window, divided by completed runs. Includes background CPU during the window. |
| Anonymous memory | Server API plus queue cgroup anonymous memory averaged in the window, or embedded steady process anonymous memory. Excludes file-backed memory. |
| RSS | Embedded process resident memory averaged in the window. Server RSS was not recorded in this export. |
| Framework overhead | Per-run elapsed time less the same run's simulated model time. Server elapsed time begins at scheduled send. |
| End-to-end latency | Per-run elapsed time including simulated model time. |
| Completed runs/s | Actual completions divided by the server window length or the elapsed time between driver marks for embedded runs. Work outside the window can still count toward output checks. |
| CPU target | Set an offered rate from the busier of API and queue using their baseline CPU per run and a target of 80% of a 1 vCPU request. The server gate checked overhead p99 ≤1 s for W1 or ≤3 s for W2, errors <0.1%, and ≥98% completion of offered arrivals by the drain deadline. The table reports in-window throughput separately. |
| Relative difference | Ratio of repeat medians. Divide Python LangGraph by Quantum Agent¹ for lower-is-better metrics and reverse the division for throughput. The range uses opposite extremes from the two sides. |

| Claim | Evidence limit |
| --- | --- |
| Trace each displayed result | The CSVs retain numeric summaries for all 36 selected repetitions. They omit per-request payloads, host identifiers, credentials, local paths, and unrelated targets. Completions are exact counts in the embedded export and reconstructed from unrounded completion rate × window length for the server. |
| Rebuild the historical numbers | Run `render.py --check` with Python 3.10 or later. It recomputes the tables from the CSVs offline; dependency provisioning and the original executable snapshots are unavailable for this archive. |
| Interpret tail latency | The original server export marks every included server point below its 2,000-run sample target. Treat p99 as descriptive. Short synthetic workloads and one reference host do not establish production behavior. |
| Measure current Quantum Agent | Use the public workload under the [benchmark index](../README.md) and keep those results separate from this archive. |

## Cloud cost model

| Input | Assumption |
| --- | --- |
| Pricing | [AWS Fargate Linux/x86, US East (N. Virginia)](https://aws.amazon.com/fargate/pricing/#Pricing_Examples). USD 0.000011244 per vCPU-second and USD 0.000001235 per GiB-second, checked December 8, 2026. |
| Deployment unit | One API task and one queue task. Each requests 2 vCPU and 4 GiB. Fargate prices requested resources, so the model uses those limits rather than observed CPU or memory. |
| Cost per 1,000 runs | Hourly cost per pair × 1,000 ÷ (median completed runs/s × 3,600). Rates come from the recorded CPU-target trials, each at its own configured arrival rate. |
| Monthly cost | Pair count × hourly cost × 730. Pair count is the target completed rate divided by the measured rate, rounded up, with one pair minimum. The example assumes continuous demand and linear scaling. |
| Excluded | PostgreSQL, Redis, model tokens, networking, storage charges, discounts, taxes, and spare capacity for failover. No cloud bill or production scaling test was collected. |
