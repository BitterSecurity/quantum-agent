# Benchmarks

The [historical Python LangGraph comparison](historical-langgraph-rs.md) gives a side-by-side view of the earlier `langgraph-rs` prototype. It is an archived result, not a measurement of this Quantum Agent release. The [current checkpoint backend comparison](#checkpoint-backend-comparison) measures this repository's public code.

| Comparison | Code measured | Result | Reason |
| --- | --- | --- | --- |
| Python LangGraph and earlier `langgraph-rs` | Historical implementations | [Archived W1 results](historical-langgraph-rs.md) | The measured Rust source predates this Quantum Agent release; original raw runs are unavailable here. |
| `MemorySaver` and file-backed `SqliteSaver` | Same compiled Quantum Agent graph | [Measured on 2026-12-06](results/2026-12-06.csv) | Different persistence guarantees; results apply to this workload. |
| Current Quantum Agent and Python LangGraph | Different implementations | No current result | The historical table cannot establish performance for the released source. |
| Quantum Agent and other Rust agent frameworks | Different APIs and persistence models | No current result | Earlier runs used a different source revision and did not establish one comparable feature set across all targets. |
| Quantum Agent API and another agent server | Different server deployments | No current result | Earlier capacity runs used unequal worker limits. They cannot establish current API throughput. |

A current cross-framework result needs pinned versions, equivalent work and output checks, raw samples, and documented resource limits.

## Checkpoint backend comparison

This benchmark compares Quantum Agent's `MemorySaver` and file-backed `SqliteSaver` while running the same one-node graph. It measures checkpointed graph execution, including state reads and writes. It does not compare Quantum Agent with another framework or measure model latency.

### Workload

The graph increments one integer. Each trial invokes the compiled graph 100 times on one thread, checks every returned count, and reads the saved count after the last invocation. A new saver and a new SQLite database are used for each trial. The measured interval includes graph invocation, output checks, and the final checkpoint read. It excludes graph compilation, saver setup, database creation, and database removal.

Five trials run for each backend. The order alternates by trial to reduce warmup and machine-load bias. SQLite uses the backend's default connection settings and a temporary file on the local filesystem. The benchmark reports the elapsed time for each set of 100 operations and a failure count. A nonzero failure count makes the command fail.

### Run it

From the repository root, run:

```sh
cargo run --release --locked -p quantum-agent-examples --bin checkpoint_benchmark
```

The command prints CSV rows with `backend`, `trial`, `operations`, `elapsed_ns`, and `failures`. Keep the release profile and the same filesystem when comparing runs.

### Results

On 2026-12-06, the command completed with zero invocation or checkpoint errors. The table shows elapsed time per 100 checkpointed graph invocations. Each backend ran five trials in alternating order.

| Backend | Median | Range | Trials | Errors |
| --- | ---: | ---: | ---: | ---: |
| `MemorySaver` | 5.181 ms | 4.581 to 7.662 ms | 5 | 0 |
| File-backed `SqliteSaver` | 1,676.951 ms | 1,364.663 to 2,563.751 ms | 5 | 0 |

The [raw samples](results/2026-12-06.csv) contain all ten trials. Every invocation returned the expected count, and each trial read the final count from its saver. The benchmark used public source revision `e98b423810910ad4fe6c85cd019bf01ac3a70847`, Rust 1.100.1, an Intel Core Ultra 7 155H, and a WSL2 Linux filesystem for SQLite. The machine had 18 logical CPUs. The host was shared; load average readings during the work ranged from 1.41 to 2.87, including build time. The benchmark did not profile the limiting operation, so the cause of the gap remains unverified.

SQLite writes to a file; MemorySaver keeps checkpoints in process memory. The two backends have different persistence guarantees. These timings do not predict application throughput or establish which backend to use.
