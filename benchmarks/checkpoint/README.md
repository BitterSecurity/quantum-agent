# Checkpoint backends

| Backend | Median elapsed | Range | Trials | Errors |
| --- | ---: | ---: | ---: | ---: |
| Memory | 5.181 ms | 4.581–7.662 ms | 5 | 0 |
| File-backed SQLite | 1,676.951 ms | 1,364.663–2,563.751 ms | 5 | 0 |

| Item | Recorded setup |
| --- | --- |
| Samples | [2026-12-06 CSV](2026-12-06.csv) |
| Source | [Public commit e98b423](https://github.com/BitterSecurity/quantum-agent/tree/e98b423810910ad4fe6c85cd019bf01ac3a70847) |
| Work | 100 serial increments on one thread. Check each response and the final saved count. |
| Timing | Invocation, state reads and writes, and final check. Excludes graph and saver setup. |
| Order | Five fresh savers per backend. Alternate backend order each trial. |
| Environment | Rust 1.100.1, Intel Core Ultra 7 155H, 18 logical CPUs, WSL2 Linux filesystem. Shared host. |
| Limit | The backends provide different durability. This run did not profile SQLite's bottleneck. |

## Run

From the repository root:

```sh
cargo run --release --locked -p quantum-agent-examples --bin checkpoint_benchmark
```
