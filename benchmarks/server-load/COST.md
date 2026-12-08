# Cloud cost model

The cost estimates in the [benchmark overview](../README.md) and in a run's `summary.md` convert scenario B throughput into AWS Fargate compute prices. They are a model, not a bill.

| Input | Assumption |
| --- | --- |
| Prices | [AWS Fargate Linux/x86, US East (N. Virginia)](https://aws.amazon.com/fargate/pricing/#Pricing_Examples): USD 0.000011244 per vCPU-second and USD 0.000001235 per GiB-second, checked December 8, 2026 |
| Deployment unit | One API task and one queue task, each with 2 vCPU and 4 GiB, as the benchmark limits them. Fargate charges for requested resources, so the model uses the limits, not the observed CPU or memory. One pair costs 4 vCPU and 8 GiB per second. |
| Throughput | The median completed runs/s of the scenario B points at the server's own HPA target rate |
| Cost per 1,000 runs | Pair price per second × 1,000 ÷ throughput |
| Monthly cost at a target rate | Pairs × pair price per hour × 730. Pairs = target rate ÷ throughput, rounded up, at least one. |
| Excluded | Postgres, Redis, model tokens, networking, storage, discounts, taxes, and spare capacity for failover |

The model assumes continuous demand and linear scaling at the measured rate. No production scaling test or cloud bill backs it. Scenario B offers each server its own rate, so the cost ratio depends on where the HPA target puts each server, not on CPU per run alone.
