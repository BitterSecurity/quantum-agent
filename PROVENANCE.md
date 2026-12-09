# Source provenance

Quantum Agent is a separate Rust agent runtime framework. Parts of its source
derive from MIT-licensed work maintained by LangChain, Inc. The following
package versions were used during development. They identify source lineage,
not complete compatibility or a Quantum Agent release version.

| Reference package | Reference version |
| --- | --- |
| langgraph | 1.2.24 |
| langgraph-prebuilt | 1.1.3 |
| langgraph-checkpoint | 4.3.2 |
| langgraph-checkpoint-sqlite | 3.1.3 |
| langgraph-checkpoint-postgres | 3.2.1 |
| langgraph-checkpoint-conformance | 0.0.2 |
| langgraph-sdk | 0.4.14 |

The [LangGraph source](https://github.com/langchain-ai/langgraph) is distributed
under the MIT License. This repository retains the applicable LangChain
copyright notice and license terms in [LICENSE](LICENSE) and [NOTICE](NOTICE).
The API server and CLI are part of this release. The API crate implements the
HTTP interface independently. Its generated request schemas and captured
response fixtures are distributed under Elastic-2.0, as recorded in the
[API NOTICE](crates/quantum-agent-api/NOTICE). Modified A2UI JSON assets are
distributed under Apache-2.0 and documented beside those files.

## Gateway connection

The gateway layer of `quantum-agent-llm` (`crates/quantum-agent-llm/src/gateway/`, described in
[GATEWAY.md](crates/quantum-agent-llm/GATEWAY.md)) ports the gateway client of
[FreeHand](https://github.com/microsoft/FreeHand) (commit 114545c, 2026-12-08), which is MIT
licensed, Copyright (c) Microsoft Corporation: its wire selection by model name
(`session.gateway_route`), the model listing and context windows (`session.models_cache`), the
tolerant error reading (`agent.error_detail`, `_innermost`, `providers.check_json_reply`,
`image_input_error`) and the reasoning strip and retry. Its sign-in, auth store, service presets,
price table and `accounts` pinning are not ported. The gateway behavior it connects to was read
from [LiteLLM](https://github.com/BerriAI/litellm) v1.113.0 (`b9004d7`, MIT) and checked against a
running proxy; nothing of LiteLLM's source is copied.

## Harness

The `quantum-agent-harness` crate is a Rust port of the public [Deep Agents 0.7.41](https://github.com/langchain-ai/deepagents) API and behavior. Its agent creation loop also follows LangChain 1.5.2. The remote sandbox file operations and media classification follow the Deep Agents 0.7.41 implementation in `backends/sandbox.py`, `middleware/filesystem.py`, and `middleware/utils.py`. LangChain, Inc. retains its upstream copyright. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

The crate was developed in a separate repository, `quantum-agent-harness`, and moved into this repository with its history preserved. Its Deep Agents mapping is in [docs/harness/UPSTREAM.md](docs/harness/UPSTREAM.md).

### Rust API mapping

| Python source | Rust location |
|---|---|
| `deepagents.create_deep_agent` | `quantum_agent_harness::create_quantum_agent_preset` |
| `deepagents.backends` | `quantum_agent_harness::backends` |
| `deepagents.middleware` | `quantum_agent_harness::middleware` |
| `langchain.agents.create_agent` | `quantum_agent_harness::create_quantum_agent` |
| LangGraph runtime | [`quantum-agent`](crates/quantum-agent) |

The `examples/fs-agent/tasks/fixture` directory is a snapshot of [python-dotenv 1.1.1](https://github.com/theskumar/python-dotenv). Its BSD-style license and copyright notice are retained in [the fixture's LICENSE](examples/fs-agent/tasks/fixture/LICENSE). The fixture is used for comparison tests and is not part of the Rust crates.

Offline behavior checks compare file tools with recorded Deep Agents outputs. The remote sandbox backend has separate local transport tests. See [examples/fs-agent/RESULTS.md](examples/fs-agent/RESULTS.md) for the comparison method and its limits.
