# Provenance

Quantum Agent Harness is a Rust port of the public [Deep Agents 0.7.41](https://github.com/langchain-ai/deepagents) API and behavior. The agent creation loop also follows LangChain 1.5.2. The remote sandbox file operations and media classification follow the Deep Agents 0.7.41 implementation in `backends/sandbox.py`, `middleware/filesystem.py`, and `middleware/utils.py`. LangChain, Inc. retains its upstream copyright. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

The Rust library was developed in a separate repository and imported into this standalone project. Its public history starts with one initial commit. This file records the public upstream references without exposing the separate repository's history.

## Rust API mapping

| Python source | Rust location |
|---|---|
| `deepagents.create_deep_agent` | `quantum_agent_harness::create_quantum_agent_preset` |
| `deepagents.backends` | `quantum_agent_harness::backends` |
| `deepagents.middleware` | `quantum_agent_harness::middleware` |
| `langchain.agents.create_agent` | `quantum_agent_harness::create_quantum_agent` |
| LangGraph runtime | [Quantum Agent](https://github.com/BitterSecurity/quantum-agent) |

The `examples/fs-agent/tasks/fixture` directory is a snapshot of [python-dotenv 1.1.1](https://github.com/theskumar/python-dotenv). Its BSD-style license and copyright notice are retained in [the fixture's LICENSE](examples/fs-agent/tasks/fixture/LICENSE). The fixture is used for comparison tests and is not part of the Rust crate.

Offline behavior checks compare file tools with recorded Deep Agents outputs. The remote sandbox backend has separate local transport tests. See [examples/fs-agent/RESULTS.md](examples/fs-agent/RESULTS.md) for the comparison method and its limits.
