# Consumer API notes

The `consumer/` project exercises the library through its public API. These are the integration points observed while building it.

| Area | Observation |
|---|---|
| Model types | The crate re-exports Quantum Agent and its LLM crate. A consumer can implement `ChatModel` without naming another Git dependency. |
| Prelude | The prelude exports `GenericFakeChatModel`, message helpers, and `ToolCall` for offline examples. |
| Async model return type | Custom `ChatModel::invoke` implementations use `quantum_agent::checkpoint::value::BoxFut`. |
| Model metadata | Supply `QuantumAgentOpts::model_info` to enable profile selection and summarization budgets. Use `ModelInfo::openai(&model, None)` for `ChatOpenAi` or fill `ModelInfo` for another model. |
| Graph execution | Wrap the `Graph` from `create_quantum_agent` or `create_quantum_agent_preset` in `Arc` before calling `invoke`. |
| Filesystem mode | `FilesystemBackend::new(root, true)` uses a virtual root. The second argument is an unnamed Boolean. |
| Planning | This library requires explicit `TodoListMiddleware` to provide `write_todos`, as Deep Agents 0.7.41 does. |

The [README](../README.md) uses the same Rust example as `consumer/src/bin/quickstart.rs`, and the repository checker compares them.
