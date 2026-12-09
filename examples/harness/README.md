# Examples

Each example runs without a network connection and uses the harness crate from this checkout.

| Command | Demonstrates |
|---|---|
| `cargo run -p quantum-agent-harness-examples --bin harness-quickstart` | The README example. It needs a live model, so it only compiles in CI. |
| `cargo run -p quantum-agent-harness-examples --bin notes` | `create_quantum_agent_preset` over `fixtures/notes`, replaying `recordings/notes.json` |
| `cargo run -p quantum-agent-harness-examples --bin mini_deep` | `TodoListMiddleware`, file writes, and a general-purpose subagent on `GenericFakeChatModel` |
| `cargo run -p fs-agent -- --root <dir> "<question>"` | [`fs-agent/`](../fs-agent/), a read-only file agent with a Deep Agents 0.7.41 twin and its comparison tests |

`cargo test -p quantum-agent-harness-examples` compares the `notes` and `mini_deep` output with `expected/` and checks that the Rust block of `crates/quantum-agent-harness/README.md` is `src/bin/quickstart.rs`.

For a live `notes` run, set `QAH_LLM_ENV` to a file containing `QAH_LLM_BASE_URL`, `QAH_LLM_MODEL`, and `QAH_LLM_KEY_FILE`, then run `cargo run -p quantum-agent-harness-examples --bin notes -- --live`. Add `--record <path>` to save the responses as a new recording.

## API notes

These are the integration points observed while writing the examples against the public API.

| Area | Observation |
|---|---|
| Model types | The crate re-exports Quantum Agent and its LLM crate. A consumer can implement `ChatModel` without naming another Git dependency. |
| Prelude | The prelude exports `GenericFakeChatModel`, message helpers, and `ToolCall` for offline examples. |
| Async model return type | Custom `ChatModel::invoke` implementations use `quantum_agent::checkpoint::value::BoxFut`. |
| Model metadata | Supply `QuantumAgentOpts::model_info` to enable profile selection and summarization budgets. Use `ModelInfo::openai(&model, None)` for `ChatOpenAi` or fill `ModelInfo` for another model. |
| Graph execution | Wrap the `Graph` from `create_quantum_agent` or `create_quantum_agent_preset` in `Arc` before calling `invoke`. |
| Filesystem mode | `FilesystemBackend::new(root, true)` uses a virtual root. The second argument is an unnamed Boolean. |
| Planning | This library requires explicit `TodoListMiddleware` to provide `write_todos`, as Deep Agents 0.7.41 does. |
