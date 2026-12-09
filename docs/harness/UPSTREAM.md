# Deep Agents API mapping

This table maps public names in [Deep Agents 0.7.41](https://github.com/langchain-ai/deepagents) to Rust paths. Module paths follow upstream imports. For example, `deepagents.backends` corresponds to `quantum_agent_harness::backends`. The crate and module roots re-export the implemented names from upstream `__all__`. The `prelude` collects common agent creation and execution types.

## `deepagents`

| Python | Rust |
|---|---|
| `create_deep_agent(model, tools, *, system_prompt, middleware, subagents, ...)` | `create_quantum_agent_preset(model, QuantumAgentOpts { ... })` |
| `AsyncSubAgent`, `AsyncSubAgentMiddleware` | Same names in `middleware::async_subagents` |
| `CompiledSubAgent`, `SubAgent`, `SubAgentMiddleware` | Same names in `middleware::subagents`; `SubAgent` is defined in `graph` |
| `FilesystemMiddleware`, `FilesystemPermission` | Same names in `middleware::filesystem` and `middleware::permissions` |
| `MemoryMiddleware`, `RubricMiddleware` | Same names |
| `GeneralPurposeSubagentProfile`, `HarnessProfile`, `register_harness_profile` | Same names in `profiles` |
| `DeepAgentState`, `FsToolName`, `HarnessProfileConfig`, `ProviderProfile`, `register_provider_profile` | No Rust equivalents; the Rust API does not expose these Python aliases, TypedDicts, or provider profiles |

## `deepagents.backends`

| Python | Rust |
|---|---|
| `BackendProtocol` | `Backend` trait in `backends` and `backends::protocol`; result types such as `FileInfo`, `ReadResult`, and `ExecuteResponse` are in `backends::protocol` |
| `StateBackend`, `StoreBackend`, `FilesystemBackend`, `CompositeBackend`, `LocalShellBackend`, `DEFAULT_EXECUTE_TIMEOUT` | Same names in `backends` |
| `NamespaceFactory` | `NamespaceFn` in `backends::store` |
| `BaseSandbox` | `SandboxBackend` and `SandboxTransport` in `backends::sandbox` |
| `ContextHubBackend`, `LangSmithSandbox`, `BackendConsumer` | No Rust equivalents |

## `deepagents.middleware`

| Python | Rust |
|---|---|
| Filesystem, subagent, summarization, memory, skills, and rubric middleware | Same type names in `middleware` |
| `PatchToolCallsMiddleware` | Same name in `middleware::patch_tool_calls` |
| `DEEPAGENTS_DEFAULT_SUMMARY_PROMPT` | `default_summary_prompt()` in `middleware::summarization` |
| `UnsupportedContentMiddleware`, `_prompt_caching` | Pass-through middleware in `middleware::patch_tool_calls`; text requests to OpenAI-compatible models retain upstream behavior |
| `create_summarization_tool_middleware` and state or result TypedDicts | No direct equivalents; state is represented as JSON values |

## `langchain.agents`

`quantum_agent_harness::agents` contains `create_quantum_agent`, `AgentOpts`, the `Middleware` trait, `TodoListMiddleware`, `HumanInTheLoopMiddleware`, `ModelCallLimitMiddleware`, and structured output support. `create_quantum_agent` starts with no tools or middleware. The preassembled `create_quantum_agent_preset` does not enable `TodoListMiddleware` by default. Add it through `QuantumAgentOpts::middleware` to enable `write_todos`.

## Model and execution

Upstream `create_deep_agent` accepts model strings such as `openai:gpt-...`. This Rust API accepts `Arc<dyn ChatModel>`. Supply model metadata through `QuantumAgentOpts::model_info`, for example `ModelInfo::openai(&model, None)`. The function returns a Quantum Agent `Graph`. Use `graph.invoke(input)` for simple runs, `quantum_agent::pregel::invoke` for checkpointing and streams, and `run_opts()` for the upstream recursion limit of 9,999.
