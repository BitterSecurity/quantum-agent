# Naming and compatibility

The Rust library uses Quantum Agent names for its public API. It retains upstream names where they are part of a tool protocol, checkpoint data, or an upstream reference.

## Public names

| Upstream name | Rust name |
|---|---|
| `deepagents` package | `quantum-agent-harness` crate |
| `create_deep_agent` | `create_quantum_agent` |
| `DeepAgentOpts` | `QuantumAgentOpts` |
| `DEEPAGENTS_DEFAULT_SUMMARY_PROMPT` | `default_summary_prompt()` |
| `middleware::misc` | `middleware::patch_tool_calls` |

The library does not provide aliases for the older Rust names.

## Names retained for compatibility

- Middleware and backend types such as `FilesystemMiddleware`, `SubAgentMiddleware`, `StateBackend`, and `FilesystemBackend` match upstream concepts.
- Model-visible tool names and descriptions, including `write_todos`, `read_file`, `edit_file`, `execute`, and `task`, retain their upstream spelling so model requests remain compatible.
- Checkpoint and stream keys such as `_deepagents_forked_context`, `deepagents_parent`, `deepagents_notification`, and `langgraph_node` retain their wire names. Changing them would break stored state or event consumers.
- Prompt text and error messages sometimes mention Deep Agents or LangGraph because those strings are compared with upstream behavior.
- Source comments can name upstream Python paths to identify the implementation being ported.

The source in `crates/` is a Rust port of Deep Agents 0.7.41. [PROVENANCE.md](../PROVENANCE.md) records the public upstream and attribution. [UPSTREAM.md](UPSTREAM.md) maps the APIs.
