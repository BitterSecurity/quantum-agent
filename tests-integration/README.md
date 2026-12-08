# Integration tests

This package rebuilds four upstream LangGraph tutorials with Quantum Agent's
public API, the way a downstream project would write them. Each test runs one
tutorial against a scripted model and compares the transcript with
`expected/<name>.txt`.

| Test | Upstream tutorial | What it checks |
| --- | --- | --- |
| `react` | [Quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart) agent with tools | Tool calls in sequence, tool results fed back to the model, final answer |
| `persist` | Persistence | SQLite checkpoints that survive reopening the database, `get_state`, `get_state_history`, and a fork from an earlier checkpoint |
| `hitl` | Human-in-the-loop for tool calls | An interrupt inside a tool, `typed_interrupts()`, and resuming with accept and edit answers |
| `stream` | Streaming | `updates`, `messages`, and `values` modes on one run, including token chunks |

The package is a workspace member with path dependencies, so it tests the code
in the pull request, not the crates published on crates.io. `tools/check.sh` and
CI build and run it with the rest of the workspace.

## Run

```sh
cargo test -p quantum-agent-integration-tests
```

The tests need no network or credentials. `GenericFakeChatModel` replays the
model turns that each tutorial's `recorded()` function lists.

After a deliberate change to a tutorial's output, rewrite the golden files and
review the diff:

```sh
UPDATE_EXPECTED=1 cargo test -p quantum-agent-integration-tests
```

## Live mode

Each tutorial is also a binary. `--live` replaces the scripted model with an
OpenAI-compatible endpoint:

```sh
export LG_LLM_BASE_URL=https://api.openai.com/v1
export LG_LLM_MODEL=gpt-4o-mini
export LG_LLM_KEY_FILE=$HOME/.config/openai-key   # a file that holds the API key
cargo run -p quantum-agent-integration-tests --bin react -- --live
```

Without `--live`, the binaries print the recorded transcript. Live output depends
on the model, so no test compares it with the golden files. CI never uses live
mode.

## What the tutorials work around

These tests use only public items. [docs/UPSTREAM.md](../docs/UPSTREAM.md) maps
upstream names to Quantum Agent names. Writing the tutorials still needed the
following code that an upstream user does not write:

- Core does not ship `create_react_agent`. `model::react_graph` builds the loop
  from a model node, `ToolNode`, and `tools_condition` in about 30 lines. Quantum
  Agent Harness provides a ready-made agent.
- Local graph runs stream through a callback passed to `invoke`, not an iterator
  like upstream's `graph.stream(...)`. The `stream` tutorial collects events in
  that callback.
- The typed graph's `Compiled::invoke` returns only the state. The `hitl`
  tutorial reads interrupts through `invoke_v2`, which returns `GraphOutput`.
- `quantum-agent-llm` has no prelude. Each tutorial imports chat model, message,
  and tool items from their modules.
