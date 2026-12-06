# AG-UI integration

Quantum Agent's API server exposes a registered graph at `POST /ag-ui/{assistant_id}`. The endpoint accepts [AG-UI 1.0 `RunAgentInput`](https://ag-ui.com/spec/1.0/schema.json) and returns `text/event-stream`. Every SSE `data:` frame is an AG-UI event object. The API server owns authentication, thread persistence, run scheduling, and cancellation when the client disconnects. A graph built with Quantum Agent Harness can be registered in the same `GraphRegistry` and uses this endpoint without a Harness-specific transport. This route currently requires a single API instance; servers configured with a shared cluster return HTTP 501 because cross-instance admission for replayed history is not yet implemented. Keep each conversation on AG-UI: concurrent writes to the same thread through generic `/runs` routes are outside this route's admission guard.

## Try the endpoint

The included echo graph needs no model key:

```sh
cargo run -p quantum-agent-api --example agui_server
```

In another terminal:

```sh
curl -N http://127.0.0.1:2024/ag-ui/echo \
  -H 'Content-Type: application/json' -H 'Accept: text/event-stream' \
  -d '{"threadId":"demo","runId":"run-1","messages":[{"id":"user-1","role":"user","content":"Hello"}]}'
```

The stream starts with `RUN_STARTED`, emits text chunks and state snapshots as the graph runs, and ends with `RUN_FINISHED` or `RUN_ERROR`. Each run ID must be unique. Reuse a thread ID for later turns. The request may resend its full message history: the server discards messages whose IDs already exist in the stored thread, preserving the stored content. On an existing thread, only new user messages are accepted. Every message needs a stable, nonempty ID. A `state` object may carry other graph input fields, but cannot contain `messages`.

An application can consume the endpoint with the official JavaScript client:

```ts
import { HttpAgent } from "@ag-ui/client";

const agent = new HttpAgent({ url: "http://127.0.0.1:2024/ag-ui/echo" });
agent.run({
  threadId: "demo",
  runId: crypto.randomUUID(),
  messages: [{ id: "user-1", role: "user", content: "Hello" }],
}).subscribe({
  next: (event) => console.log(event.type, event),
  error: (error) => console.error(error),
});
```

Install the client with `npm install @ag-ui/client`. Configure browser CORS and authentication through the Quantum API server as you would for its other routes. The example uses a local, unauthenticated server.

## What the adapter carries

| Quantum source | AG-UI event |
| --- | --- |
| Run start and completion | `RUN_STARTED`, `RUN_FINISHED`, `RUN_ERROR` |
| Model text chunks in `messages` mode | `TEXT_MESSAGE_START`, `TEXT_MESSAGE_CONTENT`, `TEXT_MESSAGE_END` |
| Tool lifecycle in `tools` mode | `TOOL_CALL_START`, `TOOL_CALL_ARGS`, `TOOL_CALL_END`, `TOOL_CALL_RESULT` |
| Graph `values` mode | `STATE_SNAPSHOT` |
| `ctx.write(value)` in `custom` mode | `CUSTOM` |

Use a graph with a `messages` channel for conversational input. On the first turn, the adapter accepts user, assistant, tool, system, and developer messages; developer messages become system messages because Quantum's message channel has no separate developer role. An assistant message may contain only tool calls. The request's object `state` becomes graph input, and AG-UI `context`, `tools`, `forwardedProps`, and `parentRunId` are passed to the graph as `context.ag_ui`. The adapter does not execute tools supplied by the frontend. Graph tools emit AG-UI tool events only when their integration emits Quantum `tools` events. For a run waiting on an interrupt, `RUN_FINISHED` carries an interrupt outcome. A later request can answer it with resolved `resume` entries using the interrupt IDs and a non-null payload. Send no new messages in that resume request; start another run for a new turn. Cancelled resume entries, activity messages, and reasoning messages are not accepted as input yet.

The route uses AG-UI for app-facing streams. The existing A2A route and its optional A2UI payload support remain available independently. [AG-UI](https://github.com/ag-ui-protocol/ag-ui) specifies the agent-to-app event stream; [A2UI](https://github.com/a2ui-project/a2ui) describes declarative UI payloads and is not required for an AG-UI client.
