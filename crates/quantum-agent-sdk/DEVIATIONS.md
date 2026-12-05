# quantum-agent-sdk: deviations from `langgraph_sdk` 0.4.14

- The SDK includes the data-only handler types `handlers::{Priority, PriorityContext, PrioritySettings, DecryptResult}`. A compatible server supplies the handler implementation.
- `Timeout.write` is accepted but not applied: `reqwest` has no per-write timeout hook (request bodies are in-memory buffers). `connect`, `read` and `pool` (100 in-flight requests per client, as httpx's default pool) are applied.
- The v3 WebSocket handshake also carries the client's default headers (user agent, `x-api-key`, custom headers); upstream sends only the session's headers and cookies, so an API-key-protected server would reject it.
- List responses decode into `Vec<T>` of lenient views; a non-list body is a `Decode` error where upstream returns whatever JSON came back.
- `runs.wait(raise_error=True)` on an errored run is `Error::Run` (upstream: a bare `Exception` with the same `"{error}: {message}"` text).
- A subscription whose `run.start` fails (or exceeds `run_start_timeout`) ends without events: `EventStream` items are events, not results (upstream raises from the iterator).
- Subscription queues are unbounded (upstream: `max_queue_size=1024`, overflow drops the shared stream).
