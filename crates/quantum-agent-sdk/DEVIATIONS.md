# Quantum Agent SDK behavior and limits

- The SDK provides the data types `handlers::{Priority, PriorityContext, PrioritySettings, DecryptResult}`. The server implements the handlers.
- `Timeout.write` is accepted but does not set a separate write timeout. Request bodies use in-memory buffers. `Timeout.connect` and `Timeout.read` apply; each client permits up to 100 in-flight requests.
- The v3 WebSocket handshake includes the client's default headers, including the user agent, `x-api-key`, and custom headers.
- List responses must be JSON arrays. A different JSON shape returns `Error::Decode`.
- `runs.wait(raise_error = true)` returns `Error::Run` when the run fails.
- A subscription ends without events if `run.start` fails or exceeds `run_start_timeout`. `EventStream` items contain events, not results.
- Subscription queues are unbounded.
