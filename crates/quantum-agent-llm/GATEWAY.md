# Calling models through a gateway

`quantum-agent-llm` sends every model call through an LLM gateway by default (feature
`gateway`), and a LiteLLM proxy is the gateway it is built for. The gateway owns provider
presets, cloud sign-in (Bedrock, Azure, Vertex AI), the ChatGPT subscription, routing,
fallbacks, retries, budgets and prices. This crate owns the connection to it and the three
wire clients that speak to it. It produces the models the rest of the workspace already uses:
[`ChatOpenAi`](src/openai.rs) (Chat Completions and Responses) and
[`ChatAnthropic`](src/anthropic.rs) (Messages), upstream-compatible with `ChatOpenAI` and
`ChatAnthropic` of LangChain, not a new model type.

A custom OpenAI-compatible endpoint is a gateway that serves fewer wires. There is no second
kind of connection.

## Configure

```rust
let gateway = Gateway::from_env()?.expect("QUANTUM_AGENT_GATEWAY_URL is set");
gateway.load_catalog().await?;                    // optional: route by the gateway's metadata
let model = gateway.chat_model("gw-claude")?;     // a ChatOpenAi or a ChatAnthropic
```

`init_chat_model("gw-claude", None)` does the same when the environment names a gateway, with
keyword arguments through `init_chat_model_with`. Any model name goes to the gateway; a provider
named `openai` or `anthropic` restricts the wire to OpenAI-style or Messages, and `litellm` is the
gateway itself. A key is never part of the configuration text: it is a file or a variable name.

| Variable | Meaning |
|---|---|
| `QUANTUM_AGENT_GATEWAY_URL` | the root of the gateway, with or without a trailing `/v1` |
| `QUANTUM_AGENT_GATEWAY_KEY_FILE` / `_KEY_ENV` | where the key is (a file wins); trimmed, never logged |
| `QUANTUM_AGENT_GATEWAY_KEY_HEADER` | one header name for the key on every wire (e.g. `x-litellm-api-key`) |
| `QUANTUM_AGENT_GATEWAY_WIRES` | the wires it serves: `chat,responses` for a gateway with no Messages |
| `QUANTUM_AGENT_GATEWAY_WIRE_OVERRIDES` | `model=wire,model=wire` pins a model to a wire |
| `QUANTUM_AGENT_GATEWAY_CLIENT_RETRIES` | client retries (default 1) |
| `QUANTUM_AGENT_GATEWAY_NUM_RETRIES` | `x-litellm-num-retries` |
| `QUANTUM_AGENT_GATEWAY_TIMEOUT_SECS` | `x-litellm-timeout`, and the deadline of a call |

`examples/gateway.rs` calls a model and prints the route, the reply, the usage, the price and
the deployment that served it; `examples/litellm-config.yaml` is a proxy with one alias per wire.

## Which wire a model speaks

One decision per model name, in this order (`src/gateway/route.rs`):

1. a per-model override;
2. the gateway's metadata (`/model/info`): the provider family picks the wire and the declared
   `supported_endpoints` and `mode` narrow it:

   | `litellm_provider` | wire |
   |---|---|
   | `openai`, `azure` | Responses |
   | `chatgpt` | Responses (the subscription; Chat is bridged by the proxy) |
   | `anthropic`, and `bedrock`, `vertex_ai`, `azure_ai` when the model sent upstream is Claude | Messages |
   | anything else | Chat Completions |

3. FreeHand's name rule when the gateway says nothing about the model: a name containing
   `claude-` goes to Messages, `gemini-` to Chat, anything else to Responses;
4. the gateway's `WireSet`: a wire it does not serve falls back to the nearest served one
   (Messages and Responses to Chat). mlapi serves Chat and Responses and answers `/messages`
   with 404, so a Claude name sent there goes to Chat.

Why not bridge everything to Chat: Claude's signed thinking blocks, prompt-cache breakpoints
and OpenAI's encrypted reasoning items survive only on their own wire.

## Rules from the LiteLLM source

Read from LiteLLM v1.113.0 (`b9004d7`) and checked against a running v1.113.0 proxy with an
mlapi upstream. "measured" means observed on that proxy.

| # | Rule | Where |
|---|---|---|
| 1 | wire by metadata, then name, then `WireSet`, overrides win | `gateway/route.rs` `route_with`, `wire_by_metadata`, `wire_by_name` |
| 2 | one root without `/v1`; Chat and Responses get `{root}/v1`, Messages gets `{root}` | `gateway/mod.rs` `normalize_root`, `route_with` |
| 3 | exactly one credential header: Bearer, `x-api-key`, or the configured name | `openai.rs` `request_headers`, `anthropic.rs` `headers`, `gateway/build.rs` |
| 4 | `/v1/models` and `/model/info` become `ModelInfo` and the chat model's `profile`; `anthropic-version` is never sent to the listing | `gateway/catalog.rs`, `model/info.rs` |
| 5 | every error shape classified; nested `litellm.XError` unwrapped; 400/401/403/404 and a 422 budget are final, 408/429/5xx and 503 `server_is_overloaded` retry with `retry-after` and `x-should-retry` | `model/error.rs`, `http/post.rs`, `http/retry.rs` |
| 6 | pings, comments and `litellm.*` events ignored; in-stream failures per wire; a stream without `[DONE]`, `response.completed` or `message_stop` is an incomplete-stream error | `http/sse.rs`, `openai.rs` `stream`, `anthropic/stream.rs` |
| 7 | `stream_options.include_usage` on Chat streams; the price from `usage.cost` and `x-litellm-response-cost`; `x-litellm-include-cost-in-streaming-usage`; a subscription is a known zero | `gateway/build.rs`, `model/usage.rs` `apply_gateway`, `model/served.rs` |
| 8 | the deployment from `x-litellm-model-name` / `-group` / `-id`, never the echoed `model` | `model/served.rs`, `openai.rs`, `anthropic.rs` |
| 9 | reasoning kept verbatim and sent back on every wire; one retry without it when refused | `model/reasoning.rs`, `openai.rs` `keep_reasoning`, `gateway/build.rs` |
| 10 | `x-litellm-session-id` and `prompt_cache_key` from the thread, block-level `cache_control` | `chat_model.rs` `session`, `gateway/build.rs` |
| 11 | the subscription route: Responses, `input` as items, no `max_output_tokens`, `metadata`, `temperature`, `prompt_cache_key`, `previous_response_id` | `gateway/build.rs` `chatgpt_omitted` |
| 12 | optional parameters gated on `supported_openai_params` and `supports_*` | `gateway/build.rs` `gated` |
| 13 | client retries stay low; `x-litellm-num-retries` and `x-litellm-timeout` are options; `x-litellm-attempted-retries` and `-fallbacks` are kept in `response_metadata["gateway"]` | `gateway/mod.rs`, `gateway/build.rs` |
| 14 | FreeHand's `accounts` / `@account` pinning is not ported | below |

Measured on v1.113.0, and what the code does with it:

- An unknown alias is HTTP 400 `invalid_request_error`, not 404; it is classified as model not found.
- `thinking` sent to a model whose entry lacks `supports_reasoning` is a 400 `UnsupportedParamsError`
  (`drop_params` is off): the reasoning parameters are left out for such a model.
- A provider's `retry-after` arrives as `llm_provider-retry-after`, not `retry-after`: both are read.
- A 529 from the provider arrives as 503 `server_is_overloaded`; a 429 keeps its status.
- `x-litellm-response-cost` is on non-streamed replies only; a stream's last usage carries `cost`.
- On `/v1/messages` for a model that is not Anthropic, `message_start` has zero usage and the
  input tokens and the price arrive in `message_delta.usage`; `thinking` blocks have an empty signature.
- A mid-stream failure is `data: {"error": {..., "code": "500"}}` followed by `[DONE]`. An upstream
  that drops its connection leaves the proxy's stream open until its own timeout: only the call
  deadline ends it.
- Responses sent to a chat-mode alias are bridged to Chat by the proxy: the reasoning item has
  `content: [{type: reasoning_text}]`, an empty `summary`, a temporary `rs_tmp_` id and no
  `encrypted_content`, even when `include` asks for it. With `store=false` such an item is not
  sent back (only items with encrypted content are).
- `x-litellm-session-id` and `prompt_cache_key` reach the proxy as sent.
- `/v1/models` answers in Anthropic's shape when `anthropic-version` is sent.
- The reply's `model` is the alias that was sent.

## FreeHand to Rust

| FreeHand | Here |
|---|---|
| `session.gateway`, `gateway_route` | `Gateway`, `Route` (`gateway/`) |
| `models_cache` (`/models`) | `Gateway::load_catalog`, `ModelInfo`, `Catalog` |
| `providers.check_json_reply` | `LlmError::from_error_object` on a 200 body (`openai.rs`, `anthropic.rs`) |
| `providers.claude_name`, `base_model` | `model::claude_name`, `model::base_model` |
| `agent.error_detail`, `_innermost` | `model::error::error_message`, `innermost` |
| `agent.image_input_error` | `model::is_image_input_error`, `LlmError::rejects_image` (the harness owns the conversation, so dropping the images is its call) |
| strip reasoning and retry (`agent.py` run loop) | `model::strip_reasoning`, `rejects_reasoning`, `retry_without_reasoning` |
| User-Agent `freehand/<version>` (#364) | `quantum-agent/<version>` on every request, listings included |
| `accounts`, `deployment()` | not ported |
| sign-in, auth store, Google ADC, service presets, `PRICING` | not ported: the gateway's job |

FreeHand is MIT licensed (Microsoft Corporation); see `PROVENANCE.md`.

## Left to the gateway

Provider presets and credentials, Bedrock/Azure/Vertex sign-in, the ChatGPT subscription login
(`chatgpt/` in LiteLLM), routing and load balancing, fallbacks and retries behind the proxy,
budgets, rate limits, and prices. Anthropic's own subscription is not supported, as in FreeHand.

## Decisions that differ from upstream or FreeHand

- **`provider="litellm"`.** Upstream `init_chat_model("litellm:...")` builds the in-process
  `ChatLiteLLM`. Rust has no LiteLLM SDK, so `litellm` names the gateway here.
- **Vendor tag.** Upstream `ChatLiteLLM` tags replies `model_provider="litellm"`. Replies here
  carry the real vendor (`openai`, `anthropic`, `google_genai`) from the gateway's provider, so
  harness logic keyed on the provider (profiles, summarization, bound reasoning) keeps working.
- **No `accounts` pinning.** `gw/gpt-6@team-a` works only when the operator names a deployment
  that way; it is not a LiteLLM feature, so no setting builds such names.
- **`thinking_blocks` in `additional_kwargs`.** `ChatOpenAI` has no place for Claude's thinking
  on Chat Completions; kept there (and resent) only when a reply carries it.
- **A catalog load blocks once.** `init_chat_model` is synchronous: it loads the catalog on its
  own thread and runtime, once per gateway, and routes by name when that fails.
