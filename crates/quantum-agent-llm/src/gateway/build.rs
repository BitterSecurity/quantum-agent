//! The chat model for a route: the existing upstream-compatible clients, configured for the
//! gateway.

use std::sync::Arc;

use quantum_agent::errors::Fail;
use serde_json::{Map, Value};

use super::{Family, Gateway, GatewayAuth, Route};
use crate::anthropic::{AnthropicConfig, ChatAnthropic};
use crate::chat_model::ChatModelRef;
use crate::model::{CostPolicy, CostSource, Wire, WireSet};
use crate::openai::{ChatOpenAi, OpenAiConfig};

/// Request fields the ChatGPT subscription route does not accept (LiteLLM `chatgpt/`: Responses
/// only, `store=false` forced; `max_output_tokens`, `metadata`, `temperature` and
/// `prompt_cache_key` must not be sent; `docs.litellm.ai/docs/providers/chatgpt`, kept in
/// `/tmp/litellm-research/docs/chatgpt.md`). The Chat names are for the bridged route.
fn chatgpt_omitted(wire: Wire) -> &'static [&'static str] {
    match wire {
        Wire::Responses => &[
            "max_output_tokens",
            "metadata",
            "temperature",
            "prompt_cache_key",
            "previous_response_id",
        ],
        _ => &[
            "max_tokens",
            "max_completion_tokens",
            "metadata",
            "temperature",
            "prompt_cache_key",
        ],
    }
}

/// Optional request parameters by the name `supported_openai_params` lists them under, for each
/// body key a route may send. LiteLLM runs with `drop_params` off, so a parameter the model does
/// not accept is a 400 (`UnsupportedParamsError`, measured on v1.113.0); a parameter the
/// gateway does not list for the model is left out instead. Functional fields (`tools`,
/// `tool_choice`, `response_format`, `stream_options`, the token limit) are never gated.
fn gated_keys(wire: Wire) -> &'static [(&'static str, &'static [&'static str])] {
    match wire {
        Wire::ChatCompletions => &[
            ("temperature", &["temperature"]),
            ("top_p", &["top_p"]),
            ("presence_penalty", &["presence_penalty"]),
            ("frequency_penalty", &["frequency_penalty"]),
            ("seed", &["seed"]),
            ("logprobs", &["logprobs"]),
            ("top_logprobs", &["top_logprobs"]),
            ("logit_bias", &["logit_bias"]),
            ("stop", &["stop"]),
            ("n", &["n"]),
            ("reasoning_effort", &["reasoning_effort"]),
            ("service_tier", &["service_tier"]),
            ("store", &["store"]),
            ("parallel_tool_calls", &["parallel_tool_calls"]),
            ("prompt_cache_key", &["prompt_cache_key"]),
        ],
        Wire::Responses => &[
            ("temperature", &["temperature"]),
            ("top_p", &["top_p"]),
            ("reasoning", &["reasoning_effort"]),
            ("service_tier", &["service_tier"]),
            ("store", &["store"]),
            ("parallel_tool_calls", &["parallel_tool_calls"]),
            ("prompt_cache_key", &["prompt_cache_key"]),
        ],
        // a Claude model behind a translating gateway takes the Messages names; the OpenAI
        // list covers the sampling parameters both have
        Wire::AnthropicMessages => &[
            ("temperature", &["temperature"]),
            ("top_p", &["top_p"]),
            ("stop_sequences", &["stop"]),
        ],
    }
}

/// The body keys of reasoning, per wire.
fn reasoning_keys(wire: Wire) -> &'static [&'static str] {
    match wire {
        Wire::ChatCompletions => &["reasoning_effort"],
        Wire::Responses => &["reasoning", "include"],
        Wire::AnthropicMessages => &["thinking", "output_config"],
    }
}

/// What the gateway's metadata says a route must not send (research report rule 12). Unknown
/// is not a refusal: only a parameter list that omits the name, or a `supports_*` of `false`,
/// removes anything. A native Anthropic route is not gated by the OpenAI parameter list.
pub(super) fn gated(route: &Route) -> Vec<String> {
    let Some(info) = route.info.as_ref() else {
        return Vec::new();
    };
    let mut out: Vec<String> = Vec::new();
    if let Some(list) = &info.supported_params
        && route.family != Some(Family::Anthropic)
    {
        for (key, names) in gated_keys(route.wire) {
            if !names.iter().any(|n| list.iter().any(|l| l == n)) {
                out.push((*key).to_string());
            }
        }
    }
    if info.supports.reasoning == Some(false) {
        out.extend(reasoning_keys(route.wire).iter().map(|k| k.to_string()));
    }
    if info.supports.sampling_params == Some(false) {
        out.extend(
            ["temperature", "top_p", "top_k"]
                .iter()
                .map(|k| k.to_string()),
        );
    }
    out.sort();
    out.dedup();
    out
}

/// The header a LiteLLM proxy groups the requests of one conversation by
/// (`litellm/proxy/litellm_pre_call_utils.py:261`, `:1244`).
const SESSION_HEADER: &str = "x-litellm-session-id";

/// A Responses route returns its reasoning as encrypted items to send back: when the gateway
/// says the model reasons, and on the subscription route (whose models all do).
fn keeps_encrypted_reasoning(route: &Route) -> bool {
    route.chatgpt()
        || route
            .info
            .as_ref()
            .is_some_and(|i| i.supports.reasoning == Some(true))
}

/// A Messages route puts cache breakpoints on the blocks the last requests ended at, as Claude's
/// prompt cache wants. A translating gateway (Claude's name over another provider) drops or
/// misplaces them, so they follow what the gateway says about the model, and Claude by name or
/// provider caches.
fn caches_prompts(route: &Route) -> bool {
    match (
        route.info.as_ref().and_then(|i| i.supports.prompt_caching),
        route.family,
    ) {
        (Some(says), _) => says,
        (None, Some(Family::Anthropic) | None) => true,
        (None, Some(_)) => false,
    }
}

/// The agent of every request to the gateway, listings included.
pub(super) fn user_agent() -> (String, String) {
    (
        "user-agent".to_string(),
        format!("quantum-agent/{}", env!("CARGO_PKG_VERSION")),
    )
}

impl Gateway {
    fn credential_header(&self) -> Option<String> {
        match &self.auth {
            GatewayAuth::Standard => None,
            GatewayAuth::Header(name) => Some(name.clone()),
        }
    }

    /// Headers every request to the gateway carries besides the key. FreeHand #364: some
    /// gateways refuse an HTTP library's default agent, so the agent is ours.
    /// `x-litellm-include-cost-in-streaming-usage` asks the proxy to put the price in the last
    /// usage of a stream (`litellm/litellm_core_utils/core_helpers.py:207`; the Messages stream
    /// carries none otherwise); `x-litellm-num-retries` and `x-litellm-timeout` are the
    /// gateway's per-request retry count and timeout.
    pub(super) fn request_headers(&self) -> Vec<(String, String)> {
        let mut h = vec![
            user_agent(),
            (
                "x-litellm-include-cost-in-streaming-usage".to_string(),
                "true".to_string(),
            ),
        ];
        if let Some(n) = self.options.num_retries {
            h.push(("x-litellm-num-retries".into(), n.to_string()));
        }
        if let Some(t) = self.options.timeout {
            h.push(("x-litellm-timeout".into(), t.as_secs().to_string()));
        }
        h
    }

    /// How a call to the gateway is priced: the gateway computes it, and a ChatGPT
    /// subscription reports none because the plan bills nothing.
    fn cost_policy(route: &Route) -> CostPolicy {
        CostPolicy {
            source: CostSource::Gateway,
            zero_if_unreported: route.chatgpt(),
        }
    }

    /// The settings of the [`ChatOpenAi`] for a Chat or Responses route, before the model is
    /// built (so a caller can still set sampling parameters).
    pub fn openai_config(&self, route: &Route) -> OpenAiConfig {
        let mut c = OpenAiConfig::new(&route.base_url, &route.model);
        c.api_key = self.key.clone();
        c.credential_header = self.credential_header();
        c.use_responses_api = Some(route.wire == Wire::Responses);
        c.upstream = route.upstream;
        c.max_retries = self.options.client_retries;
        c.timeout = self.options.timeout;
        c.default_headers = self.request_headers();
        c.profile = route.profile();
        c.cost_policy = Self::cost_policy(route);
        // the proxy strips usage from a Chat stream unless it is asked for
        // (`stream_options.include_usage`; LangChain's `stream_usage=True`)
        c.stream_usage = Some(true);
        c.session_header = Some(SESSION_HEADER.into());
        c.prompt_cache_key_from_session = true;
        c.retry_without_reasoning = true;
        if route.wire == Wire::Responses && keeps_encrypted_reasoning(route) {
            // reasoning items verify only by their encrypted content when nothing is stored
            c.include = Some(vec!["reasoning.encrypted_content".into()]);
            c.store = Some(false);
        }
        c.omit_params = gated(route);
        if route.chatgpt() {
            c.omit_params
                .extend(chatgpt_omitted(route.wire).iter().map(|k| k.to_string()));
        }
        c
    }

    /// The settings of the [`ChatAnthropic`] for a Messages route.
    pub fn anthropic_config(&self, route: &Route) -> AnthropicConfig {
        let mut c = AnthropicConfig::new(&route.base_url, &route.model);
        c.api_key = self.key.clone();
        c.credential_header = self.credential_header();
        c.max_retries = self.options.client_retries;
        c.timeout = self.options.timeout;
        c.default_headers = self.request_headers();
        c.profile = route.profile();
        c.cost_policy = Self::cost_policy(route);
        c.session_header = Some(SESSION_HEADER.into());
        c.retry_without_reasoning = true;
        c.cache_breakpoints = caches_prompts(route);
        c.omit_params = gated(route);
        c
    }

    /// The chat model for `route`.
    pub fn build(&self, route: &Route) -> Result<ChatModelRef, Fail> {
        Ok(match route.wire {
            Wire::AnthropicMessages => Arc::new(ChatAnthropic::new(self.anthropic_config(route))?),
            Wire::ChatCompletions | Wire::Responses => {
                Arc::new(ChatOpenAi::new(self.openai_config(route))?)
            }
        })
    }

    /// [`Gateway::chat_model`] with `ChatOpenAI(**kwargs)` / `ChatAnthropic(**kwargs)` settings
    /// (whichever the route's wire needs), and optionally restricted to the wires of `only`.
    pub fn chat_model_with(
        &self,
        model: &str,
        only: Option<WireSet>,
        kwargs: &Map<String, Value>,
    ) -> Result<ChatModelRef, Fail> {
        let route = match only {
            Some(set) => self.route_within(model, set)?,
            None => self.route(model),
        };
        Ok(match route.wire {
            Wire::AnthropicMessages => Arc::new(ChatAnthropic::new(
                self.anthropic_config(&route).apply_kwargs(kwargs)?,
            )?),
            Wire::ChatCompletions | Wire::Responses => Arc::new(ChatOpenAi::new(
                self.openai_config(&route).apply_kwargs(kwargs)?,
            )?),
        })
    }

    /// The chat model for the gateway's model `model`, on the wire the gateway's metadata, the
    /// model name and the gateway's wires settle on ([`Gateway::route`]).
    pub fn chat_model(&self, model: &str) -> Result<ChatModelRef, Fail> {
        self.build(&self.route(model))
    }
}
