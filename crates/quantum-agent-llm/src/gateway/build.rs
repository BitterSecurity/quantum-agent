//! The chat model for a route: the existing upstream-compatible clients, configured for the
//! gateway.

use std::sync::Arc;

use quantum_agent::errors::Fail;

use super::{Gateway, GatewayAuth, Route};
use crate::anthropic::{AnthropicConfig, ChatAnthropic};
use crate::chat_model::ChatModelRef;
use crate::model::Wire;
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

impl Gateway {
    fn credential_header(&self) -> Option<String> {
        match &self.auth {
            GatewayAuth::Standard => None,
            GatewayAuth::Header(name) => Some(name.clone()),
        }
    }

    /// Headers every request to the gateway carries besides the key. FreeHand #364: some
    /// gateways refuse an HTTP library's default agent, so the agent is ours.
    fn request_headers(&self) -> Vec<(String, String)> {
        vec![(
            "user-agent".into(),
            format!("quantum-agent/{}", env!("CARGO_PKG_VERSION")),
        )]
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
        c.default_headers = self.request_headers();
        c.profile = route.profile();
        if route.chatgpt() {
            c.omit_params = chatgpt_omitted(route.wire)
                .iter()
                .map(|k| k.to_string())
                .collect();
        }
        c
    }

    /// The settings of the [`ChatAnthropic`] for a Messages route.
    pub fn anthropic_config(&self, route: &Route) -> AnthropicConfig {
        let mut c = AnthropicConfig::new(&route.base_url, &route.model);
        c.api_key = self.key.clone();
        c.credential_header = self.credential_header();
        c.max_retries = self.options.client_retries;
        c.default_headers = self.request_headers();
        c.profile = route.profile();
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

    /// The chat model for the gateway's model `model`, on the wire the gateway's metadata, the
    /// model name and the gateway's wires settle on ([`Gateway::route`]).
    pub fn chat_model(&self, model: &str) -> Result<ChatModelRef, Fail> {
        self.build(&self.route(model))
    }
}
