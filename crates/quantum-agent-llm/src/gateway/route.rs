//! Which wire a model speaks through the gateway, and where its client connects.
//!
//! The decision, in order (research report rule 1):
//! 1. a per-model override ([`Gateway::wire_override`]);
//! 2. the gateway's own metadata for the model ([`ModelInfo`], LiteLLM `/model/info`): the
//!    provider family picks the wire, and the declared `supported_endpoints` and `mode` narrow it;
//! 3. FreeHand's name rule when the gateway says nothing about the model (`claude-` goes to
//!    Messages, `gemini-` to Chat, anything else to Responses; `session.gateway_route`);
//! 4. the gateway's [`WireSet`]: a wire it does not serve falls back to the nearest served one.

use quantum_agent::errors::{Fail, fail};

use super::Gateway;
use crate::model::{ModelInfo, Vendor, Wire, WireSet};

/// Who serves a model, as far as the wire choice cares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// OpenAI or Azure OpenAI: Responses is the native API.
    OpenAi,
    /// The ChatGPT subscription (LiteLLM `chatgpt/`): Responses only; Chat is bridged. It
    /// accepts a narrower request ([`Route::chatgpt`]) and reports no cost.
    Chatgpt,
    /// Anthropic itself, or Claude on Bedrock, Vertex AI or Azure AI: the Messages API is
    /// native, and carries signed thinking blocks and cache breakpoints that Chat does not.
    Anthropic,
    /// Anything else: Chat Completions.
    Other,
}

impl Family {
    /// The family of a model entry: LiteLLM's `litellm_provider`, and for the clouds that also
    /// serve other models, whether the model sent upstream is Claude.
    pub fn of(info: &ModelInfo) -> Family {
        let Some(provider) = info.provider.as_deref() else {
            return Family::Other;
        };
        let claude = info
            .upstream_model
            .as_deref()
            .is_some_and(|m| m.to_ascii_lowercase().contains("claude"));
        match provider {
            "chatgpt" => Family::Chatgpt,
            "openai" | "azure" => Family::OpenAi,
            p if p.contains("anthropic") => Family::Anthropic,
            "bedrock" | "bedrock_converse" | "vertex_ai" | "azure_ai" if claude => {
                Family::Anthropic
            }
            _ => Family::Other,
        }
    }

    /// The vendor behind the family, for the `model_provider` tag of replies.
    pub fn vendor(self) -> Option<Vendor> {
        match self {
            Family::OpenAi | Family::Chatgpt => Some(Vendor::OpenAi),
            Family::Anthropic => Some(Vendor::Anthropic),
            Family::Other => None,
        }
    }

    /// The wire the family's native API speaks.
    fn native(self) -> Wire {
        match self {
            Family::OpenAi | Family::Chatgpt => Wire::Responses,
            Family::Anthropic => Wire::AnthropicMessages,
            Family::Other => Wire::ChatCompletions,
        }
    }
}

/// How the wanted wire was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Basis {
    /// The operator pinned the model to it.
    Override,
    /// The gateway's metadata for the model.
    Metadata,
    /// The model name (the gateway said nothing about the model).
    Name,
}

/// Where and how to call one model through the gateway.
#[derive(Clone, Debug, PartialEq)]
pub struct Route {
    /// The name a request carries (the gateway's own alias).
    pub model: String,
    /// The wire the call speaks.
    pub wire: Wire,
    /// The wire the rules wanted before the gateway's [`WireSet`](crate::model::WireSet)
    /// constrained it; differs from [`Route::wire`] when the gateway does not serve it.
    pub wanted: Wire,
    /// How `wanted` was found.
    pub basis: Basis,
    /// The base URL the wire's client takes: `{root}/v1` for Chat and Responses, `{root}` for
    /// Messages.
    pub base_url: String,
    /// The family, when the gateway's metadata named a provider.
    pub family: Option<Family>,
    /// The vendor behind the model: from the provider, else from the name.
    pub upstream: Option<Vendor>,
    /// What the gateway says about the model.
    pub info: Option<ModelInfo>,
}

impl Route {
    /// The model is a ChatGPT subscription alias.
    pub fn chatgpt(&self) -> bool {
        self.family == Some(Family::Chatgpt)
    }

    /// The `model.profile` the gateway's metadata makes for the model, when it says anything
    /// (upstream profiles are keyed by exact vendor names and would miss an alias).
    pub fn profile(&self) -> Option<serde_json::Map<String, serde_json::Value>> {
        self.info
            .as_ref()
            .map(ModelInfo::profile)
            .filter(|p| !p.is_empty())
    }
}

/// FreeHand `session.gateway_route`: a name containing `claude-` takes Messages, one
/// containing `gemini-` takes Chat (some gateways serve Gemini only there), the rest Responses.
fn wire_by_name(model: &str) -> Wire {
    if model.contains("claude-") {
        Wire::AnthropicMessages
    } else if model.contains("gemini-") {
        Wire::ChatCompletions
    } else {
        Wire::Responses
    }
}

/// The wire the gateway's metadata wants: the family's native wire when the model declares
/// it (or declares nothing), else the first declared wire in the family's preference order.
/// A model of `mode: responses` outside the OpenAI and Anthropic families works on Responses
/// only.
fn wire_by_metadata(info: &ModelInfo, family: Family) -> Wire {
    let native = family.native();
    let preferred = match (family, info.mode.as_deref()) {
        (Family::Other, Some("responses")) => Wire::Responses,
        _ => native,
    };
    if info.wires.is_empty() || info.wires.contains(&preferred) || family == Family::Chatgpt {
        return preferred;
    }
    let order = match preferred {
        Wire::AnthropicMessages => [
            Wire::AnthropicMessages,
            Wire::ChatCompletions,
            Wire::Responses,
        ],
        Wire::Responses => [
            Wire::Responses,
            Wire::ChatCompletions,
            Wire::AnthropicMessages,
        ],
        Wire::ChatCompletions => [
            Wire::ChatCompletions,
            Wire::Responses,
            Wire::AnthropicMessages,
        ],
    };
    order
        .into_iter()
        .find(|w| info.wires.contains(w))
        .unwrap_or(preferred)
}

impl Gateway {
    /// The route of `model` by what is known now: the pinned wire, the cached catalog entry, the
    /// name rule.
    pub fn route(&self, model: &str) -> Route {
        self.route_with(model, self.cached_info(model).as_ref())
    }

    /// [`Gateway::route`] among the wires of `only` that the gateway serves (`init_chat_model`
    /// with an explicit `openai` or `anthropic` provider). An error when it serves none.
    pub fn route_within(&self, model: &str, only: WireSet) -> Result<Route, Fail> {
        let allowed = self.wires.intersect(only).ok_or_else(|| {
            let names = |s: WireSet| {
                s.wires()
                    .iter()
                    .map(|w| w.as_str())
                    .collect::<Vec<_>>()
                    .join(",")
            };
            fail(
                "ValueError",
                format!(
                    "the gateway serves {} but {model:?} needs one of {}",
                    names(self.wires),
                    names(only)
                ),
            )
        })?;
        Ok(Gateway {
            wires: allowed,
            ..self.clone()
        }
        .route(model))
    }

    /// The route of `model` given what the gateway says about it.
    pub fn route_with(&self, model: &str, info: Option<&ModelInfo>) -> Route {
        let family = info.map(Family::of);
        let (wanted, basis) = if let Some(w) = self.overrides.get(model) {
            (*w, Basis::Override)
        } else if let (Some(info), Some(family)) = (info, family)
            && info.provider.is_some()
        {
            (wire_by_metadata(info, family), Basis::Metadata)
        } else {
            (wire_by_name(model), Basis::Name)
        };
        let wire = self.wires.constrain(wanted);
        let base_url = match wire {
            Wire::AnthropicMessages => self.root.clone(),
            Wire::ChatCompletions | Wire::Responses => format!("{}/v1", self.root),
        };
        Route {
            model: model.to_string(),
            wire,
            wanted,
            basis,
            base_url,
            family,
            upstream: family
                .and_then(Family::vendor)
                .or_else(|| Vendor::of_model(model)),
            info: info.cloned(),
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::model::WireSet;

    fn entry(provider: &str, upstream: &str) -> ModelInfo {
        ModelInfo::from_listing(&json!({
            "model_name": "alias",
            "litellm_params": {"model": upstream},
            "model_info": {"litellm_provider": provider, "mode": "chat"}
        }))
        .unwrap()
    }

    fn gw() -> Gateway {
        Gateway::new("http://127.0.0.1:4000/v1")
    }

    #[test]
    fn metadata_picks_the_wire_by_provider_family() {
        for (provider, upstream, wire) in [
            ("openai", "openai/gpt-6", Wire::Responses),
            ("azure", "azure/my-deployment", Wire::Responses),
            ("chatgpt", "chatgpt/gpt-6-sol", Wire::Responses),
            (
                "anthropic",
                "anthropic/claude-opus-5-5",
                Wire::AnthropicMessages,
            ),
            (
                "bedrock",
                "bedrock/anthropic.claude-sonnet-4-5",
                Wire::AnthropicMessages,
            ),
            (
                "vertex_ai",
                "vertex_ai/claude-opus-4-8",
                Wire::AnthropicMessages,
            ),
            (
                "azure_ai",
                "azure_ai/claude-haiku-4-5",
                Wire::AnthropicMessages,
            ),
            ("bedrock", "bedrock/meta.llama4", Wire::ChatCompletions),
            (
                "vertex_ai",
                "vertex_ai/gemini-4-carbon",
                Wire::ChatCompletions,
            ),
            (
                "hosted_vllm",
                "hosted_vllm/glm-5.3-flash",
                Wire::ChatCompletions,
            ),
            ("together_ai", "together_ai/qwen", Wire::ChatCompletions),
        ] {
            let r = gw().route_with("alias", Some(&entry(provider, upstream)));
            assert_eq!(
                (r.wire, r.basis),
                (wire, Basis::Metadata),
                "{provider} {upstream}"
            );
        }
        // an alias without `claude-` in it still goes to Messages when Claude is behind it
        let r = gw().route_with(
            "smart",
            Some(&entry("bedrock", "bedrock/anthropic.claude-sonnet-4-5")),
        );
        assert_eq!(
            (r.wire, r.upstream),
            (Wire::AnthropicMessages, Some(Vendor::Anthropic))
        );
        // and a `claude-` alias served by a GPT is not sent to Messages
        let r = gw().route_with("claude-fake", Some(&entry("openai", "openai/gpt-6")));
        assert_eq!(
            (r.wire, r.upstream),
            (Wire::Responses, Some(Vendor::OpenAi))
        );
    }

    #[test]
    fn declared_endpoints_and_mode_narrow_the_native_wire() {
        let chat_only = ModelInfo::from_listing(&json!({
            "model_name": "old-gpt",
            "model_info": {"litellm_provider": "openai", "supported_endpoints": ["/v1/chat/completions"]}
        }))
        .unwrap();
        assert_eq!(
            gw().route_with("old-gpt", Some(&chat_only)).wire,
            Wire::ChatCompletions
        );
        // chatgpt declares chat and responses, and stays on Responses
        let chatgpt = ModelInfo::from_listing(&json!({
            "model_name": "chatgpt-sol",
            "model_info": {"litellm_provider": "chatgpt", "mode": "responses",
                "supported_endpoints": ["/v1/chat/completions", "/v1/responses"]}
        }))
        .unwrap();
        let r = gw().route_with("chatgpt-sol", Some(&chatgpt));
        assert_eq!((r.wire, r.chatgpt()), (Wire::Responses, true));
        let responses_only = ModelInfo::from_listing(&json!({
            "model_name": "m", "model_info": {"litellm_provider": "hosted_vllm", "mode": "responses"}
        }))
        .unwrap();
        assert_eq!(
            gw().route_with("m", Some(&responses_only)).wire,
            Wire::Responses
        );
    }

    #[test]
    fn without_metadata_the_name_decides_as_in_freehand() {
        for (name, wire) in [
            ("claude-opus-5-5", Wire::AnthropicMessages),
            ("my-gateway-claude-opus-5-5", Wire::AnthropicMessages),
            ("gw-gemini-4-carbon", Wire::ChatCompletions),
            ("gw-gpt-6-astra", Wire::Responses),
            ("glm-5.3-flash", Wire::Responses),
        ] {
            let r = gw().route_with(name, None);
            assert_eq!((r.wire, r.basis), (wire, Basis::Name), "{name}");
        }
        // an entry with no provider says nothing about the wire
        let bare = ModelInfo::with_window("claude-x", 1000);
        assert_eq!(gw().route_with("claude-x", Some(&bare)).basis, Basis::Name);
    }

    #[test]
    fn the_wire_set_constrains_and_an_override_wins_inside_it() {
        let mlapi = gw().wires(WireSet::parse("chat,responses").unwrap());
        // measured on mlapi: /messages answers 404, so a Claude name takes Chat
        let r = mlapi.route_with("claude-opus-5-5", None);
        assert_eq!(
            (r.wire, r.wanted),
            (Wire::ChatCompletions, Wire::AnthropicMessages)
        );
        assert_eq!(
            mlapi.route_with("glm-5.3-flash", None).wire,
            Wire::Responses
        );
        let pinned = mlapi
            .clone()
            .wire_override("glm-5.3-flash", Wire::ChatCompletions);
        let r = pinned.route_with("glm-5.3-flash", Some(&entry("openai", "openai/glm")));
        assert_eq!((r.wire, r.basis), (Wire::ChatCompletions, Basis::Override));
        // an override to a wire the gateway does not serve is constrained too
        let bad = mlapi.wire_override("x", Wire::AnthropicMessages);
        assert_eq!(bad.route_with("x", None).wire, Wire::ChatCompletions);
    }

    #[test]
    fn openai_style_clients_get_v1_and_messages_gets_the_root() {
        for url in ["http://gw:4000", "http://gw:4000/", "http://gw:4000/v1"] {
            let g = Gateway::new(url);
            assert_eq!(g.route_with("gpt-6", None).base_url, "http://gw:4000/v1");
            assert_eq!(
                g.route_with("claude-opus-5-5", None).base_url,
                "http://gw:4000"
            );
        }
    }
}
