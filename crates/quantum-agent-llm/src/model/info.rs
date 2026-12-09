//! What is known about a model: its context window, output limit and the wires it is served
//! over. The built-in [`Catalog`] is a seed; what a gateway reports for its own models
//! (`/models`) is merged over it, and the gateway's entry wins.

use std::collections::HashMap;
use std::sync::OnceLock;

use serde_json::{Map, Value};

use super::model_ref::{Vendor, base_model_in};
use super::wire::Wire;

/// What a gateway's metadata says a model can do (LiteLLM `supports_*`). `None`: it does not
/// say; only `Some(false)` is a statement that the model cannot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Supports {
    /// `supports_reasoning`.
    pub reasoning: Option<bool>,
    /// `supports_function_calling`.
    pub function_calling: Option<bool>,
    /// `supports_vision`.
    pub vision: Option<bool>,
    /// `supports_pdf_input`.
    pub pdf_input: Option<bool>,
    /// `supports_prompt_caching`.
    pub prompt_caching: Option<bool>,
    /// `supports_response_schema`.
    pub response_schema: Option<bool>,
    /// `supports_tool_choice`.
    pub tool_choice: Option<bool>,
    /// `supports_sampling_params` (false for models that reject `temperature`, `top_p`, `top_k`).
    pub sampling_params: Option<bool>,
}

impl Supports {
    fn or(self, old: Supports) -> Supports {
        Supports {
            reasoning: self.reasoning.or(old.reasoning),
            function_calling: self.function_calling.or(old.function_calling),
            vision: self.vision.or(old.vision),
            pdf_input: self.pdf_input.or(old.pdf_input),
            prompt_caching: self.prompt_caching.or(old.prompt_caching),
            response_schema: self.response_schema.or(old.response_schema),
            tool_choice: self.tool_choice.or(old.tool_choice),
            sampling_params: self.sampling_params.or(old.sampling_params),
        }
    }
}

/// What is known about one model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelInfo {
    /// The name this entry is keyed by: a vendor name in the built-in catalog, a gateway's own
    /// name in what a gateway reports.
    pub name: String,
    /// Input tokens the model accepts.
    pub context_window: Option<u64>,
    /// Output tokens the model can produce.
    pub max_output_tokens: Option<u64>,
    /// The wires the serving side declares for this model; empty when it does not say.
    pub wires: Vec<Wire>,
    /// Who serves it, as the gateway names it (LiteLLM `litellm_provider`: `openai`,
    /// `anthropic`, `bedrock`, `chatgpt`, ...).
    pub provider: Option<String>,
    /// The kind of model (LiteLLM `mode`: `chat`, `responses`, ...).
    pub mode: Option<String>,
    /// The model name the gateway sends upstream (LiteLLM `litellm_params.model`, e.g.
    /// `bedrock/anthropic.claude-sonnet-4-5`); only the name, never the rest of the params.
    pub upstream_model: Option<String>,
    /// What the model supports.
    pub supports: Supports,
    /// The OpenAI request parameters the model accepts (LiteLLM `supported_openai_params`);
    /// `None` when the gateway does not say.
    pub supported_params: Option<Vec<String>>,
}

impl ModelInfo {
    /// An entry with only a name and a window.
    pub fn with_window(name: &str, window: u64) -> Self {
        ModelInfo {
            name: name.into(),
            context_window: Some(window),
            ..ModelInfo::default()
        }
    }

    /// The entry a gateway's model object describes: an OpenAI-style `/models` item
    /// (`{"id", "context_window"|"context_length"|"max_input_tokens"|"max_model_len", ...}`) or a
    /// LiteLLM `/model/info` item (`{"model_name", "litellm_params": {"model"}, "model_info":
    /// {"litellm_provider", "mode", "max_input_tokens", "max_output_tokens", "supported_endpoints",
    /// "supports_*", "supported_openai_params"}}`). `None` when the object names no model.
    pub fn from_listing(item: &Value) -> Option<Self> {
        let info = item.get("model_info").and_then(Value::as_object);
        let name = item
            .get("id")
            .or_else(|| item.get("model_name"))
            .and_then(Value::as_str)?;
        let num = |m: &Map<String, Value>, keys: &[&str]| {
            keys.iter().find_map(|k| m.get(*k).and_then(Value::as_u64))
        };
        let top = item.as_object()?;
        let context_window = num(
            top,
            &[
                "context_window",
                "context_length",
                "max_input_tokens",
                "max_model_len",
            ],
        )
        .or_else(|| info.and_then(|i| num(i, &["max_input_tokens", "context_window"])));
        let max_output_tokens = num(top, &["max_output_tokens", "max_completion_tokens"])
            .or_else(|| info.and_then(|i| num(i, &["max_output_tokens", "max_tokens"])));
        let mut wires = Vec::new();
        let declared = top
            .get("supported_endpoints")
            .or_else(|| info.and_then(|i| i.get("supported_endpoints")));
        for e in declared
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            let w = match e.trim_end_matches('/').rsplit('/').next() {
                Some("completions") => Some(Wire::ChatCompletions),
                Some("responses") => Some(Wire::Responses),
                Some("messages") => Some(Wire::AnthropicMessages),
                _ => None,
            };
            if let Some(w) = w.filter(|w| !wires.contains(w)) {
                wires.push(w);
            }
        }
        let text = |m: Option<&Map<String, Value>>, k: &str| {
            m.and_then(|m| m.get(k))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(String::from)
        };
        let flag = |k: &str| info.and_then(|i| i.get(k)).and_then(Value::as_bool);
        let params = info
            .and_then(|i| i.get("supported_openai_params"))
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect()
            });
        // the model name only: `litellm_params` also holds the provider's address and key
        let upstream = item
            .get("litellm_params")
            .and_then(Value::as_object)
            .and_then(|p| text(Some(p), "model"));
        Some(ModelInfo {
            name: name.into(),
            context_window,
            max_output_tokens,
            wires,
            provider: text(info, "litellm_provider"),
            mode: text(info, "mode").or_else(|| text(Some(top), "mode")),
            upstream_model: upstream,
            supports: Supports {
                reasoning: flag("supports_reasoning"),
                function_calling: flag("supports_function_calling"),
                vision: flag("supports_vision"),
                pdf_input: flag("supports_pdf_input"),
                prompt_caching: flag("supports_prompt_caching"),
                response_schema: flag("supports_response_schema"),
                tool_choice: flag("supports_tool_choice"),
                sampling_params: flag("supports_sampling_params"),
            },
            supported_params: params,
        })
    }

    /// The vendor, by the entry's name.
    pub fn vendor(&self) -> Option<Vendor> {
        Vendor::of_model(&self.name)
    }

    /// The model profile a chat model reports (`model.profile`, LangChain's `ModelProfile`
    /// keys). Upstream profiles match exact model names only, so a gateway's alias would get
    /// none; this builds one from what the gateway says, and leaves out what it does not.
    pub fn profile(&self) -> Map<String, Value> {
        let mut p = Map::new();
        let mut put = |k: &str, v: Option<Value>| {
            if let Some(v) = v {
                p.insert(k.into(), v);
            }
        };
        put("max_input_tokens", self.context_window.map(Value::from));
        put("max_output_tokens", self.max_output_tokens.map(Value::from));
        put(
            "tool_calling",
            self.supports.function_calling.map(Value::from),
        );
        put("image_inputs", self.supports.vision.map(Value::from));
        put("pdf_inputs", self.supports.pdf_input.map(Value::from));
        put("reasoning_output", self.supports.reasoning.map(Value::from));
        put(
            "structured_output",
            self.supports.response_schema.map(Value::from),
        );
        put("tool_choice", self.supports.tool_choice.map(Value::from));
        p
    }

    /// `other` over this entry: what it says wins, what it leaves out keeps the old value.
    fn overlay(&mut self, other: ModelInfo) {
        self.context_window = other.context_window.or(self.context_window);
        self.max_output_tokens = other.max_output_tokens.or(self.max_output_tokens);
        if !other.wires.is_empty() {
            self.wires = other.wires;
        }
        self.provider = other.provider.or_else(|| self.provider.take());
        self.mode = other.mode.or_else(|| self.mode.take());
        self.upstream_model = other.upstream_model.or_else(|| self.upstream_model.take());
        self.supports = other.supports.or(self.supports);
        self.supported_params = other
            .supported_params
            .or_else(|| self.supported_params.take());
    }
}

/// Model entries by name, looked up by the configured name or the vendor name inside it.
#[derive(Clone, Debug, Default)]
pub struct Catalog {
    by_name: HashMap<String, ModelInfo>,
}

/// Context windows of the models the agents run on (FreeHand `session.CONTEXT_WINDOWS`,
/// 2026-11): the OpenAI and Anthropic documented windows and the windows of mainstream
/// third-party models when a gateway omits them.
const WINDOWS: [(&str, u64); 59] = [
    ("gpt-6.2-astra", 1_050_000),
    ("gpt-6.2-sol", 1_050_000),
    ("gpt-6.1-terra", 1_050_000),
    ("gpt-6.1-sol", 500_000),
    ("gpt-6-astra", 272_000),
    ("gpt-6-sol", 272_000),
    ("gpt-6-luna", 272_000),
    ("gpt-5.6-sol", 272_000),
    ("gpt-5.6-terra", 272_000),
    ("gpt-5.6-luna", 272_000),
    ("claude-fable-5-2", 1_000_000),
    ("claude-fable-5-1", 1_000_000),
    ("claude-fable-5", 1_000_000),
    ("claude-opus-5-5", 1_000_000),
    ("claude-opus-5", 1_000_000),
    ("claude-opus-4-8", 1_000_000),
    ("claude-opus-4-7", 1_000_000),
    ("claude-opus-4-6", 1_000_000),
    ("claude-sonnet-4-6", 1_000_000),
    ("claude-sonnet-5-5", 1_000_000),
    ("claude-sonnet-5", 1_000_000),
    ("claude-haiku-5-5", 1_000_000),
    ("claude-haiku-4-5", 200_000),
    ("claude-sonnet-4-5", 200_000),
    ("claude-opus-4-5", 200_000),
    ("gemini-4-neon", 1_048_576),
    ("gemini-4-hydrogen", 1_048_576),
    ("gemini-4-carbon", 1_048_576),
    ("gemini-4-argon", 1_048_576),
    ("gemini-3.8-flash", 1_048_576),
    ("gemini-3.1-pro-preview", 1_048_576),
    ("gemini-2.5-pro", 1_048_576),
    ("gemini-2.5-flash", 1_048_576),
    ("deepseek-v4-pro", 1_048_576),
    ("deepseek-v4.1-flash", 1_048_576),
    ("deepseek-v4-flash", 1_048_576),
    ("deepseek-chat", 128_000),
    ("deepseek-reasoner", 128_000),
    ("kimi-k3.1-pro", 1_048_576),
    ("kimi-k3", 1_048_576),
    ("kimi-k2.7-code", 262_144),
    ("kimi-k2.6", 262_144),
    ("qwen4-max", 1_000_000),
    ("qwen3.8-max", 1_000_000),
    ("qwen3.8-flash", 1_000_000),
    ("glm-5.3", 1_048_576),
    ("glm-5.3-flash", 1_048_576),
    ("glm-5", 200_000),
    ("glm-4.7", 200_000),
    ("minimax-m3", 1_000_000),
    ("minimax-m3.1-flash", 1_048_576),
    ("mistral-large-4", 1_048_576),
    ("mistral-large-4-0", 1_048_576),
    ("devstral-2512", 262_144),
    ("gpt-oss-120b", 131_072),
    ("grok-4.7", 500_000),
    ("grok-4.6", 500_000),
    ("grok-4.5", 500_000),
    ("grok-4", 256_000),
];

impl Catalog {
    /// A catalog with no entries.
    pub fn empty() -> Self {
        Catalog::default()
    }

    /// The built-in seed: the context windows of the models the agents run on.
    pub fn builtin() -> &'static Catalog {
        static BUILTIN: OnceLock<Catalog> = OnceLock::new();
        BUILTIN.get_or_init(|| {
            let mut c = Catalog::empty();
            for (name, window) in WINDOWS {
                c.insert(ModelInfo::with_window(name, window));
            }
            c
        })
    }

    /// Add an entry, replacing one of the same name; fields the new entry leaves unset keep the
    /// old value, so a listing that omits a window does not erase the seed's.
    pub fn insert(&mut self, info: ModelInfo) {
        match self.by_name.get_mut(&info.name) {
            Some(old) => old.overlay(info),
            None => {
                self.by_name.insert(info.name.clone(), info);
            }
        }
    }

    /// The entries of `other` merged over this catalog's ([`Catalog::insert`]).
    pub fn merge(&mut self, other: &Catalog) {
        for info in other.by_name.values() {
            self.insert(info.clone());
        }
    }

    /// The number of entries.
    pub fn len(&self) -> usize {
        self.by_name.len()
    }

    /// No entries.
    pub fn is_empty(&self) -> bool {
        self.by_name.is_empty()
    }

    /// The vendor name inside a configured name, against this catalog's names.
    pub fn base_name(&self, model: &str) -> String {
        base_model_in(model, self.by_name.keys().map(String::as_str))
    }

    /// The entry for a model: by the configured name, then its vendor name, then that lower-cased.
    pub fn lookup(&self, model: &str) -> Option<&ModelInfo> {
        let base = self.base_name(model);
        self.by_name
            .get(model)
            .or_else(|| self.by_name.get(&base))
            .or_else(|| self.by_name.get(&base.to_lowercase()))
    }

    /// The context window of a model, when any entry knows it.
    pub fn context_window(&self, model: &str) -> Option<u64> {
        self.lookup(model).and_then(|m| m.context_window)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn every_current_claude_model_through_a_gateway_has_its_window() {
        let c = Catalog::builtin();
        for name in [
            "claude-sonnet-4-6",
            "claude-opus-4-7",
            "claude-opus-4-6",
            "claude-opus-4-8",
            "claude-haiku-5-5",
        ] {
            assert_eq!(
                c.context_window(&format!("gw-anthropic-{name}")),
                Some(1_000_000),
                "{name}"
            );
        }
        assert_eq!(
            c.context_window("gw-anthropic-claude-haiku-4-5"),
            Some(200_000)
        );
        assert_eq!(
            c.context_window("my-gateway-claude-opus-5-5"),
            Some(1_000_000)
        );
        assert_eq!(c.context_window("mystery"), None);
    }

    #[test]
    fn a_listing_entry_wins_and_does_not_erase_the_seed() {
        let mut c = Catalog::builtin().clone();
        let mut gw = Catalog::empty();
        gw.insert(
            ModelInfo::from_listing(&json!({"id": "gw-gpt-6-astra", "context_window": 400000}))
                .unwrap(),
        );
        gw.insert(ModelInfo::from_listing(&json!({"id": "claude-opus-5-5"})).unwrap());
        c.merge(&gw);
        assert_eq!(c.context_window("gw-gpt-6-astra"), Some(400_000));
        assert_eq!(c.context_window("gpt-6-astra"), Some(272_000));
        assert_eq!(c.context_window("claude-opus-5-5"), Some(1_000_000));
    }

    #[test]
    fn listing_items_of_the_gateway_shapes() {
        let openai =
            ModelInfo::from_listing(&json!({"id": "m1", "object": "model", "max_model_len": 8192}))
                .unwrap();
        assert_eq!(
            (openai.name.as_str(), openai.context_window),
            ("m1", Some(8192))
        );
        let litellm = ModelInfo::from_listing(&json!({
            "model_name": "gw-claude",
            "litellm_params": {"model": "bedrock/anthropic.claude-sonnet-4-5", "api_base": "https://private.example/v1", "api_key": "k"},
            "model_info": {
                "litellm_provider": "bedrock", "mode": "chat",
                "max_input_tokens": 200000, "max_output_tokens": 64000,
                "supported_endpoints": ["/v1/messages", "/v1/chat/completions"],
                "supports_reasoning": true, "supports_vision": false, "supports_function_calling": null,
                "supported_openai_params": ["temperature", "tools"]
            }
        }))
        .unwrap();
        assert_eq!(
            (
                litellm.provider.as_deref(),
                litellm.mode.as_deref(),
                litellm.upstream_model.as_deref()
            ),
            (
                Some("bedrock"),
                Some("chat"),
                Some("bedrock/anthropic.claude-sonnet-4-5")
            )
        );
        assert_eq!(
            (
                litellm.supports.reasoning,
                litellm.supports.vision,
                litellm.supports.function_calling
            ),
            (Some(true), Some(false), None)
        );
        assert_eq!(
            litellm.supported_params.as_deref(),
            Some(&["temperature".to_string(), "tools".to_string()][..])
        );
        assert_eq!(
            Value::Object(litellm.profile()),
            json!({"max_input_tokens": 200000, "max_output_tokens": 64000, "image_inputs": false, "reasoning_output": true})
        );
        assert_eq!(
            (litellm.context_window, litellm.max_output_tokens),
            (Some(200_000), Some(64_000))
        );
        assert_eq!(
            litellm.wires,
            [Wire::AnthropicMessages, Wire::ChatCompletions]
        );
        assert!(ModelInfo::from_listing(&json!({"object": "model"})).is_none());
    }
}
