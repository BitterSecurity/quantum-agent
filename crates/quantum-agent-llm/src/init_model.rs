//! `init_chat_model("provider:model")` (`langchain.chat_models.init_chat_model`, langchain
//! 1.5.2): a chat model from a model string.
//!
//! The provider comes from a `provider:` prefix (when it names a known provider) or is inferred
//! from the model name (`gpt-…` → `openai`, `claude…` → `anthropic`, …). A Rust provider is a
//! registered factory; `openai` is built in with the `openai` feature (`openai::ChatOpenAi`).
//! A known provider without a Rust integration fails as upstream does when its package is not
//! installed (`ImportError`).
//!
//! With a gateway (the `gateway` module, feature `gateway`) every model string goes to it: the
//! environment's `QUANTUM_AGENT_GATEWAY_URL` makes the gateway the default connection, and the
//! model's wire comes from the gateway's metadata, not from the provider. A provider named
//! `openai` or `anthropic` restricts the wire to OpenAI-style (Chat, Responses) or Messages;
//! `litellm` names the gateway itself (upstream builds the in-process `ChatLiteLLM`, which Rust
//! has no equivalent of); any other provider is left to the gateway. Without a gateway, `openai`
//! and `anthropic` connect directly.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use super::chat_model::ChatModelRef;
#[cfg(feature = "gateway")]
use super::gateway::Gateway;
#[cfg(feature = "gateway")]
use super::model::{Wire, WireSet};
use quantum_agent::errors::{Fail, fail};
use serde_json::{Map, Value};

/// Builds a chat model for a model name.
pub type ProviderFactory = Arc<dyn Fn(&str) -> Result<ChatModelRef, Fail> + Send + Sync>;

/// `_BUILTIN_PROVIDERS`: provider key → (package, class).
const BUILTIN_PROVIDERS: [(&str, &str, &str); 28] = [
    ("anthropic", "langchain_anthropic", "ChatAnthropic"),
    ("anthropic_bedrock", "langchain_aws", "ChatAnthropicBedrock"),
    ("azure_ai", "langchain_azure_ai.chat_models", "AzureAIOpenAIApiChatModel"),
    ("azure_openai", "langchain_openai", "AzureChatOpenAI"),
    ("baseten", "langchain_baseten", "ChatBaseten"),
    ("bedrock", "langchain_aws", "ChatBedrock"),
    ("bedrock_converse", "langchain_aws", "ChatBedrockConverse"),
    ("bedrock_mantle_anthropic", "langchain_aws", "ChatAnthropicMantle"),
    ("bedrock_mantle_openai", "langchain_aws", "ChatOpenAIMantle"),
    ("cohere", "langchain_cohere", "ChatCohere"),
    ("deepseek", "langchain_deepseek", "ChatDeepSeek"),
    ("fireworks", "langchain_fireworks", "ChatFireworks"),
    ("google_anthropic_vertex", "langchain_google_vertexai.model_garden", "ChatAnthropicVertex"),
    ("google_genai", "langchain_google_genai", "ChatGoogleGenerativeAI"),
    ("google_vertexai", "langchain_google_vertexai", "ChatVertexAI"),
    ("groq", "langchain_groq", "ChatGroq"),
    ("huggingface", "langchain_huggingface", "ChatHuggingFace"),
    ("ibm", "langchain_ibm", "ChatWatsonx"),
    ("langsmith", "langchain_openai", "ChatOpenAI"),
    ("litellm", "langchain_litellm", "ChatLiteLLM"),
    ("meta", "langchain_meta", "ChatMetaModel"),
    ("mistralai", "langchain_mistralai", "ChatMistralAI"),
    ("nvidia", "langchain_nvidia_ai_endpoints", "ChatNVIDIA"),
    ("ollama", "langchain_ollama", "ChatOllama"),
    ("openai", "langchain_openai", "ChatOpenAI"),
    ("openrouter", "langchain_openrouter", "ChatOpenRouter"),
    ("perplexity", "langchain_perplexity", "ChatPerplexity"),
    ("together", "langchain_together", "ChatTogether"),
];
// (upstream also lists `upstage` and `xai`)
const MORE_PROVIDERS: [(&str, &str, &str); 2] = [("upstage", "langchain_upstage", "ChatUpstage"), ("xai", "langchain_xai", "ChatXAI")];

fn builtin(p: &str) -> Option<(&'static str, &'static str)> {
    BUILTIN_PROVIDERS.iter().chain(MORE_PROVIDERS.iter()).find(|(k, _, _)| *k == p).map(|(_, pkg, cls)| (*pkg, *cls))
}

fn builtin_keys() -> Vec<&'static str> {
    BUILTIN_PROVIDERS.iter().chain(MORE_PROVIDERS.iter()).map(|(k, _, _)| *k).collect()
}

fn registry() -> &'static Mutex<HashMap<String, ProviderFactory>> {
    static R: OnceLock<Mutex<HashMap<String, ProviderFactory>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Register (or replace) the factory of a provider key (e.g. a local model server).
pub fn register_chat_model_provider(provider: &str, factory: ProviderFactory) {
    registry().lock().unwrap().insert(provider.to_string(), factory);
}

/// `_attempt_infer_model_provider`.
pub fn infer_model_provider(model: &str) -> Option<&'static str> {
    let m = model.to_lowercase();
    let starts = |ps: &[&str]| ps.iter().any(|p| m.starts_with(p));
    Some(if starts(&["gpt-", "o1", "o3", "chatgpt", "text-davinci"]) {
        "openai"
    } else if starts(&["claude"]) {
        "anthropic"
    } else if starts(&["command"]) {
        "cohere"
    } else if starts(&["accounts/fireworks"]) {
        "fireworks"
    } else if starts(&["gemini"]) {
        "google_vertexai"
    } else if starts(&["amazon.", "anthropic.", "meta."]) {
        "bedrock"
    } else if starts(&["mistral", "mixtral"]) {
        "mistralai"
    } else if starts(&["deepseek"]) {
        "deepseek"
    } else if starts(&["grok"]) {
        "xai"
    } else if starts(&["sonar"]) {
        "perplexity"
    } else if starts(&["solar"]) {
        "upstage"
    } else {
        return None;
    })
}

/// `_parse_model`: (model, provider).
pub fn parse_model(model: &str, provider: Option<&str>) -> Result<(String, String), Fail> {
    parse_model_named(model, provider).map(|(m, p, _)| (m, p))
}

/// [`parse_model`], and whether the provider was named (an argument or a `provider:` prefix)
/// rather than inferred from the model name.
fn parse_model_named(model: &str, provider: Option<&str>) -> Result<(String, String, bool), Fail> {
    let mut model = model.to_string();
    let mut provider = provider.filter(|p| !p.is_empty()).map(String::from);
    if provider.is_none()
        && let Some((p, rest)) = model.split_once(':')
        && (builtin(p).is_some() || registry().lock().unwrap().contains_key(p))
    {
        provider = Some(p.to_string());
        model = rest.to_string();
    }
    let named = provider.is_some();
    if provider.is_none() {
        provider = infer_model_provider(&model).map(String::from);
    }
    let Some(p) = provider else {
        let mut keys = builtin_keys();
        keys.sort();
        return Err(fail(
            "ValueError",
            format!(
                "Unable to infer model provider for model={}. Please specify 'model_provider' directly.\n\nSupported providers: {}\n\nFor help with specific providers, see: https://docs.langchain.com/oss/python/integrations/providers",
                quantum_agent::pycompat::py_repr(&serde_json::json!(model)),
                keys.join(", ")
            ),
        ));
    };
    Ok((model, p.replace('-', "_").to_lowercase(), named))
}

/// The gateway the environment describes, one per connection for the life of the process so
/// that its catalog is loaded once.
#[cfg(feature = "gateway")]
fn env_gateway() -> Result<Option<Gateway>, Fail> {
    static LAST: Mutex<Option<Gateway>> = Mutex::new(None);
    let Some(gw) = Gateway::from_env()? else {
        return Ok(None);
    };
    let mut last = LAST.lock().unwrap();
    if let Some(old) = last.as_ref().filter(|o| o.same_connection(&gw)) {
        return Ok(Some(old.clone()));
    }
    *last = Some(gw.clone());
    Ok(Some(gw))
}

/// `init_chat_model(model, model_provider=…)`.
pub fn init_chat_model(model: &str, model_provider: Option<&str>) -> Result<ChatModelRef, Fail> {
    init_chat_model_with(model, model_provider, &Map::new())
}

/// `init_chat_model(model, model_provider=…, **kwargs)`: `kwargs` are the settings of the chat
/// model that is built (`ChatOpenAI` or `ChatAnthropic` keyword arguments, by the wire). A
/// registered provider factory takes only the model name.
pub fn init_chat_model_with(
    model: &str,
    model_provider: Option<&str>,
    kwargs: &Map<String, Value>,
) -> Result<ChatModelRef, Fail> {
    #[cfg(feature = "gateway")]
    let gateway = env_gateway()?;
    #[cfg(not(feature = "gateway"))]
    let gateway: Option<()> = None;
    init(model, model_provider, kwargs, gateway.as_ref())
}

/// [`init_chat_model_with`] through `gateway` instead of the one the environment names.
#[cfg(feature = "gateway")]
pub fn init_chat_model_via(
    gateway: &Gateway,
    model: &str,
    model_provider: Option<&str>,
    kwargs: &Map<String, Value>,
) -> Result<ChatModelRef, Fail> {
    init(model, model_provider, kwargs, Some(gateway))
}

#[cfg(feature = "gateway")]
type GatewayRef<'a> = &'a Gateway;
#[cfg(not(feature = "gateway"))]
type GatewayRef<'a> = &'a ();

fn init(
    model: &str,
    model_provider: Option<&str>,
    kwargs: &Map<String, Value>,
    gateway: Option<GatewayRef<'_>>,
) -> Result<ChatModelRef, Fail> {
    let parsed = parse_model_named(model, model_provider);
    // a gateway names its models as it likes (`gw-claude`): one no provider can be inferred
    // from is still the gateway's
    let (model, provider, named) = match (parsed, gateway) {
        (Ok(p), _) => p,
        (Err(_), Some(_)) => (model.to_string(), "litellm".to_string(), false),
        (Err(e), None) => return Err(e),
    };
    let registered = registry().lock().unwrap().get(&provider).cloned();
    if let Some(f) = registered {
        return f(&model);
    }
    #[cfg(feature = "gateway")]
    if let Some(gw) = gateway {
        // the wire comes from the gateway; a named openai or anthropic provider limits it
        let only = match (named, provider.as_str()) {
            (true, "openai") => WireSet::of(&[Wire::ChatCompletions, Wire::Responses]),
            (true, "anthropic") => WireSet::of(&[Wire::AnthropicMessages]),
            _ => None,
        };
        // the catalog is loaded once per gateway; a gateway that cannot be asked leaves the
        // name rule in charge
        let _ = gw.load_catalog_blocking();
        return gw.chat_model_with(&model, only, kwargs);
    }
    #[cfg(not(feature = "gateway"))]
    let _ = (gateway, named);
    #[cfg(feature = "openai")]
    if provider == "openai" {
        let cfg = super::openai::OpenAiConfig::from_env(&model).apply_kwargs(kwargs)?;
        return Ok(Arc::new(super::openai::ChatOpenAi::new(cfg)?));
    }
    #[cfg(feature = "anthropic")]
    if provider == "anthropic" {
        let cfg = super::anthropic::AnthropicConfig::from_env(&model).apply_kwargs(kwargs)?;
        return Ok(Arc::new(super::anthropic::ChatAnthropic::new(cfg)?));
    }
    if provider == "litellm" {
        return Err(fail(
            "ValueError",
            "The \"litellm\" provider is the LLM gateway: set QUANTUM_AGENT_GATEWAY_URL (and a key file or variable) to name it",
        ));
    }
    match builtin(&provider) {
        Some((pkg, cls)) => {
            let pkg = pkg.split('.').next().unwrap_or(pkg).replace('_', "-");
            Err(fail("ImportError", format!("Initializing {cls} requires the {pkg} package. Please install it with `pip install {pkg}`")))
        }
        None => Err(fail(
            "ValueError",
            format!("Unsupported provider={}.\n\nSupported model providers are: {}", quantum_agent::pycompat::py_repr(&serde_json::json!(provider)), builtin_keys().join(", ")),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse() {
        assert_eq!(parse_model("openai:gpt-4o", None).unwrap(), ("gpt-4o".into(), "openai".into()));
        assert_eq!(parse_model("gpt-4o", None).unwrap(), ("gpt-4o".into(), "openai".into()));
        assert_eq!(parse_model("claude-3", None).unwrap().1, "anthropic");
        assert!(parse_model("foo:bar", None).is_err());
        assert_eq!(init_chat_model("cohere:command-x", None).err().unwrap().kind(), "ImportError");
        for (m, p, named) in [
            ("openai:gpt-4o", None, true),
            ("gpt-4o", None, false),
            ("x", Some("litellm"), true),
        ] {
            assert_eq!(parse_model_named(m, p).unwrap().2, named);
        }
    }
}
