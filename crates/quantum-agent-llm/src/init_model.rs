//! `init_chat_model("provider:model")` (`langchain.chat_models.init_chat_model`, langchain
//! 1.5.2): a chat model from a model string.
//!
//! The provider comes from a `provider:` prefix (when it names a known provider) or is inferred
//! from the model name (`gpt-…` → `openai`, `claude…` → `anthropic`, …). A Rust provider is a
//! registered factory; `openai` is built in with the `openai` feature (`openai::ChatOpenAi`).
//! A known provider without a Rust integration fails as upstream does when its package is not
//! installed (`ImportError`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use super::chat_model::ChatModelRef;
use quantum_agent::errors::{Fail, fail};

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
    let mut model = model.to_string();
    let mut provider = provider.filter(|p| !p.is_empty()).map(String::from);
    if provider.is_none()
        && let Some((p, rest)) = model.split_once(':')
        && (builtin(p).is_some() || registry().lock().unwrap().contains_key(p))
    {
        provider = Some(p.to_string());
        model = rest.to_string();
    }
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
    Ok((model, p.replace('-', "_").to_lowercase()))
}

/// `init_chat_model(model, model_provider=…)`.
pub fn init_chat_model(model: &str, model_provider: Option<&str>) -> Result<ChatModelRef, Fail> {
    let (model, provider) = parse_model(model, model_provider)?;
    let registered = registry().lock().unwrap().get(&provider).cloned();
    if let Some(f) = registered {
        return f(&model);
    }
    #[cfg(feature = "openai")]
    if provider == "openai" {
        return Ok(Arc::new(super::openai::ChatOpenAi::from_model(&model)?));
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
        assert_eq!(init_chat_model("anthropic:claude-x", None).err().unwrap().kind(), "ImportError");
    }
}
