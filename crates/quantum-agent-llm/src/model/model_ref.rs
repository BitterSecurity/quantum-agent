//! Model names: the one a caller configured (`gw-claude-opus-5-5`, `deepseek/deepseek-reasoner`)
//! and the vendor's own name inside it (`claude-opus-5-5`), which the built-in tables key on.

use super::info::Catalog;

/// The family prefixes a vendor name starts with; a gateway or router name embeds one
/// (`my-gateway-claude-opus-5-5`, `openrouter/qwen3.8-max`).
const FAMILIES: [&str; 8] = [
    "claude-",
    "gemini-",
    "deepseek-",
    "kimi-",
    "qwen",
    "glm-",
    "minimax-",
    "grok-",
];

/// Who made the model, as LangChain tags it in `response_metadata["model_provider"]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Vendor {
    /// `openai`.
    OpenAi,
    /// `anthropic`.
    Anthropic,
    /// `google_genai`.
    Google,
}

impl Vendor {
    /// The LangChain provider tag.
    pub fn tag(self) -> &'static str {
        match self {
            Vendor::OpenAi => "openai",
            Vendor::Anthropic => "anthropic",
            Vendor::Google => "google_genai",
        }
    }

    /// The vendor of a model by the name it carries; `None` for a third-party model.
    pub fn of_model(name: &str) -> Option<Vendor> {
        let base = base_model(name);
        if base.starts_with("claude-") {
            Some(Vendor::Anthropic)
        } else if base.starts_with("gemini-") {
            Some(Vendor::Google)
        } else if ["gpt-", "chatgpt", "o1", "o3", "o4", "codex-"]
            .iter()
            .any(|p| base.starts_with(p))
        {
            Some(Vendor::OpenAi)
        } else {
            None
        }
    }
}

/// A model as configured: the name a request carries and the vendor name inside it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ModelRef {
    /// The name as configured and as a request sends it.
    pub name: String,
    /// The vendor's own name ([`base_model`]).
    pub base: String,
}

impl ModelRef {
    /// A reference for `name`.
    pub fn new(name: impl Into<String>) -> Self {
        let name = name.into();
        let base = base_model(&name);
        ModelRef { name, base }
    }

    /// The vendor, when the name says.
    pub fn vendor(&self) -> Option<Vendor> {
        Vendor::of_model(&self.base)
    }
}

/// The Claude model name inside a gateway's (`my-gateway-claude-opus-5-5` becomes
/// `claude-opus-5-5`); a name with no `claude-` stays as it is.
pub fn claude_name(model: &str) -> &str {
    model.find("claude-").map_or(model, |i| &model[i..])
}

/// [`base_model`] against known names: a lower-cased name that is a key of `known` is itself,
/// and a key that the name ends with after a dash (`gw-gpt-6-astra`, key `gpt-6-astra`) is
/// that key, the longest first.
pub(super) fn base_model_in<'a>(
    model: &str,
    known: impl Iterator<Item = &'a str> + Clone,
) -> String {
    let no_account = model.split('@').next().unwrap_or("");
    let after_slash = no_account.rsplit('/').next().unwrap_or("");
    let slug = after_slash.split(':').next().unwrap_or("");
    let low = slug.to_lowercase();
    if known.clone().any(|k| k == low) {
        return low;
    }
    for fam in FAMILIES {
        if let Some(i) = low.find(fam) {
            return low[i..].to_string();
        }
    }
    known
        .filter(|k| low.ends_with(&format!("-{k}")))
        .max_by_key(|k| k.len())
        .map_or_else(|| slug.to_string(), str::to_string)
}

/// The model's own name without a gateway or provider prefix, for the built-in tables:
/// `gw-gpt-6-astra` becomes `gpt-6-astra`, `deepseek/deepseek-reasoner` becomes
/// `deepseek-reasoner`, `my-gateway-claude-opus-5-5` becomes `claude-opus-5-5`.
/// Names of the built-in [`Catalog`] are known, so a prefixed OpenAI name resolves too.
pub fn base_model(model: &str) -> String {
    Catalog::builtin().base_name(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gateway_and_router_prefixes_are_dropped() {
        assert_eq!(base_model("gw-gpt-6-astra"), "gpt-6-astra");
        assert_eq!(base_model("my-gateway-claude-opus-5-5"), "claude-opus-5-5");
        assert_eq!(
            base_model("deepseek/deepseek-reasoner"),
            "deepseek-reasoner"
        );
        assert_eq!(base_model("gw/gpt-6-astra@team-a"), "gpt-6-astra");
        assert_eq!(
            base_model("openrouter/anthropic/Claude-Opus-5-5:beta"),
            "claude-opus-5-5"
        );
        assert_eq!(base_model("gpt-6.1-sol"), "gpt-6.1-sol");
        assert_eq!(base_model("mystery"), "mystery");
        assert_eq!(base_model("Mystery"), "Mystery");
    }

    #[test]
    fn claude_names_keep_the_part_from_claude() {
        assert_eq!(claude_name("my-gateway-claude-opus-5-5"), "claude-opus-5-5");
        assert_eq!(claude_name("gpt-6-astra"), "gpt-6-astra");
    }

    #[test]
    fn the_vendor_comes_from_the_base_name() {
        assert_eq!(
            ModelRef::new("gw-anthropic-claude-haiku-4-5").vendor(),
            Some(Vendor::Anthropic)
        );
        assert_eq!(
            ModelRef::new("gw-gpt-6-astra").vendor(),
            Some(Vendor::OpenAi)
        );
        assert_eq!(
            ModelRef::new("gw-gemini-4-carbon").vendor(),
            Some(Vendor::Google)
        );
        assert_eq!(ModelRef::new("glm-5.3-flash").vendor(), None);
        assert_eq!(Vendor::Anthropic.tag(), "anthropic");
    }
}
