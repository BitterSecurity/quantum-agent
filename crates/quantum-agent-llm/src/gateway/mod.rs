//! The connection to an LLM gateway: one root URL and one key, every model call through it.
//!
//! A gateway (LiteLLM proxy first) owns provider presets, cloud sign-in, routing, fallbacks,
//! retries, budgets and pricing. This module owns only the connection: where the gateway is
//! ([`Gateway`]), which wire each model speaks ([`Route`]), and the existing upstream-compatible
//! chat models ([`ChatOpenAi`](crate::openai::ChatOpenAi),
//! [`ChatAnthropic`](crate::anthropic::ChatAnthropic)) built for that route
//! ([`Gateway::chat_model`]). A custom OpenAI-compatible endpoint is a gateway that serves fewer
//! wires ([`WireSet`]).
//!
//! The rules come from LiteLLM v1.113.0 (`b9004d7`, source under `litellm/`); each cites the
//! file it was read from.

mod build;
mod catalog;
mod route;

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use quantum_agent::errors::{Fail, fail};

pub use catalog::CatalogLoad;
pub use route::{Basis, Family, Route};

use crate::model::{ApiKey, Catalog, ModelInfo, Wire, WireSet};

/// How the gateway wants the key: the header each wire's own convention uses, or one header
/// name for all of them. LiteLLM reads the configured `litellm_key_header_name` first, then
/// `Authorization`, `API-Key`, `x-api-key` and others, so a request carries exactly one
/// (`litellm/proxy/auth/user_api_key_auth.py:1574-1603` and `:2107`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum GatewayAuth {
    /// `Authorization: Bearer` on Chat and Responses, `x-api-key` on Messages.
    #[default]
    Standard,
    /// This header on every wire (e.g. `x-litellm-api-key`).
    Header(String),
}

/// Connection options that are the gateway's to apply but the client sends along.
#[derive(Clone, Debug, PartialEq)]
pub struct GatewayOptions {
    /// Client-side retries on a retryable failure. LiteLLM retries and falls back itself, so
    /// the client keeps this low (FreeHand turns SDK retries off).
    pub client_retries: usize,
    /// `x-litellm-num-retries`: the retries the gateway makes for a request
    /// (`litellm/proxy/litellm_pre_call_utils.py:2011`).
    pub num_retries: Option<u32>,
    /// `x-litellm-timeout`: the gateway's timeout for a request, in seconds
    /// (`litellm/proxy/litellm_pre_call_utils.py:1978`); also the client's deadline for a call.
    pub timeout: Option<Duration>,
}

impl Default for GatewayOptions {
    fn default() -> Self {
        GatewayOptions {
            client_retries: 1,
            num_retries: None,
            timeout: None,
        }
    }
}

/// An LLM gateway.
#[derive(Clone, Debug)]
pub struct Gateway {
    root: String,
    key: ApiKey,
    auth: GatewayAuth,
    wires: WireSet,
    overrides: BTreeMap<String, Wire>,
    options: GatewayOptions,
    /// What the gateway reported about its models, shared by the clones of this gateway.
    catalog: Arc<Mutex<Option<catalog::Loaded>>>,
    /// A blocking catalog load was tried: one that failed is not repeated by every
    /// `init_chat_model`.
    blocking_tried: Arc<AtomicBool>,
}

/// The gateway root without a trailing `/` or a `/v1`: OpenAI-style wires take `{root}/v1`,
/// the Messages wire takes `{root}` and adds `/v1/messages` itself (the Anthropic SDK's
/// layout; LiteLLM serves `/v1/messages` and `/v1/chat/completions` at the same root,
/// `litellm/proxy/anthropic_endpoints/endpoints.py:161`).
pub fn normalize_root(url: &str) -> String {
    let t = url.trim().trim_end_matches('/');
    t.strip_suffix("/v1")
        .unwrap_or(t)
        .trim_end_matches('/')
        .to_string()
}

impl Gateway {
    /// A gateway at `url` (a root, or a base ending in `/v1`), serving every wire, with no key.
    pub fn new(url: &str) -> Self {
        Gateway {
            root: normalize_root(url),
            key: ApiKey::None,
            auth: GatewayAuth::Standard,
            wires: WireSet::ALL,
            overrides: BTreeMap::new(),
            options: GatewayOptions::default(),
            catalog: Arc::default(),
            blocking_tried: Arc::default(),
        }
    }

    /// Use `catalog` as what the gateway reports about its models (see
    /// [`Gateway::route`]); it replaces any catalog loaded before.
    pub fn with_catalog(self, catalog: Catalog) -> Self {
        *self.catalog.lock().unwrap() = Some(catalog::Loaded {
            catalog,
            models: Vec::new(),
        });
        self
    }

    /// What the loaded catalog says about `model`, by the gateway's name for it.
    pub(crate) fn cached_info(&self, model: &str) -> Option<ModelInfo> {
        self.catalog
            .lock()
            .unwrap()
            .as_ref()?
            .catalog
            .lookup(model)
            .cloned()
    }

    /// Read the key from a file.
    pub fn key_file(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.key = ApiKey::File(path.into());
        self
    }

    /// Read the key from an environment variable.
    pub fn key_env(mut self, var: impl Into<String>) -> Self {
        self.key = ApiKey::Env(var.into());
        self
    }

    /// Send the key in this header on every wire ([`GatewayAuth::Header`]).
    pub fn key_header(mut self, name: impl Into<String>) -> Self {
        self.auth = GatewayAuth::Header(name.into());
        self
    }

    /// The wires this gateway serves; a model whose natural wire is not served takes the
    /// nearest one that is ([`WireSet::constrain`]).
    pub fn wires(mut self, wires: WireSet) -> Self {
        self.wires = wires;
        self
    }

    /// Pin one model name to a wire, over metadata and name rules (still inside
    /// [`Gateway::wires`]).
    pub fn wire_override(mut self, model: impl Into<String>, wire: Wire) -> Self {
        self.overrides.insert(model.into(), wire);
        self
    }

    /// The connection options.
    pub fn options(mut self, options: GatewayOptions) -> Self {
        self.options = options;
        self
    }

    /// The same connection: the same root, key, wires, overrides and options (the catalog each
    /// has loaded is not compared).
    pub fn same_connection(&self, other: &Gateway) -> bool {
        self.root == other.root
            && self.key == other.key
            && self.auth == other.auth
            && self.wires == other.wires
            && self.overrides == other.overrides
            && self.options == other.options
    }

    /// The root URL, without `/v1`.
    pub fn root(&self) -> &str {
        &self.root
    }

    /// The connection options.
    pub fn connection_options(&self) -> &GatewayOptions {
        &self.options
    }

    /// The gateway the environment describes; `None` when `QUANTUM_AGENT_GATEWAY_URL` is unset.
    ///
    /// | variable | meaning |
    /// |---|---|
    /// | `QUANTUM_AGENT_GATEWAY_URL` | root, or a base ending in `/v1` |
    /// | `QUANTUM_AGENT_GATEWAY_KEY_FILE` / `_KEY_ENV` | where the key is (a file wins) |
    /// | `QUANTUM_AGENT_GATEWAY_KEY_HEADER` | one header name for the key on every wire |
    /// | `QUANTUM_AGENT_GATEWAY_WIRES` | wires served, e.g. `chat,responses` |
    /// | `QUANTUM_AGENT_GATEWAY_WIRE_OVERRIDES` | `model=wire,model=wire` |
    /// | `QUANTUM_AGENT_GATEWAY_CLIENT_RETRIES` | client retries (default 1) |
    /// | `QUANTUM_AGENT_GATEWAY_NUM_RETRIES` | `x-litellm-num-retries` |
    /// | `QUANTUM_AGENT_GATEWAY_TIMEOUT_SECS` | `x-litellm-timeout` and the call deadline |
    pub fn from_env() -> Result<Option<Gateway>, Fail> {
        Self::from_vars(|k| std::env::var(k).ok())
    }

    /// [`Gateway::from_env`] over any variable source.
    pub fn from_vars(get: impl Fn(&str) -> Option<String>) -> Result<Option<Gateway>, Fail> {
        let var =
            |k: &str| get(&format!("QUANTUM_AGENT_GATEWAY_{k}")).filter(|v| !v.trim().is_empty());
        let Some(url) = var("URL") else {
            return Ok(None);
        };
        let bad =
            |k: &str, why: String| fail("ValueError", format!("QUANTUM_AGENT_GATEWAY_{k}: {why}"));
        let mut gw = Gateway::new(&url);
        if let Some(f) = var("KEY_FILE") {
            gw = gw.key_file(f);
        } else if let Some(v) = var("KEY_ENV") {
            gw = gw.key_env(v);
        }
        if let Some(h) = var("KEY_HEADER") {
            gw = gw.key_header(h.trim());
        }
        if let Some(w) = var("WIRES") {
            gw = gw.wires(WireSet::parse(&w).map_err(|e| bad("WIRES", e))?);
        }
        if let Some(list) = var("WIRE_OVERRIDES") {
            for pair in list.split(',').map(str::trim).filter(|p| !p.is_empty()) {
                let (model, wire) = pair
                    .split_once('=')
                    .ok_or_else(|| bad("WIRE_OVERRIDES", format!("{pair:?} is not model=wire")))?;
                let wire = Wire::parse(wire.trim()).ok_or_else(|| {
                    bad(
                        "WIRE_OVERRIDES",
                        format!("unknown wire {wire:?} (chat, responses or messages)"),
                    )
                })?;
                gw = gw.wire_override(model.trim(), wire);
            }
        }
        let number = |k: &str| -> Result<Option<u64>, Fail> {
            var(k)
                .map(|v| v.trim().parse::<u64>().map_err(|e| bad(k, e.to_string())))
                .transpose()
        };
        let mut o = GatewayOptions::default();
        if let Some(n) = number("CLIENT_RETRIES")? {
            o.client_retries = n as usize;
        }
        o.num_retries = number("NUM_RETRIES")?.map(|n| n as u32);
        o.timeout = number("TIMEOUT_SECS")?.map(Duration::from_secs);
        Ok(Some(gw.options(o)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vars<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.to_string())
        }
    }

    #[test]
    fn the_root_never_ends_in_v1_whichever_way_it_was_given() {
        for url in [
            "http://127.0.0.1:4000",
            "http://127.0.0.1:4000/",
            "http://127.0.0.1:4000/v1",
            "http://127.0.0.1:4000/v1/",
            " http://127.0.0.1:4000/v1 ",
        ] {
            assert_eq!(normalize_root(url), "http://127.0.0.1:4000", "{url}");
        }
        assert_eq!(normalize_root("https://h/openai/v1"), "https://h/openai");
        assert_eq!(normalize_root("https://h/v1beta"), "https://h/v1beta");
    }

    #[test]
    fn no_url_means_no_gateway_and_a_url_is_the_whole_configuration() {
        assert!(Gateway::from_vars(vars(&[])).unwrap().is_none());
        assert!(
            Gateway::from_vars(vars(&[("QUANTUM_AGENT_GATEWAY_KEY_ENV", "K")]))
                .unwrap()
                .is_none()
        );
        let gw = Gateway::from_vars(vars(&[(
            "QUANTUM_AGENT_GATEWAY_URL",
            "http://127.0.0.1:4000/v1",
        )]))
        .unwrap()
        .unwrap();
        assert_eq!(gw.root(), "http://127.0.0.1:4000");
        assert_eq!(gw.wires, WireSet::ALL);
        assert_eq!(gw.connection_options().client_retries, 1);
    }

    #[test]
    fn every_setting_is_read_and_a_bad_one_names_its_variable() {
        let gw = Gateway::from_vars(vars(&[
            ("QUANTUM_AGENT_GATEWAY_URL", "https://gw.example/"),
            ("QUANTUM_AGENT_GATEWAY_KEY_FILE", "/run/secrets/gw"),
            ("QUANTUM_AGENT_GATEWAY_KEY_ENV", "IGNORED"),
            ("QUANTUM_AGENT_GATEWAY_KEY_HEADER", " x-litellm-api-key "),
            ("QUANTUM_AGENT_GATEWAY_WIRES", "chat,responses"),
            (
                "QUANTUM_AGENT_GATEWAY_WIRE_OVERRIDES",
                "claude-x=chat, gpt-y = messages",
            ),
            ("QUANTUM_AGENT_GATEWAY_CLIENT_RETRIES", "0"),
            ("QUANTUM_AGENT_GATEWAY_NUM_RETRIES", "3"),
            ("QUANTUM_AGENT_GATEWAY_TIMEOUT_SECS", "90"),
        ]))
        .unwrap()
        .unwrap();
        assert!(matches!(&gw.key, ApiKey::File(p) if p.to_str() == Some("/run/secrets/gw")));
        assert_eq!(gw.auth, GatewayAuth::Header("x-litellm-api-key".into()));
        assert_eq!(gw.wires.wires(), [Wire::ChatCompletions, Wire::Responses]);
        assert_eq!(gw.overrides.get("gpt-y"), Some(&Wire::AnthropicMessages));
        assert_eq!(
            *gw.connection_options(),
            GatewayOptions {
                client_retries: 0,
                num_retries: Some(3),
                timeout: Some(Duration::from_secs(90))
            }
        );
        for (k, v) in [
            ("WIRES", "chat,grpc"),
            ("WIRE_OVERRIDES", "claude-x"),
            ("TIMEOUT_SECS", "soon"),
        ] {
            let name = format!("QUANTUM_AGENT_GATEWAY_{k}");
            let e = Gateway::from_vars(|n| match n {
                "QUANTUM_AGENT_GATEWAY_URL" => Some("http://h".into()),
                n if n == name => Some(v.into()),
                _ => None,
            })
            .unwrap_err();
            assert!(e.to_string().contains(&name), "{e}");
        }
    }
}
