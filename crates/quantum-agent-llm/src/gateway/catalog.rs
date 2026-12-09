//! What the gateway says about its models: `GET {root}/v1/models`, merged with LiteLLM's
//! `GET {root}/model/info`, cached per gateway.
//!
//! `/v1/models` lists the names a key may call (`id`, `mode`, `max_input_tokens`,
//! `max_output_tokens`); any OpenAI-compatible gateway has it. `/model/info` is LiteLLM's: one
//! item per deployment with `litellm_provider`, `mode`, `supported_endpoints`, `supports_*` and
//! `supported_openai_params`, and what the wire choice and the parameter gates need. It is
//! best effort: a gateway without it still lists its models and the name rule routes them.
//!
//! Measured on v1.113.0: sending `anthropic-version` to `/v1/models` switches the listing to
//! Anthropic's shape (`max_tokens` instead of `max_output_tokens`, no `mode`), so it is never
//! sent here. `/model_group/info` reports `false` for what `/model/info` reports as unknown
//! (`null`); it is used only as the fallback for the provider and the limits when `/model/info`
//! is refused (`litellm/proxy/proxy_server.py:19212`, `:19575`).

use std::collections::BTreeMap;
use std::time::Duration;

use quantum_agent::errors::{Fail, fail};
use serde_json::Value;

use super::route::Family;
use super::{Gateway, GatewayAuth};
use crate::http;
use crate::model::{Catalog, ModelInfo, Wire};

/// What a catalog load found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogLoad {
    /// Models the gateway listed (chat and responses modes).
    pub models: usize,
    /// Of them, those `/model/info` described.
    pub described: usize,
    /// Why `/model/info` gave nothing, when it did not.
    pub info_unavailable: Option<String>,
}

/// The catalog a gateway reported: its models in listing order, and a [`Catalog`] of them over
/// the built-in seed.
#[derive(Clone, Debug, Default)]
pub(super) struct Loaded {
    pub(super) catalog: Catalog,
    pub(super) models: Vec<ModelInfo>,
}

const TIMEOUT: Duration = Duration::from_secs(20);

/// Only models a chat client can call: the listing also carries embeddings, images, audio.
fn is_chat(info: &ModelInfo) -> bool {
    info.mode
        .as_deref()
        .is_none_or(|m| matches!(m, "chat" | "responses"))
}

fn items(body: &Value) -> impl Iterator<Item = &Value> {
    body.get("data")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
}

impl Gateway {
    fn listing_headers(&self) -> Result<Vec<(String, String)>, Fail> {
        let mut h = vec![super::build::user_agent()];
        let key = self.key.read().map_err(|e| {
            fail(
                "ValueError",
                format!("cannot read the gateway key: {}", key_problem(&e)),
            )
        })?;
        if let Some(k) = key {
            match &self.auth {
                GatewayAuth::Standard => h.push(("authorization".into(), format!("Bearer {k}"))),
                GatewayAuth::Header(name) => h.push((name.clone(), k)),
            }
        }
        Ok(h)
    }

    async fn get_json(
        &self,
        client: &reqwest::Client,
        path: &str,
        headers: &[(String, String)],
    ) -> Result<Value, Fail> {
        let mut req = client.get(format!("{}{path}", self.root));
        for (k, v) in headers {
            req = req.header(k, v);
        }
        let resp = req.send().await.map_err(|e| {
            if e.is_timeout() {
                crate::model::LlmError::timeout(Wire::ChatCompletions)
            } else {
                crate::model::LlmError::connection(Wire::ChatCompletions, None)
            }
        })?;
        if !resp.status().is_success() {
            return Err(http::status_error(Wire::ChatCompletions, resp).await.into());
        }
        let text = resp.text().await.unwrap_or_default();
        serde_json::from_str(text.trim()).map_err(|e| {
            crate::model::LlmError::protocol(
                Wire::ChatCompletions,
                crate::model::Delivery::PreStream,
                format!("{path} did not answer with JSON: {e}"),
            )
            .into()
        })
    }

    /// Load what the gateway reports about its models and keep it for routing
    /// ([`Gateway::route`]) and model profiles. A listing that fails is an error (the key or the
    /// address is wrong); `/model/info` failing only leaves the models undescribed.
    pub async fn load_catalog(&self) -> Result<CatalogLoad, Fail> {
        let headers = self.listing_headers()?;
        let client = http::build_client(&self.root, Duration::from_secs(5), TIMEOUT)
            .map_err(|e| fail("ValueError", e.0))?;
        let listing = self.get_json(&client, "/v1/models", &headers).await?;
        let mut by_name: BTreeMap<String, Vec<ModelInfo>> = BTreeMap::new();
        let mut order = Vec::new();
        for info in items(&listing)
            .filter_map(ModelInfo::from_listing)
            .filter(is_chat)
        {
            order.push(info.name.clone());
            by_name.entry(info.name.clone()).or_default().push(info);
        }
        let mut described = 0;
        let mut info_unavailable = None;
        match self.get_json(&client, "/model/info", &headers).await {
            Ok(body) => {
                for info in items(&body)
                    .filter_map(ModelInfo::from_listing)
                    .filter(is_chat)
                {
                    described += 1;
                    by_name.entry(info.name.clone()).or_default().push(info);
                }
            }
            Err(e) => {
                info_unavailable = Some(e.to_string());
                // the groups carry the provider and the limits, but report `false` for the
                // `supports_*` a deployment leaves unknown, so only those are read
                if let Ok(body) = self.get_json(&client, "/model_group/info", &headers).await {
                    for g in items(&body) {
                        if let Some(info) = group_entry(g).filter(is_chat) {
                            described += 1;
                            by_name.entry(info.name.clone()).or_default().push(info);
                        }
                    }
                }
            }
        }
        // a model only `/model/info` names (a key that lists fewer) is still one the gateway serves
        order.extend(
            by_name
                .keys()
                .filter(|n| !order.contains(*n))
                .cloned()
                .collect::<Vec<_>>(),
        );
        let mut catalog = Catalog::builtin().clone();
        let mut models = Vec::new();
        for name in order {
            let Some(infos) = by_name.remove(&name) else {
                continue;
            };
            let info = merge_deployments(infos);
            catalog.insert(info.clone());
            models.push(info);
        }
        let load = CatalogLoad {
            models: models.len(),
            described,
            info_unavailable,
        };
        *self.catalog.lock().unwrap() = Some(Loaded { catalog, models });
        Ok(load)
    }

    /// [`Gateway::load_catalog`] for a caller that is not async (`init_chat_model`): the same
    /// request, run on its own thread and runtime so it also works inside a running one. A
    /// catalog already loaded is kept; a failure leaves the name rule in charge.
    pub fn load_catalog_blocking(&self) -> Result<CatalogLoad, Fail> {
        if let Some(l) = self.catalog.lock().unwrap().as_ref() {
            return Ok(CatalogLoad {
                models: l.models.len(),
                described: 0,
                info_unavailable: None,
            });
        }
        if self
            .blocking_tried
            .swap(true, std::sync::atomic::Ordering::SeqCst)
        {
            return Err(fail(
                "RuntimeError",
                "the catalog could not be loaded before; the name rule routes",
            ));
        }
        let gw = self.clone();
        std::thread::scope(|s| {
            s.spawn(move || {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| fail("RuntimeError", e.to_string()))?
                    .block_on(gw.load_catalog())
            })
            .join()
            .unwrap_or_else(|_| Err(fail("RuntimeError", "the catalog load panicked")))
        })
    }

    /// The models the gateway listed, once [`Gateway::load_catalog`] ran.
    pub fn models(&self) -> Vec<ModelInfo> {
        self.catalog
            .lock()
            .unwrap()
            .as_ref()
            .map(|l| l.models.clone())
            .unwrap_or_default()
    }

    /// The chat model for `model`, after loading the catalog when it is not loaded yet (a
    /// gateway that cannot be asked leaves the name rule in charge).
    pub async fn chat_model_async(
        &self,
        model: &str,
    ) -> Result<crate::chat_model::ChatModelRef, Fail> {
        let loaded = self.catalog.lock().unwrap().is_some();
        if !loaded {
            let _ = self.load_catalog().await;
        }
        self.chat_model(model)
    }
}

fn key_problem(e: &crate::model::KeyError) -> String {
    match e {
        crate::model::KeyError::Unreadable { path, kind } => format!("{} ({kind})", path.display()),
        crate::model::KeyError::EnvMissing(v) => format!("{v} is not set"),
    }
}

/// An alias served by several deployments: one entry. Deployments of the same family merge
/// (the later one wins what it says); deployments of different families make the alias a
/// provider-less one, which takes Chat, the wire every family serves.
fn merge_deployments(infos: Vec<ModelInfo>) -> ModelInfo {
    let mut catalog = Catalog::empty();
    let families: Vec<Option<Family>> = infos
        .iter()
        .filter(|i| i.provider.is_some())
        .map(|i| Some(Family::of(i)))
        .collect();
    let mixed = families.windows(2).any(|w| w[0] != w[1]);
    let name = infos[0].name.clone();
    for i in infos {
        catalog.insert(i);
    }
    let mut merged = catalog.lookup(&name).cloned().unwrap_or_default();
    if mixed {
        merged.provider = Some("mixed".into());
    }
    merged
}

/// What `/model_group/info` says about one alias: the provider, the mode and the limits.
fn group_entry(g: &Value) -> Option<ModelInfo> {
    let name = g.get("model_group").and_then(Value::as_str)?;
    let providers = g.get("providers").and_then(Value::as_array);
    let provider = providers
        .filter(|p| p.len() == 1)
        .and_then(|p| p[0].as_str())
        .map(String::from);
    let mut info = ModelInfo::from_listing(&serde_json::json!({
        "id": name,
        "mode": g.get("mode"),
        "max_input_tokens": g.get("max_input_tokens"),
        "max_output_tokens": g.get("max_output_tokens"),
    }))?;
    info.provider = provider;
    info.supported_params = g
        .get("supported_openai_params")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect()
        });
    Some(info)
}
