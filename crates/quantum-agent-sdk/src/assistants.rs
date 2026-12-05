//! `client.assistants` (`_async/assistants.py`): versioned configurations of graphs.

use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::errors::Result;
use crate::http::{HttpClient, OnResponse, Params, merge_params, quote_path_param as q};
use crate::schema::*;
use crate::util::*;

/// `get_graph(xray=…)`.
#[derive(Clone, Debug, Default)]
pub struct GetGraphOptions {
    /// `False` (default), `True`, or a depth.
    pub xray: Option<Value>,
    pub request: RequestOptions,
}

/// `get_subgraphs(namespace=…, recurse=…)`.
#[derive(Clone, Debug, Default)]
pub struct GetSubgraphsOptions {
    pub namespace: Option<String>,
    pub recurse: bool,
    pub request: RequestOptions,
}

/// `create(graph_id, …)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct AssistantCreate {
    pub config: Option<Value>,
    pub context: Option<Value>,
    pub metadata: Option<Value>,
    pub assistant_id: Option<String>,
    pub if_exists: Option<OnConflictBehavior>,
    pub name: Option<String>,
    pub description: Option<String>,
    pub request: RequestOptions,
}

/// `update(assistant_id, …)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct AssistantUpdate {
    pub graph_id: Option<String>,
    pub config: Option<Value>,
    pub context: Option<Value>,
    pub metadata: Option<Value>,
    pub name: Option<String>,
    pub description: Option<String>,
    pub request: RequestOptions,
}

/// `delete(assistant_id, delete_threads=…)`.
#[derive(Clone, Debug, Default)]
pub struct AssistantDelete {
    pub delete_threads: bool,
    pub request: RequestOptions,
}

/// `search(response_format=…)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResponseFormat {
    #[default]
    Array,
    /// `{"assistants": [...], "next": <X-Pagination-Next>}`.
    Object,
}

/// `search(...)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct AssistantSearch {
    pub metadata: Option<Value>,
    pub graph_id: Option<String>,
    pub name: Option<String>,
    /// Default 10.
    pub limit: Option<i64>,
    /// Default 0.
    pub offset: Option<i64>,
    pub sort_by: Option<AssistantSortBy>,
    pub sort_order: Option<SortOrder>,
    pub select: Option<Vec<String>>,
    pub response_format: ResponseFormat,
    pub request: RequestOptions,
}

/// `count(...)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct AssistantCount {
    pub metadata: Option<Value>,
    pub graph_id: Option<String>,
    pub name: Option<String>,
    pub request: RequestOptions,
}

/// `get_versions(...)` arguments.
#[derive(Clone, Debug, Default)]
pub struct AssistantVersions {
    pub metadata: Option<Value>,
    /// Default 10.
    pub limit: Option<i64>,
    /// Default 0.
    pub offset: Option<i64>,
    pub request: RequestOptions,
}

/// Client for assistants (`AssistantsClient`).
#[derive(Clone)]
pub struct AssistantsClient {
    pub http: HttpClient,
}

impl AssistantsClient {
    pub fn new(http: HttpClient) -> Self {
        AssistantsClient { http }
    }

    /// `GET /assistants/{id}`.
    pub async fn get(&self, assistant_id: &str, o: RequestOptions) -> Result<Assistant> {
        let v = self.http.get(&format!("/assistants/{}", q(assistant_id)), &o.params.unwrap_or_default(), o.headers.as_ref(), None).await?;
        conv(v)
    }

    /// `GET /assistants/{id}/graph?xray=…`: the drawable graph JSON (`{"nodes": [...], "edges": [...]}`).
    pub async fn get_graph(&self, assistant_id: &str, o: GetGraphOptions) -> Result<Value> {
        let params = merge_params(vec![p("xray", o.xray.unwrap_or(Value::Bool(false)))], o.request.params.as_ref());
        self.http.get(&format!("/assistants/{}/graph", q(assistant_id)), &params, o.request.headers.as_ref(), None).await
    }

    /// `GET /assistants/{id}/schemas`.
    pub async fn get_schemas(&self, assistant_id: &str, o: RequestOptions) -> Result<GraphSchema> {
        let v = self.http.get(&format!("/assistants/{}/schemas", q(assistant_id)), &o.params.unwrap_or_default(), o.headers.as_ref(), None).await?;
        conv(v)
    }

    /// `GET /assistants/{id}/subgraphs[/{namespace}]?recurse=…`.
    pub async fn get_subgraphs(&self, assistant_id: &str, o: GetSubgraphsOptions) -> Result<Subgraphs> {
        let params = merge_params(vec![p("recurse", o.recurse)], o.request.params.as_ref());
        let path = match &o.namespace {
            Some(ns) => format!("/assistants/{}/subgraphs/{}", q(assistant_id), q(ns)),
            None => format!("/assistants/{}/subgraphs", q(assistant_id)),
        };
        conv(self.http.get(&path, &params, o.request.headers.as_ref(), None).await?)
    }

    /// `POST /assistants`.
    pub async fn create(&self, graph_id: Option<&str>, o: AssistantCreate) -> Result<Assistant> {
        let mut b = Payload::new();
        b.set("graph_id", graph_id);
        b.truthy("config", &o.config)
            .truthy("context", &o.context)
            .truthy("metadata", &o.metadata)
            .truthy("assistant_id", &o.assistant_id)
            .truthy("if_exists", &o.if_exists)
            .truthy("name", &o.name)
            .truthy("description", &o.description);
        let v = self.http.post("/assistants", Some(&b.value()), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None).await?;
        conv(v)
    }

    /// `PATCH /assistants/{id}`.
    pub async fn update(&self, assistant_id: &str, o: AssistantUpdate) -> Result<Assistant> {
        let mut b = Payload::new();
        b.truthy("graph_id", &o.graph_id)
            .some("config", &o.config)
            .some("context", &o.context)
            .truthy("metadata", &o.metadata)
            .truthy("name", &o.name)
            .truthy("description", &o.description);
        let v = self
            .http
            .patch(&format!("/assistants/{}", q(assistant_id)), &b.value(), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None)
            .await?;
        conv(v)
    }

    /// `DELETE /assistants/{id}[?delete_threads=true]`.
    pub async fn delete(&self, assistant_id: &str, o: AssistantDelete) -> Result<()> {
        let mut params: Params = Vec::new();
        if o.delete_threads {
            params.push(p("delete_threads", true));
        }
        let params = merge_params(params, o.request.params.as_ref());
        self.http.delete(&format!("/assistants/{}", q(assistant_id)), None, &params, o.request.headers.as_ref(), None).await
    }

    /// `POST /assistants/search`.
    pub async fn search(&self, o: AssistantSearch) -> Result<AssistantsSearch> {
        let mut b = Payload::new();
        b.set("limit", o.limit.unwrap_or(10)).set("offset", o.offset.unwrap_or(0));
        b.truthy("metadata", &o.metadata)
            .truthy("graph_id", &o.graph_id)
            .truthy("name", &o.name)
            .truthy("sort_by", &o.sort_by)
            .truthy("sort_order", &o.sort_order)
            .truthy("select", &o.select);
        let next: Arc<Mutex<Option<String>>> = Arc::default();
        let hook: Option<OnResponse> = (o.response_format == ResponseFormat::Object).then(|| {
            let next = next.clone();
            Arc::new(move |r: &crate::http::ResponseInfo| {
                *next.lock().unwrap() = r.headers.get("X-Pagination-Next").and_then(|v| v.to_str().ok()).map(String::from);
            }) as OnResponse
        });
        let v = self
            .http
            .post("/assistants/search", Some(&b.value()), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), hook.as_ref())
            .await?;
        let assistants: Vec<Assistant> = conv(v)?;
        Ok(match o.response_format {
            ResponseFormat::Array => AssistantsSearch::Array(assistants),
            ResponseFormat::Object => AssistantsSearch::Object(AssistantsSearchResponse { assistants, next: next.lock().unwrap().clone() }),
        })
    }

    /// `POST /assistants/count`.
    pub async fn count(&self, o: AssistantCount) -> Result<i64> {
        let mut b = Payload::new();
        b.truthy("metadata", &o.metadata).truthy("graph_id", &o.graph_id).truthy("name", &o.name);
        conv(self.http.post("/assistants/count", Some(&b.value()), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None).await?)
    }

    /// `POST /assistants/{id}/versions`.
    pub async fn get_versions(&self, assistant_id: &str, o: AssistantVersions) -> Result<Vec<AssistantVersion>> {
        let mut b = Payload::new();
        b.set("limit", o.limit.unwrap_or(10)).set("offset", o.offset.unwrap_or(0));
        b.truthy("metadata", &o.metadata);
        let v = self
            .http
            .post(&format!("/assistants/{}/versions", q(assistant_id)), Some(&b.value()), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None)
            .await?;
        conv(v)
    }

    /// `POST /assistants/{id}/latest`: make `version` the active one.
    pub async fn set_latest(&self, assistant_id: &str, version: i64, o: RequestOptions) -> Result<Assistant> {
        let mut b = Payload::new();
        b.set("version", version);
        let v = self
            .http
            .post(&format!("/assistants/{}/latest", q(assistant_id)), Some(&b.value()), &o.params.unwrap_or_default(), o.headers.as_ref(), None)
            .await?;
        conv(v)
    }
}
