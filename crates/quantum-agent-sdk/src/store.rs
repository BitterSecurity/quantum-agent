//! `client.store` (`_async/store.py`): the cross-thread key-value store.

use serde_json::Value;

use crate::errors::{Error, Result};
use crate::http::HttpClient;
use crate::schema::*;
use crate::util::*;

/// `put_item(...)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct StorePut {
    pub index: Option<StoreIndex>,
    /// Minutes.
    pub ttl: Option<f64>,
    pub request: RequestOptions,
}

/// `get_item(...)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct StoreGet {
    pub refresh_ttl: Option<bool>,
    pub request: RequestOptions,
}

/// `search_items(...)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct StoreSearch {
    pub filter: Option<Value>,
    /// Default 10.
    pub limit: Option<i64>,
    /// Default 0.
    pub offset: Option<i64>,
    /// Natural-language query (semantic search).
    pub query: Option<String>,
    pub refresh_ttl: Option<bool>,
    pub request: RequestOptions,
}

/// `list_namespaces(...)` keyword arguments.
#[derive(Clone, Debug, Default)]
pub struct StoreListNamespaces {
    pub prefix: Option<Vec<String>>,
    pub suffix: Option<Vec<String>>,
    pub max_depth: Option<i64>,
    /// Default 100.
    pub limit: Option<i64>,
    /// Default 0.
    pub offset: Option<i64>,
    pub request: RequestOptions,
}

fn check_labels<S: AsRef<str>>(namespace: &[S]) -> Result<()> {
    for label in namespace {
        let label = label.as_ref();
        if label.contains('.') {
            return Err(Error::Value(format!("Invalid namespace label '{label}'. Namespace labels cannot contain periods ('.').")));
        }
    }
    Ok(())
}

/// Client for the store (`StoreClient`).
#[derive(Clone)]
pub struct StoreClient {
    pub http: HttpClient,
}

impl StoreClient {
    pub fn new(http: HttpClient) -> Self {
        StoreClient { http }
    }

    /// `PUT /store/items`.
    pub async fn put_item<S: AsRef<str>>(&self, namespace: &[S], key: &str, value: Value, o: StorePut) -> Result<()> {
        check_labels(namespace)?;
        let mut b = Payload::new();
        b.set("namespace", str_list(namespace))
            .set("key", key)
            .set("value", value)
            .set("index", o.index.as_ref().map(StoreIndex::to_value))
            .set("ttl", o.ttl.map(num));
        self.http.put("/store/items", &b.drop_nulls().value(), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None).await?;
        Ok(())
    }

    /// `GET /store/items?namespace=a.b&key=k`.
    pub async fn get_item<S: AsRef<str>>(&self, namespace: &[S], key: &str, o: StoreGet) -> Result<Item> {
        check_labels(namespace)?;
        let mut params = vec![p("namespace", str_list(namespace).join(".")), p("key", key)];
        if let Some(r) = o.refresh_ttl {
            params.push(p("refresh_ttl", r));
        }
        let params = crate::http::merge_params(params, o.request.params.as_ref());
        conv(self.http.get("/store/items", &params, o.request.headers.as_ref(), None).await?)
    }

    /// `DELETE /store/items` with `{namespace, key}`.
    pub async fn delete_item<S: AsRef<str>>(&self, namespace: &[S], key: &str, o: RequestOptions) -> Result<()> {
        let body = serde_json::json!({"namespace": str_list(namespace), "key": key});
        self.http.delete("/store/items", Some(&body), &o.params.unwrap_or_default(), o.headers.as_ref(), None).await
    }

    /// `POST /store/items/search`.
    pub async fn search_items<S: AsRef<str>>(&self, namespace_prefix: &[S], o: StoreSearch) -> Result<SearchItemsResponse> {
        let mut b = Payload::new();
        b.set("namespace_prefix", str_list(namespace_prefix))
            .set("filter", &o.filter)
            .set("limit", o.limit.unwrap_or(10))
            .set("offset", o.offset.unwrap_or(0))
            .set("query", &o.query)
            .set("refresh_ttl", o.refresh_ttl);
        conv(self.http.post("/store/items/search", Some(&b.drop_nulls().value()), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None).await?)
    }

    /// `POST /store/namespaces`.
    pub async fn list_namespaces(&self, o: StoreListNamespaces) -> Result<ListNamespaceResponse> {
        let mut b = Payload::new();
        b.set("prefix", &o.prefix)
            .set("suffix", &o.suffix)
            .set("max_depth", o.max_depth)
            .set("limit", o.limit.unwrap_or(100))
            .set("offset", o.offset.unwrap_or(0));
        conv(self.http.post("/store/namespaces", Some(&b.drop_nulls().value()), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None).await?)
    }
}
