//! `StoreBackend` (`deepagents/backends/store.py`): files as items of a QuantumAgent `Store`
//! under a namespace (persistent, cross-thread). The store is the one given at construction,
//! else the run's (`get_store()`).

use std::sync::Arc;

use quantum_agent::store::base::{IndexSpec, Item, Store};
use serde_json::{Map, Value, json};

use super::utils::{self, file_text};
use super::*;

/// `namespace=`: the run context (`runtime.context`) to the namespace tuple.
pub type NamespaceFn = Arc<dyn Fn(Option<&Value>) -> Vec<String> + Send + Sync>;

#[derive(Clone)]
pub struct StoreBackend {
    pub namespace: NamespaceFn,
    pub store: Option<Store>,
}

const NO_STORE: &str = "StoreBackend must be used inside a LangGraph graph execution (e.g. via create_deep_agent), or initialized with an explicit store and namespace: StoreBackend(store=my_store, namespace=lambda _rt: ('filesystem',))";

/// `_validate_namespace`.
fn validate_namespace(ns: &[String]) -> Result<(), String> {
    if ns.is_empty() {
        return Err("Namespace tuple must not be empty.".into());
    }
    for (i, c) in ns.iter().enumerate() {
        if c.is_empty() {
            return Err(format!(
                "Namespace component at index {i} must not be empty."
            ));
        }
        if !c
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || "-_.@+:~".contains(ch))
        {
            return Err(format!(
                "Namespace component at index {i} contains disallowed characters: {}. Only alphanumeric characters, hyphens, underscores, dots, @, +, colons, and tildes are allowed.",
                quantum_agent::pycompat::py_str_repr(c)
            ));
        }
    }
    Ok(())
}

/// `_convert_store_item_to_file_data`.
fn to_file_data(v: &Map<String, Value>) -> Result<Value, String> {
    let content = match v.get("content") {
        None | Some(Value::Null) => {
            return Err(format!(
                "Store item does not contain valid content field. Got: dict_keys({})",
                quantum_agent::pycompat::py_repr(&json!(v.keys().collect::<Vec<_>>()))
            ));
        }
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(l)) if l.iter().all(Value::is_string) => l
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join("\n"),
        Some(other) => {
            return Err(format!(
                "Store item `content` must be a `str` or legacy `list[str]`, got {}.",
                quantum_agent::pycompat::py_type(other)
            ));
        }
    };
    let mut fd = Map::new();
    fd.insert("content".into(), json!(content));
    fd.insert(
        "encoding".into(),
        v.get("encoding").cloned().unwrap_or(json!("utf-8")),
    );
    for k in ["created_at", "modified_at"] {
        if let Some(s) = v.get(k).filter(|x| x.is_string()) {
            fd.insert(k.into(), s.clone());
        }
    }
    Ok(Value::Object(fd))
}

fn to_store_value(fd: &Value) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("content".into(), fd["content"].clone());
    m.insert(
        "encoding".into(),
        fd.get("encoding").cloned().unwrap_or(json!("utf-8")),
    );
    for k in ["created_at", "modified_at"] {
        if let Some(v) = fd.get(k) {
            m.insert(k.into(), v.clone());
        }
    }
    m
}

impl StoreBackend {
    pub fn new(namespace: NamespaceFn, store: Option<Store>) -> Self {
        StoreBackend { namespace, store }
    }

    fn resolve(&self, cx: &BackendCx) -> Result<(Store, Vec<String>), String> {
        let store = self
            .store
            .clone()
            .or_else(|| cx.store.clone())
            .ok_or_else(|| NO_STORE.to_string())?;
        let ns = (self.namespace)(cx.context.as_ref());
        validate_namespace(&ns)?;
        Ok((store, ns))
    }

    /// `_search_store_paginated` (pages of 100).
    async fn all_items(store: &Store, ns: &[String]) -> Vec<Item> {
        let mut out = Vec::new();
        let mut offset = 0;
        loop {
            let page = store
                .search(ns, None, None, 100, offset)
                .await
                .unwrap_or_default();
            let n = page.len();
            out.extend(page.into_iter().map(|s| s.item));
            if n < 100 {
                break;
            }
            offset += 100;
        }
        out
    }

    async fn files(store: &Store, ns: &[String]) -> Files {
        let mut files = Map::new();
        for it in Self::all_items(store, ns).await {
            if let Ok(fd) = to_file_data(&it.value) {
                files.insert(it.key.clone(), fd);
            }
        }
        files
    }
}

impl Backend for StoreBackend {
    fn ls<'a>(&'a self, cx: &'a mut BackendCx, path: &'a str) -> Fut<'a, Result<LsResult, Fail>> {
        Box::pin(async move {
            let (store, ns) = match self.resolve(cx) {
                Ok(x) => x,
                Err(e) => {
                    return Ok(LsResult {
                        error: Some(e),
                        entries: None,
                    });
                }
            };
            Ok(LsResult {
                error: None,
                entries: Some(utils::ls(&Self::files(&store, &ns).await, path)),
            })
        })
    }
    fn read<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        path: &'a str,
        offset: i64,
        limit: i64,
    ) -> Fut<'a, Result<ReadResult, Fail>> {
        Box::pin(async move {
            let (store, ns) = match self.resolve(cx) {
                Ok(x) => x,
                Err(e) => {
                    return Ok(ReadResult {
                        error: Some(e),
                        ..Default::default()
                    });
                }
            };
            let Some(it) = store.get(&ns, path).await.ok().flatten() else {
                return Ok(ReadResult {
                    error: Some(format!("File '{path}' not found")),
                    ..Default::default()
                });
            };
            Ok(match to_file_data(&it.value) {
                Err(e) => ReadResult {
                    error: Some(e),
                    ..Default::default()
                },
                Ok(fd) => utils::slice_read_response(&fd, offset, limit),
            })
        })
    }
    fn write<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        path: &'a str,
        content: &'a str,
    ) -> Fut<'a, WriteResult> {
        Box::pin(async move {
            let (store, ns) = match self.resolve(cx) {
                Ok(x) => x,
                Err(e) => {
                    return WriteResult {
                        error: Some(e),
                        path: None,
                    };
                }
            };
            let mut fd = match store.get(&ns, path).await.ok().flatten() {
                Some(it) => match to_file_data(&it.value) {
                    Ok(e) => utils::update_file_data(&e, content),
                    Err(e) => {
                        return WriteResult {
                            error: Some(e),
                            path: None,
                        };
                    }
                },
                None => utils::create_file_data(content),
            };
            fd["encoding"] = json!("utf-8");
            if let Err(e) = store
                .put(&ns, path, to_store_value(&fd), IndexSpec::Default, None)
                .await
            {
                return WriteResult {
                    error: Some(e.repr()),
                    path: None,
                };
            }
            WriteResult {
                error: None,
                path: Some(path.into()),
            }
        })
    }
    fn edit<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        path: &'a str,
        old: &'a str,
        new: &'a str,
        replace_all: bool,
    ) -> Fut<'a, EditResult> {
        Box::pin(async move {
            let (store, ns) = match self.resolve(cx) {
                Ok(x) => x,
                Err(e) => {
                    return EditResult {
                        error: Some(e),
                        ..Default::default()
                    };
                }
            };
            let Some(it) = store.get(&ns, path).await.ok().flatten() else {
                return EditResult {
                    error: Some(format!("Error: File '{path}' not found")),
                    ..Default::default()
                };
            };
            let fd = match to_file_data(&it.value) {
                Ok(fd) => fd,
                Err(e) => {
                    return EditResult {
                        error: Some(format!("Error: {e}")),
                        ..Default::default()
                    };
                }
            };
            if fd.get("encoding").and_then(Value::as_str) == Some("base64") {
                return EditResult {
                    error: Some("Error: Cannot edit binary files with text replacements.".into()),
                    ..Default::default()
                };
            }
            match utils::string_replacement(&file_text(&fd), old, new, replace_all) {
                Err(e) => EditResult {
                    error: Some(e),
                    ..Default::default()
                },
                Ok((c, n)) => {
                    let nfd = utils::update_file_data(&fd, &c);
                    if let Err(e) = store
                        .put(&ns, path, to_store_value(&nfd), IndexSpec::Default, None)
                        .await
                    {
                        return EditResult {
                            error: Some(e.repr()),
                            ..Default::default()
                        };
                    }
                    EditResult {
                        error: None,
                        path: Some(path.into()),
                        occurrences: Some(n),
                    }
                }
            }
        })
    }
    fn delete<'a>(&'a self, cx: &'a mut BackendCx, path: &'a str) -> Fut<'a, DeleteResult> {
        Box::pin(async move {
            let (store, ns) = match self.resolve(cx) {
                Ok(x) => x,
                Err(e) => {
                    return DeleteResult {
                        error: Some(e),
                        path: None,
                    };
                }
            };
            let base = path.trim_end_matches('/');
            let pre = format!("{base}/");
            let keys: Vec<String> = Self::all_items(&store, &ns)
                .await
                .into_iter()
                .map(|i| i.key)
                .filter(|k| k == base || k.starts_with(&pre))
                .collect();
            if keys.is_empty() {
                return DeleteResult {
                    error: Some(format!("Error: File '{path}' not found")),
                    path: None,
                };
            }
            for k in keys {
                let _ = store.delete(&ns, &k).await;
            }
            DeleteResult {
                error: None,
                path: Some(path.into()),
            }
        })
    }
    fn grep<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        pattern: &'a str,
        path: Option<&'a str>,
        glob: Option<&'a str>,
        max_count: Option<usize>,
    ) -> Fut<'a, GrepResult> {
        Box::pin(async move {
            let (store, ns) = match self.resolve(cx) {
                Ok(x) => x,
                Err(e) => {
                    return GrepResult {
                        error: Some(e),
                        ..Default::default()
                    };
                }
            };
            utils::grep(
                &Self::files(&store, &ns).await,
                pattern,
                path,
                glob,
                max_count,
            )
        })
    }
    fn glob<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        pattern: &'a str,
        path: Option<&'a str>,
    ) -> Fut<'a, Result<GlobResult, Fail>> {
        Box::pin(async move {
            let (store, ns) = match self.resolve(cx) {
                Ok(x) => x,
                Err(e) => {
                    return Ok(GlobResult {
                        error: Some(e),
                        ..Default::default()
                    });
                }
            };
            let files = Self::files(&store, &ns).await;
            Ok(match utils::glob(&files, pattern, path) {
                Ok(m) => GlobResult {
                    error: None,
                    matches: m,
                    truncated: false,
                },
                Err(e) => GlobResult {
                    error: Some(e),
                    ..Default::default()
                },
            })
        })
    }
    /// `upload_files`: text when valid UTF-8 without NUL bytes, else base64 (`_encode_upload`).
    fn upload_files<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        files: &'a [(String, Vec<u8>)],
    ) -> Option<Fut<'a, Vec<UploadResponse>>> {
        Some(Box::pin(async move {
            let (store, ns) = match self.resolve(cx) {
                Ok(x) => x,
                Err(e) => {
                    return files
                        .iter()
                        .map(|(p, _)| UploadResponse {
                            path: p.clone(),
                            error: Some(e.clone()),
                        })
                        .collect();
                }
            };
            let mut out = Vec::new();
            for (path, content) in files {
                let (text, enc) = match std::str::from_utf8(content) {
                    Ok(t) if !content.contains(&0) => (t.to_string(), "utf-8"),
                    _ => (quantum_agent::checkpoint::serde::b64(content), "base64"),
                };
                let fd = utils::create_file_data_with(&text, None, enc);
                let error = store
                    .put(&ns, path, to_store_value(&fd), IndexSpec::Default, None)
                    .await
                    .err()
                    .map(|e| e.repr());
                out.push(UploadResponse {
                    path: path.clone(),
                    error,
                });
            }
            out
        }))
    }
    fn download_files<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        paths: &'a [String],
    ) -> Fut<'a, Vec<DownloadResponse>> {
        Box::pin(async move {
            let Ok((store, ns)) = self.resolve(cx) else {
                return paths
                    .iter()
                    .map(|p| DownloadResponse {
                        path: p.clone(),
                        content: None,
                        error: Some("file_not_found".into()),
                    })
                    .collect();
            };
            let mut out = Vec::new();
            for p in paths {
                match store
                    .get(&ns, p)
                    .await
                    .ok()
                    .flatten()
                    .and_then(|it| to_file_data(&it.value).ok())
                {
                    None => out.push(DownloadResponse {
                        path: p.clone(),
                        content: None,
                        error: Some("file_not_found".into()),
                    }),
                    Some(fd) => out.push(DownloadResponse {
                        path: p.clone(),
                        content: Some(file_text(&fd).into_bytes()),
                        error: None,
                    }),
                }
            }
            out
        })
    }
}
