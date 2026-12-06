//! `CompositeBackend` (`deepagents/backends/composite.py`): routes each path to the backend of
//! its longest matching prefix (the prefix stripped), else to the default; listings, globs and
//! greps at the root merge the default with every route.

use super::*;

pub struct CompositeBackend {
    pub default: BackendRef,
    /// `(prefix, backend)` in the order given (`routes.items()`).
    pub routes: Vec<(String, BackendRef)>,
    pub artifacts_root: String,
}

impl CompositeBackend {
    pub fn new(default: BackendRef, routes: Vec<(String, BackendRef)>) -> Self {
        CompositeBackend {
            default,
            routes,
            artifacts_root: "/".into(),
        }
    }

    /// Routes longest first (`sorted(..., key=len, reverse=True)`, stable).
    fn sorted_routes(&self) -> Vec<&(String, BackendRef)> {
        let mut r: Vec<&(String, BackendRef)> = self.routes.iter().collect();
        r.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        r
    }

    /// `_route_for_path`: (backend, backend path, matched prefix).
    fn route(&self, path: &str) -> (BackendRef, String, Option<String>) {
        for (prefix, b) in self.sorted_routes() {
            let no_slash = prefix.trim_end_matches('/');
            if path == no_slash {
                return (b.clone(), "/".into(), Some(prefix.clone()));
            }
            let norm = if prefix.ends_with('/') {
                prefix.clone()
            } else {
                format!("{prefix}/")
            };
            if let Some(suffix) = path.strip_prefix(&norm) {
                return (
                    b.clone(),
                    if suffix.is_empty() {
                        "/".into()
                    } else {
                        format!("/{suffix}")
                    },
                    Some(prefix.clone()),
                );
            }
        }
        (self.default.clone(), path.to_string(), None)
    }
}

fn remap(fi: FileInfo, prefix: &str) -> FileInfo {
    FileInfo {
        path: format!("{}{}", prefix.trim_end_matches('/'), fi.path),
        ..fi
    }
}

/// `_route_glob_pattern`.
fn route_glob_pattern(pattern: &str, prefix: &str) -> Option<String> {
    let bare = pattern.trim_start_matches('/');
    let bp = format!("{}/", prefix.trim_matches('/'));
    let rewritten = match bare.strip_prefix(&bp) {
        Some(rest) => format!("/{rest}"),
        None => pattern.to_string(),
    };
    if rewritten == pattern && pattern.starts_with('/') {
        None
    } else {
        Some(rewritten)
    }
}

impl Backend for CompositeBackend {
    fn ls<'a>(&'a self, cx: &'a mut BackendCx, path: &'a str) -> Fut<'a, Result<LsResult, Fail>> {
        Box::pin(async move {
            let (b, bp, prefix) = self.route(path);
            if let Some(p) = prefix {
                let r = b.ls(cx, &bp).await?;
                if r.error.is_some() {
                    return Ok(r);
                }
                return Ok(LsResult {
                    error: None,
                    entries: Some(
                        r.entries
                            .unwrap_or_default()
                            .into_iter()
                            .map(|f| remap(f, &p))
                            .collect(),
                    ),
                });
            }
            if path == "/" {
                let r = self.default.ls(cx, path).await?;
                if r.error.is_some() {
                    return Ok(r);
                }
                let mut all = r.entries.unwrap_or_default();
                for (p, _) in self.sorted_routes() {
                    all.push(FileInfo {
                        path: p.clone(),
                        is_dir: true,
                        size: 0,
                        modified_at: String::new(),
                    });
                }
                all.sort_by(|a, b| a.path.cmp(&b.path));
                return Ok(LsResult {
                    error: None,
                    entries: Some(all),
                });
            }
            self.default.ls(cx, path).await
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
            let (b, bp, _) = self.route(path);
            b.read(cx, &bp, offset, limit).await
        })
    }
    fn write<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        path: &'a str,
        content: &'a str,
    ) -> Fut<'a, WriteResult> {
        Box::pin(async move {
            let (b, bp, _) = self.route(path);
            let mut r = b.write(cx, &bp, content).await;
            if r.path.is_some() && bp != path {
                r.path = Some(path.into());
            }
            r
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
            let (b, bp, _) = self.route(path);
            let mut r = b.edit(cx, &bp, old, new, replace_all).await;
            if r.path.is_some() {
                r.path = Some(path.into());
            }
            r
        })
    }
    fn delete<'a>(&'a self, cx: &'a mut BackendCx, path: &'a str) -> Fut<'a, DeleteResult> {
        Box::pin(async move {
            let (b, bp, _) = self.route(path);
            let mut r = b.delete(cx, &bp).await;
            if r.path.is_some() {
                r.path = Some(path.into());
            }
            r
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
            if let Some(p) = path {
                let (b, bp, prefix) = self.route(p);
                if let Some(pre) = prefix {
                    let r = apply_grep_max_count(
                        b.grep(cx, pattern, Some(&bp), glob, max_count).await,
                        max_count,
                    );
                    if r.error.is_some() {
                        return r;
                    }
                    return GrepResult {
                        error: None,
                        matches: r
                            .matches
                            .into_iter()
                            .map(|m| GrepMatch {
                                path: format!("{}{}", pre.trim_end_matches('/'), m.path),
                                ..m
                            })
                            .collect(),
                        truncated: r.truncated,
                    };
                }
            }
            if path.is_none() || path == Some("/") {
                let d = apply_grep_max_count(
                    self.default.grep(cx, pattern, path, glob, max_count).await,
                    max_count,
                );
                if d.error.is_some() {
                    return d;
                }
                let mut all = d.matches;
                let mut truncated = d.truncated;
                for (pre, b) in &self.routes {
                    let remaining = max_count.map(|m| m.saturating_sub(all.len()));
                    if remaining == Some(0) {
                        truncated = true;
                        break;
                    }
                    let r = apply_grep_max_count(
                        b.grep(cx, pattern, Some("/"), glob, remaining).await,
                        remaining,
                    );
                    if r.error.is_some() {
                        return r;
                    }
                    all.extend(r.matches.into_iter().map(|m| GrepMatch {
                        path: format!("{}{}", pre.trim_end_matches('/'), m.path),
                        ..m
                    }));
                    truncated |= r.truncated;
                }
                if let Some(m) = max_count
                    && all.len() > m
                {
                    all.truncate(m);
                    truncated = true;
                }
                return GrepResult {
                    error: None,
                    matches: all,
                    truncated,
                };
            }
            apply_grep_max_count(
                self.default.grep(cx, pattern, path, glob, max_count).await,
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
            if let Some(p) = path {
                let (b, bp, prefix) = self.route(p);
                if let Some(pre) = prefix {
                    let r = b.glob(cx, pattern, Some(&bp)).await?;
                    if r.error.is_some() {
                        return Ok(r);
                    }
                    return Ok(GlobResult {
                        error: None,
                        matches: r.matches.into_iter().map(|f| remap(f, &pre)).collect(),
                        truncated: r.truncated,
                    });
                }
            }
            if path.is_none() || path == Some("/") {
                let d = self.default.glob(cx, pattern, path).await?;
                if d.error.is_some() {
                    return Ok(d);
                }
                let mut all = d.matches;
                let mut truncated = d.truncated;
                for (pre, b) in &self.routes {
                    let Some(rp) = route_glob_pattern(pattern, pre) else {
                        continue;
                    };
                    let r = b.glob(cx, &rp, Some("/")).await?;
                    if r.error.is_some() {
                        return Ok(r);
                    }
                    all.extend(r.matches.into_iter().map(|f| remap(f, pre)));
                    truncated |= r.truncated;
                }
                all.sort_by(|a, b| a.path.cmp(&b.path));
                return Ok(GlobResult {
                    error: None,
                    matches: all,
                    truncated,
                });
            }
            self.default.glob(cx, pattern, path).await
        })
    }
    fn download_files<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        paths: &'a [String],
    ) -> Fut<'a, Vec<DownloadResponse>> {
        Box::pin(async move {
            let mut out = Vec::new();
            for p in paths {
                let (b, bp, _) = self.route(p);
                let mut r = b
                    .download_files(cx, std::slice::from_ref(&bp))
                    .await
                    .into_iter()
                    .next()
                    .unwrap_or_default();
                r.path = p.clone();
                out.push(r);
            }
            out
        })
    }
    fn real_path(&self, path: &str) -> Result<String, String> {
        let (b, bp, prefix) = self.route(path);
        let r = b.real_path(&bp)?;
        match prefix {
            None => Ok(r),
            Some(p) => utils::validate_path(&format!("{}{r}", p.trim_end_matches('/'))),
        }
    }
    fn route_prefixes(&self) -> Vec<String> {
        self.routes.iter().map(|(p, _)| p.clone()).collect()
    }
    /// `upload_files`: grouped by target backend, results in input order with the original paths.
    fn upload_files<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        files: &'a [(String, Vec<u8>)],
    ) -> Option<Fut<'a, Vec<UploadResponse>>> {
        Some(Box::pin(async move {
            let mut results: Vec<UploadResponse> = files
                .iter()
                .map(|(p, _)| UploadResponse {
                    path: p.clone(),
                    error: None,
                })
                .collect();
            // batches in first-seen backend order
            type Batch = Vec<(usize, String, Vec<u8>)>;
            let mut batches: Vec<(BackendRef, Batch)> = Vec::new();
            for (i, (p, c)) in files.iter().enumerate() {
                let (b, bp, _) = self.route(p);
                match batches.iter_mut().find(|(x, _)| Arc::ptr_eq(x, &b)) {
                    Some((_, v)) => v.push((i, bp, c.clone())),
                    None => batches.push((b, vec![(i, bp, c.clone())])),
                }
            }
            for (b, batch) in batches {
                let payload: Vec<(String, Vec<u8>)> = batch
                    .iter()
                    .map(|(_, p, c)| (p.clone(), c.clone()))
                    .collect();
                let resp = match b.upload_files(cx, &payload) {
                    Some(f) => f.await,
                    None => payload
                        .iter()
                        .map(|(p, _)| UploadResponse {
                            path: p.clone(),
                            error: Some("NotImplementedError: upload_files".into()),
                        })
                        .collect(),
                };
                for (j, (orig, _, _)) in batch.iter().enumerate() {
                    results[*orig].error = resp.get(j).and_then(|r| r.error.clone());
                }
            }
            results
        }))
    }
    fn supports_execution(&self) -> bool {
        self.default.supports_execution()
    }
    fn execute<'a>(
        &'a self,
        command: &'a str,
        timeout: Option<i64>,
    ) -> Fut<'a, Result<ExecuteResponse, String>> {
        self.default.execute(command, timeout)
    }
    fn sandbox_id(&self) -> Option<String> {
        self.default.sandbox_id()
    }
    fn artifacts_root(&self) -> String {
        self.artifacts_root.clone()
    }
    fn uses_state(&self) -> bool {
        self.default.uses_state() || self.routes.iter().any(|(_, b)| b.uses_state())
    }
}
