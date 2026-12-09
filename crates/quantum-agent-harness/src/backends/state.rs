//! `StateBackend` (`deepagents/backends/state.py`): files in the graph state's `files` channel.
//! Reads see the task's state with its own queued writes; writes are queued on the
//! [`BackendCx`] (upstream `CONFIG_KEY_SEND`) and written back by the caller.

use super::utils::{self, file_text};
use super::*;

#[derive(Clone, Copy, Debug, Default)]
pub struct StateBackend;

impl Backend for StateBackend {
    fn ls<'a>(&'a self, cx: &'a mut BackendCx, path: &'a str) -> Fut<'a, Result<LsResult, Fail>> {
        Box::pin(async move {
            Ok(LsResult {
                error: None,
                entries: Some(utils::ls(&cx.files, path)),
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
        Box::pin(async move { Ok(utils::read(&cx.files, path, offset, limit)) })
    }
    fn write<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        path: &'a str,
        content: &'a str,
    ) -> Fut<'a, WriteResult> {
        Box::pin(async move {
            let u = utils::write(&cx.files, path, content);
            cx.send_files(u);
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
            match utils::edit(&cx.files, path, old, new, replace_all) {
                Err(e) => EditResult {
                    error: Some(e),
                    ..Default::default()
                },
                Ok((u, n)) => {
                    cx.send_files(u);
                    EditResult {
                        error: None,
                        path: Some(path.into()),
                        occurrences: Some(n),
                    }
                }
            }
        })
    }
    /// `upload_files`: UTF-8 content as text, anything else base64 (creation time kept).
    fn upload_files<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        files: &'a [(String, Vec<u8>)],
    ) -> Option<Fut<'a, Vec<UploadResponse>>> {
        Some(Box::pin(async move {
            let mut update = Map::new();
            let mut out = Vec::new();
            for (path, content) in files {
                let (text, enc) = match std::str::from_utf8(content) {
                    Ok(t) => (t.to_string(), "utf-8"),
                    Err(_) => (quantum_agent::checkpoint::serde::b64(content), "base64"),
                };
                let created = cx
                    .files
                    .get(path)
                    .and_then(|f| f.get("created_at"))
                    .and_then(Value::as_str)
                    .filter(|c| !c.is_empty())
                    .map(String::from);
                update.insert(
                    path.clone(),
                    utils::create_file_data_with(&text, created.as_deref(), enc),
                );
                out.push(UploadResponse {
                    path: path.clone(),
                    error: None,
                });
            }
            if !update.is_empty() {
                cx.send_files(update);
            }
            out
        }))
    }
    fn delete<'a>(&'a self, cx: &'a mut BackendCx, path: &'a str) -> Fut<'a, DeleteResult> {
        Box::pin(async move {
            match utils::delete(&cx.files, path) {
                Err(e) => DeleteResult {
                    error: Some(e),
                    path: None,
                },
                Ok(u) => {
                    cx.send_files(u);
                    DeleteResult {
                        error: None,
                        path: Some(path.into()),
                    }
                }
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
            utils::grep(
                &cx.files,
                pattern,
                Some(path.unwrap_or("/")),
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
            Ok(match utils::glob(&cx.files, pattern, path) {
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
    fn download_files<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        paths: &'a [String],
    ) -> Fut<'a, Vec<DownloadResponse>> {
        Box::pin(async move {
            paths
                .iter()
                .map(|p| match cx.files.get(p) {
                    None => DownloadResponse {
                        path: p.clone(),
                        content: None,
                        error: Some("file_not_found".into()),
                    },
                    Some(fd) => DownloadResponse {
                        path: p.clone(),
                        content: Some(file_text(fd).into_bytes()),
                        error: None,
                    },
                })
                .collect()
        })
    }
    fn uses_state(&self) -> bool {
        true
    }
}
