//! Backends (`deepagents/backends`): where the filesystem tools keep files. The protocol
//! (`protocol.py`) is [`Backend`]; ports: [`state::StateBackend`] (files in the graph state),
//! [`store::StoreBackend`] (a QuantumAgent `Store`), [`composite::CompositeBackend`] (routing by
//! path prefix). Result types mirror `protocol.py`'s dataclasses; error texts are the model's
//! input and match upstream.
//!
//! A backend runs in a [`BackendCx`]: a snapshot of the run's graph state, the current `files`
//! view, the `files` writes it queues (upstream's `CONFIG_KEY_SEND`; the caller writes them back
//! as a state update), the run's store and context.

pub mod composite;
pub mod filesystem;
pub mod local_shell;
pub mod sandbox;
pub mod state;
pub mod store;
pub mod utils;

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use quantum_agent::errors::Fail;
use quantum_agent::store::base::Store;
use serde_json::{Map, Value, json};

pub use composite::CompositeBackend;
pub use filesystem::FilesystemBackend;
pub use local_shell::{DEFAULT_EXECUTE_TIMEOUT, LocalShellBackend};
pub use sandbox::{SandboxBackend, SandboxTransport};
pub use state::StateBackend;
pub use store::{NamespaceFn, StoreBackend};
pub use utils::Files;

/// `deepagents.backends.protocol`: the backend trait ([`Backend`], upstream `BackendProtocol`) and
/// its result types.
pub mod protocol {
    pub use super::utils::{GrepMatch, GrepResult, ReadResult};
    pub use super::{
        Backend, BackendCx, BackendRef, DeleteResult, DownloadResponse, EditResult,
        ExecuteResponse, FileInfo, GlobResult, LsResult, UploadResponse, WriteResult,
    };
}

pub type Fut<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// `FileInfo`.
#[derive(Clone, Debug, PartialEq)]
pub struct FileInfo {
    pub path: String,
    pub is_dir: bool,
    pub size: u64,
    pub modified_at: String,
}

impl FileInfo {
    pub fn to_json(&self) -> Value {
        json!({"path": self.path, "is_dir": self.is_dir, "size": self.size, "modified_at": self.modified_at})
    }
}

#[derive(Clone, Debug, Default)]
pub struct LsResult {
    pub error: Option<String>,
    pub entries: Option<Vec<FileInfo>>,
}

#[derive(Clone, Debug, Default)]
pub struct WriteResult {
    pub error: Option<String>,
    pub path: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct EditResult {
    pub error: Option<String>,
    pub path: Option<String>,
    pub occurrences: Option<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct DeleteResult {
    pub error: Option<String>,
    pub path: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct GlobResult {
    pub error: Option<String>,
    pub matches: Vec<FileInfo>,
    pub truncated: bool,
}

pub use utils::{GrepMatch, GrepResult, ReadResult};

/// `FileDownloadResponse`.
#[derive(Clone, Debug, Default)]
pub struct DownloadResponse {
    pub path: String,
    pub content: Option<Vec<u8>>,
    pub error: Option<String>,
}

/// `ExecuteResponse`.
#[derive(Clone, Debug, Default)]
pub struct ExecuteResponse {
    pub output: String,
    pub exit_code: Option<i64>,
    pub truncated: bool,
}

/// `FileUploadResponse`.
#[derive(Clone, Debug, Default)]
pub struct UploadResponse {
    pub path: String,
    pub error: Option<String>,
}

/// What a backend call can reach: graph state, queued `files` writes, store and context.
#[derive(Clone, Default)]
pub struct BackendCx {
    /// The graph state supplied to this backend call. This is a snapshot: use `files` for
    /// pending file writes made during the same call. Other state keys can scope a backend
    /// per run without mutable process-wide bindings.
    pub state: Value,
    /// The `files` channel as this task sees it: the state it was given plus its own queued
    /// writes (`CONFIG_KEY_READ(..., fresh=True)`).
    pub files: Files,
    /// `files` writes queued by this call (`CONFIG_KEY_SEND`), merged.
    pub pending: Files,
    pub store: Option<Store>,
    /// `runtime.context`.
    pub context: Option<Value>,
}

impl BackendCx {
    pub fn new(state: &Value, store: Option<Store>, context: Option<Value>) -> Self {
        let files = state
            .get("files")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        BackendCx {
            state: state.clone(),
            files,
            pending: Map::new(),
            store,
            context,
        }
    }

    /// `send([("files", update)])`: visible to later reads of this call, written back by the caller.
    pub fn send_files(&mut self, update: Files) {
        self.files = utils::merge_files(&self.files, &[&update]);
        for (k, v) in update {
            self.pending.insert(k, v);
        }
    }
}

/// `BackendProtocol`.
pub trait Backend: Send + Sync {
    /// `Err` is an exception the call lets escape (e.g. `FilesystemBackend`'s `ValueError` for a
    /// path outside its root), as are `read`'s and `glob`'s.
    fn ls<'a>(&'a self, cx: &'a mut BackendCx, path: &'a str) -> Fut<'a, Result<LsResult, Fail>>;
    fn read<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        path: &'a str,
        offset: i64,
        limit: i64,
    ) -> Fut<'a, Result<ReadResult, Fail>>;
    fn write<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        path: &'a str,
        content: &'a str,
    ) -> Fut<'a, WriteResult>;
    fn edit<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        path: &'a str,
        old: &'a str,
        new: &'a str,
        replace_all: bool,
    ) -> Fut<'a, EditResult>;
    fn delete<'a>(&'a self, cx: &'a mut BackendCx, path: &'a str) -> Fut<'a, DeleteResult>;
    fn grep<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        pattern: &'a str,
        path: Option<&'a str>,
        glob: Option<&'a str>,
        max_count: Option<usize>,
    ) -> Fut<'a, GrepResult>;
    fn glob<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        pattern: &'a str,
        path: Option<&'a str>,
    ) -> Fut<'a, Result<GlobResult, Fail>>;
    fn download_files<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        paths: &'a [String],
    ) -> Fut<'a, Vec<DownloadResponse>>;
    /// `upload_files` (`None`: the backend has none).
    fn upload_files<'a>(
        &'a self,
        _cx: &'a mut BackendCx,
        _files: &'a [(String, Vec<u8>)],
    ) -> Option<Fut<'a, Vec<UploadResponse>>> {
        None
    }
    /// The path an operation on `path` would touch through symlinks (`_resolve_real_path`, for
    /// filesystem permissions); backends without path aliasing return it unchanged.
    fn real_path(&self, path: &str) -> Result<String, String> {
        Ok(path.to_string())
    }
    /// `CompositeBackend.routes` prefixes (others: none).
    fn route_prefixes(&self) -> Vec<String> {
        Vec::new()
    }
    /// `SandboxBackendProtocol` (`supports_execution`).
    fn supports_execution(&self) -> bool {
        false
    }
    /// `SandboxBackendProtocol.execute(command, timeout=…)`; `Err` is upstream's exception
    /// (`NotImplementedError` / `ValueError`) as `"Kind: message"`.
    fn execute<'a>(
        &'a self,
        _command: &'a str,
        _timeout: Option<i64>,
    ) -> Fut<'a, Result<ExecuteResponse, String>> {
        Box::pin(async {
            Err("NotImplementedError: this backend does not support command execution".into())
        })
    }
    /// `SandboxBackendProtocol.id`.
    fn sandbox_id(&self) -> Option<String> {
        None
    }
    /// `CompositeBackend.artifacts_root` (`/` otherwise).
    fn artifacts_root(&self) -> String {
        "/".into()
    }
    /// The backend keeps (some) files in graph state (`_uses_state_backend`).
    fn uses_state(&self) -> bool {
        false
    }
}

pub type BackendRef = Arc<dyn Backend>;

/// `_apply_grep_max_count`.
pub fn apply_grep_max_count(mut r: GrepResult, max_count: Option<usize>) -> GrepResult {
    if let Some(m) = max_count
        && r.matches.len() > m
    {
        r.matches.truncate(m);
        r.truncated = true;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_context_keeps_run_state_separate_from_pending_files() {
        let state = json!({
            "workspace_path": "/workspace/engagement-a",
            "files": {"/workspace/original.txt": {"content": "old"}}
        });
        let mut cx = BackendCx::new(&state, None, Some(json!({"run": "a"})));
        cx.send_files(Map::from_iter([(
            "/workspace/new.txt".to_string(),
            json!({"content": "new"}),
        )]));

        assert_eq!(cx.state["workspace_path"], "/workspace/engagement-a");
        assert_eq!(cx.context.as_ref().unwrap()["run"], "a");
        assert!(cx.files.contains_key("/workspace/new.txt"));
        assert!(cx.pending.contains_key("/workspace/new.txt"));
        assert!(cx.state["files"].get("/workspace/new.txt").is_none());
    }
}
