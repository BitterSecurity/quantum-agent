//! The sync `RemoteGraph` methods (`invoke`, `stream`, `get_state`, `get_state_history`,
//! `update_state`, `get_graph`, `stream_events(version="v3")`): [`SyncRemoteGraph`] drives a
//! [`RemoteGraph`] on a one-worker runtime it owns, so a v3 run's fan-out and lifecycle watcher
//! keep running between calls (upstream: the sync SDK's background threads).
//!
//! Must not be used from inside an async runtime. Create it with a `url` (a `client` built on
//! another runtime would share that runtime's connections).

use std::sync::Arc;

use crate::draw::DrawGraph;
use futures_util::StreamExt;
use quantum_agent_sdk::blocking::{SyncChatModelStream, SyncIter, SyncProjectionItem, SyncScopedStreamHandle, SyncThreadStream, SyncToolCallHandle};
use quantum_agent_sdk::thread_stream::InterruptPayload;
use serde_json::Value;
use tokio::runtime::Runtime;

use super::{Chunk, ChunkStream, InvokeOutput, RemoteError, RemoteGraph, RemoteGraphOptions, RemoteInput, RemoteRunStream, Result, StateSnapshot, StreamEventsOptions, StreamOptions};

fn runtime() -> Result<Arc<Runtime>> {
    tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build().map(Arc::new).map_err(|e| RemoteError::Value(e.to_string()))
}

/// `RemoteGraph` with the sync methods.
pub struct SyncRemoteGraph {
    rt: Arc<Runtime>,
    pub inner: RemoteGraph,
}

/// A blocking iterator over `stream()` chunks.
pub struct SyncChunks<'a> {
    rt: &'a Runtime,
    s: ChunkStream<'a>,
}

impl Iterator for SyncChunks<'_> {
    type Item = Result<Chunk>;
    fn next(&mut self) -> Option<Self::Item> {
        self.rt.block_on(self.s.next())
    }
}

impl SyncRemoteGraph {
    /// `RemoteGraph(assistant_id, url=…, …)` for sync use.
    pub fn new(assistant_id: &str, o: RemoteGraphOptions) -> Result<Self> {
        let rt = runtime()?;
        let inner = {
            let _g = rt.enter();
            RemoteGraph::new(assistant_id, o)?
        };
        Ok(SyncRemoteGraph { rt, inner })
    }
    /// `get_graph(xray=…)`.
    pub fn get_graph(&self, xray: Value) -> Result<DrawGraph> {
        self.rt.block_on(self.inner.get_graph(xray))
    }
    /// `get_state(config, subgraphs=…)`.
    pub fn get_state(&self, config: &Value, subgraphs: bool) -> Result<StateSnapshot> {
        self.rt.block_on(self.inner.get_state(config, subgraphs))
    }
    /// `get_state_history(config, filter=…, before=…, limit=…)`.
    pub fn get_state_history(&self, config: &Value, filter: Option<Value>, before: Option<&Value>, limit: Option<i64>) -> Result<Vec<StateSnapshot>> {
        self.rt.block_on(self.inner.get_state_history(config, filter, before, limit))
    }
    /// `update_state(config, values, as_node=…)`.
    pub fn update_state(&self, config: &Value, values: Value, as_node: Option<&str>) -> Result<Value> {
        self.rt.block_on(self.inner.update_state(config, values, as_node))
    }
    /// `copy(update)`.
    pub fn copy(&self, update: Value) -> Result<Self> {
        Ok(SyncRemoteGraph { rt: self.rt.clone(), inner: self.inner.copy(update)? })
    }
    /// `bulk_update_state` (`NotImplementedError`, as upstream).
    pub fn bulk_update_state(&self, config: &Value, updates: &[(Option<Value>, Option<String>)]) -> Result<Value> {
        self.rt.block_on(self.inner.bulk_update_state(config, updates))
    }
    /// `invoke(input, config, …)`.
    pub fn invoke(&self, input: RemoteInput, config: Option<Value>, o: StreamOptions) -> Result<Option<InvokeOutput>> {
        self.rt.block_on(self.inner.invoke(input, config, o))
    }
    /// `stream(input, config, …)`.
    pub fn stream(&self, input: RemoteInput, config: Option<Value>, o: StreamOptions) -> SyncChunks<'_> {
        let _g = self.rt.enter();
        SyncChunks { rt: &self.rt, s: self.inner.stream(input, config, o) }
    }
    /// `stream_events(input, config, version="v3")` (entered).
    pub fn stream_events_v3(&self, input: RemoteInput, config: Option<Value>, o: StreamEventsOptions) -> Result<SyncRemoteRunStream> {
        let run = self.rt.block_on(self.inner.stream_events_v3(input, config, o))?;
        let sdk = SyncThreadStream::from_async(self.rt.clone(), run.sdk().clone());
        Ok(SyncRemoteRunStream { rt: self.rt.clone(), run, sdk })
    }
}

/// `_RemoteGraphRunStream`: a remote v3 run, blocking. Closed on drop.
pub struct SyncRemoteRunStream {
    rt: Arc<Runtime>,
    run: RemoteRunStream,
    sdk: SyncThreadStream,
}

impl SyncRemoteRunStream {
    pub fn run_id(&self) -> &str {
        &self.run.run_id
    }
    /// The SDK session.
    pub fn sdk(&self) -> &SyncThreadStream {
        &self.sdk
    }
    /// `run.output` (blocks until the run ends).
    pub fn output(&self) -> Result<Value> {
        Ok(self.sdk.output()?)
    }
    /// `run.interrupted` (non-blocking snapshot).
    pub fn interrupted(&self) -> bool {
        self.sdk.interrupted()
    }
    /// `run.interrupts` (non-blocking snapshot).
    pub fn interrupts(&self) -> Vec<InterruptPayload> {
        self.sdk.interrupts()
    }
    pub fn values(&self) -> SyncIter<Value> {
        self.sdk.values()
    }
    pub fn messages(&self) -> SyncIter<SyncChatModelStream> {
        self.sdk.messages()
    }
    pub fn tool_calls(&self) -> SyncIter<SyncToolCallHandle> {
        self.sdk.tool_calls()
    }
    pub fn subgraphs(&self) -> SyncIter<SyncScopedStreamHandle> {
        self.sdk.subgraphs()
    }
    /// `run.extensions[name]`, as [`RemoteRunStream::extension`].
    pub fn extension(&self, name: &str) -> Result<SyncIter<Value>> {
        let _g = self.rt.enter();
        let s = self.run.extension(name)?;
        Ok(SyncIter::new(self.rt.clone(), s))
    }
    /// `for e in run`: every raw event.
    pub fn events(&self) -> SyncIter<Value> {
        self.sdk.events()
    }
    /// `run.interleave(*names)`.
    pub fn interleave<S: AsRef<str>>(&self, names: &[S]) -> Result<SyncIter<(String, SyncProjectionItem)>> {
        Ok(self.sdk.interleave_projections(names)?)
    }
    /// `abort()`: cancel the remote run (no wait) and close.
    pub fn abort(&self) {
        self.rt.block_on(self.run.abort());
    }
    /// `__exit__`.
    pub fn close(&self) {
        self.sdk.close();
    }
}
