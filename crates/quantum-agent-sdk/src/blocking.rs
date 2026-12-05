//! Blocking client (`_sync/*.py`, `get_sync_client`): the async client driven by a
//! current-thread tokio runtime owned by the client; streams are iterators.
//!
//! Like `reqwest::blocking`, it must not be used from inside an async runtime (blocking a
//! runtime thread panics).
//!
//! [`SyncThreadsClient::stream`] opens a [`SyncThreadStream`] (`_sync/stream.py`): the async
//! [`ThreadStream`] driven by its own one-worker runtime and HTTP client, so its fan-out and
//! lifecycle watcher keep running between calls (upstream: background threads), e.g. while the
//! caller polls [`SyncThreadStream::interrupted`]. Its projections yield blocking wrappers
//! ([`SyncChatModelStream`], [`SyncToolCallHandle`], [`SyncScopedStreamHandle`]).

use std::sync::Arc;

use futures_util::StreamExt;
use serde_json::Value;
use tokio::runtime::Runtime;

use crate::assistants::*;
use crate::chat_stream::{ChatModelStream, Projection};
use crate::projections::{ProjectionItem, ScopedStreamHandle, SubgraphStatus, ToolCallHandle};
use crate::thread_stream::{InterruptPayload, SubscribeParams, ThreadStream, ThreadStreamOptions};
use crate::crons::*;
use crate::errors::{Error, Result};
use crate::http::{Headers, HttpClient};
use crate::runs::*;
use crate::schema::*;
use crate::sse::StreamPart;
use crate::store::*;
use crate::threads::*;
use crate::util::RequestOptions;
use crate::{ApiKey, Timeout};

/// A blocking iterator over an SSE stream (`Iterator[StreamPart]`).
pub struct SyncStream<T> {
    rt: Arc<Runtime>,
    inner: std::pin::Pin<Box<dyn futures_core::Stream<Item = Result<T>> + Send>>,
}

impl<T> Iterator for SyncStream<T> {
    type Item = Result<T>;
    fn next(&mut self) -> Option<Self::Item> {
        self.rt.block_on(self.inner.next())
    }
}

macro_rules! sync_client {
    ($(#[$m:meta])* $name:ident wraps $inner:ty { $( fn $f:ident ( $($a:ident : $t:ty),* ) -> $ret:ty ; )* } streams { $( fn $sf:ident ( $($sa:ident : $st:ty),* ) -> $item:ty ; )* }) => {
        $(#[$m])*
        #[derive(Clone)]
        pub struct $name {
            pub inner: $inner,
            rt: Arc<Runtime>,
            #[allow(dead_code)]
            cfg: Option<Arc<SyncConfig>>,
        }

        impl $name {
            $(
                pub fn $f(&self, $($a: $t),*) -> Result<$ret> {
                    self.rt.block_on(self.inner.$f($($a),*))
                }
            )*
            $(
                pub fn $sf(&self, $($sa: $st),*) -> SyncStream<$item> {
                    let _g = self.rt.enter();
                    SyncStream { rt: self.rt.clone(), inner: self.inner.$sf($($sa),*) }
                }
            )*
        }
    };
}

sync_client!(
    /// `SyncAssistantsClient`.
    SyncAssistantsClient wraps AssistantsClient {
        fn get(assistant_id: &str, o: RequestOptions) -> Assistant;
        fn get_graph(assistant_id: &str, o: GetGraphOptions) -> Value;
        fn get_schemas(assistant_id: &str, o: RequestOptions) -> GraphSchema;
        fn get_subgraphs(assistant_id: &str, o: GetSubgraphsOptions) -> Subgraphs;
        fn create(graph_id: Option<&str>, o: AssistantCreate) -> Assistant;
        fn update(assistant_id: &str, o: AssistantUpdate) -> Assistant;
        fn delete(assistant_id: &str, o: AssistantDelete) -> ();
        fn search(o: AssistantSearch) -> AssistantsSearch;
        fn count(o: AssistantCount) -> i64;
        fn get_versions(assistant_id: &str, o: AssistantVersions) -> Vec<Assistant>;
        fn set_latest(assistant_id: &str, version: i64, o: RequestOptions) -> Assistant;
    } streams {}
);

sync_client!(
    /// `SyncThreadsClient`.
    SyncThreadsClient wraps ThreadsClient {
        fn get(thread_id: &str, o: ThreadGet) -> Thread;
        fn create(o: ThreadCreate) -> Thread;
        fn update(thread_id: &str, metadata: Value, o: ThreadUpdate) -> Option<Thread>;
        fn delete(thread_id: &str, o: RequestOptions) -> ();
        fn search(o: ThreadSearch) -> Vec<Thread>;
        fn count(o: ThreadCount) -> i64;
        fn copy(thread_id: &str, o: RequestOptions) -> Value;
        fn prune(thread_ids: &[&str], o: ThreadPrune) -> Value;
        fn get_state(thread_id: &str, o: ThreadGetState) -> ThreadState;
        fn update_state(thread_id: &str, values: Value, o: ThreadUpdateState) -> ThreadUpdateStateResponse;
        fn get_history(thread_id: &str, o: ThreadHistory) -> Vec<ThreadState>;
    } streams {
        fn join_stream(thread_id: &str, o: ThreadJoinStream) -> StreamPart;
    }
);

sync_client!(
    /// `SyncRunsClient`.
    SyncRunsClient wraps RunsClient {
        fn create(thread_id: Option<&str>, assistant_id: &str, o: RunOptions) -> Run;
        fn create_batch(payloads: Vec<Value>, o: RequestOptions) -> Vec<Run>;
        fn wait(thread_id: Option<&str>, assistant_id: &str, o: RunOptions) -> Value;
        fn list(thread_id: &str, o: RunList) -> Vec<Run>;
        fn get(thread_id: &str, run_id: &str, o: RequestOptions) -> Run;
        fn cancel(thread_id: &str, run_id: &str, o: RunCancel) -> Value;
        fn cancel_many(o: RunCancelMany) -> ();
        fn join(thread_id: &str, run_id: &str, o: RequestOptions) -> Value;
        fn delete(thread_id: &str, run_id: &str, o: RequestOptions) -> ();
    } streams {
        fn stream(thread_id: Option<&str>, assistant_id: &str, o: RunOptions) -> StreamPart;
        fn stream_v2(thread_id: Option<&str>, assistant_id: &str, o: RunOptions) -> StreamPartV2;
        fn join_stream(thread_id: &str, run_id: &str, o: RunJoinStream) -> StreamPart;
    }
);

sync_client!(
    /// `SyncCronClient`.
    SyncCronClient wraps CronClient {
        fn create_for_thread(thread_id: &str, assistant_id: &str, schedule: &str, o: CronCreate) -> Run;
        fn create(assistant_id: &str, schedule: &str, o: CronCreate) -> Run;
        fn delete(cron_id: &str, o: RequestOptions) -> ();
        fn update(cron_id: &str, o: CronUpdate) -> Cron;
        fn search(o: CronSearch) -> Vec<Cron>;
        fn count(o: CronCount) -> i64;
    } streams {}
);

sync_client!(
    /// `SyncStoreClient`.
    SyncStoreClient wraps StoreClient {
        fn put_item(namespace: &[&str], key: &str, value: Value, o: StorePut) -> ();
        fn get_item(namespace: &[&str], key: &str, o: StoreGet) -> Item;
        fn delete_item(namespace: &[&str], key: &str, o: RequestOptions) -> ();
        fn search_items(namespace_prefix: &[&str], o: StoreSearch) -> SearchItemsResponse;
        fn list_namespaces(o: StoreListNamespaces) -> ListNamespaceResponse;
    } streams {}
);

/// How the blocking client was configured (a thread stream builds its own HTTP client).
struct SyncConfig {
    url: Option<String>,
    api_key: ApiKey,
    headers: Option<Headers>,
    timeout: Option<Timeout>,
}

impl SyncThreadsClient {
    /// `client.threads.stream(thread_id, assistant_id=…, headers=…, run_start_timeout=…,
    /// transport=…)` + `__enter__`.
    pub fn stream(&self, thread_id: Option<&str>, assistant_id: &str, o: ThreadStreamOptions) -> Result<SyncThreadStream> {
        let rt = Arc::new(tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build().map_err(|e| Error::transport(e.to_string()))?);
        let http = match &self.cfg {
            Some(c) => {
                let _g = rt.enter();
                crate::build_http(c.url.as_deref(), c.api_key.clone(), c.headers.clone(), c.timeout)?
            }
            None => self.inner.http.clone(),
        };
        let inner = {
            let _g = rt.enter();
            ThreadStream::open(http, thread_id, assistant_id, o)
        };
        Ok(SyncThreadStream { rt, inner })
    }
}

/// A blocking iterator over any stream, driven by a runtime.
pub struct SyncIter<T> {
    rt: Arc<Runtime>,
    inner: std::pin::Pin<Box<dyn futures_core::Stream<Item = T> + Send>>,
}

impl<T> SyncIter<T> {
    /// Iterate `s` by blocking on `rt`.
    pub fn new(rt: Arc<Runtime>, s: impl futures_core::Stream<Item = T> + Send + 'static) -> Self {
        SyncIter { rt, inner: Box::pin(s) }
    }
}

impl<T> Iterator for SyncIter<T> {
    type Item = T;
    fn next(&mut self) -> Option<T> {
        self.rt.block_on(self.inner.next())
    }
}

fn iter<T: Send + 'static>(rt: &Arc<Runtime>, s: impl futures_core::Stream<Item = T> + Send + 'static) -> SyncIter<T> {
    SyncIter { rt: rt.clone(), inner: Box::pin(s) }
}

/// A blocking [`Projection`] (`SyncProjection` / `SyncTextProjection`).
pub struct SyncProjection<D, F> {
    rt: Arc<Runtime>,
    p: Projection<D, F>,
}

impl<D: Clone + Send + Sync + 'static, F: Clone + Send + Sync + 'static> SyncProjection<D, F> {
    /// `for delta in projection`.
    pub fn iter(&self) -> SyncIter<Result<D>> {
        let _g = self.rt.enter();
        iter(&self.rt, self.p.deltas())
    }
    /// `projection.get()`: the final value (blocks until the message ends).
    pub fn get(&self) -> Result<F> {
        self.rt.block_on(self.p.get())
    }
    pub fn done(&self) -> bool {
        self.p.done()
    }
}

/// `ChatModelStream` (sync).
#[derive(Clone)]
pub struct SyncChatModelStream {
    rt: Arc<Runtime>,
    pub inner: ChatModelStream,
}

impl SyncChatModelStream {
    pub fn namespace(&self) -> &[String] {
        self.inner.namespace()
    }
    pub fn node(&self) -> Option<&str> {
        self.inner.node()
    }
    pub fn message_id(&self) -> Option<String> {
        self.inner.message_id()
    }
    pub fn done(&self) -> bool {
        self.inner.done()
    }
    pub fn text(&self) -> SyncProjection<String, String> {
        SyncProjection { rt: self.rt.clone(), p: self.inner.text().clone() }
    }
    pub fn reasoning(&self) -> SyncProjection<String, String> {
        SyncProjection { rt: self.rt.clone(), p: self.inner.reasoning().clone() }
    }
    pub fn tool_calls(&self) -> SyncProjection<Value, Vec<Value>> {
        SyncProjection { rt: self.rt.clone(), p: self.inner.tool_calls().clone() }
    }
    /// `stream.output`: the assembled `AIMessage` dict (blocks until the message ends).
    pub fn output(&self) -> Result<Value> {
        self.rt.block_on(self.inner.message())
    }
    /// `for event in stream`: the raw protocol events.
    pub fn events(&self) -> SyncProjection<Value, Vec<Value>> {
        SyncProjection { rt: self.rt.clone(), p: self.inner.events().clone() }
    }
}

/// `SyncToolCallHandle`.
#[derive(Clone)]
pub struct SyncToolCallHandle {
    rt: Arc<Runtime>,
    pub inner: ToolCallHandle,
}

impl SyncToolCallHandle {
    pub fn tool_call_id(&self) -> &str {
        self.inner.tool_call_id()
    }
    pub fn name(&self) -> &str {
        self.inner.name()
    }
    pub fn input(&self) -> &Value {
        self.inner.input()
    }
    pub fn namespace(&self) -> &[String] {
        self.inner.namespace()
    }
    pub fn done(&self) -> bool {
        self.inner.done()
    }
    pub fn error(&self) -> Option<Error> {
        self.inner.error()
    }
    /// `handle.output` (blocks until the call ends).
    pub fn output(&self) -> Result<Value> {
        self.rt.block_on(self.inner.output())
    }
    /// `handle.deltas` (single consumer).
    pub fn deltas(&self) -> Result<SyncIter<String>> {
        let _g = self.rt.enter();
        Ok(iter(&self.rt, self.inner.deltas()?))
    }
}

/// `SyncScopedStreamHandle`.
#[derive(Clone)]
pub struct SyncScopedStreamHandle {
    rt: Arc<Runtime>,
    pub inner: ScopedStreamHandle,
}

impl SyncScopedStreamHandle {
    pub fn path(&self) -> &[String] {
        self.inner.path()
    }
    pub fn graph_name(&self) -> Option<&str> {
        self.inner.graph_name()
    }
    pub fn trigger_call_id(&self) -> Option<&str> {
        self.inner.trigger_call_id()
    }
    pub fn status(&self) -> SubgraphStatus {
        self.inner.status()
    }
    pub fn error(&self) -> Option<String> {
        self.inner.error()
    }
    pub fn messages(&self) -> SyncIter<SyncChatModelStream> {
        let rt = self.rt.clone();
        let _g = self.rt.enter();
        iter(&self.rt, self.inner.messages().map(move |inner| SyncChatModelStream { rt: rt.clone(), inner }))
    }
    pub fn tool_calls(&self) -> SyncIter<SyncToolCallHandle> {
        let rt = self.rt.clone();
        let _g = self.rt.enter();
        iter(&self.rt, self.inner.tool_calls().map(move |inner| SyncToolCallHandle { rt: rt.clone(), inner }))
    }
    pub fn subgraphs(&self) -> SyncIter<SyncScopedStreamHandle> {
        let rt = self.rt.clone();
        let _g = self.rt.enter();
        iter(&self.rt, self.inner.subgraphs().map(move |inner| SyncScopedStreamHandle { rt: rt.clone(), inner }))
    }
    pub fn extension(&self, name: &str) -> Result<SyncIter<Value>> {
        let _g = self.rt.enter();
        Ok(iter(&self.rt, self.inner.extension(name)?))
    }
}

/// A `SyncThreadStream.interleave_projections` item.
#[derive(Clone)]
pub enum SyncProjectionItem {
    Data(Value),
    Message(SyncChatModelStream),
    ToolCall(SyncToolCallHandle),
    Subgraph(SyncScopedStreamHandle),
}

/// One thread's v3 streaming session, blocking (`SyncThreadStream`, already entered). Closed
/// on drop.
pub struct SyncThreadStream {
    rt: Arc<Runtime>,
    inner: ThreadStream,
}

impl SyncThreadStream {
    /// Drive an async session with `rt` (which must keep running between calls: a
    /// multi-thread runtime, the one the session's HTTP client was created on).
    pub fn from_async(rt: Arc<Runtime>, inner: ThreadStream) -> Self {
        SyncThreadStream { rt, inner }
    }

    /// The async session underneath.
    pub fn inner(&self) -> &ThreadStream {
        &self.inner
    }
    pub fn thread_id(&self) -> &str {
        self.inner.thread_id()
    }
    pub fn assistant_id(&self) -> &str {
        self.inner.assistant_id()
    }
    pub fn interrupted(&self) -> bool {
        self.inner.interrupted()
    }
    pub fn interrupts(&self) -> Vec<InterruptPayload> {
        self.inner.interrupts()
    }
    /// `thread.run.start(...)`.
    pub fn run_start(&self, input: Option<Value>, config: Option<Value>, metadata: Option<Value>, langsmith_tracing: Option<Value>) -> Result<Value> {
        self.rt.block_on(self.inner.run_start(input, config, metadata, langsmith_tracing))
    }
    /// `thread.run.respond(response, interrupt_id=…)`.
    pub fn run_respond(&self, response: Value, interrupt_id: Option<&str>) -> Result<Value> {
        self.rt.block_on(self.inner.run_respond(response, interrupt_id))
    }
    /// `thread.agent.get_tree(xray=…)`.
    pub fn agent_get_tree(&self, xray: Option<Value>) -> Result<Value> {
        self.rt.block_on(self.inner.agent_get_tree(xray))
    }
    /// `_send_command`.
    pub fn send_command(&self, method: &str, params: Value) -> Result<Value> {
        self.rt.block_on(self.inner.send_command(method, params))
    }
    /// `thread.output` (blocks until the run ends).
    pub fn output(&self) -> Result<Value> {
        self.rt.block_on(self.inner.output())
    }
    /// `thread.output.with_timeout(seconds)`.
    pub fn output_with_timeout(&self, timeout: std::time::Duration) -> Result<Value> {
        self.rt.block_on(self.inner.output_with_timeout(timeout))
    }
    /// `thread.events`.
    pub fn events(&self) -> SyncIter<Value> {
        let _g = self.rt.enter();
        iter(&self.rt, self.inner.events())
    }
    /// `thread.subscribe(channels, namespaces=…, depth=…)`.
    pub fn subscribe(&self, params: SubscribeParams) -> SyncIter<Value> {
        let _g = self.rt.enter();
        iter(&self.rt, self.inner.subscribe(params))
    }
    /// `thread.values`.
    pub fn values(&self) -> SyncIter<Value> {
        let _g = self.rt.enter();
        iter(&self.rt, self.inner.values())
    }
    /// `thread.messages`.
    pub fn messages(&self) -> SyncIter<SyncChatModelStream> {
        let rt = self.rt.clone();
        let _g = self.rt.enter();
        iter(&self.rt, self.inner.messages().map(move |inner| SyncChatModelStream { rt: rt.clone(), inner }))
    }
    /// `thread.tool_calls`.
    pub fn tool_calls(&self) -> SyncIter<SyncToolCallHandle> {
        let rt = self.rt.clone();
        let _g = self.rt.enter();
        iter(&self.rt, self.inner.tool_calls().map(move |inner| SyncToolCallHandle { rt: rt.clone(), inner }))
    }
    /// `thread.subgraphs`.
    pub fn subgraphs(&self) -> SyncIter<SyncScopedStreamHandle> {
        let rt = self.rt.clone();
        let _g = self.rt.enter();
        iter(&self.rt, self.inner.subgraphs().map(move |inner| SyncScopedStreamHandle { rt: rt.clone(), inner }))
    }
    /// `thread.extensions[name]`.
    pub fn extension(&self, name: &str) -> Result<SyncIter<Value>> {
        let _g = self.rt.enter();
        Ok(iter(&self.rt, self.inner.extension(name)?))
    }
    /// `thread.interleave_projections(channels)`.
    pub fn interleave_projections<S: AsRef<str>>(&self, channels: &[S]) -> Result<SyncIter<(String, SyncProjectionItem)>> {
        let rt = self.rt.clone();
        let _g = self.rt.enter();
        let s = self.inner.interleave_projections(channels)?;
        Ok(iter(
            &self.rt,
            s.map(move |(name, item)| {
                let item = match item {
                    ProjectionItem::Data(v) => SyncProjectionItem::Data(v),
                    ProjectionItem::Message(inner) => SyncProjectionItem::Message(SyncChatModelStream { rt: rt.clone(), inner }),
                    ProjectionItem::ToolCall(inner) => SyncProjectionItem::ToolCall(SyncToolCallHandle { rt: rt.clone(), inner }),
                    ProjectionItem::Subgraph(inner) => SyncProjectionItem::Subgraph(SyncScopedStreamHandle { rt: rt.clone(), inner }),
                };
                (name, item)
            }),
        ))
    }
    /// `close()` / `__exit__`. Idempotent.
    pub fn close(&self) {
        self.rt.block_on(self.inner.close());
    }
}

impl Drop for SyncThreadStream {
    fn drop(&mut self) {
        if tokio::runtime::Handle::try_current().is_err() {
            self.rt.block_on(self.inner.close());
        }
    }
}

/// `SyncHttpClient`: the HTTP layer, blocking.
#[derive(Clone)]
pub struct SyncHttpClient {
    pub inner: HttpClient,
    rt: Arc<Runtime>,
}

impl SyncHttpClient {
    /// `GET`, JSON response.
    pub fn get(&self, path: &str, params: &crate::http::Params, headers: Option<&Headers>, on_response: Option<&crate::http::OnResponse>) -> Result<Value> {
        self.rt.block_on(self.inner.get(path, params, headers, on_response))
    }
    /// `POST` a JSON body (`None`: empty body).
    pub fn post(&self, path: &str, json: Option<&Value>, params: &crate::http::Params, headers: Option<&Headers>, on_response: Option<&crate::http::OnResponse>) -> Result<Value> {
        self.rt.block_on(self.inner.post(path, json, params, headers, on_response))
    }
    /// `PUT` a JSON body.
    pub fn put(&self, path: &str, json: &Value, params: &crate::http::Params, headers: Option<&Headers>, on_response: Option<&crate::http::OnResponse>) -> Result<Value> {
        self.rt.block_on(self.inner.put(path, json, params, headers, on_response))
    }
    /// `PATCH` a JSON body.
    pub fn patch(&self, path: &str, json: &Value, params: &crate::http::Params, headers: Option<&Headers>, on_response: Option<&crate::http::OnResponse>) -> Result<Value> {
        self.rt.block_on(self.inner.patch(path, json, params, headers, on_response))
    }
    /// `DELETE`.
    pub fn delete(&self, path: &str, json: Option<&Value>, params: &crate::http::Params, headers: Option<&Headers>, on_response: Option<&crate::http::OnResponse>) -> Result<()> {
        self.rt.block_on(self.inner.delete(path, json, params, headers, on_response))
    }
    /// `request_reconnect`.
    #[allow(clippy::too_many_arguments)]
    pub fn request_reconnect(
        &self,
        path: &str,
        method: reqwest::Method,
        json: Option<&Value>,
        params: &crate::http::Params,
        headers: Option<&Headers>,
        on_response: Option<&crate::http::OnResponse>,
        reconnect_limit: u32,
    ) -> Result<Value> {
        self.rt.block_on(self.inner.request_reconnect(path, method, json, params, headers, on_response, reconnect_limit))
    }
    /// `stream`: SSE parts, blocking.
    pub fn stream(
        &self,
        path: &str,
        method: reqwest::Method,
        json: Option<Value>,
        params: crate::http::Params,
        headers: Option<Headers>,
        on_response: Option<crate::http::OnResponse>,
    ) -> SyncStream<StreamPart> {
        let _g = self.rt.enter();
        SyncStream { rt: self.rt.clone(), inner: self.inner.stream(path, method, json, params, headers, on_response) }
    }
}

/// Top-level blocking client (upstream `SyncLangGraphClient`).
#[derive(Clone)]
pub struct SyncClient {
    pub http: SyncHttpClient,
    pub assistants: SyncAssistantsClient,
    pub threads: SyncThreadsClient,
    pub runs: SyncRunsClient,
    pub crons: SyncCronClient,
    pub store: SyncStoreClient,
}

impl SyncClient {
    /// `client.close()`: later requests fail (`RuntimeError`), as on a closed httpx client.
    pub fn close(&self) {
        self.http.inner.close();
    }
}

/// `get_sync_client(url=…, api_key=…, headers=…, timeout=…)`.
pub fn get_sync_client(url: Option<&str>, api_key: ApiKey, headers: Option<Headers>, timeout: Option<Timeout>) -> Result<SyncClient> {
    let rt = Arc::new(tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| Error::transport(e.to_string()))?);
    let http = {
        let _g = rt.enter();
        crate::build_http(url, api_key.clone(), headers.clone(), timeout)?
    };
    let c = crate::Client::new(http.clone());
    let cfg = Some(Arc::new(SyncConfig { url: url.map(String::from), api_key, headers, timeout }));
    Ok(SyncClient {
        http: SyncHttpClient { inner: http, rt: rt.clone() },
        assistants: SyncAssistantsClient { inner: c.assistants, rt: rt.clone(), cfg: None },
        threads: SyncThreadsClient { inner: c.threads, rt: rt.clone(), cfg },
        runs: SyncRunsClient { inner: c.runs, rt: rt.clone(), cfg: None },
        crons: SyncCronClient { inner: c.crons, rt: rt.clone(), cfg: None },
        store: SyncStoreClient { inner: c.store, rt, cfg: None },
    })
}
