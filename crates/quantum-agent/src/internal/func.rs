//! Functional API (`langgraph/func`): `@entrypoint` and `@task`.
//!
//! An entrypoint is a one-node graph: the function runs on the input (`START`), its return
//! value goes to `END` (the output) and its save value to `__previous__` (handed to the next
//! run on the thread as `previous`). A task call from inside a running node starts a `PUSH`
//! task right away (`accept_push`) and returns a future of its result; the result is saved as
//! the task's `RETURN` write, so after an interrupt the rerun gets finished calls back without
//! running them again.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use indexmap::IndexMap;
use serde_json::Value;

use crate::base::*;
use crate::cache::BaseCache;
use crate::types::CachePolicy;
use crate::channels::Channel;
use crate::graph::*;

/// `__previous__`: the channel holding an entrypoint's save value.
pub const PREVIOUS: &str = "__previous__";

/// A task function: `(input, ctx) -> value`.
pub type TaskFn = Arc<dyn Fn(Value, NodeCtx) -> BoxFut<Result<Value, Fail>> + Send + Sync>;

/// `@task(name=…, retry_policy=…, cache_policy=…, timeout=…)`.
pub struct TaskDef {
    pub name: String,
    pub func: TaskFn,
    pub retry: Vec<RetryPolicy>,
    pub cache: Option<CachePolicy>,
    pub timeout: Option<TimeoutPolicy>,
    node: Arc<Node>,
}

/// Define a task.
pub fn task<F, Fut>(name: &str, f: F) -> TaskBuilder
where
    F: Fn(Value, NodeCtx) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Value, Fail>> + Send + 'static,
{
    let f = Arc::new(f);
    TaskBuilder {
        name: name.to_string(),
        func: Arc::new(move |v, ctx| {
            let f = f.clone();
            Box::pin(async move { f(v, ctx).await })
        }),
        retry: Vec::new(),
        cache: None,
        timeout: None,
    }
}

pub struct TaskBuilder {
    name: String,
    func: TaskFn,
    retry: Vec<RetryPolicy>,
    cache: Option<CachePolicy>,
    timeout: Option<TimeoutPolicy>,
}

impl TaskBuilder {
    pub fn retry(mut self, r: Vec<RetryPolicy>) -> Self {
        self.retry = r;
        self
    }
    pub fn cache(mut self, c: CachePolicy) -> Self {
        self.cache = Some(c);
        self
    }
    pub fn timeout(mut self, t: TimeoutPolicy) -> Self {
        self.timeout = Some(t);
        self
    }
    pub fn build(self) -> Arc<TaskDef> {
        let func = self.func.clone();
        // the task as a node: its return value is the `RETURN` write
        let node_fn: NodeFn = Arc::new(move |input: NodeInput, ctx: NodeCtx| {
            let func = func.clone();
            Box::pin(async move {
                let arg = match input {
                    NodeInput::Arg(a) => (*a).clone(),
                    NodeInput::State(s) => Value::Object(s.iter().map(|(k, v)| (k.clone(), v.to_value())).collect()),
                };
                let v = func(arg, ctx.clone()).await?;
                ctx.push_write(RETURN, CVal::json(v));
                Ok(NodeOut::Update(Vec::new()))
            })
        });
        let node = Arc::new(Node {
            name: self.name.clone(),
            func: Some(node_fn),
            triggers: vec![PUSH.into()],
            is_start: false,
            input_keys: None,
            branch_writes: Vec::new(),
            join_writes: Vec::new(),
            branches: Vec::new(),
            retry: self.retry.clone(),
            error_handler: None,
            cache: self.cache.clone(),
            timeout: self.timeout.clone(),
            subgraph: None,
            subgraph_protocol: None,
            ends: None,
            metadata: None,
            tools: None,
            lc_id: None,
            tags: Vec::new(),
            task_tags: Vec::new(),
            single_input: false,
        });
        Arc::new(TaskDef { name: self.name, func: self.func, retry: self.retry, cache: self.cache, timeout: self.timeout, node })
    }
}

impl TaskDef {
    pub(crate) fn node(&self) -> Arc<Node> {
        self.node.clone()
    }

    /// `task.clear_cache(cache)`.
    pub fn clear_cache(&self, cache: &dyn BaseCache) {
        if self.cache.is_some() {
            cache.clear(Some(&[format!("__pregel_ns_writes:{}", self.name)]));
        }
    }
}

/// A call in flight (`SyncAsyncFuture`): its result once the task ends.
pub struct TaskFuture {
    pub(crate) rx: tokio::sync::oneshot::Receiver<Result<V, Fail>>,
}

impl Future for TaskFuture {
    type Output = Result<V, Fail>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.rx)
            .poll(cx)
            .map(|r| r.unwrap_or_else(|_| Err(fail("CancelledError", "the run stopped before the task finished"))))
    }
}

/// A task call sent to the loop running the caller.
pub(crate) struct CallReq {
    #[allow(dead_code)]
    pub(crate) parent_id: String,
    pub(crate) parent_path: String,
    pub(crate) idx: usize,
    pub(crate) def: Arc<TaskDef>,
    pub(crate) input: Value,
    pub(crate) reply: tokio::sync::oneshot::Sender<Result<V, Fail>>,
}

/// `entrypoint.final(value=…, save=…)`: return `value`, keep `save` as the next `previous`.
#[derive(Clone, Debug)]
pub struct Final {
    pub value: Value,
    pub save: Value,
}

/// What an entrypoint function returns.
pub enum EntryOut {
    Value(Value),
    Final(Final),
}

impl From<Value> for EntryOut {
    fn from(v: Value) -> Self {
        EntryOut::Value(v)
    }
}

impl From<Final> for EntryOut {
    fn from(f: Final) -> Self {
        EntryOut::Final(f)
    }
}

/// `entrypoint(checkpointer=…, cache=…, retry_policy=…, cache_policy=…)` options.
#[derive(Default, Clone)]
pub struct EntryOpts {
    pub retry: Vec<RetryPolicy>,
    pub cache: Option<Arc<dyn BaseCache>>,
    pub cache_policy: Option<CachePolicy>,
    pub timeout: Option<TimeoutPolicy>,
    pub store: Option<crate::store::Store>,
}

/// `@entrypoint()`: compile `f(input, ctx)` into a graph (`ctx.previous()` is the last save).
pub fn entrypoint<F, Fut, O>(name: &str, opts: EntryOpts, f: F) -> Graph
where
    F: Fn(Value, NodeCtx) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<O, Fail>> + Send + 'static,
    O: Into<EntryOut>,
{
    let f = Arc::new(f);
    let node_fn: NodeFn = Arc::new(move |input: NodeInput, ctx: NodeCtx| {
        let f = f.clone();
        Box::pin(async move {
            let arg = match &input {
                NodeInput::State(s) => s.iter().find(|(k, _)| k == START).map(|(_, v)| v.to_value()).unwrap_or(Value::Null),
                NodeInput::Arg(a) => (**a).clone(),
            };
            let (value, save) = match f(arg, ctx.clone()).await?.into() {
                EntryOut::Value(v) => (v.clone(), v),
                EntryOut::Final(fin) => (fin.value, fin.save),
            };
            ctx.push_write(END, CVal::json(value));
            ctx.push_write(PREVIOUS, CVal::json(save));
            Ok(NodeOut::Update(Vec::new()))
        })
    });
    let node = Arc::new(Node {
        name: name.to_string(),
        func: Some(node_fn),
        triggers: vec![START.into()],
        is_start: false,
        input_keys: Some(vec![START.into()]),
        branch_writes: Vec::new(),
        join_writes: Vec::new(),
        branches: Vec::new(),
        retry: opts.retry.clone(),
        error_handler: None,
        cache: opts.cache_policy.clone(),
        timeout: opts.timeout.clone(),
        subgraph: None,
        subgraph_protocol: None,
        ends: None,
        metadata: None,
        tools: None,
        lc_id: None,
        tags: Vec::new(),
        task_tags: Vec::new(),
        single_input: false,
    });
    let mut chans: IndexMap<String, Channel> = IndexMap::new();
    chans.insert(START.into(), Channel::Ephemeral { guard: true });
    chans.insert(END.into(), Channel::LastValue);
    chans.insert(PREVIOUS.into(), Channel::LastValue);
    chans.insert(TASKS.into(), Channel::Topic { accumulate: false });
    let mut nodes = IndexMap::new();
    nodes.insert(name.to_string(), node);
    let mut t2n = HashMap::new();
    t2n.insert(START.to_string(), vec![name.to_string()]);
    Graph {
        state: chans.clone(),
        state_keys: Vec::new(),
        input_keys: vec![START.into()],
        output_keys: vec![END.into()],
        stream_keys: vec![END.into()],
        nodes,
        chan_specs: chans,
        trigger_to_nodes: t2n,
        interrupt_before: Vec::new(),
        interrupt_after: Vec::new(),
        managed: IndexMap::new(),
        cache: opts.cache,
        store: opts.store,
        single_io: true,
        schema_info: None,
        step_timeout: None,
        context_schema: None,
        stream_transformers: Vec::new(),
        raw_io: None,
    }
}
