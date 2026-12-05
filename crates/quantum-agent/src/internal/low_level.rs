//! The low-level Pregel API (`langgraph.pregel.Pregel` + `NodeBuilder`): nodes subscribe to
//! channels, read channels, run a function and write its result to channels — no state schema,
//! no `START` node. The input is written to `input_channels` directly; the output (and the
//! `values` stream) is `output_channels` (`stream_channels`): one channel's bare value, or a dict.
//!
//! ```ignore
//! let node1 = NodeBuilder::new().subscribe_only("a")?.do_(|x, _| async move { Ok(json!(format!("{0}{0}", x.as_str().unwrap()))) }).write_to(&["b"]);
//! let app = Pregel::new()
//!     .node("node1", node1)
//!     .channel("a", Channel::Ephemeral { guard: true })
//!     .channel("b", Channel::Ephemeral { guard: true })
//!     .input(Channels::one("a"))
//!     .output(Channels::one("b"))
//!     .compile()?;
//! ```

use std::future::Future;
use std::sync::Arc;

use indexmap::IndexMap;
use serde_json::{Map, Value};

use crate::base::*;
use crate::cache::BaseCache;
use crate::types::CachePolicy;
use crate::channels::Channel;
use crate::graph::*;

/// `RESERVED` (`_internal/_constants.py`): names a channel or node may not take.
pub const RESERVED: [&str; 28] = [
    "langsmith:hidden", "__input__", "__interrupt__", "__resume__", "__error__", "__error_source_node__", "__no_writes__",
    "__snapshot_bumps__", "__pregel_send", "__pregel_read", "__pregel_checkpointer", "__pregel_stream", "checkpoint_map",
    "__pregel_resuming", "__pregel_replay_state", "__pregel_task_id", "checkpoint_id", "checkpoint_ns",
    "__pregel_timed_attempt_observer", "__pregel_resume_map", "__pregel_strict_resume", "__pregel_stream_messages_v2",
    "__pregel_push", "__pregel_pull", "|", ":", "configurable", "__pregel_push",
];

/// `str | Sequence[str]`: one channel (its bare value) or several (a dict).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Channels {
    One(String),
    Many(Vec<String>),
}

impl Channels {
    pub fn one(c: &str) -> Self {
        Channels::One(c.to_string())
    }
    pub fn many(cs: &[&str]) -> Self {
        Channels::Many(cs.iter().map(|c| c.to_string()).collect())
    }
    /// The channel names.
    pub fn names(&self) -> Vec<String> {
        match self {
            Channels::One(c) => vec![c.clone()],
            Channels::Many(cs) => cs.clone(),
        }
    }
    /// Python `repr` of the value (`'a'` / `['a', 'b']`), for error messages.
    fn repr(&self) -> String {
        match self {
            Channels::One(c) => py_str_repr(c),
            Channels::Many(cs) => format!("[{}]", cs.iter().map(|c| py_str_repr(c)).collect::<Vec<_>>().join(", ")),
        }
    }
}

/// A node body (`do(...)`): the node's input (one channel's value, or a dict of the read
/// channels) to its output.
pub type Bound = Arc<dyn Fn(Value, NodeCtx) -> BoxFut<Result<Value, Fail>> + Send + Sync>;

/// A channel write of the node (`ChannelWriteEntry`).
#[derive(Clone)]
pub enum WriteEntry {
    /// The node's output (`write_to("c")`).
    Output(String),
    /// A fixed value (`write_to(c=value)`).
    Value(String, Value),
    /// The node's output through a function (`write_to(c=callable)`).
    Mapper(String, Arc<dyn Fn(&Value) -> Value + Send + Sync>),
}

/// `NodeBuilder`.
#[derive(Clone, Default)]
pub struct NodeBuilder {
    single: Option<String>,
    channels: Vec<String>,
    triggers: Vec<String>,
    tags: Vec<String>,
    metadata: Map<String, Value>,
    writes: Vec<WriteEntry>,
    bound: Vec<Bound>,
    retry: Vec<RetryPolicy>,
    cache: Option<CachePolicy>,
    timeout: Option<TimeoutPolicy>,
}

impl NodeBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// `subscribe_only(channel)`: triggered by `channel`, given its value as the input.
    pub fn subscribe_only(mut self, channel: &str) -> Result<Self, Fail> {
        if self.single.is_some() || !self.channels.is_empty() {
            return Err(fail("ValueError", "Cannot subscribe to single channels when other channels are already subscribed to"));
        }
        self.single = Some(channel.to_string());
        self.triggers.push(channel.to_string());
        Ok(self)
    }

    /// `subscribe_to(*channels, read=…)`: triggered by any of `channels`; with `read`, they are
    /// in the node's input dict.
    pub fn subscribe_to(mut self, channels: &[&str], read: bool) -> Result<Self, Fail> {
        if self.single.is_some() {
            return Err(fail("ValueError", "Cannot subscribe to channels when subscribed to a single channel"));
        }
        if read {
            self.channels.extend(channels.iter().map(|c| c.to_string()));
        }
        self.triggers.extend(channels.iter().map(|c| c.to_string()));
        Ok(self)
    }

    /// `read_from(*channels)`: in the input dict, without triggering the node.
    pub fn read_from(mut self, channels: &[&str]) -> Result<Self, Fail> {
        if self.single.is_some() {
            return Err(fail("AssertionError", "Cannot read additional channels when subscribed to single channels"));
        }
        self.channels.extend(channels.iter().map(|c| c.to_string()));
        Ok(self)
    }

    /// `do(node)`: run `f` on the input (after the previous `do`, on its output).
    pub fn do_<F, Fut>(mut self, f: F) -> Self
    where
        F: Fn(Value, NodeCtx) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Value, Fail>> + Send + 'static,
    {
        let f = Arc::new(f);
        self.bound.push(Arc::new(move |v, ctx| {
            let f = f.clone();
            Box::pin(async move { f(v, ctx).await })
        }));
        self
    }

    /// `write_to(*channels)`: write the node's output to each channel.
    pub fn write_to(mut self, channels: &[&str]) -> Self {
        self.writes.extend(channels.iter().map(|c| WriteEntry::Output(c.to_string())));
        self
    }

    /// `write_to(**{channel: value_or_mapper})` and other `ChannelWriteEntry`s.
    pub fn write_entry(mut self, e: WriteEntry) -> Self {
        self.writes.push(e);
        self
    }

    /// `meta(*tags, **metadata)`: the task's config tags (`TAG_HIDDEN` hides its tasks) and
    /// run metadata.
    pub fn meta(mut self, tags: &[&str], metadata: Map<String, Value>) -> Self {
        self.tags.extend(tags.iter().map(|t| t.to_string()));
        self.metadata.extend(metadata);
        self
    }

    pub fn add_retry_policies(mut self, policies: Vec<RetryPolicy>) -> Self {
        self.retry.extend(policies);
        self
    }

    pub fn add_cache_policy(mut self, policy: CachePolicy) -> Self {
        self.cache = Some(policy);
        self
    }

    pub fn set_timeout(mut self, timeout: Option<TimeoutPolicy>) -> Self {
        self.timeout = timeout;
        self
    }

    /// `build()`: the node, named `name`.
    fn build(self, name: &str) -> Node {
        let bound = Arc::new(self.bound);
        let writes = Arc::new(self.writes);
        let func: NodeFn = Arc::new(move |input: NodeInput, ctx: NodeCtx| {
            let (bound, writes) = (bound.clone(), writes.clone());
            Box::pin(async move {
                let mut v = match input {
                    NodeInput::Arg(a) => (*a).clone(),
                    NodeInput::State(s) => Value::Object(s.iter().map(|(k, v)| (k.clone(), v.to_value())).collect()),
                };
                for f in bound.iter() {
                    v = f(v, ctx.clone()).await?;
                }
                let out: Vec<(String, CVal)> = writes
                    .iter()
                    .map(|w| match w {
                        WriteEntry::Output(c) => (c.clone(), crate::checkpoint::json_to_cval(&v)),
                        WriteEntry::Value(c, x) => (c.clone(), crate::checkpoint::json_to_cval(x)),
                        WriteEntry::Mapper(c, f) => (c.clone(), crate::checkpoint::json_to_cval(&f(&v))),
                    })
                    .collect();
                Ok(NodeOut::Update(out))
            }) as BoxFut<Result<NodeOut, Fail>>
        });
        Node {
            name: name.to_string(),
            func: Some(func),
            triggers: self.triggers,
            is_start: false,
            input_keys: Some(match &self.single {
                Some(c) => vec![c.clone()],
                None => self.channels,
            }),
            branch_writes: Vec::new(),
            join_writes: Vec::new(),
            branches: Vec::new(),
            retry: self.retry,
            error_handler: None,
            cache: self.cache,
            timeout: self.timeout,
            subgraph: None,
            subgraph_protocol: None,
            ends: None,
            metadata: (!self.metadata.is_empty()).then_some(self.metadata),
            tools: None,
            lc_id: None,
            tags: Vec::new(),
            task_tags: self.tags,
            single_input: self.single.is_some(),
        }
    }
}

/// `Pregel(nodes=…, channels=…, input_channels=…, output_channels=…, …)`.
#[derive(Clone)]
pub struct Pregel {
    nodes: IndexMap<String, NodeBuilder>,
    channels: IndexMap<String, Channel>,
    input: Channels,
    output: Channels,
    stream: Option<Channels>,
    interrupt_before: Vec<String>,
    interrupt_after: Vec<String>,
    step_timeout: Option<f64>,
    store: Option<crate::store::Store>,
    cache: Option<Arc<dyn BaseCache>>,
    transformers: Vec<crate::run_stream::TransformerFactory>,
}

impl Default for Pregel {
    fn default() -> Self {
        Pregel {
            nodes: IndexMap::new(),
            channels: IndexMap::new(),
            input: Channels::Many(Vec::new()),
            output: Channels::Many(Vec::new()),
            stream: None,
            interrupt_before: Vec::new(),
            interrupt_after: Vec::new(),
            step_timeout: None,
            store: None,
            cache: None,
            transformers: Vec::new(),
        }
    }
}

impl Pregel {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn node(mut self, name: &str, n: NodeBuilder) -> Self {
        self.nodes.insert(name.to_string(), n);
        self
    }
    pub fn channel(mut self, name: &str, c: Channel) -> Self {
        self.channels.insert(name.to_string(), c);
        self
    }
    /// `input_channels=`.
    pub fn input(mut self, c: Channels) -> Self {
        self.input = c;
        self
    }
    /// `output_channels=`.
    pub fn output(mut self, c: Channels) -> Self {
        self.output = c;
        self
    }
    /// `stream_channels=` (default: every channel).
    pub fn stream(mut self, c: Channels) -> Self {
        self.stream = Some(c);
        self
    }
    pub fn interrupt_before(mut self, nodes: &[&str]) -> Self {
        self.interrupt_before = nodes.iter().map(|n| n.to_string()).collect();
        self
    }
    pub fn interrupt_after(mut self, nodes: &[&str]) -> Self {
        self.interrupt_after = nodes.iter().map(|n| n.to_string()).collect();
        self
    }
    pub fn step_timeout(mut self, secs: f64) -> Self {
        self.step_timeout = Some(secs);
        self
    }
    pub fn store(mut self, s: crate::store::Store) -> Self {
        self.store = Some(s);
        self
    }
    pub fn cache(mut self, c: Arc<dyn BaseCache>) -> Self {
        self.cache = Some(c);
        self
    }
    /// `stream_transformers=`.
    pub fn transformers(mut self, t: Vec<crate::run_stream::TransformerFactory>) -> Self {
        self.transformers = t;
        self
    }

    /// `Pregel(...)` with `auto_validate=True` (`validate_graph`): the runnable graph.
    pub fn compile(self) -> Result<Graph, Fail> {
        let mut channels = self.channels;
        if channels.contains_key(TASKS) && !matches!(channels[TASKS], Channel::Topic { .. }) {
            return Err(fail("ValueError", format!("Channel '{TASKS}' is reserved and cannot be used in the graph.")));
        }
        channels.insert(TASKS.to_string(), Channel::Topic { accumulate: false });
        let known = || {
            let mut k: Vec<&String> = channels.keys().collect();
            k.sort();
            let r = format!("[{}]", k.iter().map(|c| py_str_repr(c)).collect::<Vec<_>>().join(", "));
            r.chars().take(100).collect::<String>()
        };
        for c in channels.keys() {
            if RESERVED.contains(&c.as_str()) {
                return Err(fail("ValueError", format!("Channel name '{c}' is reserved")));
            }
        }
        let mut subscribed: std::collections::BTreeSet<String> = Default::default();
        for (name, n) in &self.nodes {
            if RESERVED.contains(&name.as_str()) {
                return Err(fail("ValueError", format!("Node name '{name}' is reserved")));
            }
            subscribed.extend(n.triggers.iter().cloned());
            let reads: Vec<&String> = match &n.single {
                Some(c) => vec![c],
                None => n.channels.iter().collect(),
            };
            for c in reads {
                if !channels.contains_key(c) {
                    return Err(fail("ValueError", format!("Node {name} reads channel '{c}' not in known channels: '{}'", known())));
                }
            }
        }
        for c in &subscribed {
            if !channels.contains_key(c) {
                return Err(fail("ValueError", format!("Subscribed channel '{c}' not in known channels: '{}'", known())));
            }
        }
        match &self.input {
            Channels::One(c) => {
                if !channels.contains_key(c) {
                    return Err(fail("ValueError", format!("Input channel '{c}' not in known channels: '{}'", known())));
                }
                if !subscribed.contains(c) {
                    return Err(fail("ValueError", format!("Input channel {c} is not subscribed to by any node")));
                }
            }
            Channels::Many(cs) => {
                for c in cs {
                    if !channels.contains_key(c) {
                        return Err(fail("ValueError", format!("Input channel '{c}' not in '{}'", known())));
                    }
                }
                if cs.iter().all(|c| !subscribed.contains(c)) {
                    return Err(fail("ValueError", format!("None of the input channels {} are subscribed to by any node", self.input.repr())));
                }
            }
        }
        for c in self.output.names().iter().chain(self.stream.as_ref().map(Channels::names).unwrap_or_default().iter()) {
            if !channels.contains_key(c) {
                return Err(fail("ValueError", format!("Output channel '{c}' not in known channels: '{}'", known())));
            }
        }
        for n in self.interrupt_after.iter().chain(&self.interrupt_before) {
            if n != "*" && !self.nodes.contains_key(n) {
                return Err(fail("ValueError", format!("Node {n} not in nodes")));
            }
        }
        let stream = self.stream.clone().unwrap_or_else(|| Channels::Many(channels.keys().cloned().collect()));
        let nodes: IndexMap<String, Arc<Node>> = self.nodes.into_iter().map(|(k, b)| (k.clone(), Arc::new(b.build(&k)))).collect();
        let mut trigger_to_nodes: std::collections::HashMap<String, Vec<String>> = Default::default();
        for n in nodes.values() {
            for t in &n.triggers {
                trigger_to_nodes.entry(t.clone()).or_default().push(n.name.clone());
            }
        }
        Ok(Graph {
            state: channels.clone(),
            state_keys: Vec::new(),
            input_keys: self.input.names(),
            output_keys: self.output.names(),
            stream_keys: stream.names(),
            nodes,
            chan_specs: channels,
            trigger_to_nodes,
            interrupt_before: self.interrupt_before,
            interrupt_after: self.interrupt_after,
            managed: IndexMap::new(),
            cache: self.cache,
            store: self.store,
            single_io: false,
            schema_info: None,
            step_timeout: self.step_timeout,
            context_schema: None,
            stream_transformers: self.transformers,
            raw_io: Some(RawIo { input: self.input, output: self.output, stream, stream_given: self.stream.is_some() }),
        })
    }
}

/// The channels a low-level [`Pregel`] graph reads its input from and reports (`input_channels`,
/// `output_channels`, `stream_channels`): a graph without a `START` node.
#[derive(Clone, Debug)]
pub struct RawIo {
    pub input: Channels,
    pub output: Channels,
    /// What `values` / `updates` report (`stream_channels_asis`: the given ones, else every
    /// channel).
    pub stream: Channels,
    /// `stream_channels=` was given (`Pregel.stream_channels` is `None` otherwise).
    pub stream_given: bool,
}

/// `app.invoke(input)` on a low-level graph: the last `values` chunk of its *output* channels
/// (`stream(..., output_keys=self.output_channels)`): one channel's bare value, or a dict.
pub async fn invoke(
    g: &Arc<Graph>,
    saver: &crate::checkpoint::Saver,
    thread: &str,
    input: crate::pregel::Input,
    opts: &crate::pregel::RunOpts,
) -> Result<Value, Fail> {
    let mut gg = (**g).clone();
    if let Some(raw) = &mut gg.raw_io {
        raw.stream = raw.output.clone();
        gg.stream_keys = raw.output.names();
    }
    let gg = Arc::new(gg);
    let cfg = crate::stream::StreamCfg::new(&[crate::stream::StreamMode::Values]);
    let o = crate::pregel::RunOpts { stream: cfg, ..opts.clone() };
    let mut last = Value::Null;
    crate::pregel::invoke(&gg, saver, thread, input, &o, &mut |e| {
        if let Some(v) = e.values_json() {
            last = v;
        }
    })
    .await?;
    Ok(last)
}
