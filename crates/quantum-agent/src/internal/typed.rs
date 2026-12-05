//! Typed layer over the dynamic core: a state struct (`#[derive(State)]`) gives the channel
//! schema; nodes take the state as that struct and return its `…Update` (or any `NodeOut`).
//! Values cross into the core as JSON (serde), as upstream coerces state into its schema type.
//!
//! ```ignore
//! #[derive(State, Clone, Debug, Default, Serialize, Deserialize)]
//! #[serde(default)]
//! struct S { #[state(reducer = "add")] log: Vec<String>, n: i64 }
//!
//! let mut g = TypedGraph::<S>::new();
//! g.add_node("a", |s: S, _ctx| async move { Ok(SUpdate { n: Some(s.n + 1), log: Some(vec!["a".into()]) }) })?;
//! g.add_edge(START, "a")?;
//! let app = g.compile(CompileOpts::default())?;
//! let out: S = app.invoke(&saver, "t", S::default()).await?;
//! ```

use std::future::Future;
use std::marker::PhantomData;
use std::sync::Arc;

use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use crate::base::*;
use crate::checkpoint::Saver;
use crate::graph::*;
use crate::checkpoint::json_to_cval;
use crate::pregel::{Event, Input, RunOpts, invoke};

/// A state schema (`#[derive(State)]`).
pub trait State: Serialize + DeserializeOwned + Send + Sync + 'static {
    /// A partial update: the fields a node sets.
    type Update: Into<NodeOut> + Default + Send;
    /// The fields as channels (or managed values), in order.
    fn schema() -> Vec<(&'static str, StateKey)>;
}

/// The update a typed `…Update` makes: its set fields as writes.
pub fn update_of<U: Serialize>(u: &U) -> NodeOut {
    match serde_json::to_value(u) {
        Ok(Value::Object(m)) => NodeOut::Update(m.into_iter().map(|(k, v)| (k, json_to_cval(&v))).collect()),
        // a non-dict return is the writer's `InvalidUpdateError` (`_get_updates`)
        Ok(v) => NodeOut::Value(v),
        Err(_) => NodeOut::Update(Vec::new()),
    }
}

/// The state as the typed struct, from a node's input (missing fields take their serde
/// defaults; a value that does not fit the type is a `ValidationError`).
pub fn state_of<S: DeserializeOwned>(input: &NodeInput) -> Result<S, Fail> {
    let obj: Map<String, Value> = match input {
        NodeInput::State(s) => s.iter().map(|(k, v)| (k.clone(), v.to_value())).collect(),
        NodeInput::Arg(a) => a.as_object().cloned().unwrap_or_default(),
    };
    serde_json::from_value(Value::Object(obj)).map_err(|e| fail("ValidationError", e.to_string()))
}

fn state_of_view<S: State>(view: &StateView) -> Result<S, Fail> {
    let mut obj = Map::new();
    for (k, _) in S::schema() {
        if let Some(v) = view.get(k)? {
            obj.insert(k.to_string(), v.to_value());
        }
    }
    serde_json::from_value(Value::Object(obj)).map_err(|e| fail("ValidationError", e.to_string()))
}

/// Where a typed path function sends the run.
pub enum Route {
    Node(String),
    End,
    Nodes(Vec<String>),
    Send(Vec<(String, Value)>),
}

impl From<&str> for Route {
    fn from(s: &str) -> Self {
        if s == END { Route::End } else { Route::Node(s.into()) }
    }
}

impl From<String> for Route {
    fn from(s: String) -> Self {
        Route::from(s.as_str())
    }
}

impl Route {
    fn gotos(self) -> Vec<Goto> {
        match self {
            Route::Node(n) => vec![Goto::Node(n)],
            Route::End => vec![Goto::End],
            Route::Nodes(ns) => ns.into_iter().map(|n| if n == END { Goto::End } else { Goto::Node(n) }).collect(),
            Route::Send(s) => s.into_iter().map(|(node, arg)| Goto::Send { node, arg }).collect(),
        }
    }
}

/// `StateGraph(S)` with typed nodes and routes.
pub struct TypedGraph<S: State> {
    pub inner: StateGraph,
    _s: PhantomData<S>,
}

impl<S: State> Default for TypedGraph<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: State> TypedGraph<S> {
    pub fn new() -> Self {
        TypedGraph { inner: StateGraph::new(S::schema()), _s: PhantomData }
    }

    /// A node `f(state, ctx) -> update`.
    pub fn add_node<F, Fut, O>(&mut self, name: &str, f: F) -> Result<&mut Self, Fail>
    where
        F: Fn(S, NodeCtx) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<O, Fail>> + Send + 'static,
        O: Into<NodeOut>,
    {
        self.add_node_with(name, f, NodeOpts::default())
    }

    /// `add_node(…, retry_policy=…, cache_policy=…, …)`.
    pub fn add_node_with<F, Fut, O>(&mut self, name: &str, f: F, opts: NodeOpts) -> Result<&mut Self, Fail>
    where
        F: Fn(S, NodeCtx) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<O, Fail>> + Send + 'static,
        O: Into<NodeOut>,
    {
        let f = Arc::new(f);
        let node: NodeFn = Arc::new(move |input: NodeInput, ctx: NodeCtx| {
            let f = f.clone();
            Box::pin(async move {
                let s: S = state_of(&input)?;
                Ok(f(s, ctx).await?.into())
            })
        });
        self.inner.add_node_with(name, node, opts)?;
        Ok(self)
    }

    /// A compiled graph as a node (`add_node(name, subgraph)`).
    pub fn add_subgraph<T: State>(&mut self, name: &str, sub: &Compiled<T>, ckpt: SubCheckpointer) -> Result<&mut Self, Fail> {
        self.inner.add_subgraph(name, sub.graph.clone(), ckpt, NodeOpts::default())?;
        Ok(self)
    }

    pub fn add_edge(&mut self, src: &str, dst: &str) -> Result<&mut Self, Fail> {
        self.inner.add_edge(src, dst)?;
        Ok(self)
    }

    /// `add_conditional_edges(src, f)` with `f(&state) -> Route`.
    pub fn add_conditional_edges<F, R>(&mut self, src: &str, name: &str, f: F, map: PathMap) -> Result<&mut Self, Fail>
    where
        F: Fn(&S) -> R + Send + Sync + 'static,
        R: Into<Route>,
    {
        let path = path_fn(move |view: &StateView| Ok(f(&state_of_view::<S>(view)?).into().gotos()));
        self.inner.add_conditional_edges(src, name, path, map)?;
        Ok(self)
    }

    /// `add_conditional_edges(src, f)` with an async `f(state) -> Route`.
    pub fn add_conditional_edges_async<F, Fut, R>(&mut self, src: &str, name: &str, f: F, map: PathMap) -> Result<&mut Self, Fail>
    where
        F: Fn(S) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = R> + Send + 'static,
        R: Into<Route>,
    {
        let f = Arc::new(f);
        let path = async_path_fn(move |view: OwnedStateView| {
            let f = f.clone();
            async move {
                let s: S = state_of_view::<S>(&view.view())?;
                Ok(f(s).await.into().gotos())
            }
        });
        self.inner.add_conditional_edges_async(src, name, path, map)?;
        Ok(self)
    }

    pub fn set_entry_point(&mut self, node: &str) -> Result<&mut Self, Fail> {
        self.inner.set_entry_point(node)?;
        Ok(self)
    }

    pub fn set_finish_point(&mut self, node: &str) -> Result<&mut Self, Fail> {
        self.inner.set_finish_point(node)?;
        Ok(self)
    }

    pub fn compile(&self, opts: CompileOpts) -> Result<Compiled<S>, Fail> {
        Ok(Compiled { graph: Arc::new(self.inner.compile(opts)?), _s: PhantomData })
    }
}

/// A compiled typed graph.
pub struct Compiled<S: State> {
    pub graph: Arc<Graph>,
    _s: PhantomData<S>,
}

impl<S: State> Clone for Compiled<S> {
    fn clone(&self) -> Self {
        Compiled { graph: self.graph.clone(), _s: PhantomData }
    }
}

impl<S: State> Compiled<S> {
    /// Run with `input` (its non-null fields) on `thread`; the state at the end (or at the
    /// interrupt).
    pub async fn invoke(&self, saver: &Saver, thread: &str, input: impl Serialize) -> Result<S, Fail> {
        let v = serde_json::to_value(input).map_err(|e| fail("ValidationError", e.to_string()))?;
        let v = match v {
            Value::Object(m) => Value::Object(m.into_iter().filter(|(_, x)| !x.is_null()).collect()),
            other => other,
        };
        self.run(saver, thread, Input::Value(v), &RunOpts::default()).await
    }

    /// `Command(resume=value)`.
    pub async fn resume(&self, saver: &Saver, thread: &str, value: Value) -> Result<S, Fail> {
        self.run(saver, thread, Input::Resume(value), &RunOpts::default()).await
    }

    pub async fn run(&self, saver: &Saver, thread: &str, input: Input, opts: &RunOpts) -> Result<S, Fail> {
        let mut last: Option<Vec<(String, CVal)>> = None;
        invoke(&self.graph, saver, thread, input, opts, &mut |e| {
            if let Event::Values { state, .. } = e {
                last = Some(state);
            }
        })
        .await?;
        let obj: Map<String, Value> = last.unwrap_or_default().iter().map(|(k, v)| (k.clone(), v.to_value())).collect();
        serde_json::from_value(Value::Object(obj)).map_err(|e| fail("ValidationError", e.to_string()))
    }

    /// `get_state(config).values` as the typed state.
    pub async fn get_state(&self, saver: &Saver, thread: &str) -> Result<S, Fail> {
        let snap = crate::pregel::get_state(&self.graph, saver, thread, None, false).await?;
        let obj: Map<String, Value> = snap.values.iter().map(|(k, v)| (k.clone(), v.to_value())).collect();
        serde_json::from_value(Value::Object(obj)).map_err(|e| fail("ValidationError", e.to_string()))
    }
}

// ------------------------------------------------------------------------------ functional

fn from_json<T: DeserializeOwned>(v: Value) -> Result<T, Fail> {
    serde_json::from_value(v).map_err(|e| fail("ValidationError", e.to_string()))
}

fn to_json<T: Serialize>(v: &T) -> Result<Value, Fail> {
    serde_json::to_value(v).map_err(|e| fail("ValidationError", e.to_string()))
}

/// `@entrypoint` with a typed input and output.
pub fn entrypoint_typed<I, O, F, Fut>(name: &str, opts: crate::func::EntryOpts, f: F) -> Graph
where
    I: DeserializeOwned + Send + 'static,
    O: Serialize + Send + 'static,
    F: Fn(I, NodeCtx) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<O, Fail>> + Send + 'static,
{
    let f = Arc::new(f);
    crate::func::entrypoint(name, opts, move |input: Value, ctx: NodeCtx| {
        let f = f.clone();
        async move {
            let out = f(from_json(input)?, ctx).await?;
            Ok::<Value, Fail>(to_json(&out)?)
        }
    })
}

/// `@task` with a typed argument and result.
pub fn task_typed<I, O, F, Fut>(name: &str, f: F) -> crate::func::TaskBuilder
where
    I: DeserializeOwned + Send + 'static,
    O: Serialize + Send + 'static,
    F: Fn(I, NodeCtx) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<O, Fail>> + Send + 'static,
{
    let f = Arc::new(f);
    crate::func::task(name, move |arg: Value, ctx: NodeCtx| {
        let f = f.clone();
        async move { to_json(&f(from_json(arg)?, ctx).await?) }
    })
}

impl NodeCtx {
    /// A task call with a typed argument and result.
    pub async fn call_typed<I: Serialize, O: DeserializeOwned>(&self, task: &Arc<crate::func::TaskDef>, input: &I) -> Result<O, Fail> {
        let v = self.call(task, to_json(input)?).await?;
        from_json((*v).clone())
    }
}
