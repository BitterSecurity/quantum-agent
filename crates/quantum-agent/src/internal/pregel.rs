//! The Pregel loop (`pregel/_loop.py`, `_algo.py`, `_runner.py`, `_io.py`): plan tasks,
//! run them (one inline, several concurrently on tokio), apply writes at the step boundary,
//! checkpoint, stream.

#[cfg(feature = "remote")]
pub mod remote;

use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use indexmap::IndexMap;
use serde_json::{Value, json};
use tokio::task::JoinHandle;

use crate::base::*;
use crate::channels::*;
use crate::checkpoint::*;
use crate::delta;
use crate::graph::*;
use crate::stream::*;

// ------------------------------------------------------------------------------ run

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Durability {
    Sync,
    Async,
    Exit,
}

#[derive(Clone, Debug)]
pub enum Input {
    Value(Value),
    None,
    Resume(Value),
}

/// A stream event. Values are shared, not copied.
#[derive(Clone, Debug)]
pub enum Event {
    /// A task's update. `writes` are the channel writes (a task's or entrypoint's value is a
    /// single `__return__` / `__end__` write); [`Event::updates_json`] gives upstream's payload.
    Updates {
        node: String,
        writes: Option<Vec<(String, CVal)>>,
        cached: bool,
    },
    Interrupt(Vec<V>),
    Values {
        state: Vec<(String, CVal)>,
        interrupts: Option<Vec<V>>,
    },
    /// `checkpoints` / `debug`: the checkpoint a step starts from.
    Checkpoint(Box<CheckpointEvent>),
    /// `tasks` / `debug`: a task about to run.
    Task(Box<TaskEvent>),
    /// `tasks` / `debug`: a task's result.
    TaskResult(Box<TaskResultEvent>),
    /// `custom`: a node's `stream_writer` value.
    Custom(V),
    /// `messages`: a chat model chunk or a message a node returned, with its metadata.
    Messages(Box<crate::stream::MessageEvent>),
    /// `tools` mode: a tool-call lifecycle payload (`tool-started` / `tool-output-delta` /
    /// `tool-finished` / `tool-error`, `StreamToolCallHandler`).
    Tools(Box<Value>),
    /// An event of a subgraph (`subgraphs=True`), with its namespace.
    Sub { ns: Vec<String>, event: Box<Event> },
}

pub(crate) struct Task {
    id: String,
    name: String,
    path: String,
    triggers: Vec<String>,
    input: TaskInput,
    writes: Vec<(String, CVal)>,
    node: Arc<Node>,
    resume: Vec<V>,
    /// `CONFIG_KEY_READ_STATE`: on a Send task, the state its node gets from an edge
    /// (`_proc_input(..., for_execution=True)`); `None` on every other task.
    read_state: Option<Arc<Vec<(String, CVal)>>>,
    /// A `Send(..., timeout=…)` task's policy, over the node's.
    timeout: Option<TimeoutPolicy>,
}

#[derive(Clone)]
pub(crate) enum TaskInput {
    State(Arc<Vec<(String, CVal)>>),
    Arg(V),
    Start(CVal),
}

pub(crate) enum Outcome {
    Done(Vec<(String, CVal)>),
    Interrupted(Vec<V>, Vec<(String, CVal)>),
    /// The error and the writes the task made before it (upstream keeps them with the error).
    Failed(Fail, Vec<(String, CVal)>),
}

pub(crate) fn uuid_bytes(id: &str) -> Vec<u8> {
    let hex: String = id.chars().filter(|c| *c != '-').collect();
    (0..hex.len() / 2)
        .filter_map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok())
        .collect()
}

pub(crate) fn task_id(ckpt: &[u8], parts: &[&str]) -> String {
    let mut buf = ckpt.to_vec();
    for p in parts {
        buf.extend_from_slice(p.as_bytes());
    }
    let h = format!("{:032x}", xxhash_rust::xxh3::xxh3_128(&buf));
    format!(
        "{}-{}-{}-{}-{}",
        &h[..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..32]
    )
}

/// A list of tool calls (`input[-1]["type"] == "tool_call"`): what `Send` carries to a
/// `ToolNode` in the `create_agent` path.
pub fn is_tool_call_list(v: &Value) -> bool {
    matches!(v, Value::Array(xs) if xs.last().and_then(|x| x.get("type")).and_then(Value::as_str) == Some("tool_call"))
}

pub(crate) fn is_command_marker(v: &Value) -> bool {
    v.get("$object").and_then(Value::as_str) == Some("Command")
}

/// A `Command` stored as a graph input (`__start__`): the marker, with or without the
/// `update`/`goto` a new thread's `START` applies.
pub fn is_command_value(v: &Value) -> bool {
    is_command_marker(v)
}

/// The JSON the facade records for a `Command` object (rust-anything's repr of it).
pub fn command_marker() -> Value {
    json!({"$object": "Command", "attrs": {}})
}

/// Which keys a task may read and write.
pub(crate) struct TaskKeys {
    /// START writes only the input schema's keys.
    pub(crate) input: Vec<String>,
    /// Other nodes may write every channel of the graph's schemas.
    pub(crate) write: HashSet<String>,
}

/// Destinations to control writes: `branch:to:X` for nodes, `TASKS` for `Send` (END writes nothing).
fn goto_writes(gotos: Vec<Goto>, writes: &mut Vec<(String, CVal)>) {
    for g in gotos {
        match g {
            Goto::Node(n) | Goto::Label(Value::String(n)) if n != END => {
                writes.push((format!("branch:to:{n}"), CVal::json(Value::Null)))
            }
            Goto::Send { node: n, arg } => {
                writes.push((TASKS.into(), CVal::json(json!({"send": n, "arg": arg}))))
            }
            Goto::SendTimeout {
                node: n,
                arg,
                timeout,
            } => writes.push((
                TASKS.into(),
                CVal::json(json!({"send": n, "arg": arg, "timeout": timeout.to_json()})),
            )),
            _ => {}
        }
    }
}

/// `_get_updates` + `_control_branch` over a node's return value.
/// A `Command(graph=PARENT)` leaving its node (`_control_branch` raises `ParentCommand`).
fn parent_command(mut c: Command) -> Fail {
    c.parent = false;
    Fail::Parent(Box::new(ParentCommand {
        cmd: c,
        graph: PARENT.to_string(),
    }))
}

fn node_out_writes(
    out: NodeOut,
    keys: &TaskKeys,
    writes: &mut Vec<(String, CVal)>,
) -> Result<(), Fail> {
    match out {
        NodeOut::Update(u) => writes.extend(u.into_iter().filter(|(k, _)| keys.write.contains(k))),
        NodeOut::Value(Value::Null) => {}
        NodeOut::Value(v) if keys.write.len() == 1 && keys.write.contains(ROOT) => {
            writes.push((ROOT.to_string(), json_to_cval(&v)))
        }
        NodeOut::Value(Value::Object(m)) => writes.extend(
            m.into_iter()
                .filter(|(k, _)| keys.write.contains(k))
                .map(|(k, v)| (k, json_to_cval(&v))),
        ),
        NodeOut::Value(v) => {
            return Err(fail(
                "InvalidUpdateError",
                create_error_message(
                    &format!("Expected dict, got {}", crate::pycompat::py_repr(&v)),
                    ErrorCode::InvalidGraphNodeReturnValue,
                ),
            ));
        }
        NodeOut::Command(c) => {
            if c.parent {
                return Err(parent_command(c));
            }
            writes.extend(c.update.into_iter().filter(|(k, _)| keys.write.contains(k)));
            goto_writes(c.goto, writes);
        }
        NodeOut::Many(items) => {
            // all updates first (`_get_updates`), then all gotos (`_control_branch`)
            let mut gotos = Vec::new();
            for it in items {
                match it {
                    NodeOut::Command(c) => {
                        if c.parent {
                            return Err(parent_command(c));
                        }
                        writes.extend(c.update.into_iter().filter(|(k, _)| keys.write.contains(k)));
                        gotos.extend(c.goto);
                    }
                    other => node_out_writes(other, keys, writes)?,
                }
            }
            goto_writes(gotos, writes);
        }
    }
    Ok(())
}

/// One task: the node function, then its writers — its output, edges, joins, and branches
/// evaluated on a fresh view of the state with only this task's writes.
pub(crate) async fn exec_task(
    node: Arc<Node>,
    input: TaskInput,
    ctx: NodeCtx,
    keys: Arc<TaskKeys>,
    fresh: Arc<HashMap<String, Chan>>,
    read_state: Option<Arc<Vec<(String, CVal)>>>,
) -> Outcome {
    let mut writes: Vec<(String, CVal)> = Vec::new();
    match (&input, &node.func) {
        (TaskInput::Start(c), _) => {
            // START: write the input schema's keys (`_get_updates`)
            match c.as_one() {
                Some(v) if is_command_marker(v) => start_command_writes(v, &keys, &mut writes),
                Some(Value::Object(o)) => {
                    for (k, v) in o {
                        if keys.input.iter().any(|s| s == k) {
                            writes.push((k.clone(), json_to_cval(v)));
                        }
                    }
                }
                Some(Value::Null) | None => {}
                // a graph whose state is one root value (`StateGraph(Annotated[list, …])`)
                Some(other) if keys.input.len() == 1 && keys.input[0] == ROOT => {
                    writes.push((ROOT.to_string(), json_to_cval(other)));
                }
                Some(other) => {
                    return Outcome::Failed(
                        fail("InvalidUpdateError", format!("Expected dict, got {other}")),
                        writes,
                    );
                }
            }
        }
        (_, Some(f)) => {
            let ni = match input {
                TaskInput::State(s) => NodeInput::State(s),
                TaskInput::Arg(a) => NodeInput::Arg(a),
                TaskInput::Start(_) => unreachable!("handled above"),
            };
            if let Some(rs) = read_state {
                // a Send task: `CONFIG_KEY_READ_STATE`, the state its node gets from an edge
                ctx.set_state_reader(Arc::new(move || match rs.as_slice() {
                    // a graph whose state is one root value
                    [(k, v)] if k == ROOT => v.to_value(),
                    s => Value::Object(s.iter().map(|(k, v)| (k.clone(), v.to_value())).collect()),
                }));
            } else if let NodeInput::Arg(a) = &ni
                && is_tool_call_list(a)
            {
                // another task given a list of tool calls: the ToolNode falls back to the state
                // channels (`CONFIG_KEY_READ`, channels only)
                let (fresh, keys) = (fresh.clone(), keys.clone());
                ctx.set_channel_reader(Arc::new(move || {
                    let mut names: Vec<&String> = fresh.keys().filter(|k| keys.write.contains(*k)).collect();
                    names.sort_by_key(|k| {
                        (keys.input.iter().position(|i| i == *k).unwrap_or(usize::MAX), (*k).clone())
                    });
                    Value::Object(names.into_iter().filter_map(|k| {
                                fresh.get(k).and_then(Chan::get).map(|v| (k.clone(), v.to_value()))
                            }).collect())
                }));
            }
            ctx.messages_see_input(&ni);
            let res = f(ni, ctx.clone()).await;
            writes.extend(ctx.take_writes());
            match res {
                Ok(mut out) => {
                    ctx.messages_emit_output(&mut out);
                    if let Err(e) = node_out_writes(out, &keys, &mut writes) {
                        return Outcome::Failed(e, writes);
                    }
                }
                Err(Fail::Interrupt(i)) => return Outcome::Interrupted(i, writes),
                Err(e) => return Outcome::Failed(e, writes),
            }
        }
        (_, None) => {}
    }
    writer_tail(&node, writes, &fresh).await
}

/// The writers after a node's own output: static edges, join channels, then branches.
async fn writer_tail(
    node: &Node,
    mut writes: Vec<(String, CVal)>,
    fresh: &HashMap<String, Chan>,
) -> Outcome {
    for b in &node.branch_writes {
        writes.push((b.clone(), CVal::json(Value::Null)));
    }
    for j in &node.join_writes {
        writes.push((j.clone(), CVal::json(Value::String(node.name.clone()))));
    }
    for br in &node.branches {
        let view = StateView {
            fresh,
            own: &writes,
        };
        let res = match &br.path_async {
            Some(a) => {
                let fut = a(view.to_owned_view());
                fut.await
            }
            None => (br.path)(&view),
        };
        let gotos = match res.and_then(|g| br.resolve(g)) {
            Ok(g) => g,
            Err(e) => return Outcome::Failed(e, writes),
        };
        goto_writes(gotos, &mut writes);
    }
    Outcome::Done(writes)
}

/// Everything a task needs to run on its own (a spawned future).
#[derive(Clone)]
pub(crate) struct TaskRun {
    node: Arc<Node>,
    input: TaskInput,
    resume: Vec<V>,
    null_resume: Arc<Mutex<Option<V>>>,
    keys: Arc<TaskKeys>,
    fresh: Arc<HashMap<String, Chan>>,
    info: TaskInfo,
    context: Option<V>,
    control: Arc<RunControl>,
    node_error: Option<Arc<NodeError>>,
    env: Arc<RunEnv>,
    read_state: Option<Arc<Vec<(String, CVal)>>>,
    /// [`RunOpts::max_concurrency`]: a spawned task holds a permit while it runs.
    sem: Option<Arc<tokio::sync::Semaphore>>,
    /// The task's timeout policy (a `Send`'s, else the node's).
    timeout: Option<TimeoutPolicy>,
}

/// `run_with_retry` (`pregel/_retry.py`): rerun the task (node + writers) while a retry policy
/// matches, sleeping `initial_interval * backoff_factor^(n-1)` (capped, optional jitter).
pub(crate) async fn run_task(t: TaskRun) -> Outcome {
    let rc = t.env.run_context.clone();
    with_run_context(rc, run_task_inner(t, false)).await
}

/// [`run_task`] for a spawned task: gated by [`RunOpts::max_concurrency`] (`gated(semaphore, …)`).
pub(crate) async fn run_task_gated(t: TaskRun) -> Outcome {
    match t.sem.clone() {
        Some(s) => {
            let _permit = s.acquire_owned().await.ok();
            let rc = t.env.run_context.clone();
            with_run_context(rc, run_task_inner(t, true)).await
        }
        None => {
            let rc = t.env.run_context.clone();
            with_run_context(rc, run_task_inner(t, true)).await
        }
    }
}

async fn run_task_inner(t: TaskRun, _spawned: bool) -> Outcome {
    let first_attempt = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or_default();
    let mut resume = t.resume.clone();
    let subgraphs = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut attempts: u32 = 0;
    loop {
        let mut info = t.info.clone();
        info.attempt = attempts + 1;
        info.node_first_attempt_time = Some(first_attempt);
        // a retry resumes the subgraphs the failed attempt started (`CONFIG_KEY_RESUMING`)
        let env = if attempts > 0 {
            Arc::new(RunEnv {
                resuming: true,
                ..(*t.env).clone()
            })
        } else {
            t.env.clone()
        };
        let ctx = NodeCtx::new(
            Arc::new(info),
            resume.clone(),
            t.null_resume.clone(),
            t.context.clone(),
            t.control.clone(),
            t.node_error.clone(),
        )
        .with_env(env)
        .with_subgraph_counter(subgraphs.clone())
        .with_call_counter(calls.clone());
        // the task's config tags: the run's, then the node's (`merge_configs`)
        if !t.node.tags.is_empty() {
            ctx.set_tags(Arc::new(
                t.env
                    .tags
                    .iter()
                    .chain(t.node.tags.iter())
                    .cloned()
                    .collect(),
            ));
        } else if !t.env.tags.is_empty() {
            ctx.set_tags(t.env.tags.clone());
        }
        let mut ctx = ctx;
        ctx.refresh_auto = t.timeout.as_ref().is_some_and(|tp| tp.idle.is_some() && tp.refresh_on == RefreshOn::Auto);
        let fut = exec_task(
            t.node.clone(),
            t.input.clone(),
            ctx.clone(),
            t.keys.clone(),
            t.fresh.clone(),
            t.read_state.clone(),
        );
        let out = match &t.timeout {
            Some(tp) if tp.run.is_some() || tp.idle.is_some() => {
                timed(fut, tp, &ctx, &t.info.node).await
            }
            _ => fut.await,
        };
        // a Command(graph=PARENT) addressed to this task is applied by its writers
        let out = match out {
            Outcome::Failed(Fail::Parent(mut p), w) => {
                let ns = &t.info.checkpoint_ns;
                if p.graph == *ns || p.graph == recast_ns(ns) || p.graph == t.info.node {
                    let mut writes = ctx.take_writes();
                    if let Err(e) = node_out_writes(NodeOut::Command(p.cmd), &t.keys, &mut writes) {
                        return Outcome::Failed(e, writes);
                    }
                    return writer_tail(&t.node, writes, &t.fresh).await;
                }
                if p.graph == PARENT {
                    p.graph = parent_ns(ns);
                }
                return Outcome::Failed(Fail::Parent(p), w);
            }
            other => other,
        };
        // a node body that raises `CancelledError` itself fails as `NodeCancelledError`, not
        // retried (the runner's own cancellations never reach here)
        let out = match out {
            Outcome::Failed(Fail::Py("CancelledError", _), w) => {
                return Outcome::Failed(fail("NodeCancelledError", format!("Node {} raised asyncio.CancelledError", py_str_repr(&t.node.name))), w);
            }
            other => other,
        };
        let Outcome::Failed(e, _) = &out else {
            return out;
        };
        let Some(policy) = t.node.retry.iter().find(|p| p.matches(e)) else {
            return out;
        };
        attempts += 1;
        if attempts >= policy.max_attempts {
            return out;
        }
        resume = ctx.inner.lock().unwrap().resume.clone();
        tokio::time::sleep(std::time::Duration::from_secs_f64(
            policy.interval(attempts),
        ))
        .await;
    }
}

fn tid_name(t: &Task) -> String {
    t.name.clone()
}

/// Run one attempt under a `TimeoutPolicy`: fail with `NodeTimeoutError` when the run deadline
/// passes, or when no heartbeat came within the idle window (`_arun_with_timeout`).
async fn timed(
    fut: impl std::future::Future<Output = Outcome>,
    tp: &TimeoutPolicy,
    ctx: &NodeCtx,
    node: &str,
) -> Outcome {
    use std::time::{Duration, Instant};
    let start = Instant::now();
    tokio::pin!(fut);
    loop {
        let run_deadline = tp.run.map(|r| start + Duration::from_secs_f64(r));
        let idle_deadline = tp
            .idle
            .map(|i| *ctx.last_beat.lock().unwrap() + Duration::from_secs_f64(i));
        let deadline = match (run_deadline, idle_deadline) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => return fut.await,
        };
        tokio::select! {
            out = &mut fut => return out,
            _ = tokio::time::sleep_until(deadline.into()) => {
                let now = Instant::now();
                let elapsed = (now - start).as_secs_f64();
                let fired = if run_deadline.is_some_and(|d| now >= d) {
                    Some(("run", tp.run.unwrap_or_default()))
                } else if tp.idle.is_some_and(|i| now >= *ctx.last_beat.lock().unwrap() + Duration::from_secs_f64(i)) {
                    Some(("idle", tp.idle.unwrap_or_default()))
                } else {
                    None
                };
                if let Some((kind, limit)) = fired {
                    let msg = format!("Node '{node}' exceeded its {kind} timeout of {limit:.3}s (elapsed: {elapsed:.3}s).");
                    return Outcome::Failed(fail("NodeTimeoutError", msg), ctx.take_writes());
                }
            }
        }
    }
}

/// `recast_checkpoint_ns`: the namespace without task ids or numeric selectors.
pub fn recast_ns(ns: &str) -> String {
    ns.split(NS_SEP)
        .filter(|p| !p.chars().all(|c| c.is_ascii_digit()))
        .map(|p| p.split(NS_END).next().unwrap_or_default())
        .collect::<Vec<_>>()
        .join(NS_SEP)
}

/// `_checkpoint_ns_for_parent_command`: the enclosing task's namespace.
pub fn parent_ns(ns: &str) -> String {
    let mut parts: Vec<&str> = ns.split(NS_SEP).collect();
    let digit = |p: &&str| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit());
    while parts.last().is_some_and(digit) {
        parts.pop();
    }
    parts.pop();
    while parts.last().is_some_and(digit) {
        parts.pop();
    }
    parts.join(NS_SEP)
}

/// A nested (subgraph) loop's link to its parent run.
#[derive(Clone)]
pub(crate) struct Nested {
    resuming: bool,
    parent_null: Arc<Mutex<Option<V>>>,
    resume_map: Option<Arc<serde_json::Map<String, Value>>>,
}

/// Run a subgraph as a nested loop in namespace `ns` (the parent node's task).
pub(crate) async fn run_nested(
    g: &Arc<Graph>,
    saver: Saver,
    env: &RunEnv,
    ns: &str,
    input: Value,
    ctx: &NodeCtx,
) -> Result<Vec<(String, CVal)>, Fail> {
    let opts = RunOpts {
        durability: env.durability,
        recursion_limit: env.recursion_limit,
        context: ctx.context().cloned(),
        control: Some(ctx.control_arc()),
        checkpoint_id: None,
        stream: env.out.as_ref().filter(|o| o.cfg.subgraphs).map_or_else(StreamCfg::default, |o| o.cfg),
        store: env.store.clone(),
        metadata: Some((**env.meta.get()).clone()),
        metadata_merge: env.meta.merge,
        command: None,
        strict_resume: false,
        checkpoint_ns: None,
        // the task's `checkpoint_map` (ancestors, and any the caller gave): a subgraph named in
        // it starts from that checkpoint
        checkpoint_map: env
            .meta
            .get()
            .get("checkpoint_map")
            .and_then(Value::as_object)
            .cloned(),
        output_keys: None,
        max_concurrency: env.max_concurrency,
        // a subgraph's tasks get their own run id (the task's child config has none)
        run_id: None,
        // the parent task's config tags (the run's) start the subgraph's tasks' tags
        tags: env.tags.to_vec(),
        server_info: env.server_info.as_deref().cloned(),
        run_context: env.run_context.clone(),
    };
    let nested = Nested {
        resuming: env.resuming,
        parent_null: env.null_resume.clone(),
        resume_map: env.resume_map.clone(),
    };
    let mut lp = Loop::new(g.clone(), saver, &env.thread, ns, &opts, Some(nested)).await;
    // with `subgraphs`, the subgraph's events go to the root stream under its namespace
    let fwd = env.out.clone().filter(|o| o.cfg.subgraphs);
    let out_ns = Arc::new(ns.split(NS_SEP).map(String::from).collect::<Vec<_>>());
    lp.out = fwd.clone();
    lp.out_ns = Some(out_ns.clone());
    lp.model_streaming = env.model_streaming;
    let mut sink = move |e: Event| {
        if let Some(o) = &fwd {
            o.send(&Some(out_ns.clone()), e);
        }
    };
    let res = lp
        .run(Input::Value(input), opts.recursion_limit, &mut sink)
        .await;
    let res = lp.exit(res, &mut sink);
    let saved = lp.flush().await;
    let out_of_steps = lp.status == Status::OutOfSteps;
    res?;
    saved?;
    if out_of_steps {
        return Err(recursion_error(opts.recursion_limit));
    }
    Ok(lp.read_keys(&g.output_keys))
}

/// How run metadata goes into checkpoint metadata: upstream leaves it to the checkpointer's `put`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MetadataMerge {
    /// The library savers' (`InMemorySaver`, `PostgresSaver`, `SqliteSaver`:
    /// `get_checkpoint_metadata`): `str`, `int`, `float` and `bool` values only, NUL removed from
    /// strings, without `__` keys and `EXCLUDED_METADATA_KEYS`.
    #[default]
    Saver,
    /// Upstream's server runtimes' (`langgraph_runtime_postgres` `Checkpointer.aput`, the
    /// in-memory runtime's `put`): every value, a subgraph task's keys included.
    Server,
}

#[derive(Clone)]
pub struct RunOpts {
    pub durability: Durability,
    pub recursion_limit: i64,
    /// `context=`: given to nodes as `runtime.context`.
    pub context: Option<Value>,
    /// `control=`: cooperative draining.
    pub control: Option<Arc<RunControl>>,
    /// `config["configurable"]["checkpoint_id"]`: start from this checkpoint (time travel).
    pub checkpoint_id: Option<String>,
    /// `stream_mode=…`, `subgraphs=…`.
    pub stream: StreamCfg,
    /// The store for this run, over the graph's own (`CONFIG_KEY_STORE`).
    pub store: Option<crate::store::Store>,
    /// Run metadata recorded on every checkpoint under the loop's own `source`/`step`/`parents`
    /// (`get_checkpoint_metadata(config, metadata)`: `config["metadata"]` and scalar configurable
    /// keys, flattened by the caller). Subgraphs inherit it with their task's keys
    /// (`checkpoint_ns`, `checkpoint_map`, `langgraph_step`/`_node`/`_triggers`/`_path`/
    /// `_checkpoint_ns`) and record `checkpoint_map` as their `parents`.
    pub metadata: Option<serde_json::Map<String, Value>>,
    /// Which checkpointer's merge of [`RunOpts::metadata`] the checkpoints record (subgraphs
    /// inherit it).
    pub metadata_merge: MetadataMerge,
    /// `Command(update=…, goto=…)` given as the input (`map_command`): written as the null
    /// task's writes before the first step (resume goes in [`Input::Resume`]).
    pub command: Option<RunCommand>,
    /// `configurable["__pregel_strict_resume"]`: a resume that does not match the pending
    /// interrupts fails with `UnknownInterruptError` before anything is written.
    pub strict_resume: bool,
    /// `config["configurable"]["checkpoint_ns"]`: the config names a subgraph's checkpoint (e.g.
    /// the config `update_state` returns for a subgraph fork). The root run then starts from
    /// [`RunOpts::checkpoint_map`]`[""]` instead of [`RunOpts::checkpoint_id`].
    pub checkpoint_ns: Option<String>,
    /// `config["configurable"]["checkpoint_map"]`: checkpoint ids by namespace. A (sub)graph
    /// whose namespace is in it starts from that checkpoint and replays from it (time travel
    /// into a subgraph fork). See [`checkpoint_config`] and [`RunOpts::at_config`].
    pub checkpoint_map: Option<serde_json::Map<String, Value>>,
    /// `stream(output_keys=…)`: the channels `values` and `updates` report (default: the graph's
    /// stream channels). Not passed to subgraphs.
    pub output_keys: Option<Vec<String>>,
    /// `config["max_concurrency"]`: at most this many tasks (and task calls) of a step run at
    /// once (a lone task runs in place, as upstream's fast path). Subgraphs inherit it.
    pub max_concurrency: Option<usize>,
    /// `config["run_id"]`: `runtime.execution_info.run_id` in every task (not subgraphs').
    pub run_id: Option<String>,
    /// `config["tags"]`: every task's tags start with them (chat-model calls in nodes inherit
    /// them: `TAG_NOSTREAM` keeps their tokens off `messages`, `TAG_HIDDEN` hides the tasks).
    pub tags: Vec<String>,
    /// `runtime.server_info` (LangGraph Server: [`ServerInfo::from_configurable`] of the run's
    /// configurable). Subgraphs inherit their parent run's.
    pub server_info: Option<ServerInfo>,
    /// A caller's value carried with the run (the server sets the run's authenticated user):
    /// every task of the run, its task calls and subgraph runs see it through
    /// [`current_run_context`], as upstream's context variables reach the run's tasks.
    /// Checkpoint saves do not run under it.
    pub run_context: Option<RunContext>,
}

/// A checkpoint address as upstream's `config["configurable"]` carries it: `checkpoint_ns`,
/// `checkpoint_id`, and `checkpoint_map` (the ancestors' checkpoint ids by namespace plus this
/// one, `patch_checkpoint_map`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CheckpointConfig {
    pub checkpoint_ns: String,
    pub checkpoint_id: Option<String>,
    pub checkpoint_map: serde_json::Map<String, Value>,
}

impl RunOpts {
    /// Run from a checkpoint config (`graph.invoke(None, config)` with the config `update_state`
    /// or `get_state` returned), e.g. a fork inside a subgraph.
    pub fn at_config(mut self, c: &CheckpointConfig) -> Self {
        self.checkpoint_id = c.checkpoint_id.clone();
        self.checkpoint_ns = (!c.checkpoint_ns.is_empty()).then(|| c.checkpoint_ns.clone());
        self.checkpoint_map = (!c.checkpoint_map.is_empty()).then(|| c.checkpoint_map.clone());
        self
    }
}

/// The config of checkpoint `checkpoint_id` in namespace `checkpoint_ns` with its
/// `checkpoint_map` (`patch_checkpoint_map(config, metadata)`: the checkpoint's `parents` plus
/// itself), as upstream's `update_state(sub_config, …)` returns it. Pass it to
/// [`RunOpts::at_config`] to run from a subgraph fork.
pub async fn checkpoint_config(
    saver: &Saver,
    thread: &str,
    checkpoint_ns: &str,
    checkpoint_id: &str,
) -> Result<CheckpointConfig, Fail> {
    let mut map = serde_json::Map::new();
    if let Some(l) = saver.get(thread, checkpoint_ns, checkpoint_id).await?
        && let Some(parents) = l
            .meta
            .get("parents")
            .and_then(Value::as_object)
            .filter(|p| !p.is_empty())
    {
        map = parents.clone();
        map.insert(checkpoint_ns.to_string(), json!(checkpoint_id));
    }
    Ok(CheckpointConfig {
        checkpoint_ns: checkpoint_ns.to_string(),
        checkpoint_id: Some(checkpoint_id.to_string()),
        checkpoint_map: map,
    })
}

/// The `update` and `goto` parts of a `Command` input.
#[derive(Clone, Debug, Default)]
pub struct RunCommand {
    /// `(channel, value)` writes (`Command._update_as_tuples`).
    pub update: Vec<(String, Value)>,
    /// Nodes to run next (`branch:to:<node>` writes).
    pub goto: Vec<String>,
    /// `Send(node, arg)` objects in `goto` (`TASKS` writes, in order): tasks of the next step.
    pub sends: Vec<(String, Value)>,
}

impl RunCommand {
    /// `map_command`'s goto writes and update writes (the resume write goes between them).
    fn writes_split(&self) -> (Vec<(String, CVal)>, Vec<(String, CVal)>) {
        let mut w: Vec<(String, CVal)> = self
            .sends
            .iter()
            .map(|(n, a)| (TASKS.to_string(), CVal::json(json!({"send": n, "arg": a}))))
            .collect();
        w.extend(self.goto.iter().map(|n| (format!("branch:to:{n}"), CVal::json(json!(START)))));
        (w, self.update.iter().map(|(k, v)| (k.clone(), json_to_cval(v))).collect())
    }

    /// The `Command` as stored in `__start__` when it is the input of a new thread: the facade's
    /// `Command` marker, plus the `update` and `goto` the `START` node applies.
    fn start_value(&self) -> Value {
        let mut goto: Vec<Value> = self.sends.iter().map(|(n, a)| json!({"send": n, "arg": a})).collect();
        goto.extend(self.goto.iter().map(|n| json!(n)));
        let mut v = command_marker();
        v[COMMAND_KEY] = json!({
            "update": self.update.iter().map(|(k, v)| json!([k, v])).collect::<Vec<_>>(),
            "goto": goto,
        });
        v
    }
}

/// Where a `Command` input stored in `__start__` keeps its `update` and `goto`.
pub const COMMAND_KEY: &str = "$command";

/// The writes the `START` node makes for a `Command` input (`_get_updates` + `_control_branch`).
fn start_command_writes(v: &Value, keys: &TaskKeys, writes: &mut Vec<(String, CVal)>) {
    let Some(c) = v.get(COMMAND_KEY) else { return };
    for kv in c["update"].as_array().into_iter().flatten() {
        if let Some(k) = kv[0].as_str()
            && keys.input.iter().any(|s| s == k)
        {
            writes.push((k.to_string(), json_to_cval(&kv[1])));
        }
    }
    let gotos: Vec<Goto> = c["goto"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|g| match g {
            Value::Object(o) => Goto::Send { node: o["send"].as_str().unwrap_or_default().to_string(), arg: o["arg"].clone() },
            other => Goto::Node(other.as_str().unwrap_or_default().to_string()),
        })
        .collect();
    goto_writes(gotos, writes);
}

impl Default for RunOpts {
    fn default() -> Self {
        RunOpts {
            durability: Durability::Async,
            recursion_limit: 25,
            context: None,
            control: None,
            checkpoint_id: None,
            stream: StreamCfg::default(),
            store: None,
            metadata: None,
            metadata_merge: MetadataMerge::Saver,
            command: None,
            strict_resume: false,
            checkpoint_ns: None,
            checkpoint_map: None,
            output_keys: None,
            max_concurrency: None,
            run_id: None,
            tags: Vec::new(),
            server_info: None,
            run_context: None,
        }
    }
}

/// Run one invocation (`Pregel.stream`) on `thread`.
pub async fn invoke(
    g: &Arc<Graph>,
    saver: &Saver,
    thread: &str,
    input: Input,
    opts: &RunOpts,
    sink: &mut (dyn FnMut(Event) + Send),
) -> Result<(), Fail> {
    let mut lp = Loop::new(g.clone(), saver.clone(), thread, "", opts, None).await;
    lp.open_stream();
    let control = lp.control.clone();
    // `RunControl::request_cancel` is observed where upstream's task cancellation lands: while
    // the loop awaits node tasks (they are dropped/aborted), or between supersteps once the step's
    // checkpoint was submitted — never during saver I/O or the input/`START` bookkeeping
    let res = lp.run(input, opts.recursion_limit, sink).await;
    let res = match res {
        Err(Fail::Py("CancelledError", _)) if control.cancel_requested() => None,
        other => Some(other),
    };
    let Some(res) = res else {
        // `AsyncBackgroundExecutor.__aexit__`: the checkpoint and write saves already submitted
        // (by this loop and its subgraphs) finish before the run reports its cancellation
        control.wait_saves().await;
        return Err(fail(
            "CancelledError",
            control.cancel_reason().unwrap_or_default(),
        ));
    };
    lp.drain(sink);
    // `_suppress_interrupt` + `BackgroundExecutor.__exit__`
    let res = lp.exit(res, sink);
    let saved = lp.flush().await;
    let out_of_steps = lp.status == Status::OutOfSteps;
    let drained = lp.status == Status::Draining;
    res?;
    saved?;
    if drained {
        return Err(fail(
            "GraphDrained",
            lp.control
                .drain_reason()
                .unwrap_or_else(|| "shutdown".into()),
        ));
    }
    if out_of_steps {
        return Err(recursion_error(opts.recursion_limit));
    }
    Ok(())
}

#[derive(PartialEq, Eq)]
enum Status {
    Pending,
    Done,
    OutOfSteps,
    Interrupted,
    Draining,
}

struct Loop {
    g: Arc<Graph>,
    saver: Saver,
    thread: String,
    durability: Durability,
    keys: Arc<TaskKeys>,
    channels: IndexMap<String, Chan>,
    ckpt: Ckpt,
    meta: Value,
    step: i64,
    stop: i64,
    pending: Vec<(String, String, CVal)>,
    updated: Option<BTreeSet<String>>,
    prev_versions: IndexMap<String, Version>,
    saved_id: String,
    written: HashSet<String>,
    tasks: IndexMap<String, Task>,
    put_chain: Option<JoinHandle<Result<(), Fail>>>,
    bg: Vec<JoinHandle<Result<(), Fail>>>,
    /// The first failed in-place save (in-memory saver), reported by `flush`.
    save_err: Option<Fail>,
    /// A database error reading the checkpoint this loop starts from: the run, snapshot or
    /// update fails with it.
    load_err: Option<Fail>,
    /// Saves of writes to delta channels (`_delta_write_futs`): the next checkpoint is stored
    /// only after them, since readers rebuild those channels from the writes.
    delta_bg: Vec<JoinHandle<Result<(), Fail>>>,
    status: Status,
    null_resume: Arc<Mutex<Option<V>>>,
    context: Option<V>,
    control: Arc<RunControl>,
    /// `Command(resume={interrupt_id: value})`.
    resume_map: Option<serde_json::Map<String, Value>>,
    /// Error-handler tasks of this run and the failure each handles.
    handler_errors: HashMap<String, Arc<NodeError>>,
    /// Checkpoint namespace ("" for the root graph, `node:task_id|…` for subgraphs).
    ns: String,
    nested: Option<Nested>,
    /// What subgraphs started by this step's tasks see as `resuming`.
    resuming_flag: bool,
    recursion_limit: i64,
    /// The checkpoint the next put follows (`checkpoint_config`'s id).
    parent_id: Option<String>,
    /// Started at a given checkpoint id, and whether the thread has moved past it.
    addressed: bool,
    superseded: bool,
    /// Finished tasks rerun instead of getting their writes back (first step only).
    is_replaying: bool,
    /// The loaded checkpoint's parent (`parent_config`).
    loaded_parent: Option<String>,
    /// What this run streams.
    stream: StreamCfg,
    /// Events from node writers and subgraphs (root: drained into the sink at task ends).
    out: Option<StreamOut>,
    out_ns: Option<Arc<Vec<String>>>,
    model_streaming: ModelStreaming,
    rx: Option<tokio::sync::mpsc::UnboundedReceiver<Event>>,
    /// The checkpoint before the current one (`prev_checkpoint_config`).
    prev_id: Option<String>,
    /// Task calls of this step's tasks come in here (set while a step runs).
    calls_tx: Option<tokio::sync::mpsc::UnboundedSender<crate::func::CallReq>>,
    calls_rx: Option<tokio::sync::mpsc::UnboundedReceiver<crate::func::CallReq>>,
    store: Option<crate::store::Store>,
    /// This step's tasks answer from a saved `Command(resume=…)` (consumed once read).
    null_armed: bool,
    /// [`RunOpts::metadata`].
    run_meta: Option<Arc<serde_json::Map<String, Value>>>,
    /// [`RunOpts::metadata_merge`].
    meta_merge: MetadataMerge,
    /// [`RunOpts::command`] (consumed by the first step).
    command: Option<RunCommand>,
    /// [`RunOpts::strict_resume`].
    strict_resume: bool,
    /// [`RunOpts::checkpoint_map`] of the root run: its subgraphs' tasks carry it on.
    user_map: Option<Arc<serde_json::Map<String, Value>>>,
    /// [`RunOpts::output_keys`], else the graph's stream channels: what `values` and `updates` report.
    out_keys: Arc<Vec<String>>,
    /// [`RunOpts::max_concurrency`] as a semaphore for spawned tasks.
    max_concurrency: Option<usize>,
    sem: Option<Arc<tokio::sync::Semaphore>>,
    run_id: Option<String>,
    tags: Arc<Vec<String>>,
    server_info: Option<Arc<ServerInfo>>,
    /// [`RunOpts::run_context`] (a subgraph's: its parent run's), re-established around every task.
    run_context: Option<RunContext>,
    /// `DeltaChannel` bookkeeping.
    delta: delta::DeltaState,
}

impl Loop {
    async fn new(
        g: Arc<Graph>,
        saver: Saver,
        thread: &str,
        ns: &str,
        opts: &RunOpts,
        nested: Option<Nested>,
    ) -> Self {
        Self::new_from(g, saver, thread, ns, opts, nested, None).await
    }

    /// [`Loop::new`] on a checkpoint already read (`get_state_history` builds each snapshot
    /// from the listed tuple, `_prepare_state_snapshot`, without reading it again).
    async fn new_from(
        g: Arc<Graph>,
        saver: Saver,
        thread: &str,
        ns: &str,
        opts: &RunOpts,
        nested: Option<Nested>,
        preloaded: Option<Loaded>,
    ) -> Self {
        let preloaded_given = preloaded.is_some();
        // `checkpoint_config`: this graph's `checkpoint_map` entry, else the config's id (none
        // when the root run is given a subgraph's config: it reads only the map)
        let in_map = opts
            .checkpoint_map
            .as_ref()
            .and_then(|m| m.get(ns))
            .and_then(Value::as_str)
            .map(String::from);
        let root_given_ns =
            nested.is_none() && opts.checkpoint_ns.as_deref().is_some_and(|n| !n.is_empty());
        let at = in_map.or_else(|| {
            if root_given_ns {
                None
            } else {
                opts.checkpoint_id.clone()
            }
        });
        // a database error reading the checkpoint fails the run (`load_err`), not the process
        let mut load_err: Option<Fail> = None;
        let mut keep = |r: Result<Option<Loaded>, Fail>| match r {
            Ok(l) => l,
            Err(e) => {
                load_err.get_or_insert(e);
                None
            }
        };
        let loaded = match (&at, preloaded) {
            (_, Some(l)) => Some(l),
            (Some(id), None) => keep(saver.get(thread, ns, id).await.map_err(Fail::from)),
            (None, None) => keep(saver.latest(thread, ns).await.map_err(Fail::from)),
        };
        let superseded = match (&at, &loaded) {
            // a snapshot of a listed checkpoint does not run
            _ if preloaded_given => false,
            (Some(id), Some(_)) => keep(saver.latest(thread, ns).await.map_err(Fail::from)).is_some_and(|l| l.ckpt.id != *id),
            _ => false,
        };
        let parent_id = loaded.as_ref().map(|l| l.ckpt.id.clone());
        let loaded_parent = loaded.as_ref().and_then(|l| l.parent.clone());
        let (ckpt, meta, values, pending) = match loaded {
            Some(l) => (l.ckpt, l.meta, l.values, l.pending),
            None => (
                Ckpt::new(new_ckpt_id(-2), Ts::default()),
                json!({"step": -2}),
                IndexMap::new(),
                Vec::new(),
            ),
        };
        let mut channels: IndexMap<String, Chan> = g
            .chan_specs
            .iter()
            .map(|(k, s)| (k.clone(), Chan::from_checkpoint(s, values.get(k))))
            .collect();
        let mut delta = delta::DeltaState::new(&g.chan_specs);
        if delta.active() {
            delta.has_persisted_parent = parent_id.is_some();
            delta.loaded_latest = at.is_none();
            delta.initial_id = ckpt.id.clone();
            delta.exit_writes = (opts.durability == Durability::Exit && !saver.is_null()).then(Vec::new);
        }
        // `channels_from_checkpoint`: a delta channel with a version but nothing stored is rebuilt
        // from its nearest snapshot plus the ancestor writes since; so is a reducer channel, which
        // was written as a delta channel before its annotation changed (`_delta_channels_to_replay`)
        let replay: Vec<String> = g
            .chan_specs
            .iter()
            .filter(|(k, c)| {
                matches!(c, Channel::Delta { .. } | Channel::BinOp { .. })
                    && ckpt.versions.contains_key(*k)
                    && !values.contains_key(*k)
            })
            .map(|(k, _)| k.clone())
            .collect();
        if !replay.is_empty() {
            let hist = match saver.delta_history_values(thread, ns, &ckpt.id, &replay).await {
                Ok(h) => h,
                Err(e) => {
                    load_err.get_or_insert(e.into());
                    IndexMap::new()
                }
            };
            for (k, (seed, writes)) in hist {
                let mut ch = Chan::from_checkpoint(&g.chan_specs[&k], seed.as_ref());
                let _ = ch.replay_writes(writes.iter().map(cval_of).collect());
                channels.insert(k, ch);
            }
        }
        let step = meta.get("step").and_then(Value::as_i64).unwrap_or(-2) + 1;
        let g_store = g.store.clone();
        let out_keys = Arc::new(opts.output_keys.clone().unwrap_or_else(|| g.stream_keys.clone()));
        let user_map = if nested.is_none() {
            opts.checkpoint_map.clone().map(Arc::new)
        } else {
            None
        };
        Loop {
            keys: Arc::new(TaskKeys {
                input: g.input_keys.clone(),
                write: g.state.keys().cloned().collect(),
            }),
            g,
            saver,
            thread: thread.to_string(),
            durability: opts.durability,
            channels,
            prev_versions: ckpt.versions.clone(),
            saved_id: ckpt.id.clone(),
            updated: ckpt.updated.as_ref().filter(|u| !u.is_empty()).map(|u| u.iter().cloned().collect()),
            ckpt,
            meta,
            step,
            stop: 0,
            pending: pending
                .into_iter()
                .map(|(t, c, v)| (t, c, CVal::json(v)))
                .collect(),
            written: HashSet::default(),
            tasks: IndexMap::new(),
            put_chain: None,
            bg: Vec::new(),
            delta_bg: Vec::new(),
            save_err: None,
            load_err,
            status: Status::Pending,
            null_resume: Arc::new(Mutex::new(None)),
            context: opts.context.clone().map(Arc::new),
            control: opts.control.clone().unwrap_or_default(),
            resume_map: nested
                .as_ref()
                .and_then(|n| n.resume_map.as_deref().cloned()),
            handler_errors: HashMap::default(),
            ns: ns.to_string(),
            resuming_flag: nested.as_ref().is_some_and(|n| n.resuming),
            nested,
            recursion_limit: opts.recursion_limit,
            parent_id,
            addressed: at.is_some(),
            superseded,
            is_replaying: false,
            prev_id: loaded_parent.clone(),
            loaded_parent,
            stream: opts.stream,
            out: None,
            out_ns: None,
            model_streaming: opts.stream.model_streaming(),
            rx: None,
            calls_tx: None,
            calls_rx: None,
            store: opts.store.clone().or_else(|| g_store.clone()),
            null_armed: false,
            run_meta: opts.metadata.clone().map(Arc::new),
            meta_merge: opts.metadata_merge,
            command: opts.command.clone(),
            strict_resume: opts.strict_resume,
            user_map,
            out_keys,
            max_concurrency: opts.max_concurrency,
            sem: opts
                .max_concurrency
                .filter(|n| *n > 0)
                .map(|n| Arc::new(tokio::sync::Semaphore::new(n))),
            run_id: opts.run_id.clone(),
            tags: Arc::new(opts.tags.clone()),
            server_info: opts.server_info.clone().map(Arc::new),
            run_context: opts.run_context.clone().or_else(current_run_context),
            delta,
        }
    }

    /// The root run: events from elsewhere come through a channel, if the modes need one.
    fn open_stream(&mut self) {
        if self.stream.needs_channel() {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            self.out = Some(StreamOut::new(tx, self.stream));
            self.rx = Some(rx);
        }
    }

    /// Pass on what nodes and subgraphs streamed so far.
    fn drain(&mut self, sink: &mut (dyn FnMut(Event) + Send)) {
        if let Some(rx) = &mut self.rx {
            while let Ok(e) = rx.try_recv() {
                sink(e);
            }
        }
    }

    /// A task's checkpoint namespace before its id: `name`, or `<loop ns>|name` in a subgraph.
    fn task_ns(&self, name: &str) -> String {
        if self.ns.is_empty() {
            name.to_string()
        } else {
            format!("{}{NS_SEP}{name}", self.ns)
        }
    }

    /// What `stream()` emits as `values`: every channel of the graph's schemas
    /// (`stream_channels`); the output schema only shapes `invoke()`'s return value.
    fn read_state(&self) -> Vec<(String, CVal)> {
        if let Some(crate::low_level::RawIo { stream: crate::low_level::Channels::One(c), .. }) = &self.g.raw_io {
            // `read_channel(channels, c)`: the bare value (`None` while empty)
            let v = self.channels.get(c).and_then(Chan::get).unwrap_or_else(|| CVal::json(Value::Null));
            return vec![(ROOT.to_string(), v)];
        }
        let s = self.read_keys(&self.out_keys);
        // an entrypoint's output before it is written reads as `None`
        if self.g.single_io && s.is_empty() {
            return vec![(END.to_string(), CVal::json(Value::Null))];
        }
        s
    }

    /// A node's input: available channels, then managed values for this step (a schema's keys
    /// are `{**channels, **managed}` upstream).
    fn read_input(&self, keys: &[String]) -> Vec<(String, CVal)> {
        let mut out: Vec<(String, CVal)> = keys
            .iter()
            .filter(|k| !self.g.managed.contains_key(*k))
            .filter_map(|k| {
                self.channels.get(k).and_then(Chan::get).map(|v| (k.clone(), v))
            })
            .collect();
        if !self.g.managed.is_empty() {
            out.extend(
                keys.iter()
                    .filter_map(|k| {
                self.g.managed.get(k).map(|m| (k.clone(), m.value(self.step, self.stop)))
            }),
            );
        }
        out
    }

    fn read_keys(&self, keys: &[String]) -> Vec<(String, CVal)> {
        keys.iter()
            .filter_map(|k| {
                self.channels
                    .get(k)
                    .and_then(Chan::get)
                    .map(|v| (k.clone(), v))
            })
            .collect()
    }

    async fn run(
        &mut self,
        input: Input,
        recursion_limit: i64,
        sink: &mut (dyn FnMut(Event) + Send),
    ) -> Result<(), Fail> {
        if let Some(e) = self.load_err.take() {
            return Err(e);
        }
        if recursion_limit < 1 {
            return Err(fail("ValueError", "recursion_limit must be at least 1"));
        }
        self.stop = self.step + recursion_limit + 1;
        self.first(input, sink)?;
        // `RunControl::request_cancel` (the root loop; subgraphs stop with their parent's task):
        // between supersteps, after a step of user tasks submitted its checkpoint
        let cancelled = |lp: &Self| lp.nested.is_none() && lp.control.cancel_requested();
        let mut user_step = false;
        while !(user_step && cancelled(self)) && self.tick(sink)? {
            user_step = self.tasks.values().any(|t| !t.node.is_start);
            self.match_cached_writes(sink);
            self.run_tasks(sink).await?;
            self.after_tick(sink)?;
            if self.durability == Durability::Sync
                && let Some(h) = self.put_chain.take()
            {
                joined(h).await?;
            }
        }
        if cancelled(self) {
            return Err(fail(
                "CancelledError",
                self.control.cancel_reason().unwrap_or_default(),
            ));
        }
        Ok(())
    }

    fn put_writes(
        &mut self,
        task_id: &str,
        writes: Vec<(String, CVal)>,
        cached: bool,
        sink: &mut (dyn FnMut(Event) + Send),
    ) {
        if writes.is_empty() {
            return;
        }
        if !self.written.contains(task_id) {
            self.written.insert(task_id.to_string());
        }
        let mut writes = writes;
        // the task keeps the writes with their ids (upstream changes `task.writes` in place)
        if self.ensure_message_ids(&mut writes)
            && let Some(t) = self.tasks.get_mut(task_id)
            && t.writes.len() == writes.len()
        {
            t.writes = writes.clone();
        }
        if writes.iter().all(|(c, _)| special_idx(c).is_some()) {
            let mut dedup: IndexMap<String, CVal> = IndexMap::new();
            for (c, v) in writes {
                dedup.insert(c, v);
            }
            writes = dedup.into_iter().collect();
        }
        let to_save: Vec<(String, CVal)> = if task_id == NULL_TASK_ID {
            self.pending
                .retain(|(t, c, _)| !(t == NULL_TASK_ID && special_idx(c).is_some()));
            writes.sort_by_key(|(c, _)| special_idx(c).is_some());
            self.pending
                .iter()
                .filter(|(t, _, _)| t == NULL_TASK_ID)
                .map(|(_, c, v)| (c.clone(), v.clone()))
                .chain(writes.iter().cloned())
                .collect()
        } else {
            self.pending.retain(|(t, _, _)| t != task_id);
            writes.clone()
        };
        // UntrackedValue writes are never persisted, also not inside Send arguments
        let to_save = self.sanitize_untracked(to_save);
        // `add_messages` ids its message objects in place, after the writes were serialized for
        // the checkpointer: the `updates` payload and the state share the id, the saved write has
        // none
        if self.assign_message_ids(&mut writes)
            && let Some(t) = self.tasks.get_mut(task_id)
            && t.writes.len() == writes.len()
        {
            t.writes = writes.clone();
        }
        self.pending.extend(
            writes
                .iter()
                .map(|(c, v)| (task_id.to_string(), c.clone(), v.clone())),
        );
        if self.durability != Durability::Exit && !self.saver.is_null() {
            let (saver, thread, ck, tid, ns, path) = (
                self.saver.clone(),
                self.thread.clone(),
                self.ckpt.id.clone(),
                task_id.to_string(),
                self.ns.clone(),
                self.task_path(task_id),
            );
            if let Some(m) = saver.sync() {
                let r = m.put_writes(&thread, &ns, &ck, &tid, &to_save, &path);
                self.keep_err(r.map_err(Fail::from));
                self.output_writes(task_id, &writes, cached, sink);
                return;
            }
            let delta = self.delta.active() && to_save.iter().any(|(c, _)| self.is_delta(c));
            let h = tokio::spawn(self.control.clone().tracked(async move { saver.put_writes(&thread, &ns, &ck, &tid, &to_save, &path).await.map_err(Fail::from) }));
            if delta { self.delta_bg.push(h) } else { self.bg.push(h) }
        }
        self.output_writes(task_id, &writes, cached, sink);
    }

    fn output_writes(
        &self,
        task_id: &str,
        writes: &[(String, CVal)],
        cached: bool,
        sink: &mut (dyn FnMut(Event) + Send),
    ) {
        let Some(task) = self.tasks.get(task_id) else {
            return;
        };
        if task.node.is_start || self.task_hidden(task) {
            return;
        }
        let first = writes[0].0.as_str();
        // a task call's interrupt reaches the stream through its caller
        if first == INTERRUPT && is_call_path(&task.path) {
            return;
        }
        if first == INTERRUPT {
            let ints: Vec<V> = writes
                .iter()
                .filter(|(c, _)| c == INTERRUPT)
                .flat_map(|(_, v)| {
                    v.elements().unwrap_or_else(|| {
                        vec![v.as_one().cloned().map(Arc::new).unwrap_or_default()]
                    })
                })
                .collect();
            sink(Event::Interrupt(ints.clone()));
            if self.stream.has(StreamMode::Values) {
                sink(Event::Values {
                    state: self.read_state(),
                    interrupts: Some(ints),
                });
            }
        } else if first != ERROR && self.stream.has(StreamMode::Updates) {
            // a task's return value is its update (`{name: value}`); a raw graph with one stream
            // channel reports the value written to it bare (`map_output_updates(stream_channels)`)
            let raw_one = match &self.g.raw_io {
                Some(crate::low_level::RawIo { stream: crate::low_level::Channels::One(c), .. }) => Some(c.as_str()),
                _ => None,
            };
            let own: Vec<(String, CVal)> = match writes.iter().find(|(c, _)| c == RETURN) {
                Some(r) => vec![r.clone()],
                None => match raw_one {
                    Some(c) => writes.iter().filter(|(k, _)| k == c).map(|(_, v)| (RETURN.to_string(), v.clone())).take(1).collect(),
                    None => writes.iter().filter(|(c, _)| self.out_keys.contains(c)).cloned().collect(),
                },
            };
            let skip = false;
            if !skip {
                sink(Event::Updates {
                    node: task.name.clone(),
                    writes: (!own.is_empty()).then_some(own),
                    cached,
                });
            }
        }
        if !cached && self.stream.tasks() {
            sink(Event::TaskResult(Box::new(TaskResultEvent {
                step: self.step,
                id: task.id.clone(),
                name: task.name.clone(),
                error: writes
                    .iter()
                    .find(|(c, _)| c == ERROR)
                    .and_then(|(_, v)| v.as_one().and_then(Value::as_str).map(String::from)),
                result: fold_writes(writes.iter().filter(|(c, _)| c == RETURN || self.g.stream_keys.contains(c))),
                interrupts: writes
                    .iter()
                    .filter(|(c, _)| c == INTERRUPT)
                    .flat_map(|(_, v)| {
                        v.elements().unwrap_or_else(|| {
                            vec![v.as_one().cloned().map(Arc::new).unwrap_or_default()]
                        })
                    })
                    .collect(),
            })));
        }
    }

    fn emits_checkpoints(&self) -> bool {
        self.stream.checkpoints() && !self.saver.is_null()
    }

    /// `_prepare_tasks_and_emit_checkpoint`'s event (`map_debug_checkpoint`).
    fn emit_checkpoint(&self, sink: &mut (dyn FnMut(Event) + Send)) {
        if !self.emits_checkpoints() {
            return;
        }
        let statuses = task_statuses(&self.pending);
        let tasks = self
            .tasks
            .values()
            .map(|t| {
                let (output, interrupts, error) = statuses.get(&t.id).cloned().unwrap_or_default();
                let finished = !output.is_empty();
                SnapshotTask {
                    id: t.id.clone(),
                    name: t.name.clone(),
                    path: t.path.clone(),
                    error,
                    interrupts,
                    state: (t.node.subgraph.is_some() || t.node.subgraph_protocol.is_some())
                        .then(|| TaskState::Ns(format!("{}{NS_END}{}", self.task_ns(&t.name), t.id))),
                    result: finished.then(|| {
                        fold_writes(output.iter().filter(|(c, _)| self.g.output_keys.contains(c)))
                    }),
                }
            })
            .collect();
        sink(Event::Checkpoint(Box::new(CheckpointEvent {
            step: self.step - 1,
            thread_id: self.thread.clone(),
            checkpoint_ns: self.ns.clone(),
            checkpoint_id: self.ckpt.id.clone(),
            parent_checkpoint_id: self.prev_id.clone(),
            values: self.read_state(),
            metadata: self.meta.clone(),
            next: self.tasks.values().map(|t| t.name.clone()).collect(),
            tasks,
        })));
    }

    fn apply_writes(&mut self, tasks: Vec<TaskWrites>) -> Result<BTreeSet<String>, Fail> {
        // (path, name, triggers, writes) sorted on path (`_algo.py#L234-L345`)
        let mut tasks = tasks;
        tasks.sort_by(|a, b| a.0.cmp(&b.0));
        let bump = tasks.iter().any(|t| !t.2.is_empty());
        for (_, name, triggers, _) in &tasks {
            let seen = self.ckpt.seen.entry(name.clone()).or_default();
            for c in triggers {
                if let Some(v) = self.ckpt.versions.get(c) {
                    seen.insert(c.clone(), *v);
                }
            }
        }
        let next = next_version(self.ckpt.versions.values().max().copied().unwrap_or(0));
        let consumed: BTreeSet<&String> = tasks.iter().flat_map(|t| t.2.iter()).collect();
        for c in consumed {
            if let Some(ch) = self.channels.get_mut(c)
                && ch.consume()
            {
                self.ckpt.versions.insert(c.clone(), next);
            }
        }
        let mut by_chan: IndexMap<String, Vec<CVal>> = IndexMap::new();
        for (_, _, _, writes) in tasks.iter() {
            for (c, v) in writes {
                if matches!(
                    c.as_str(),
                    NO_WRITES | PUSH | RESUME | INTERRUPT | RETURN | ERROR | ERROR_SOURCE_NODE
                ) {
                    continue;
                }
                if self.channels.contains_key(c) {
                    by_chan.entry(c.clone()).or_default().push(v.clone());
                }
            }
        }
        let mut updated = BTreeSet::new();
        for (c, vals) in by_chan {
            let ch = self.channels.get_mut(&c).unwrap();
            if ch.update(&c, vals)? {
                self.ckpt.versions.insert(c.clone(), next);
                if ch.is_available() {
                    updated.insert(c);
                }
            }
        }
        if bump {
            for (c, ch) in self.channels.iter_mut() {
                if ch.is_available() && !updated.contains(c) && ch.update(c, Vec::new())? {
                    self.ckpt.versions.insert(c.clone(), next);
                    if ch.is_available() {
                        updated.insert(c.clone());
                    }
                }
            }
        }
        // tentatively the last superstep: notify every channel of finish (deferred nodes wake)
        if bump
            && !updated
                .iter()
                .any(|c| self.g.trigger_to_nodes.contains_key(c))
        {
            for (c, ch) in self.channels.iter_mut() {
                if ch.finish() {
                    self.ckpt.versions.insert(c.clone(), next);
                    if ch.is_available() {
                        updated.insert(c.clone());
                    }
                }
            }
        }
        Ok(updated)
    }

    fn prepare_tasks(&self) -> IndexMap<String, Task> {
        let mut out = IndexMap::new();
        let cid = uuid_bytes(&self.ckpt.id);
        let step = self.step.to_string();
        let null_resume_write = self
            .pending
            .iter()
            .find(|(t, c, _)| t == NULL_TASK_ID && c == RESUME)
            .map(|(_, _, v)| v.clone());
        let _ = null_resume_write;
        // the state a Send task's node gets from an edge, read once per input schema this step
        let mut send_state: Option<Arc<Vec<(String, CVal)>>> = None;
        let mut send_state_by_node: Vec<(&str, Arc<Vec<(String, CVal)>>)> = Vec::new();
        if let Some(Chan::Topic(sends, _)) = self.channels.get(TASKS) {
            for (idx, s) in sends.iter().enumerate() {
                let Some(name) = s.get("send").and_then(Value::as_str) else {
                    continue;
                };
                let Some(node) = self.g.nodes.get(name) else {
                    continue;
                };
                let read_state = Some(match &node.input_keys {
                    Some(keys) => match send_state_by_node.iter().find(|(n, _)| *n == name) {
                        Some((_, v)) => v.clone(),
                        None => {
                            let v = Arc::new(self.read_input(keys));
                            send_state_by_node.push((name, v.clone()));
                            v
                        }
                    },
                    None => send_state.get_or_insert_with(|| Arc::new(self.read_input(&self.g.state_keys))).clone(),
                });
                let tns = self.task_ns(name);
                let id = task_id(&cid, &[&tns, &step, name, PUSH, &idx.to_string()]);
                let arg = Arc::new(s.get("arg").cloned().unwrap_or(Value::Null));
                out.insert(
                    id.clone(),
                    Task {
                        resume: self.task_resume(&id, &format!("{tns}:{id}")),
                        id,
                        name: name.to_string(),
                        path: format!("~{PUSH}, {idx:010}, 0000000000"),
                        triggers: vec![PUSH.into()],
                        input: TaskInput::Arg(arg),
                        writes: Vec::new(),
                        node: node.clone(),
                        read_state,
                        timeout: s.get("timeout").and_then(TimeoutPolicy::from_json),
                    },
                );
            }
        }
        let candidates: Vec<String> = match &self.updated {
            Some(u) if !u.is_empty() => {
                let mut s: BTreeSet<String> = BTreeSet::new();
                for c in u {
                    if let Some(ns) = self.g.trigger_to_nodes.get(c) {
                        s.extend(ns.iter().cloned());
                    }
                }
                s.into_iter().collect()
            }
            _ if self.ckpt.versions.is_empty() => Vec::new(),
            _ => self.g.nodes.keys().cloned().collect(),
        };
        if self.ckpt.versions.is_empty() {
            return out;
        }
        let mut state_input: Option<Arc<Vec<(String, CVal)>>> = None;
        for name in candidates {
            let node = &self.g.nodes[name.as_str()];
            let seen = self.ckpt.seen.get(&name);
            let fire = node.triggers.iter().any(|c| {
                let avail = self.channels.get(c).is_some_and(Chan::is_available);
                match seen {
                    None => avail,
                    Some(s) => {
                        avail
                            && self.ckpt.versions.get(c).copied().unwrap_or(0)
                                > s.get(c).copied().unwrap_or(0)
                    }
                }
            });
            if !fire {
                continue;
            }
            let mut triggers = node.triggers.clone();
            triggers.sort();
            let input = if node.is_start {
                match self.channels.get(START).and_then(Chan::get) {
                    Some(v) => TaskInput::Start(v),
                    None => continue,
                }
            } else if node.single_input {
                // `_proc_input` on a `str` channel: `MISSING` (no task) while it is empty
                let ch = node.input_keys.as_ref().and_then(|k| k.first()).map(String::as_str).unwrap_or_default();
                match self.channels.get(ch).and_then(Chan::get) {
                    Some(v) => TaskInput::Arg(Arc::new(v.to_value())),
                    None => continue,
                }
            } else {
                match &node.input_keys {
                    Some(keys) => TaskInput::State(Arc::new(self.read_input(keys))),
                    None => TaskInput::State(
                        state_input
                            .get_or_insert_with(|| Arc::new(self.read_input(&self.g.state_keys)))
                            .clone(),
                    ),
                }
            };
            let tns = self.task_ns(&name);
            let mut parts: Vec<&str> = vec![&tns, &step, &name, PULL];
            parts.extend(triggers.iter().map(String::as_str));
            let id = task_id(&cid, &parts);
            out.insert(
                id.clone(),
                Task {
                    resume: self.task_resume(&id, &format!("{tns}:{id}")),
                    id,
                    name: name.clone(),
                    path: format!("~{PULL}, {name}"),
                    triggers,
                    input,
                    writes: Vec::new(),
                    node: node.clone(),
                    read_state: None,
                    timeout: None,
                },
            );
        }
        out
    }

    /// The task's resume values (`_scratchpad`): its stored `RESUME` list, plus the answer
    /// addressed to its next interrupt in a resume map.
    fn task_resume(&self, id: &str, ns: &str) -> Vec<V> {
        let mut r: Vec<V> = self
            .pending
            .iter()
            .find(|(t, c, _)| t == id && c == RESUME)
            .map(|(_, _, v)| {
                v.elements()
                    .unwrap_or_else(|| vec![v.as_one().cloned().map(Arc::new).unwrap_or_default()])
            })
            .unwrap_or_default();
        if let Some(m) = &self.resume_map {
            let next = interrupt_id(ns, r.len());
            if let Some(v) = m.get(&next).or_else(|| m.get(&interrupt_id(ns, 0))) {
                r.push(Arc::new(v.clone()));
            }
        }
        r
    }

    fn first(&mut self, input: Input, sink: &mut (dyn FnMut(Event) + Send)) -> Result<(), Fail> {
        let is_command = matches!(input, Input::Resume(_)) || self.command.is_some();
        // a subgraph resumes when its parent says so; the root when given no input or a Command
        let is_resuming = !self.ckpt.versions.is_empty()
            && match &self.nested {
                Some(n) => n.resuming,
                // the same run id as the saved checkpoint's: re-entry into an ongoing run
                None => {
                    matches!(input, Input::None | Input::Resume(_)) || self.command.is_some()
                        || self
                            .run_meta
                            .as_ref()
                            .and_then(|m| m.get("run_id"))
                            .is_some_and(|r| self.meta.get("run_id") == Some(r))
                }
            };
        if self.nested.is_none() {
            self.resuming_flag = is_resuming;
        }
        // time travel: a run addressed at a checkpoint replays from it, unless it answers an
        // interrupt there; a superseded checkpoint replays as well
        let resume_given = matches!(&input, Input::Resume(v) if !v.is_null());
        let is_time_traveling = self.addressed && !resume_given;
        self.is_replaying = is_time_traveling || self.superseded;
        if is_time_traveling {
            self.pending.retain(|(_, c, _)| c != RESUME);
        }
        self.delta_first(is_resuming);
        let source = self.meta.get("source").and_then(Value::as_str).unwrap_or_default().to_string();
        let forks = is_resuming && is_time_traveling && (!matches!(source.as_str(), "update" | "fork") || self.superseded);
        let resume_is_map = matches!(&input, Input::Resume(Value::Object(m))
            if m.keys().all(|k| k.len() == 32 && k.chars().all(|c| c.is_ascii_hexdigit())));
        // strict resume (`CONFIG_KEY_STRICT_RESUME`): not for nested runs, nor at a superseded
        // checkpoint (a finished task can rerun and interrupt again)
        let strict = self.strict_resume && self.nested.is_none() && !self.superseded && matches!(input, Input::Resume(_));
        let pending_ids = || -> BTreeSet<String> {
            self.pending
                .iter()
                .filter(|(t, c, _)| {
                    c == INTERRUPT && !self.pending.iter().any(|(t2, c2, _)| t2 == t && c2 != INTERRUPT && c2 != RESUME)
                })
                .flat_map(|(_, _, v)| {
                    v.elements().unwrap_or_else(|| {
                        vec![v.as_one().cloned().map(Arc::new).unwrap_or_default()]
                    })
                })
                .filter_map(|i| i.get("id").and_then(Value::as_str).map(String::from))
                .collect()
        };
        if let (true, Input::Resume(Value::Object(m))) = (resume_is_map, &input) {
            if strict {
                let pending = pending_ids();
                if m.is_empty() {
                    return Err(fail("UnknownInterruptError", "The resume map names no interrupt"));
                }
                let unknown: Vec<&String> = m.keys().filter(|k| !pending.contains(*k)).collect::<BTreeSet<_>>().into_iter().collect();
                if let Some(u) = unknown.first() {
                    return Err(fail("UnknownInterruptError", format!("Unknown or already-consumed interrupt: {u}")));
                }
            }
            self.resume_map = Some(m.clone());
        }
        let mut resume_write: Option<(String, CVal)> = None;
        if let (false, Input::Resume(v)) = (resume_is_map, &input) {
            if v.is_null() {
                return Err(fail("EmptyInputError", "Received empty Command input"));
            }
            // `_pending_interrupts`: distinct ids of unanswered interrupts (a task call and its
            // caller record the same one)
            let pending_interrupts = self
                .pending
                .iter()
                .filter(|(t, c, _)| {
                    c == INTERRUPT
                        && !self
                            .pending
                            .iter()
                            .any(|(t2, c2, _)| t2 == t && c2 != INTERRUPT && c2 != RESUME)
                })
                .flat_map(|(_, _, v)| {
                    v.elements().unwrap_or_else(|| {
                        vec![v.as_one().cloned().map(Arc::new).unwrap_or_default()]
                    })
                })
                .map(|i| {
                    i.get("id").map(|x| x.to_string()).unwrap_or_else(|| i.to_string())
                })
                .collect::<HashSet<String>>()
                .len();
            if pending_interrupts > 1 {
                return Err(fail(
                    if strict { "UnknownInterruptError" } else { "RuntimeError" },
                    "When there are multiple pending interrupts, you must specify the interrupt id when resuming.",
                ));
            }
            resume_write = Some((RESUME.to_string(), CVal::json(v.clone())));
        }
        // `Command(goto=…, resume=…, update=…)`: the null task's writes, in one call
        // (`map_command`). A run that forks (time travel) carries them to the fork checkpoint
        // instead of storing them on the checkpoint it addressed, whose other children would
        // replay them.
        let command = self.command.take();
        let mut carried: Vec<(String, CVal)> = Vec::new();
        {
            let (mut writes, update) = command.as_ref().map(RunCommand::writes_split).unwrap_or_default();
            writes.extend(resume_write);
            writes.extend(update);
            if !writes.is_empty() {
                if forks {
                    self.ensure_message_ids(&mut writes);
                    self.delta.forced.extend(delta::with_pending(&self.g.chan_specs, writes.iter().map(|(c, _)| c.as_str())));
                    carried = writes;
                } else {
                    if self.delta.exit_writes.is_some() {
                        let dw = writes.iter().filter(|(c, _)| self.is_delta(c)).cloned().collect::<Vec<_>>();
                        self.delta.exit_command.extend(dw);
                    }
                    self.put_writes(NULL_TASK_ID, writes, false, sink);
                }
            }
        }
        let null_writes: Vec<(String, CVal)> = self
            .pending
            .iter()
            .filter(|(t, _, _)| t == NULL_TASK_ID)
            .map(|(_, c, v)| (c.clone(), v.clone()))
            .chain(carried)
            .collect();
        if !null_writes.is_empty() {
            let up =
                self.apply_writes(vec![(String::new(), INPUT.into(), Vec::new(), null_writes)])?;
            if let Some(u) = &mut self.updated {
                u.extend(up);
            }
        }
        if is_resuming {
            let seen: IndexMap<String, Version> = self
                .channels
                .keys()
                .filter_map(|k| self.ckpt.versions.get(k).map(|v| (k.clone(), *v)))
                .collect();
            let entry = self.ckpt.seen.entry(INTERRUPT.into()).or_default();
            for (k, v) in seen {
                entry.insert(k, v);
            }
            if forks {
                // the replay starts a new branch: a fork checkpoint without the old interrupts
                self.pending.retain(|(_, c, _)| c != INTERRUPT);
                let updated = self.updated.take();
                self.put_checkpoint("fork");
                self.updated = updated;
            }
            if self.stream.has(StreamMode::Values) {
                sink(Event::Values {
                    state: self.read_state(),
                    interrupts: None,
                });
            }
        } else if let (Some(raw), Input::Value(v)) = (&self.g.raw_io, &input) {
            let writes: Vec<(String, CVal)> = match (&raw.input, v) {
                (_, Value::Null) => Vec::new(),
                (crate::low_level::Channels::One(c), v) => vec![(c.clone(), json_to_cval(v))],
                (crate::low_level::Channels::Many(cs), Value::Object(o)) => {
                    o.iter().filter(|(k, _)| cs.contains(k)).map(|(k, v)| (k.clone(), json_to_cval(v))).collect()
                }
                (_, other) => return Err(fail("TypeError", format!("Expected chunk to be a dict, got {}", py_type(other)))),
            };
            if writes.is_empty() {
                return Err(fail("EmptyInputError", format!("Received no input for {}", raw_input_repr(&raw.input))));
            }
            let discard = self.prepare_tasks();
            let mut tasks: Vec<TaskWrites> = discard.into_values().map(|t| (t.path, t.name, t.triggers, Vec::new())).collect();
            tasks.push((String::new(), INPUT.into(), Vec::new(), writes));
            let up = self.apply_writes(tasks)?;
            self.updated = Some(up);
            self.put_checkpoint("input");
        } else if !matches!(input, Input::None) || command.is_some() {
            // a `Command` input on a new thread is stored as the input; `START` applies it
            let value = match (input, &command) {
                (Input::Value(v), _) => v,
                (_, Some(c)) => c.start_value(),
                _ => command_marker(),
            };
            let _ = is_command;
            let discard = self.prepare_tasks();
            let mut tasks: Vec<TaskWrites> = discard
                .into_values()
                .map(|t| (t.path, t.name, t.triggers, Vec::new()))
                .collect();
            tasks.push((
                String::new(),
                INPUT.into(),
                Vec::new(),
                vec![(START.into(), CVal::json(value))],
            ));
            let up = self.apply_writes(tasks)?;
            self.updated = Some(up);
            self.put_checkpoint("input");
        } else {
            return Err(fail("EmptyInputError", "Received no input for __start__"));
        }
        Ok(())
    }

    fn tick(&mut self, sink: &mut (dyn FnMut(Event) + Send)) -> Result<bool, Fail> {
        if self.step > self.stop {
            self.status = Status::OutOfSteps;
            // stream the checkpoint the last step saved, as a tick that runs would
            if self.emits_checkpoints() {
                self.tasks = self.prepare_tasks();
                self.emit_checkpoint(sink);
            }
            return Ok(false);
        }
        self.tasks = self.prepare_tasks();
        self.emit_checkpoint(sink);
        if self.tasks.is_empty() {
            self.status = Status::Done;
            return Ok(false);
        }
        let own_null = self
            .pending
            .iter()
            .find(|(t, c, _)| t == NULL_TASK_ID && c == RESUME)
            .and_then(|(_, _, v)| v.as_one().cloned().map(Arc::new));
        // a subgraph without its own resume value answers from its parent's (`get_null_resume`)
        self.null_armed = own_null.is_some();
        match (&self.nested, own_null) {
            (Some(n), None) => self.null_resume = n.parent_null.clone(),
            (_, own) => self.null_resume = Arc::new(Mutex::new(own)),
        }
        if !self.is_replaying && !self.pending.is_empty() {
            // `_reapply_writes_to_succeeded_nodes` / `read_task_statuses`
            let mut outputs: IndexMap<String, Vec<(String, CVal)>> = IndexMap::new();
            for (t, c, v) in &self.pending {
                if t == NULL_TASK_ID || !self.tasks.contains_key(t) {
                    continue;
                }
                let o = outputs.entry(t.clone()).or_default();
                if !matches!(c.as_str(), ERROR | ERROR_SOURCE_NODE | INTERRUPT | RESUME) {
                    o.push((c.clone(), v.clone()));
                }
            }
            for (t, o) in outputs {
                self.delta.reapplied.insert(t.clone());
                if !o.is_empty() {
                    self.tasks[t.as_str()].writes.extend(o);
                }
            }
            self.resume_error_handlers();
        }
        if self.should_interrupt(&self.g.interrupt_before) {
            self.status = Status::Interrupted;
            return Err(Fail::Interrupt(Vec::new()));
        }
        // a drain stops before the next tasks run, after the breakpoint check
        if self.control.drain_requested() {
            self.status = Status::Draining;
            return Ok(false);
        }
        if self.stream.tasks() {
            let evs: Vec<Event> = self
                .tasks
                .values()
                .filter(|t| !t.node.is_start && !self.task_hidden(t))
                .map(|t| {
                    Event::Task(Box::new(TaskEvent {
                        step: self.step,
                        id: t.id.clone(),
                        name: t.name.clone(),
                        input: match &t.input {
                            TaskInput::State(s) => state_json(s),
                            TaskInput::Arg(a) => (**a).clone(),
                            TaskInput::Start(v) => v.to_value(),
                        },
                        triggers: t.triggers.clone(),
                    }))
                })
                .collect();
            for e in evs {
                sink(e);
            }
        }
        let cached: Vec<(String, Vec<(String, CVal)>)> = self
            .tasks
            .values()
            .filter(|t| !t.writes.is_empty())
            .map(|t| (t.id.clone(), t.writes.clone()))
            .collect();
        for (id, w) in cached {
            self.output_writes(&id, &w, true, sink);
        }
        Ok(true)
    }

    /// (namespace, key, ttl) of a task's cached result, if its node has a cache policy and the
    /// graph a cache.
    fn cache_key(&self, t: &Task) -> Option<(String, String, Option<u64>)> {
        let policy = t.node.cache.as_ref()?;
        self.g.cache.as_ref()?;
        let input = match &t.input {
            TaskInput::State(s) => NodeInput::State(s.clone()),
            TaskInput::Arg(a) => NodeInput::Arg(a.clone()),
            TaskInput::Start(_) => return None,
        };
        Some((
            format!("__pregel_ns_writes:{}", t.name),
            policy.key(&input),
            policy.ttl,
        ))
    }

    /// `match_cached_writes`: tasks whose result is cached take it instead of running.
    fn match_cached_writes(&mut self, sink: &mut (dyn FnMut(Event) + Send)) {
        let Some(cache) = self.g.cache.clone() else {
            return;
        };
        let hits: Vec<(String, Vec<(String, CVal)>)> = self
            .tasks
            .values()
            .filter(|t| t.writes.is_empty())
            .filter_map(|t| {
                let (ns, key, _) = self.cache_key(t)?;
                cache.get(&ns, &key).map(|w| (t.id.clone(), w))
            })
            .collect();
        for (id, w) in hits {
            self.tasks[id.as_str()].writes = w.clone();
            self.put_writes(&id, w, true, sink);
        }
    }

    /// `should_interrupt`: a channel changed since the last interrupt and one of `nodes` runs next.
    fn should_interrupt(&self, nodes: &[String]) -> bool {
        if nodes.is_empty() {
            return false;
        }
        let since = self.ckpt.seen.get(INTERRUPT);
        let any_new = self
            .ckpt
            .versions
            .iter()
            .any(|(c, v)| *v > since.and_then(|s| s.get(c)).copied().unwrap_or(0));
        // `interrupt_before="*"`: every task not tagged `TAG_HIDDEN`
        let all = nodes.iter().any(|n| n == "*");
        any_new && self.tasks.values().any(|t| {
                if all {
                    !self.task_hidden(t)
                } else {
                    nodes.contains(&t.name)
                }
            })
    }

    /// The task's config tags include `TAG_HIDDEN` (the run's tags; `START` is always hidden):
    /// it streams no updates, task events or node-output messages, and `"*"` breakpoints skip it.
    /// (A node's `NodeOpts::tags` bind its runnable, not the task's config, as upstream.)
    fn task_hidden(&self, t: &Task) -> bool {
        t.node.is_start
            || self.tags.iter().any(|x| x == crate::stream::TAG_HIDDEN)
            || t.node.task_tags.iter().any(|x| x == crate::stream::TAG_HIDDEN)
    }

    fn task_run(
        &self,
        t: &Task,
        fresh: &Arc<HashMap<String, Chan>>,
        node_error: Option<Arc<NodeError>>,
    ) -> TaskRun {
        if let Some(o) = &self.out {
            o.register_task(&t.id, &t.path, &t.triggers);
        }
        TaskRun {
            node: t.node.clone(),
            input: t.input.clone(),
            resume: t.resume.clone(),
            null_resume: self.null_resume.clone(),
            keys: self.keys.clone(),
            fresh: fresh.clone(),
            info: TaskInfo {
                node: t.name.clone(),
                task_id: t.id.clone(),
                checkpoint_ns: format!("{}{NS_END}{}", self.task_ns(&t.name), t.id),
                checkpoint_id: self.ckpt.id.clone(),
                thread_id: self.thread.clone(),
                step: self.step,
                stop: self.stop,
                attempt: 1,
                run_id: self.run_id.clone(),
                node_first_attempt_time: None,
            },
            context: self.context.clone(),
            control: self.control.clone(),
            node_error,
            read_state: t.read_state.clone(),
            env: Arc::new(RunEnv {
                saver: self.saver.clone(),
                thread: self.thread.clone(),
                durability: self.durability,
                recursion_limit: self.recursion_limit,
                resuming: self.resuming_flag,
                resume_map: self.resume_map.clone().map(Arc::new),
                null_resume: self.null_resume.clone(),
                out: self.out.clone(),
                out_ns: self.out_ns.clone(),
                model_streaming: self.model_streaming,
                calls: self.calls_tx.clone(),
                call_path: t.path.clone(),
                previous: self.channels.get(crate::func::PREVIOUS).and_then(Chan::get),
                store: self.store.clone(),
                meta: TaskMeta {
                    run_meta: self.run_meta.clone(),
                    merge: self.meta_merge,
                    user_map: self.user_map.clone(),
                    ns: self.ns.clone(),
                    ckpt_id: self.ckpt.id.clone(),
                    step: self.step,
                    name: t.name.clone(),
                    triggers: t.triggers.clone(),
                    path: t.path.clone(),
                    task_ns: format!("{}{NS_END}{}", self.task_ns(&t.name), t.id),
                    ..Default::default()
                },
                node_metadata: t.node.metadata.clone(),
                config_metadata: Default::default(),
                server_info: self.server_info.clone(),
                run_context: self.run_context.clone(),
                tags: self.tags.clone(),
                max_concurrency: self.max_concurrency,
            }),
            sem: self.sem.clone(),
            timeout: t.timeout.clone().or_else(|| t.node.timeout.clone()),
        }
    }

    /// A task for the failed task's error handler (`prepare_node_error_handler_task`).
    fn handler_task(&self, failed: &Task, handler: &Arc<Node>) -> Task {
        let cid = uuid_bytes(&self.ckpt.id);
        let step = self.step.to_string();
        let h = handler.name.as_str();
        let tns = self.task_ns(h);
        let id = task_id(
            &cid,
            &[&tns, &step, h, PUSH, "node_error_handler", &failed.id],
        );
        Task {
            resume: self.task_resume(&id, &format!("{tns}:{id}")),
            path: format!("{}, node_error_handler, 0000000000", failed.path),
            id,
            name: h.to_string(),
            triggers: vec![PUSH.into()],
            input: failed.input.clone(),
            writes: Vec::new(),
            node: handler.clone(),
            read_state: None,
            timeout: None,
        }
    }

    /// `_resume_error_handlers_if_applicable`: a task that already failed and was routed to its
    /// handler is not rerun; its handler is scheduled instead.
    fn resume_error_handlers(&mut self) {
        let failed: Vec<(String, String)> = self
            .pending
            .iter()
            .filter(|(_, c, _)| c == ERROR_SOURCE_NODE)
            .filter_map(|(t, _, _)| {
                self.pending
                    .iter()
                    .find(|(t2, c, _)| t2 == t && c == ERROR)
                    .and_then(|(_, _, v)| {
                        v.as_one()
                            .and_then(Value::as_str)
                            .map(|e| (t.clone(), e.to_string()))
                    })
            })
            .collect();
        for (tid, err) in failed {
            let Some(task) = self.tasks.get(&tid) else {
                continue;
            };
            let Some(handler) = task.node.error_handler.clone() else {
                continue;
            };
            let ht = self.handler_task(task, &handler);
            // upstream reloads the stored error as its string form, so a resumed handler sees a
            // `str` (UPSTREAM-FINDINGS.md #3)
            let error = Fail::Py("str", err.clone());
            self.tasks[tid.as_str()]
                .writes
                .push((ERROR.into(), CVal::json(Value::String(err))));
            self.handler_errors.insert(
                ht.id.clone(),
                Arc::new(NodeError {
                    node: tid_name(&self.tasks[tid.as_str()]),
                    error,
                }),
            );
            self.tasks.insert(ht.id.clone(), ht);
        }
    }

    async fn run_tasks(&mut self, sink: &mut (dyn FnMut(Event) + Send)) -> Result<(), Fail> {
        let todo: Vec<String> = self
            .tasks
            .values()
            .filter(|t| t.writes.is_empty())
            .map(|t| t.id.clone())
            .collect();
        // channels as of the step start, for branches' fresh reads (only if a branch runs)
        let any_branch = self.tasks.values().any(|t| !t.node.branches.is_empty())
            || self.tasks.values().any(|t| {
                t.node
                    .error_handler
                    .as_ref()
                    .is_some_and(|h| !h.branches.is_empty())
            })
            // a non-Send task given a list of tool calls reads the state as of the step start
            || self.tasks.values().any(|t| t.read_state.is_none() && matches!(&t.input, TaskInput::Arg(a) if is_tool_call_list(a)));
        let fresh: Arc<HashMap<String, Chan>> = Arc::new(if any_branch {
            self.fresh_channels()
        } else {
            HashMap::default()
        });
        let mut interrupts: Vec<V> = Vec::new();
        let mut first_error: Option<Fail> = None;
        // one call channel per loop, made on first use
        let mut calls_rx = match self.calls_rx.take() {
            Some(rx) => rx,
            None => {
                let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<crate::func::CallReq>();
                self.calls_tx = Some(tx);
                rx
            }
        };
        let runs: Vec<(String, TaskRun)> = todo
            .iter()
            .map(|id| {
                let ne = self.handler_errors.get(id).cloned();
                (
                    id.clone(),
                    self.task_run(&self.tasks[id.as_str()], &fresh, ne),
                )
            })
            .collect();
        // a lone task runs in place; several run on the executor. Task calls they make run
        // on the executor too, and are answered as they finish.
        let mut set: tokio::task::JoinSet<(String, Outcome)> = tokio::task::JoinSet::new();
        let single = if runs.len() == 1 { runs.into_iter().next() } else {
            for (id, tr) in runs {
                set.spawn(async move { (id, run_task_gated(tr).await) });
            }
            None
        };
        let mut inline_live = single.is_some();
        let inline = async move {
            match single {
                Some((id, tr)) => Some((id, run_task(tr).await)),
                None => None,
            }
        };
        tokio::pin!(inline);
        let mut waiters: HashMap<String, Vec<tokio::sync::oneshot::Sender<Result<V, Fail>>>> = HashMap::default();
        // tasks of this step still running (not counting task calls)
        let mut main_left = todo.len();
        // `step_timeout`: unfinished tasks are cancelled when it passes (`_panic_or_proceed`)
        let deadline = self.g.step_timeout.map(|t| tokio::time::Instant::now() + std::time::Duration::from_secs_f64(t));
        let mut timed_out = false;
        let mut returned: HashSet<String> = HashSet::default();
        // `RunControl::request_cancel` while the root loop awaits user tasks
        let control = self.control.clone();
        let watch_cancel = self.nested.is_none() && self.tasks.values().any(|t| !t.node.is_start);
        while main_left > 0 {
            tokio::select! {
                biased;
                _ = control.cancelled(), if watch_cancel => {
                    set.abort_all();
                    self.calls_rx = Some(calls_rx);
                    return Err(fail("CancelledError", control.cancel_reason().unwrap_or_default()));
                }
                _ = async { match deadline { Some(d) => tokio::time::sleep_until(d).await, None => std::future::pending().await } } => {
                    timed_out = true;
                    break;
                }
                Some(req) = calls_rx.recv() => {
                    self.accept_call(req, &mut set, &mut waiters, &fresh, sink);
                }
                // what nodes and subgraphs stream (`custom`, `messages`, ...) goes out as it is
                // written, not when the task ends (upstream's stream queue is read concurrently)
                Some(e) = recv_event(&mut self.rx) => sink(e),
                out = &mut inline, if inline_live => {
                    inline_live = false;
                    if let Some((id, out)) = out {
                        main_left -= 1;
                        returned.insert(id.clone());
                        self.finish_task(&id, out, &fresh, &mut interrupts, &mut first_error, sink).await;
                    }
                }
                Some(r) = set.join_next(), if !set.is_empty() => {
                    let (id, out) = r.expect("task panicked");
                    if let Some(ws) = waiters.remove(&id) {
                        self.finish_call(&id, out, ws, sink);
                    } else {
                        main_left -= 1;
                        returned.insert(id.clone());
                        self.finish_task(&id, out, &fresh, &mut interrupts, &mut first_error, sink).await;
                    }
                }
            }
            if first_error.is_some() {
                break;
            }
        }
        set.abort_all();
        if first_error.is_some() || timed_out {
            // a task still running stops at its next await; one that returns first is still
            // committed (upstream commits each task in its done callback, cancelled or not), but
            // its error or interrupt does not decide how the step ends (`_panic_or_proceed`)
            let (mut late_interrupts, mut late_error) = (Vec::new(), None);
            while let Some(r) = set.join_next().await {
                let (id, out) = match r {
                    Err(e) if e.is_cancelled() => continue,
                    r => r.expect("task panicked"),
                };
                if let Some(ws) = waiters.remove(&id) {
                    self.finish_call(&id, out, ws, sink);
                    continue;
                }
                returned.insert(id.clone());
                self.finish_task(&id, out, &fresh, &mut late_interrupts, &mut late_error, sink).await;
            }
        }
        self.calls_rx = Some(calls_rx);
        // a failure other than a parent command, or the step timeout, cancels the tasks still
        // running: each records a `CancelledError` (upstream's async runner commits a cancelled
        // future as an error write)
        let cancelled = match &first_error {
            Some(e) => !matches!(e, Fail::Parent(_)),
            None => timed_out,
        };
        if cancelled {
            for id in todo.iter().filter(|id| !returned.contains(*id)) {
                let mut ignored = None;
                self.commit(id, Outcome::Failed(Fail::Py("CancelledError", String::new()), Vec::new()), &mut interrupts, &mut ignored, sink);
            }
        }
        if let Some(e) = first_error {
            return Err(e);
        }
        if !interrupts.is_empty() {
            self.status = Status::Interrupted;
            return Err(Fail::Interrupt(interrupts));
        }
        if timed_out {
            return Err(fail("TimeoutError", "Timed out"));
        }
        Ok(())
    }

    /// Commit a finished task; a failure on a node with an error handler runs the handler now,
    /// in the same step, instead of failing the run.
    async fn finish_task(
        &mut self,
        id: &str,
        out: Outcome,
        fresh: &Arc<HashMap<String, Chan>>,
        interrupts: &mut Vec<V>,
        first_error: &mut Option<Fail>,
        sink: &mut (dyn FnMut(Event) + Send),
    ) {
        let handler = match &out {
            Outcome::Failed(Fail::Py(..), _) if !self.handler_errors.contains_key(id) => {
                self.tasks[id].node.error_handler.clone()
            }
            _ => None,
        };
        let Some(handler) = handler else {
            self.commit(id, out, interrupts, first_error, sink);
            return;
        };
        let Outcome::Failed(e, partial) = out else {
            unreachable!("matched above")
        };
        let mut w = partial;
        w.push((ERROR.into(), CVal::json(Value::String(e.repr()))));
        w.push((
            ERROR_SOURCE_NODE.into(),
            CVal::json(Value::String(self.tasks[id].name.clone())),
        ));
        self.tasks[id].writes = w.clone();
        self.put_writes(id, w, false, sink);
        let ht = self.handler_task(&self.tasks[id], &handler);
        let ne = Arc::new(NodeError {
            node: self.tasks[id].name.clone(),
            error: e,
        });
        let hid = ht.id.clone();
        self.handler_errors.insert(hid.clone(), ne.clone());
        let tr = self.task_run(&ht, fresh, Some(ne));
        self.tasks.insert(hid.clone(), ht);
        // boxed: the handler path is rare, and its task future inline would size every
        // `finish_task` (and so `run_tasks`, `Loop::run` and the run's future) for it
        let hout = Box::pin(run_task(tr)).await;
        self.commit(&hid, hout, interrupts, first_error, sink);
    }

    fn commit(
        &mut self,
        id: &str,
        out: Outcome,
        interrupts: &mut Vec<V>,
        first_error: &mut Option<Fail>,
        sink: &mut (dyn FnMut(Event) + Send),
    ) {
        // what the task streamed while running comes before its result
        self.drain(sink);
        match out {
            Outcome::Done(mut writes) => {
                if writes.iter().all(|(c, _)| {
                    matches!(c.as_str(), ERROR | ERROR_SOURCE_NODE | INTERRUPT | RESUME)
                }) {
                    writes.push((NO_WRITES.into(), CVal::json(Value::Null)));
                }
                self.tasks[id].writes = writes.clone();
                // a node that finished goes to the cache (`_cacheable`: no error, no interrupt)
                if let (Some(cache), Some((ns, key, ttl))) =
                    (self.g.cache.clone(), self.cache_key(&self.tasks[id]))
                {
                    cache.set(&ns, &key, writes.clone(), ttl);
                }
                self.put_writes(id, writes, false, sink);
            }
            Outcome::Interrupted(ints, partial) => {
                let mut w = vec![(
                    INTERRUPT.to_string(),
                    CVal::json(Value::Array(ints.iter().map(|x| (**x).clone()).collect())),
                )];
                w.extend(partial.iter().filter(|(c, _)| c == RESUME).cloned());
                interrupts.extend(ints);
                self.tasks[id].writes = partial;
                self.put_writes(id, w, false, sink);
            }
            Outcome::Failed(e @ Fail::Parent(_), _) => {
                // a ParentCommand bubbles up unrecorded (the parent's task applies it)
                if first_error.is_none() {
                    *first_error = Some(e);
                }
            }
            Outcome::Failed(e, partial) => {
                let mut w = partial;
                w.push((ERROR.into(), CVal::json(Value::String(e.repr()))));
                self.tasks[id].writes = w.clone();
                self.put_writes(id, w, false, sink);
                if first_error.is_none() {
                    *first_error = Some(e);
                }
            }
        }
    }

    fn task_tuples(&self) -> Vec<TaskWrites> {
        self.tasks
            .values()
            .map(|t| {
                (
                    t.path.clone(),
                    t.name.clone(),
                    t.triggers.clone(),
                    t.writes.clone(),
                )
            })
            .collect()
    }

    fn after_tick(&mut self, sink: &mut (dyn FnMut(Event) + Send)) -> Result<(), Fail> {
        let writes_state = self
            .tasks
            .values()
            .any(|t| t.writes.iter().any(|(c, _)| self.out_keys.contains(c)));
        self.delta_after_tick();
        let up = self.apply_writes(self.task_tuples())?;
        if self.stream.has(StreamMode::Values) && writes_state && up.iter().any(|c| self.out_keys.contains(c)) {
            sink(Event::Values {
                state: self.read_state(),
                interrupts: None,
            });
        }
        self.updated = Some(up);
        self.delta_capture_exit();
        self.pending.clear();
        // subgraphs of later steps start fresh (`config.pop(CONFIG_KEY_RESUMING)`)
        self.resuming_flag = false;
        self.is_replaying = false;
        self.put_checkpoint("loop");
        if self.should_interrupt(&self.g.interrupt_after) {
            self.status = Status::Interrupted;
            // the next tick, which streams this checkpoint, never runs
            if self.emits_checkpoints() {
                self.tasks = self.prepare_tasks();
                self.emit_checkpoint(sink);
            }
            return Err(Fail::Interrupt(Vec::new()));
        }
        Ok(())
    }

    fn has_untracked(&self) -> bool {
        self.g.chan_specs.values().any(Channel::is_untracked)
    }

    fn is_untracked_key(&self, k: &str) -> bool {
        self.g.chan_specs.get(k).is_some_and(Channel::is_untracked)
    }

    /// `sanitize_untracked_values_in_send`: drop untracked keys from a `Send` argument.
    fn sanitize_send(&self, v: &CVal) -> CVal {
        let Some(Value::Object(send)) = v.as_one() else {
            return v.clone();
        };
        let Some(Value::Object(arg)) = send.get("arg") else {
            return v.clone();
        };
        let arg: serde_json::Map<String, Value> = arg
            .iter()
            .filter(|(k, _)| !self.is_untracked_key(k))
            .map(|(k, x)| (k.clone(), x.clone()))
            .collect();
        let mut out = send.clone();
        out.insert("arg".into(), Value::Object(arg));
        CVal::json(Value::Object(out))
    }

    fn sanitize_untracked(&self, writes: Vec<(String, CVal)>) -> Vec<(String, CVal)> {
        if !self.has_untracked() {
            return writes;
        }
        writes
            .into_iter()
            .filter(|(c, _)| !self.is_untracked_key(c))
            .map(|(c, v)| {
                if c == TASKS {
                    let s = self.sanitize_send(&v);
                    (c, s)
                } else {
                    (c, v)
                }
            })
            .collect()
    }

    fn values_snapshot(&self) -> Vec<(String, CVal)> {
        self.channels
            .iter()
            .filter(|(k, _)| self.ckpt.versions.contains_key(*k))
            .filter_map(|(k, c)| {
                c.checkpoint().or_else(|| self.delta_blob(k, c)).map(|v| (k.clone(), v))
            })
            .map(|(k, v)| match (&*k, &v) {
                (TASKS, CVal::Seq(sends)) if self.has_untracked() => {
                    let clean: Vec<V> = sends
                        .iter()
                        .map(|x| match self.sanitize_send(&CVal::One(x.clone())) {
                            CVal::One(o) => o,
                            CVal::Seq(_) => x.clone(),
                        })
                        .collect();
                    (k, CVal::Seq(Arc::new(clean)))
                }
                _ => (k, v),
            })
            .collect()
    }

    fn advance_ids(&mut self) {
        self.prev_id = self.parent_id.take();
        self.parent_id = Some(self.ckpt.id.clone());
    }

    fn save(&mut self) {
        if self.saver.is_null() {
            self.prev_versions.clone_from(&self.ckpt.versions);
            self.advance_ids();
            return;
        }
        let values = self.values_snapshot();
        let new_versions: Vec<(String, Version)> = self
            .ckpt
            .versions
            .iter()
            .filter(|(k, v)| **v > self.prev_versions.get(*k).copied().unwrap_or(0))
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        self.prev_versions.clone_from(&self.ckpt.versions);
        // the in-memory saver stores in place: no task to spawn, nothing to copy, and the order
        // of saves is the order of calls (`self.err` keeps a failure for `flush`)
        // A large snapshot (a growing list on a reducer channel) is serialized off the step, as
        // upstream's background `put` does; the saver keeps ids sorted, so the order of saves
        // does not matter (delta graphs keep the in-place order their replay reads)
        let heavy = || -> bool {
            let w: usize = new_versions
                .iter()
                .filter_map(|(k, _)| values.iter().find(|(n, _)| n == k))
                .map(|(_, v)| cval_weight(v))
                .sum();
            w > HEAVY_SAVE
        };
        if let Some(m) = self.saver.sync()
            && (self.delta.active() || !heavy())
        {
            let r = m.put(&self.thread, &self.ns, &self.ckpt, &self.meta, &values, &new_versions, self.parent_id.as_deref());
            self.keep_err(r.map_err(Fail::from));
            self.advance_ids();
            return;
        }
        let (saver, thread, ck, meta, ns, parent) = (
            self.saver.clone(),
            self.thread.clone(),
            self.ckpt.clone(),
            self.meta.clone(),
            self.ns.clone(),
            self.parent_id.clone(),
        );
        self.advance_ids();
        let prev = self.put_chain.take();
        // `_delta_write_futs`: a delta channel is rebuilt from the writes along the parent
        // chain, so its checkpoint is stored only after the writes before it
        let writes = std::mem::take(&mut self.delta_bg);
        self.put_chain = Some(tokio::spawn(self.control.clone().tracked(async move {
            // a failed write or earlier save fails this save too (`fut.result()` raises)
            for w in writes {
                joined(w).await?;
            }
            if let Some(p) = prev {
                joined(p).await?;
            }
            Box::pin(saver.put(&thread, &ns, &ck, &meta, &values, &new_versions, parent.as_deref())).await.map_err(Fail::from)
        })));
    }

    /// Merge the run's metadata under the loop's own keys, as [`RunOpts::metadata_merge`] says; a
    /// subgraph records its `checkpoint_map` as `parents`.
    fn stamp_meta(&mut self) {
        let (Some(extra), Value::Object(m)) = (&self.run_meta, &mut self.meta) else { return;
        };
        if !self.ns.is_empty()
            && let Some(map) = extra.get("checkpoint_map").filter(|v| v.is_object())
        {
            m.insert("parents".into(), map.clone());
        }
        match self.meta_merge {
            MetadataMerge::Saver => crate::checkpoint::merge_scalar_metadata(m, extra),
            MetadataMerge::Server => {
                for (k, v) in extra.iter() {
                    if !m.contains_key(k) {
                        m.insert(k.clone(), v.clone());
                    }
                }
            }
        }
    }

    /// The run metadata a subgraph started by task `t` (namespace `task_ns`) records.
    fn put_checkpoint(&mut self, source: &str) {
        let counters = self.delta_counters();
        self.meta = json!({"source": source, "step": self.step, "parents": {}});
        self.stamp_meta();
        self.ckpt.id = new_ckpt_id(self.step);
        self.ckpt.ts = Ts::now();
        self.ckpt.updated = Some(
            self.updated
                .as_ref()
                .map(|u| u.iter().cloned().collect())
                .unwrap_or_default(),
        );
        self.delta_plan(counters, self.durability != Durability::Exit);
        if self.durability != Durability::Exit {
            self.save();
        }
        self.step += 1;
    }

    /// `_suppress_interrupt`: exit-mode save, swallow interrupts.
    fn exit(
        &mut self,
        res: Result<(), Fail>,
        sink: &mut (dyn FnMut(Event) + Send),
    ) -> Result<(), Fail> {
        // exit mode saves at the end: the root graph, a subgraph that failed or paused, or a
        // `checkpointer=True` subgraph (its namespace has no task ids)
        let persist = self.durability == Durability::Exit
            && (self.nested.is_none()
                || res.is_err()
                || self.ns.split(NS_SEP).all(|p| !p.contains(NS_END)));
        if persist {
            self.put_exit_delta_writes();
        }
        if persist && self.ckpt.id != self.saved_id {
            let counters = delta::counters_of(&self.meta);
            self.delta_plan(counters, true);
            // the exit save rebuilds the checkpoint with the loop's current `updated_channels`
            self.ckpt.updated = self.updated.as_ref().map(|u| u.iter().cloned().collect());
            self.save();
            self.saved_id = self.ckpt.id.clone();
        }
        if persist && !self.saver.is_null() && !self.pending.is_empty() {
            // a consumed `Command(resume=…)` left the pending writes (`get_null_resume(consume=True)`)
            let null_consumed = self.null_armed && self.null_resume.lock().unwrap().is_none();
            let mut by_task: IndexMap<String, Vec<(String, CVal)>> = IndexMap::new();
            for (t, c, v) in &self.pending {
                if t == NULL_TASK_ID && c == RESUME && null_consumed {
                    continue;
                }
                if self.written.contains(t) {
                    by_task
                        .entry(t.clone())
                        .or_default()
                        .push((c.clone(), v.clone()));
                }
            }
            for (t, w) in by_task {
                let (saver, thread, ck, ns, path) = (
                    self.saver.clone(),
                    self.thread.clone(),
                    self.ckpt.id.clone(),
                    self.ns.clone(),
                    self.task_path(&t),
                );
                if let Some(m) = saver.sync() {
                    let r = m.put_writes(&thread, &ns, &ck, &t, &w, &path);
                    self.keep_err(r.map_err(Fail::from));
                    continue;
                }
                let prev = self.put_chain.take();
                self.put_chain = Some(tokio::spawn(self.control.clone().tracked(async move {
                    if let Some(p) = prev {
                        joined(p).await?;
                    }
                    saver.put_writes(&thread, &ns, &ck, &t, &w, &path).await.map_err(Fail::from)
                })));
            }
        }
        match res {
            // a subgraph's interrupt reaches its parent task (`not self.is_nested`)
            Err(Fail::Interrupt(ints)) if self.nested.is_none() => {
                if !self.pending.is_empty() && self.tasks.values().any(|t| !t.writes.is_empty()) {
                    let writes_state = self
                        .tasks
                        .values()
                        .any(|t| t.writes.iter().any(|(c, _)| self.out_keys.contains(c)));
                    if let Ok(up) = self.apply_writes(self.task_tuples())
                        && self.stream.has(StreamMode::Values)
                        && writes_state
                        && up.iter().any(|c| self.out_keys.contains(c))
                    {
                        sink(Event::Values {
                            state: self.read_state(),
                            interrupts: None,
                        });
                    }
                }
                if ints.is_empty() {
                    sink(Event::Interrupt(Vec::new()));
                }
                Ok(())
            }
            other => other,
        }
    }

    fn keep_err(&mut self, r: Result<(), Fail>) {
        if let Err(e) = r
            && self.save_err.is_none()
        {
            self.save_err = Some(e);
        }
    }

    /// Wait for every save of this run; the first storage error, if any (upstream re-raises a
    /// background save's exception when the loop exits).
    async fn flush(&mut self) -> Result<(), Fail> {
        let mut first: Result<(), Fail> = match self.save_err.take() {
            Some(e) => Err(e),
            None => Ok(()),
        };
        let hs: Vec<_> = self.bg.drain(..).chain(self.delta_bg.drain(..)).chain(self.put_chain.take()).collect();
        for h in hs {
            let r = joined(h).await;
            if first.is_ok() {
                first = r;
            }
        }
        first
    }
}

/// A background save's result (a panicked save is an error too).
/// The next streamed event, or never when the run streams nothing through a channel.
async fn recv_event(rx: &mut Option<tokio::sync::mpsc::UnboundedReceiver<Event>>) -> Option<Event> {
    match rx {
        Some(r) => r.recv().await,
        None => std::future::pending().await,
    }
}

/// Above this [`cval_weight`] a checkpoint's new values are saved by a spawned task.
const HEAVY_SAVE: usize = 256;

/// A cheap size estimate: elements of a list or map, string bytes / 64.
fn cval_weight(v: &CVal) -> usize {
    fn w(v: &Value) -> usize {
        match v {
            Value::Array(a) => a.len(),
            Value::Object(o) => o.len(),
            Value::String(s) => s.len() / 64,
            _ => 0,
        }
    }
    match v {
        CVal::Seq(items) => {
            items.len()
                + items.iter().take(4).map(|x| w(x)).sum::<usize>() * items.len()
                    / items.len().clamp(1, 4)
        }
        CVal::One(x) => w(x),
    }
}

/// `input_channels` as Python shows it (`'a'` / `['a', 'b']`).
fn raw_input_repr(c: &crate::low_level::Channels) -> String {
    match c {
        crate::low_level::Channels::One(c) => py_str_repr(c),
        crate::low_level::Channels::Many(cs) => format!("[{}]", cs.iter().map(|c| py_str_repr(c)).collect::<Vec<_>>().join(", ")),
    }
}

/// `GraphRecursionError` with upstream's message.
fn recursion_error(limit: i64) -> Fail {
    fail(
        "GraphRecursionError",
        create_error_message(
            &format!("Recursion limit of {limit} reached without hitting a stop condition. You can increase the limit by setting the `recursion_limit` config key."),
            ErrorCode::GraphRecursionLimit,
        ),
    )
}

async fn joined(h: JoinHandle<Result<(), Fail>>) -> Result<(), Fail> {
    h.await.unwrap_or_else(|e| Err(fail("RuntimeError", format!("checkpoint save failed: {e}"))))
}

/// Bytes a JSON-ish value occupies in msgpack (for storage metrics).
pub fn msgpack_len(state: &[(String, CVal)]) -> usize {
    ser(&Named(state)).len()
}

// ------------------------------------------------------------------------------ state API

/// A task in a state snapshot (`types.PregelTask`).
#[derive(Clone, Debug)]
pub struct SnapshotTask {
    pub id: String,
    pub name: String,
    pub path: String,
    /// `repr` of the error it raised, if any.
    pub error: Option<String>,
    pub interrupts: Vec<V>,
    /// A subgraph task: its namespace, or (with `subgraphs=true`) its own snapshot.
    pub state: Option<TaskState>,
    /// The task's output when it finished (writes to stream keys).
    pub result: Option<Vec<(String, Value)>>,
}

#[derive(Clone, Debug)]
pub enum TaskState {
    Ns(String),
    Snapshot(Box<StateSnapshot>),
}

/// `StateSnapshot`: a thread's state at a checkpoint.
#[derive(Clone, Debug, Default)]
pub struct StateSnapshot {
    pub values: Vec<(String, CVal)>,
    pub next: Vec<String>,
    pub checkpoint_id: Option<String>,
    pub checkpoint_ns: String,
    pub metadata: Option<Value>,
    pub parent_checkpoint_id: Option<String>,
    pub tasks: Vec<SnapshotTask>,
    pub interrupts: Vec<V>,
    /// `StateSnapshot.created_at`: the checkpoint's timestamp (ISO 8601), `None` without one.
    pub created_at: Option<String>,
}

impl StateSnapshot {
    /// `StateSnapshot.values` as upstream shows it: the channels as a dict, or for an entrypoint
    /// graph its bare value (`None` before it returns), not `{"__end__": value}`.
    pub fn values_json(&self) -> Value {
        crate::stream::state_json(&self.values)
    }
}

impl Event {
    /// The `updates` stream payload upstream emits for this event: `{node: update}` (a task's or
    /// entrypoint's return value bare, not `{"__return__": …}` / `{"__end__": …}`), or
    /// `{"__interrupt__": [...]}`. `None` for other events.
    pub fn updates_json(&self) -> Option<Value> {
        match self {
            Event::Updates { node, writes, .. } => {
                let mut m = serde_json::Map::new();
                m.insert(node.clone(), writes.as_ref().map_or(Value::Null, |w| crate::stream::updates_json(w)));
                Some(Value::Object(m))
            }
            Event::Interrupt(ints) => {
                Some(json!({ INTERRUPT: ints.iter().map(|x| (**x).clone()).collect::<Vec<_>>() }))
            }
            _ => None,
        }
    }

    /// The `values` stream payload upstream emits: the state dict, or an entrypoint's bare value.
    pub fn values_json(&self) -> Option<Value> {
        match self {
            Event::Values { state, .. } => Some(crate::stream::state_json(state)),
            _ => None,
        }
    }
}

/// One update of `bulk_update_state` (`StateUpdate`).
#[derive(Clone, Debug, Default)]
pub struct StateUpdate {
    /// `None` with `as_node = END` clears the pending tasks' work.
    pub values: Option<NodeOut>,
    pub as_node: Option<String>,
    /// The task id the update's writes are stored under (`StateUpdate.task_id`); default: the
    /// id the checkpoint's next task of that node would have, else `_update_task_id`.
    pub task_id: Option<String>,
    /// With `as_node = "__copy__"`: the updates applied on top of the copy, as one more
    /// superstep (upstream `values=[(values, as_node), …]`); each reuses the task id the copy's
    /// next task of that node would have.
    pub copy_updates: Vec<StateUpdate>,
}

/// `as_node="__copy__"`: copy the checkpoint as a sibling (`source="fork"`).
pub const COPY: &str = "__copy__";

impl Loop {
    /// `_prepare_state_snapshot`.
    async fn snapshot(&mut self, recurse: bool, live: bool) -> Result<StateSnapshot, Fail> {
        if let Some(e) = self.load_err.take() {
            return Err(e);
        }
        if self.parent_id.is_none() {
            // nothing saved: an empty snapshot
            return Ok(StateSnapshot { checkpoint_ns: self.ns.clone(), ..Default::default() });
        }
        self.step = self.meta.get("step").and_then(Value::as_i64).unwrap_or(-1) + 1;
        self.stop = self.step + 2;
        self.updated = None;
        let mut tasks = self.prepare_tasks();
        let null_writes: Vec<(String, CVal)> =
            self.pending.iter().filter(|(t, _, _)| t == NULL_TASK_ID).map(|(_, c, v)| (c.clone(), v.clone())).collect();
        let saved_versions = self.ckpt.versions.clone();
        if !null_writes.is_empty() {
            let _ = self.apply_writes_versioned(vec![(String::new(), INPUT.into(), Vec::new(), null_writes)], false);
        }
        let statuses = task_statuses(&self.pending);
        if live {
            for (tid, (out, _, _)) in &statuses {
                if let Some(t) = tasks.get_mut(tid) {
                    t.writes.extend(out.iter().cloned());
                }
            }
            let with_writes: Vec<TaskWrites> = tasks
                .values()
                .filter(|t| !t.writes.is_empty())
                .map(|t| {
                    (t.path.clone(), t.name.clone(), t.triggers.clone(), t.writes.clone())
                })
                .collect();
            if !with_writes.is_empty() {
                let _ = self.apply_writes_versioned(with_writes, false);
            }
        }
        self.ckpt.versions = saved_versions;
        let mut out_tasks = Vec::new();
        for t in tasks.values() {
            let (output, interrupts, error) = statuses.get(&t.id).cloned().unwrap_or_default();
            let finished = !output.is_empty();
            let result = finished.then(|| {
                fold_writes(output.iter().filter(|(c, _)| self.g.stream_keys.contains(c)))
            });
            let state = match &t.node.subgraph {
                Some((sg, mode)) => {
                    let ns = format!("{}{NS_END}{}", self.task_ns(&t.name), t.id);
                    let ns = if *mode == SubCheckpointer::Own { strip_task_ids(&ns) } else { ns };
                    if recurse {
                        let saver = if *mode == SubCheckpointer::Off { Saver::null() } else { self.saver.clone() };
                        let snap = Box::pin(state_at(sg, &saver, &self.thread, &ns, None, true)).await?;
                        Some(TaskState::Snapshot(Box::new(snap)))
                    } else {
                        Some(TaskState::Ns(ns))
                    }
                }
                None => match &t.node.subgraph_protocol {
                    // a graph the node runs elsewhere (`RemoteGraph`): its own `get_state`
                    Some(p) => {
                        let ns = format!("{}{NS_END}{}", self.task_ns(&t.name), t.id);
                        if recurse {
                            Some(TaskState::Snapshot(Box::new(p.get_state(self.thread.clone(), ns.clone()).await?)))
                        } else {
                            Some(TaskState::Ns(ns))
                        }
                    }
                    None => None,
                },
            };
            // `live`: only interrupts still waiting for an answer
            let interrupts = if live && finished { Vec::new() } else { interrupts };
            out_tasks.push(SnapshotTask {
                id: t.id.clone(),
                name: t.name.clone(),
                path: t.path.clone(),
                error,
                interrupts,
                state,
                result: if finished { result } else { None },
            });
        }
        Ok(StateSnapshot {
            values: self.read_state(),
            next: tasks.values().filter(|t| t.writes.is_empty()).map(|t| t.name.clone()).collect(),
            checkpoint_id: Some(self.ckpt.id.clone()),
            checkpoint_ns: self.ns.clone(),
            metadata: Some(self.meta.clone()),
            parent_checkpoint_id: self.loaded_parent.clone(),
            interrupts: out_tasks.iter().flat_map(|t| t.interrupts.clone()).collect(),
            tasks: out_tasks,
            created_at: Some(self.ckpt.ts.text()).filter(|t| !t.is_empty()),
        })
    }

    /// `apply_writes`, optionally without bumping versions (snapshots read, never store).
    fn apply_writes_versioned(&mut self, tasks: Vec<TaskWrites>, _bump: bool) -> Result<BTreeSet<String>, Fail> {
        self.apply_writes(tasks)
    }

    /// `_infer_as_node`: the node that ran last, if that is unambiguous.
    fn infer_as_node(&self) -> Option<String> {
        let user: Vec<&String> = self.g.nodes.keys().filter(|n| *n != START).collect();
        if self.g.nodes.len() == 1 {
            return self.g.nodes.keys().next().cloned();
        }
        let seen = &delta::seen_without_bumps(&self.ckpt.seen);
        if !seen.values().any(|s| s.values().any(|v| *v > 0)) {
            return self.g.nodes.contains_key(START).then(|| START.to_string());
        }
        let _ = user;
        let mut last: Vec<(Version, String)> = seen
            .iter()
            .filter(|(n, _)| self.g.nodes.contains_key(n.as_str()))
            .flat_map(|(n, s)| s.values().map(move |v| (*v, n.clone())))
            .collect();
        last.sort();
        match last.len() {
            0 => None,
            1 => Some(last[0].1.clone()),
            k if last[k - 1].0 != last[k - 2].0 => Some(last[k - 1].1.clone()),
            _ => None,
        }
    }

    /// The writes `as_node`'s writers make for `values` (`flat_writers.invoke(values)`).
    async fn update_writes(&self, node: &Arc<Node>, values: NodeOut, fresh: &HashMap<String, Chan>) -> Result<Vec<(String, CVal)>, Fail> {
        let mut writes = Vec::new();
        if node.is_start {
            let NodeOut::Update(u) = values else {
                return Err(fail("InvalidUpdateError", "START takes a state update"));
            };
            writes.extend(u.into_iter().filter(|(k, _)| self.keys.input.contains(k)));
        } else {
            node_out_writes(values, &self.keys, &mut writes)?;
        }
        match writer_tail(node, writes, fresh).await {
            Outcome::Done(w) => Ok(w),
            Outcome::Failed(e, _) => Err(e),
            Outcome::Interrupted(..) => {
                Err(fail("InvalidUpdateError", "interrupt during update_state"))
            }
        }
    }

    fn fresh_channels(&self) -> HashMap<String, Chan> {
        let mut m: HashMap<String, Chan> =
            self.g.state.keys().filter_map(|k| self.channels.get(k).map(|c| (k.clone(), c.clone()))).collect();
        // managed values as this step's tasks see them (upstream `local_read` includes them)
        for (k, mv) in &self.g.managed {
            let v = mv.value(self.step, self.stop).to_value();
            m.insert(k.clone(), Chan::from_checkpoint(&crate::channels::Channel::LastValue, Some(&v)));
        }
        m
    }

    /// Store the current checkpoint as the update's result (`create_checkpoint` + `put`).
    async fn put_update(&mut self, source: &str, step: i64, updated: Option<Vec<String>>, parent: Option<String>) -> Result<String, Fail> {
        let plan = self.delta_update_plan(parent.is_none());
        // `parents=saved.metadata.get("parents", {})`: a subgraph's update keeps its ancestors
        let parents = if parent.is_some() {
            self.meta.get("parents").cloned().unwrap_or(json!({}))
        } else {
            json!({})
        };
        self.meta = json!({"source": source, "step": step, "parents": parents});
        self.stamp_meta();
        self.ckpt.id = new_ckpt_id(step);
        self.ckpt.ts = Ts::now();
        self.ckpt.updated = updated;
        self.parent_id = parent;
        self.delta_apply_update_plan(plan);
        self.save();
        self.flush().await?;
        Ok(self.ckpt.id.clone())
    }

    /// One superstep of `bulk_update_state`.
    async fn update_superstep(&mut self, updates: Vec<StateUpdate>, is_first: bool) -> Result<String, Fail> {
        if let Some(e) = self.load_err.take() {
            return Err(e);
        }
        let saved = self.parent_id.clone();
        // `_store_or_fork_delta_writes`: an update's writes are kept as pending writes of the
        // checkpoint it builds on, unless the thread already moved past an addressed checkpoint
        let store_writes = match &saved {
            None => false,
            Some(id) => {
                !(is_first
                    && self.addressed
                    && self.saver.latest(&self.thread, &self.ns).await?.is_some_and(|l| &l.ckpt.id != id))
            }
        };
        let step = if saved.is_some() { self.meta.get("step").and_then(Value::as_i64).unwrap_or(-1) } else { -1 };
        // `fork_pending`: delta channels the new checkpoint must snapshot (the base's pending
        // writes belong to a child; an update on a superseded checkpoint stores no writes)
        let mut fork: BTreeSet<String> = if is_first {
            delta::with_pending(&self.g.chan_specs, self.pending.iter().map(|(_, c, _)| c.as_str()))
        } else {
            BTreeSet::new()
        };
        let forks_writes = saved.is_some() && !store_writes;
        let first = updates.first().cloned().ok_or_else(|| fail("ValueError", "No updates provided"))?;
        if first.as_node.as_deref() == Some(COPY) {
            return self.copy_checkpoint(updates).await;
        }
        // clear: as END with no values runs the pending tasks' saved writes and stops
        if first.values.is_none() && first.as_node.as_deref() == Some(END) {
            if updates.len() > 1 {
                return Err(fail("InvalidUpdateError", "Cannot apply multiple updates when clearing state"));
            }
            let mut updated = BTreeSet::new();
            if saved.is_some() {
                self.step = step + 1;
                self.stop = step + 3;
                self.updated = None;
                let mut tasks = self.prepare_tasks();
                let null_writes: Vec<(String, CVal)> =
                    self.pending.iter().filter(|(t, _, _)| t == NULL_TASK_ID).map(|(_, c, v)| (c.clone(), v.clone())).collect();
                if !null_writes.is_empty() {
                    updated.extend(self.apply_writes(vec![(String::new(), INPUT.into(), Vec::new(), null_writes)])?);
                }
                for (tid, (out, _, _)) in task_statuses(&self.pending) {
                    if let Some(t) = tasks.get_mut(&tid) {
                        t.writes.extend(out);
                    }
                }
                let tw: Vec<TaskWrites> = tasks.values().map(|t| {
                        (t.path.clone(), t.name.clone(), t.triggers.clone(), t.writes.clone())
                    }).collect();
                updated.extend(self.apply_writes(tw)?);
            }
            self.step = step + 1;
            self.delta.update_args = Some((updated, fork));
            return self.put_update("update", step + 1, None, saved).await;
        }
        // as input: apply to START as a new run's input would be
        if first.as_node.as_deref() == Some(INPUT) {
            if updates.len() > 1 {
                return Err(fail("InvalidUpdateError", "Cannot apply multiple updates when updating as input"));
            }
            let value = match first.values {
                Some(NodeOut::Update(u)) => {
                    Value::Object(u.into_iter().map(|(k, v)| (k, v.to_value())).collect())
                }
                _ => {
                    return Err(fail("InvalidUpdateError", format!("Received no input writes for {START}")));
                }
            };
            let input_writes = vec![(START.into(), CVal::json(value))];
            if store_writes {
                let tid = task_id(&uuid_bytes(&self.ckpt.id), &[INPUT]);
                self.store_update_writes(&tid, &input_writes, "").await?;
            } else if forks_writes {
                fork.extend(delta::with_pending(&self.g.chan_specs, input_writes.iter().map(|(c, _)| c.as_str())));
            }
            fork.extend(delta::overwritten(&self.g.chan_specs, input_writes.iter().map(|(c, v)| (c, v))));
            let updated = self.apply_writes(vec![(String::new(), INPUT.into(), Vec::new(), input_writes)])?;
            self.delta.update_args = Some((updated, fork));
            let next_step = if saved.is_some() { step + 1 } else { -1 };
            return self.put_update("input", next_step, None, saved).await;
        }
        // as nodes: each update runs that node's writers as a task of one superstep
        let mut valid: Vec<(String, NodeOut, Option<String>)> = Vec::new();
        if updates.len() == 1 {
            let as_node = match first.as_node.clone() {
                Some(n) => Some(n),
                None => self.infer_as_node(),
            }
            .ok_or_else(|| fail("InvalidUpdateError", "Ambiguous update, specify as_node"))?;
            if !self.g.nodes.contains_key(&as_node) {
                return Err(fail("InvalidUpdateError", format!("Node {as_node} does not exist")));
            }
            valid.push((as_node, first.values.unwrap_or(NodeOut::Update(Vec::new())), first.task_id.clone()));
        } else {
            for u in updates {
                let as_node = u.as_node.ok_or_else(|| {
                    fail("InvalidUpdateError", "as_node is required when applying multiple updates")
                })?;
                if !self.g.nodes.contains_key(&as_node) {
                    return Err(fail("InvalidUpdateError", format!("Node {as_node} does not exist")));
                }
                valid.push((as_node, u.values.unwrap_or(NodeOut::Update(Vec::new())), u.task_id));
            }
        }
        // reuse the task ids the saved checkpoint's next tasks would have, so their results
        // show in the history; otherwise `_update_task_id`
        let mut prepared: HashMap<String, std::collections::VecDeque<String>> = HashMap::default();
        if saved.is_some() {
            let cur = self.step;
            self.step = step + 1;
            for t in self.prepare_tasks().into_values() {
                prepared.entry(t.name).or_default().push_back(t.id);
            }
            self.step = cur;
        }
        let cid = uuid_bytes(&self.ckpt.id);
        let fresh = self.fresh_channels();
        let mut run: Vec<TaskWrites> = Vec::new();
        let mut ids: Vec<String> = Vec::new();
        for (i, (as_node, values, given)) in valid.into_iter().enumerate() {
            let node = self.g.nodes[as_node.as_str()].clone();
            let writes = self.update_writes(&node, values, &fresh).await?;
            let tid = given.or_else(|| prepared.get_mut(&as_node).and_then(|q| q.pop_front())).unwrap_or_else(|| {
                if i == 0 { task_id(&cid, &[INTERRUPT]) } else { task_id(&cid, &[INTERRUPT, ":", &i.to_string()]) }
            });
            ids.push(tid);
            run.push((format!("~{INTERRUPT}, {i:010}"), as_node, vec![INTERRUPT.into()], writes));
        }
        // (upstream filters `PUSH`, a task-path marker no write uses as its channel: all go)
        let all = || run.iter().flat_map(|(_, _, _, w)| w.iter());
        let updated: BTreeSet<String> = all().filter(|(c, _)| c != PUSH).map(|(c, _)| c.clone()).collect();
        fork.extend(delta::overwritten(&self.g.chan_specs, all().map(|(c, v)| (c, v))));
        if store_writes {
            for (tid, (path, _, _, w)) in ids.iter().zip(&run) {
                self.store_update_writes(tid, w, path).await?;
            }
        } else if forks_writes {
            fork.extend(delta::with_pending(&self.g.chan_specs, all().map(|(c, _)| c.as_str())));
        }
        self.delta.update_args = Some((updated, fork));
        self.apply_writes(run)?;
        self.step = step + 1;
        self.put_update("update", step + 1, None, saved).await
    }

    /// `as_node="__copy__"`: store the checkpoint again under a new id, as a child of its parent
    /// (`source="fork"`, step + 1, same values, versions and delta counters), then apply the
    /// copy's updates as the next superstep.
    async fn copy_checkpoint(&mut self, updates: Vec<StateUpdate>) -> Result<String, Fail> {
        if updates.len() > 1 {
            return Err(fail("InvalidUpdateError", "Cannot copy checkpoint with multiple updates"));
        }
        if self.parent_id.is_none() {
            return Err(fail("InvalidUpdateError", "Cannot copy a non-existent checkpoint"));
        }
        let step = self.meta.get("step").and_then(Value::as_i64).unwrap_or(-1);
        let mut meta = json!({"source": "fork", "step": step + 1, "parents": self.meta.get("parents").cloned().unwrap_or(json!({}))});
        if let Some(c) = self.meta.get(delta::COUNTERS_KEY) {
            meta[delta::COUNTERS_KEY] = c.clone();
        }
        self.meta = meta;
        self.stamp_meta();
        self.ckpt.id = new_ckpt_id(step);
        self.ckpt.ts = Ts::now();
        self.ckpt.updated = None;
        // the stored values as they are: no snapshot blob is written again
        let saved_id = self.parent_id.clone().unwrap_or_default();
        let values: Vec<(String, CVal)> = match self.saver.get(&self.thread, &self.ns, &saved_id).await? {
            Some(l) => l.values.iter().map(|(k, v)| (k.clone(), json_to_cval(v))).collect(),
            None => Vec::new(),
        };
        let (ck, meta, parent) = (self.ckpt.clone(), self.meta.clone(), self.loaded_parent.clone());
        self.saver.put(&self.thread, &self.ns, &ck, &meta, &values, &[], parent.as_deref()).await?;
        let id = ck.id.clone();
        let then = updates.into_iter().next().map(|u| u.copy_updates).unwrap_or_default();
        if then.is_empty() {
            return Ok(id);
        }
        let opts = RunOpts { checkpoint_id: Some(id), metadata: self.run_meta.as_deref().cloned(), metadata_merge: self.meta_merge, ..Default::default() };
        let mut lp = Loop::new(self.g.clone(), self.saver.clone(), &self.thread, &self.ns, &opts, None).await;
        Box::pin(lp.update_superstep(then, false)).await
    }

    async fn store_update_writes(&self, tid: &str, writes: &[(String, CVal)], path: &str) -> Result<(), Fail> {
        if !writes.is_empty() {
            self.saver.put_writes(&self.thread, &self.ns, &self.ckpt.id, tid, writes, path).await?;
        }
        Ok(())
    }

    /// `task_path_str(task.path)` of a task of this step ("" for the null task).
    fn task_path(&self, task_id: &str) -> String {
        self.tasks.get(task_id).map(|t| t.path.clone()).unwrap_or_default()
    }
}

/// Per task id: (output writes, interrupts, error repr) from stored pending writes
/// (`read_task_statuses`).
type TaskStatus = (Vec<(String, CVal)>, Vec<V>, Option<String>);
fn task_statuses(pending: &[(String, String, CVal)]) -> HashMap<String, TaskStatus> {
    let mut out: HashMap<String, TaskStatus> = HashMap::default();
    for (t, c, v) in pending {
        if t == NULL_TASK_ID {
            continue;
        }
        let e = out.entry(t.clone()).or_default();
        match c.as_str() {
            INTERRUPT => e.1.extend(v.elements().unwrap_or_else(|| {
                    vec![v.as_one().cloned().map(Arc::new).unwrap_or_default()]
                })),
            ERROR => {
                if e.2.is_none() {
                    e.2 = v.as_one().and_then(Value::as_str).map(String::from);
                }
            }
            ERROR_SOURCE_NODE | RESUME => {}
            _ => e.0.push((c.clone(), v.clone())),
        }
    }
    out
}

async fn state_at(g: &Arc<Graph>, saver: &Saver, thread: &str, ns: &str, checkpoint_id: Option<&str>, subgraphs: bool) -> Result<StateSnapshot, Fail> {
    let opts = RunOpts { checkpoint_id: checkpoint_id.map(String::from), ..Default::default() };
    let mut lp = Loop::new(g.clone(), saver.clone(), thread, ns, &opts, None).await;
    lp.snapshot(subgraphs, checkpoint_id.is_none()).await
}

/// `get_state(config, subgraphs=…)`: the latest checkpoint (live), or the given one. A
/// checkpointer failure, or a [`SubgraphProtocol`] node's failing `get_state`
/// (`subgraphs=true`), is returned, as upstream raises it.
pub async fn get_state(g: &Arc<Graph>, saver: &Saver, thread: &str, checkpoint_id: Option<&str>, subgraphs: bool) -> Result<StateSnapshot, Fail> {
    state_at(g, saver, thread, "", checkpoint_id, subgraphs).await
}

/// `get_state_history(config, filter=…, before=…, limit=…)`: newest first; a checkpointer
/// failure is returned (see [`crate::checkpoint::is_transient`]).
pub async fn get_state_history(
    g: &Arc<Graph>,
    saver: &Saver,
    thread: &str,
    filter: Option<&serde_json::Map<String, Value>>,
    before: Option<&str>,
    limit: Option<usize>,
) -> Result<Vec<StateSnapshot>, Fail> {
    let mut out = Vec::new();
    for l in saver.list(thread, "", filter, before, limit).await? {
        let opts = RunOpts { checkpoint_id: Some(l.ckpt.id.clone()), ..Default::default() };
        let mut lp = Loop::new_from(g.clone(), saver.clone(), thread, "", &opts, None, Some(l)).await;
        out.push(lp.snapshot(false, false).await?);
    }
    Ok(out)
}

/// `bulk_update_state(config, supersteps)`: each superstep's updates as one step; returns the
/// last new checkpoint id.
pub async fn bulk_update_state(
    g: &Arc<Graph>,
    saver: &Saver,
    thread: &str,
    checkpoint_id: Option<&str>,
    supersteps: Vec<Vec<StateUpdate>>,
) -> Result<String, Fail> {
    bulk_update_state_with(g, saver, thread, checkpoint_id, supersteps, None, MetadataMerge::Saver).await
}

/// [`bulk_update_state`] recording `metadata` on the first superstep's checkpoint (as
/// [`RunOpts::metadata`], merged as `merge` says). Each later superstep runs, as upstream's, with
/// the config the previous `put` returned: its metadata is the thread and checkpoint ids, which
/// the library savers' merge leaves out (`EXCLUDED_METADATA_KEYS`) and the server's keeps.
pub async fn bulk_update_state_with(
    g: &Arc<Graph>,
    saver: &Saver,
    thread: &str,
    checkpoint_id: Option<&str>,
    supersteps: Vec<Vec<StateUpdate>>,
    metadata: Option<serde_json::Map<String, Value>>,
    merge: MetadataMerge,
) -> Result<String, Fail> {
    if supersteps.is_empty() {
        return Err(fail("ValueError", "No supersteps provided"));
    }
    if supersteps.iter().any(Vec::is_empty) {
        return Err(fail("ValueError", "No updates provided"));
    }
    bulk_update_state_ns(g, saver, thread, "", checkpoint_id, supersteps, metadata, merge).await
}

/// [`bulk_update_state_with`] on the checkpoint namespace `checkpoint_ns` (`""`: the graph
/// itself): upstream's `update_state(config)` with `config["configurable"]["checkpoint_ns"]`
/// set updates that subgraph's state (`_subgraph_for_namespace(..., for_update=True)`), e.g. to
/// fork inside a subgraph. An unknown namespace is `ValueError: Subgraph … not found`.
pub async fn bulk_update_state_ns(
    g: &Arc<Graph>,
    saver: &Saver,
    thread: &str,
    checkpoint_ns: &str,
    checkpoint_id: Option<&str>,
    supersteps: Vec<Vec<StateUpdate>>,
    metadata: Option<serde_json::Map<String, Value>>,
    merge: MetadataMerge,
) -> Result<String, Fail> {
    if supersteps.is_empty() {
        return Err(fail("ValueError", "No supersteps provided"));
    }
    if supersteps.iter().any(Vec::is_empty) {
        return Err(fail("ValueError", "No updates provided"));
    }
    let g = if checkpoint_ns.is_empty() {
        g.clone()
    } else {
        let recast = recast_ns(checkpoint_ns);
        match get_subgraphs(g, Some(&recast), true).into_iter().next() {
            Some((_, sg)) => sg,
            None => return Err(fail("ValueError", format!("Subgraph {recast} not found"))),
        }
    };
    let mut at: Option<String> = checkpoint_id.map(String::from);
    let mut metadata = metadata;
    let mut last = String::new();
    for (i, updates) in supersteps.into_iter().enumerate() {
        let opts = RunOpts { checkpoint_id: at.clone(), metadata, metadata_merge: merge, ..Default::default() };
        let mut lp = Loop::new(g.clone(), saver.clone(), thread, checkpoint_ns, &opts, None).await;
        last = lp.update_superstep(updates, i == 0).await?;
        metadata = Some(serde_json::Map::from_iter([("thread_id".into(), json!(thread)), ("checkpoint_id".into(), json!(last))]));
        at = Some(last.clone());
    }
    Ok(last)
}

/// `update_state(config, values, as_node=…)` with `config` naming a checkpoint namespace: a
/// subgraph's state (see [`bulk_update_state_ns`]).
pub async fn update_state_ns(
    g: &Arc<Graph>,
    saver: &Saver,
    thread: &str,
    checkpoint_ns: &str,
    checkpoint_id: Option<&str>,
    values: Option<NodeOut>,
    as_node: Option<&str>,
) -> Result<String, Fail> {
    let u = StateUpdate { values, as_node: as_node.map(String::from), ..Default::default() };
    bulk_update_state_ns(g, saver, thread, checkpoint_ns, checkpoint_id, vec![vec![u]], None, MetadataMerge::Saver).await
}

/// `update_state(config, values, as_node=…)`.
pub async fn update_state(
    g: &Arc<Graph>,
    saver: &Saver,
    thread: &str,
    checkpoint_id: Option<&str>,
    values: Option<NodeOut>,
    as_node: Option<&str>,
) -> Result<String, Fail> {
    bulk_update_state(g, saver, thread, checkpoint_id, vec![vec![StateUpdate { values, as_node: as_node.map(String::from), ..Default::default() }]]).await
}

/// `map_task_result_writes`: one value per channel, repeated writes as `{"$writes": [...]}`.
fn fold_writes<'a>(writes: impl Iterator<Item = &'a (String, CVal)>) -> Vec<(String, Value)> {
    let mut r: Vec<(String, Value)> = Vec::new();
    for (c, v) in writes {
        match r.iter_mut().find(|(k, _)| k == c) {
            Some((_, existing)) => {
                let mut list = match existing.get("$writes") {
                    Some(Value::Array(a)) => a.clone(),
                    _ => vec![existing.clone()],
                };
                list.push(v.to_value());
                *existing = json!({ "$writes": list });
            }
            None => r.push((c.clone(), v.to_value())),
        }
    }
    r
}

/// A task call's path (`(PUSH, parent path, idx, True)`).
fn is_call_path(path: &str) -> bool {
    path.starts_with("~__pregel_push") && path.ends_with(", True")
}

impl Loop {
    /// `accept_push` for a task call: the call's task, answered from its saved result if it
    /// finished before, else started on the executor.
    fn accept_call(
        &mut self,
        req: crate::func::CallReq,
        set: &mut tokio::task::JoinSet<(String, Outcome)>,
        waiters: &mut HashMap<String, Vec<tokio::sync::oneshot::Sender<Result<V, Fail>>>>,
        fresh: &Arc<HashMap<String, Chan>>,
        sink: &mut (dyn FnMut(Event) + Send),
    ) {
        let name = req.def.name.clone();
        let tns = self.task_ns(&name);
        let step = self.step.to_string();
        let idx = format!("{:010}", req.idx);
        let id = task_id(&uuid_bytes(&self.ckpt.id), &[&tns, &step, &name, PUSH, &req.parent_path, &idx]);
        if let Some(w) = waiters.get_mut(&id) {
            w.push(req.reply);
            return;
        }
        if let Some(t) = self.tasks.get(&id)
            && !t.writes.is_empty()
        {
            let _ = req.reply.send(call_result(&t.writes));
            return;
        }
        let mut task = Task {
            resume: self.task_resume(&id, &format!("{tns}{NS_END}{id}")),
            path: format!("~{PUSH}, {}, {idx}, True", req.parent_path),
            id: id.clone(),
            name: name.clone(),
            triggers: vec![PUSH.into()],
            input: TaskInput::Arg(Arc::new(req.input)),
            writes: Vec::new(),
            node: req.def.node(),
            read_state: None,
            timeout: None,
        };
        // what the caller streamed before the call comes first
        self.drain(sink);
        if self.stream.tasks() {
            sink(Event::Task(Box::new(TaskEvent {
                step: self.step,
                id: id.clone(),
                name: name.clone(),
                // `call.input`: (args, kwargs)
                input: match &task.input {
                    TaskInput::Arg(a) => json!([[(**a).clone()], {}]),
                    _ => Value::Null,
                },
                triggers: task.triggers.clone(),
            })));
        }
        // `_reapply_writes_to_succeeded_nodes`: a call that finished before keeps its result
        if !self.is_replaying
            && let Some((out, _, _)) = task_statuses(&self.pending).remove(&id)
            && !out.is_empty()
        {
            task.writes = out;
        }
        if !task.writes.is_empty() {
            let r = call_result(&task.writes);
            self.tasks.insert(id, task);
            let _ = req.reply.send(r);
            return;
        }
        // `match_cached_writes` after `accept_push`: a cached call answers from the cache
        if let (Some(cache), Some((ns, key, _))) = (self.g.cache.clone(), self.cache_key(&task))
            && let Some(w) = cache.get(&ns, &key)
        {
            task.writes = w.clone();
            self.tasks.insert(id.clone(), task);
            self.put_writes(&id, w.clone(), true, sink);
            let _ = req.reply.send(call_result(&w));
            return;
        }
        let tr = self.task_run(&task, fresh, None);
        self.tasks.insert(id.clone(), task);
        waiters.insert(id.clone(), vec![req.reply]);
        set.spawn(async move { (id, run_task_gated(tr).await) });
    }

    /// A task call ended: save its writes, answer its callers. Its failure is theirs to
    /// handle, not the step's (`SKIP_RERAISE_SET`).
    fn finish_call(
        &mut self,
        id: &str,
        out: Outcome,
        waiters: Vec<tokio::sync::oneshot::Sender<Result<V, Fail>>>,
        sink: &mut (dyn FnMut(Event) + Send),
    ) {
        self.drain(sink);
        let result = match out {
            Outcome::Done(writes) => {
                self.tasks[id].writes = writes.clone();
                if let (Some(cache), Some((ns, key, ttl))) = (self.g.cache.clone(), self.cache_key(&self.tasks[id])) {
                    cache.set(&ns, &key, writes.clone(), ttl);
                }
                self.put_writes(id, writes.clone(), false, sink);
                call_result(&writes)
            }
            Outcome::Interrupted(ints, partial) => {
                let mut w = vec![(
                    INTERRUPT.to_string(),
                    CVal::json(Value::Array(ints.iter().map(|x| (**x).clone()).collect())),
                )];
                w.extend(partial.iter().filter(|(c, _)| c == RESUME).cloned());
                self.tasks[id].writes = partial;
                self.put_writes(id, w, false, sink);
                Err(Fail::Interrupt(ints))
            }
            Outcome::Failed(e, partial) => {
                let mut w = partial;
                w.push((ERROR.into(), CVal::json(Value::String(e.repr()))));
                self.tasks[id].writes = w.clone();
                self.put_writes(id, w, false, sink);
                Err(e)
            }
        };
        for tx in waiters {
            let _ = tx.send(result.clone());
        }
    }
}

/// A finished call's result from its writes: its `RETURN` value, else its error, else `None`.
fn call_result(writes: &[(String, CVal)]) -> Result<V, Fail> {
    if let Some((_, v)) = writes.iter().find(|(c, _)| c == RETURN) {
        return Ok(Arc::new(v.to_value()));
    }
    if let Some((_, v)) = writes.iter().find(|(c, _)| c == ERROR) {
        let repr = v.as_one().and_then(Value::as_str).unwrap_or_default().to_string();
        let kind = repr.split('(').next().unwrap_or("Exception").to_string();
        return Err(Fail::Py(intern_kind(&kind), crate::run_stream::error_str_from_repr(&repr)));
    }
    Ok(Arc::new(Value::Null))
}

// ------------------------------------------------------------------------------ get_graph

/// An edge `get_graph` found: (source, target, conditional, label).
pub(crate) type SimEdge = (String, String, bool, Option<String>);

/// Python `str()` of a path-map key.
fn label_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Null => "None".into(),
        other => repr_value(other),
    }
}

/// `draw_graph`'s simulated run: tasks make their static writes (edges, joins, the declared
/// targets of branches and Commands, never node output), the loop finds the tasks those writes
/// trigger, and each trigger's sources become edges. Returns (edges, first tasks, deferred
/// nodes, sources of the last step).
pub(crate) async fn simulate_edges(g: &Arc<Graph>, limit: i64) -> Result<(Vec<SimEdge>, Vec<String>, BTreeSet<String>, Vec<String>), Fail> {
    type Trigger = (String, bool, Option<String>);
    let mut lp = Loop::new(g.clone(), Saver::null(), "", "", &RunOpts::default(), None).await;
    lp.step = -1;
    lp.stop = limit;
    let up = lp.apply_writes(vec![(String::new(), INPUT.into(), Vec::new(), vec![(START.into(), CVal::json(json!({})))])])?;
    lp.updated = Some(up);
    let mut tasks = lp.prepare_tasks();
    let start_tasks: Vec<String> = tasks.values().map(|t| t.name.clone()).collect();
    let mut edges: BTreeSet<SimEdge> = BTreeSet::new();
    let mut sources: IndexMap<String, BTreeSet<Trigger>> = IndexMap::new();
    let mut step_sources: IndexMap<String, BTreeSet<Trigger>> = IndexMap::new();
    let mut declared: HashMap<String, BTreeSet<Trigger>> = HashMap::default();
    let mut seen_static: HashSet<String> = HashSet::default();
    // trigger channel -> (source, conditional, label), kept in step with `sources`
    let mut trigger_to_sources: HashMap<String, BTreeSet<Trigger>> = HashMap::default();
    let deferred: BTreeSet<String> = g
        .chan_specs
        .iter()
        .filter(|(_, c)| matches!(c, crate::channels::Channel::LastValueAfterFinish))
        .filter_map(|(k, _)| k.splitn(3, ':').last().map(String::from))
        .collect();
    let mut step = -1;
    while step < limit {
        if tasks.is_empty() {
            break;
        }
        // run the writers: plain writes, then static (conditional) ones once per node
        let mut conditionals: HashMap<(String, String), Option<String>> = HashMap::default();
        let mut task_writes: IndexMap<String, Vec<(String, CVal)>> = IndexMap::new();
        for t in tasks.values() {
            let mut w: Vec<(String, CVal)> = Vec::new();
            for c in &t.node.branch_writes {
                w.push((c.clone(), CVal::json(Value::Null)));
            }
            for c in &t.node.join_writes {
                w.push((c.clone(), CVal::json(Value::String(t.name.clone()))));
            }
            if seen_static.insert(t.name.clone()) {
                let mut statics: Vec<(String, Option<String>)> = Vec::new();
                for b in &t.node.branches {
                    for (label, e) in b.ends.iter().flatten() {
                        statics.push((e.clone(), Some(label_str(label))));
                    }
                }
                for e in t.node.ends.iter().flatten() {
                    statics.push((e.clone(), None));
                }
                for (e, label) in statics {
                    if e == END {
                        edges.insert((t.name.clone(), END.into(), true, label));
                        continue;
                    }
                    let ch = format!("branch:to:{e}");
                    conditionals.insert((t.name.clone(), ch.clone()), label.clone());
                    declared.entry(t.name.clone()).or_default().insert((ch.clone(), true, label));
                    w.push((ch, CVal::json(Value::Null)));
                }
            }
            task_writes.insert(t.id.clone(), w);
        }
        step_sources = IndexMap::new();
        for t in tasks.values() {
            let mut te: BTreeSet<Trigger> = task_writes[&t.id]
                .iter()
                .map(|(c, v)| {
                    let key = (t.name.clone(), c.clone());
                    let cond = v.as_one().is_some_and(Value::is_null) && conditionals.contains_key(&key);
                    (c.clone(), cond, if cond { conditionals[&key].clone() } else { None })
                })
                .collect();
            te.extend(declared.get(&t.name).cloned().unwrap_or_default());
            step_sources.insert(t.name.clone(), te);
        }
        for (k, v) in &step_sources {
            if let Some(old) = sources.insert(k.clone(), v.clone()) {
                for (c, cond, label) in old {
                    if let Some(s) = trigger_to_sources.get_mut(&c) {
                        s.remove(&(k.clone(), cond, label));
                    }
                }
            }
            for (c, cond, label) in v {
                trigger_to_sources.entry(c.clone()).or_default().insert((k.clone(), *cond, label.clone()));
            }
        }
        // removals from `sources` reach the lookup table after this step (a snapshot per step)
        let mut removed: Vec<(String, String, bool, Option<String>)> = Vec::new();
        let tw: Vec<TaskWrites> = tasks
            .values()
            .map(|t| {
                (t.path.clone(), t.name.clone(), t.triggers.clone(), task_writes[&t.id].clone())
            })
            .collect();
        let up = lp.apply_writes(tw)?;
        lp.updated = Some(up);
        lp.step += 1;
        tasks = lp.prepare_tasks();
        for t in tasks.values() {
            let mut added = false;
            for trig in &t.triggers {
                let Some(found) = trigger_to_sources.get(trig) else { continue;
                };
                for (src, cond, label) in found {
                    edges.insert((src.clone(), t.name.clone(), *cond, label.clone()));
                    let key = (trig.clone(), *cond, label.clone());
                    if step_sources.get(src).is_some_and(|s| s.contains(&key)) {
                        added = true;
                    } else if let Some(s) = sources.get_mut(src)
                        && s.remove(&key)
                    {
                        removed.push((trig.clone(), src.clone(), *cond, label.clone()));
                    }
                }
            }
            if !added {
                for src in step_sources.keys() {
                    edges.insert((src.clone(), t.name.clone(), true, None));
                }
            }
        }
        for (trig, src, cond, label) in removed {
            if let Some(s) = trigger_to_sources.get_mut(&trig) {
                s.remove(&(src, cond, label));
            }
        }
        step += 1;
    }
    Ok((edges.into_iter().collect(), start_tasks, deferred, step_sources.keys().cloned().collect()))
}

/// `DeltaChannel` integration (`_loop.py`, `_checkpoint.py`, `main.py`).
impl Loop {
    /// `ensure_message_ids`: messages written to delta channels get stable ids before the writes
    /// are saved, kept pending or applied. Returns whether a write changed.
    fn ensure_message_ids(&self, writes: &mut [(String, CVal)]) -> bool {
        if !self.delta.active() {
            return false;
        }
        let mut changed = false;
        for (c, v) in writes.iter_mut() {
            let Some(Channel::Delta { messages, .. }) = self.g.chan_specs.get(c) else { continue;
            };
            // a message dict that cannot be a message fails here upstream; the reducer reports it
            if let Ok(Some(n)) = crate::channels::ensure_message_ids_value(v, *messages) {
                *v = n;
                changed = true;
            }
        }
        changed
    }

    /// [`crate::channels::assign_message_object_ids`] on writes to `add_messages` channels.
    fn assign_message_ids(&self, writes: &mut [(String, CVal)]) -> bool {
        let mut changed = false;
        for (c, v) in writes.iter_mut() {
            if self
                .g
                .chan_specs
                .get(c)
                .is_some_and(Channel::is_add_messages)
                && let Some(n) = crate::channels::assign_message_object_ids(v) {
                *v = n;
                changed = true;
            }
        }
        changed
    }

    fn is_delta(&self, c: &str) -> bool {
        self.g.chan_specs.get(c).is_some_and(Channel::is_delta)
    }

    /// `_first`'s delta setup: the writes stored on the loaded checkpoint, and the channels a
    /// branch from it must snapshot.
    fn delta_first(&mut self, is_resuming: bool) {
        if !self.delta.active() {
            return;
        }
        self.delta.stored = self
            .pending
            .iter()
            .filter(|(t, c, _)| t != NULL_TASK_ID && self.is_delta(c))
            .map(|(t, c, _)| (t.clone(), c.clone()))
            .collect();
        self.delta.exit_command.clear();
        // a resume that hands the loaded writes back to their tasks seals the rest after the tick
        let reapplies = is_resuming && !self.is_replaying;
        self.delta.resume_loaded = if reapplies {
            self.pending.iter().filter(|(t, _, _)| t != NULL_TASK_ID).cloned().collect()
        } else {
            Vec::new()
        };
        self.delta.reapplied.clear();
        self.delta.forced = if reapplies {
            BTreeSet::new()
        } else {
            delta::with_pending(&self.g.chan_specs, self.pending.iter().map(|(_, c, _)| c.as_str()))
        };
    }

    /// `after_tick` before the writes apply: an `Overwrite` forces a snapshot, as do loaded
    /// writes no task took back.
    fn delta_after_tick(&mut self) {
        if !self.delta.active() {
            return;
        }
        let ow = delta::overwritten(&self.g.chan_specs, self.tasks.values().flat_map(|t| t.writes.iter().map(|(c, v)| (c, v))));
        self.delta.forced.extend(ow);
        if !self.delta.resume_loaded.is_empty() {
            let loaded = std::mem::take(&mut self.delta.resume_loaded);
            let left = delta::with_pending(
                &self.g.chan_specs,
                loaded.iter().filter(|(t, _, _)| !self.delta.reapplied.contains(t)).map(|(_, c, _)| c.as_str()),
            );
            self.delta.forced.extend(left);
        }
    }

    /// Exit durability: keep this superstep's delta writes for the anchor checkpoint.
    fn delta_capture_exit(&mut self) {
        let Some(mut acc) = self.delta.exit_writes.take() else { return;
        };
        let first = self.delta.exit_first_step.is_none();
        if first {
            self.delta.exit_first_step = Some(self.step);
            for (c, v) in &self.delta.exit_command {
                acc.push((self.step, NULL_TASK_ID.into(), String::new(), c.clone(), v.clone()));
            }
        }
        for (t, c, v) in &self.pending {
            if !self.is_delta(c) {
                continue;
            }
            // the first tick's pending writes still hold those stored on the loaded checkpoint
            if first && (t == NULL_TASK_ID || self.delta.stored.contains(&(t.clone(), c.clone()))) {
                continue;
            }
            acc.push((self.step, t.clone(), self.task_path(t), c.clone(), v.clone()));
        }
        self.delta.exit_writes = Some(acc);
    }

    /// The cadence counters one superstep on (`_put_checkpoint`).
    fn delta_counters(&self) -> delta::Counters {
        if !self.delta.active() {
            return delta::Counters::default();
        }
        let prev = delta::counters_of(&self.meta);
        let upd = self.updated.clone().unwrap_or_default();
        delta::advance(&self.delta.names, &prev, &|k| upd.contains(k))
    }

    /// Choose the channels the checkpoint about to be stored snapshots, bump what needs it,
    /// reset their counters and record the rest in the metadata.
    fn delta_plan(&mut self, mut counters: delta::Counters, do_ckpt: bool) {
        if !self.delta.active() {
            self.delta.snap_now.clear();
            return;
        }
        let do_ckpt = do_ckpt && !self.saver.is_null();
        let mut snap = BTreeSet::new();
        if do_ckpt {
            snap = delta::to_snapshot(&self.g.chan_specs, &self.channels, &counters, &self.ckpt.versions);
            snap.extend(self.delta.forced.iter().cloned());
            let order: Vec<String> = self.channels.keys().cloned().collect();
            delta::bump(&mut self.ckpt, &self.prev_versions, order, &snap, &self.g.trigger_to_nodes);
            self.delta.forced.retain(|k| !snap.contains(k));
        }
        for k in &snap {
            counters.insert(k.clone(), (0, 0));
        }
        delta::set_counters(&mut self.meta, &counters);
        self.delta.snap_now = snap;
    }

    /// A snapshotted delta channel's blob (`_DeltaSnapshot(ch.get())`).
    fn delta_blob(&self, k: &str, c: &Chan) -> Option<CVal> {
        if !self.delta.snap_now.contains(k) {
            return None;
        }
        Some(CVal::json(json!({ DELTA_SNAPSHOT_KEY: c.get()?.to_value() })))
    }

    /// `_put_exit_delta_writes`: the delta writes of an exit-durability run that the final
    /// checkpoint does not snapshot go on the checkpoint the run started from (or on a stub
    /// root checkpoint, on a new thread), under synthetic task ids in superstep order.
    fn put_exit_delta_writes(&mut self) {
        let Some(acc) = self.delta.exit_writes.clone().filter(|a| !a.is_empty()) else { return;
        };
        if self.saver.is_null() {
            return;
        }
        // an addressed checkpoint may have children that read the writes stored on it
        if self.delta.has_persisted_parent && !self.delta.loaded_latest {
            self.delta.forced.extend(acc.iter().map(|w| w.3.clone()));
        }
        let counters = delta::counters_of(&self.meta);
        let mut snap = delta::to_snapshot(&self.g.chan_specs, &self.channels, &counters, &self.ckpt.versions);
        snap.extend(self.delta.forced.iter().cloned());
        let pending: Vec<_> = acc.into_iter().filter(|w| !snap.contains(&w.3)).collect();
        if pending.is_empty() {
            return;
        }
        let anchor = self.delta.initial_id.clone();
        let (saver, thread, ns) = (self.saver.clone(), self.thread.clone(), self.ns.clone());
        if !self.delta.has_persisted_parent {
            let stub = Ckpt::new(anchor.clone(), Ts::now());
            let (saver, thread, ns) = (saver.clone(), thread.clone(), ns.clone());
            let prev = self.put_chain.take();
            self.put_chain = Some(tokio::spawn(self.control.clone().tracked(async move {
                if let Some(p) = prev {
                    joined(p).await?;
                }
                saver.put(&thread, &ns, &stub, &json!({"step": -2}), &[], &[], None).await.map_err(Fail::from)
            })));
            self.parent_id = Some(anchor.clone());
        }
        let mut grouped: IndexMap<(String, String), Vec<(String, CVal)>> = IndexMap::new();
        for (step, tid, path, ch, v) in pending {
            let key = if tid == NULL_TASK_ID {
                (delta::exit_task_id(step, &tid), String::new())
            } else if Some(step) == self.delta.exit_first_step {
                (delta::exit_task_id(step, &tid), path)
            } else {
                (delta::exit_late_task_id(step, &tid), format!("~~{step:010}{path}"))
            };
            grouped.entry(key).or_default().push((ch, v));
        }
        for ((tid, path), w) in grouped {
            let (saver, thread, ns, anchor) = (saver.clone(), thread.clone(), ns.clone(), anchor.clone());
            let prev = self.put_chain.take();
            self.put_chain = Some(tokio::spawn(self.control.clone().tracked(async move {
                if let Some(p) = prev {
                    joined(p).await?;
                }
                saver.put_writes(&thread, &ns, &anchor, &tid, &w, &path).await.map_err(Fail::from)
            })));
        }
    }

    /// `create_checkpoint_plan_for_update_state_api` (before the metadata is replaced).
    fn delta_update_plan(&mut self, fresh: bool) -> Option<(BTreeSet<String>, Option<delta::Counters>)> {
        if !self.delta.active() {
            return None;
        }
        let (updated, fork) = self.delta.update_args.take().unwrap_or_default();
        if fresh {
            // a new thread snapshots every delta channel it wrote
            let snap = self
                .delta
                .names
                .iter()
                .filter(|k| {
                    self.channels.get(*k).is_some_and(Chan::is_available) && self.ckpt.versions.contains_key(*k)
                })
                .cloned()
                .collect();
            return Some((snap, None));
        }
        let mut c = delta::advance(&self.delta.names, &delta::counters_of(&self.meta), &|k| {
            updated.contains(k)
        });
        let mut snap = delta::to_snapshot(&self.g.chan_specs, &self.channels, &c, &self.ckpt.versions);
        snap.extend(fork);
        for k in &snap {
            c.insert(k.clone(), (0, 0));
        }
        Some((snap, Some(c)))
    }

    fn delta_apply_update_plan(&mut self, plan: Option<(BTreeSet<String>, Option<delta::Counters>)>) {
        let Some((snap, counters)) = plan else {
            self.delta.snap_now.clear();
            return;
        };
        let order: Vec<String> = self.channels.keys().cloned().collect();
        delta::bump(&mut self.ckpt, &self.prev_versions, order, &snap, &self.g.trigger_to_nodes);
        if let Some(c) = counters {
            delta::set_counters(&mut self.meta, &c);
        }
        self.delta.snap_now = snap;
    }
}

// ------------------------------------------------------------------------------ graph helpers

/// `get_subgraphs(namespace=…, recurse=…)`: `(namespace, graph)` of the subgraph nodes (local
/// compiled graphs; `checkpointer=False` subgraphs are not subgraphs upstream), in node order.
pub fn get_subgraphs(g: &Arc<Graph>, namespace: Option<&str>, recurse: bool) -> Vec<(String, Arc<Graph>)> {
    let mut out = Vec::new();
    for (name, node) in &g.nodes {
        if let Some(ns) = namespace
            && ns != name
            && !ns.starts_with(&format!("{name}{NS_SEP}"))
        {
            continue;
        }
        let Some((sg, mode)) = &node.subgraph else { continue;
        };
        if *mode == SubCheckpointer::Off {
            continue;
        }
        if namespace == Some(name.as_str()) {
            out.push((name.clone(), sg.clone()));
            return out;
        }
        if namespace.is_none() {
            out.push((name.clone(), sg.clone()));
        }
        if recurse {
            let child = namespace.map(|ns| &ns[name.len() + 1..]);
            for (n, s) in get_subgraphs(sg, child, recurse) {
                out.push((format!("{name}{NS_SEP}{n}"), s));
            }
        }
    }
    out
}

/// `clear_cache(nodes=None)`: drop the cached writes of these nodes (default: all).
pub fn clear_cache(g: &Arc<Graph>, nodes: Option<&[String]>) -> Result<(), Fail> {
    let cache = g.cache.as_ref().ok_or_else(|| {
        fail("ValueError", "No cache is set for this graph. Cannot clear cache.")
    })?;
    let nodes = nodes.filter(|n| !n.is_empty()); // `nodes or self.nodes.keys()`
    let ns: Vec<String> = g
        .nodes
        .keys()
        .filter(|n| nodes.is_none_or(|ns| ns.contains(*n)))
        .map(|n| format!("__pregel_ns_writes:{n}"))
        .collect();
    cache.clear(Some(&ns));
    Ok(())
}

/// `compiled.nodes[name].invoke(input)`: run one node of a compiled graph on its own (e.g. to
/// unit-test it) and return what upstream's `PregelNode.invoke` returns: the node's output — its
/// update dict, or for a `Command` the facade's `Command` marker. The input dict goes to the node
/// as given (no channel reads); no checkpointer, store or
/// stream is attached, so `interrupt` fails as outside a run.
pub async fn invoke_node(g: &Arc<Graph>, name: &str, input: Value, context: Option<Value>) -> Result<Value, Fail> {
    let node = g.nodes.get(name).filter(|n| !n.is_start).ok_or_else(|| fail("KeyError", format!("'{name}'")))?;
    let Some(f) = node.func.clone() else { return Ok(Value::Null);
    };
    // the input goes to the node as given (upstream calls the bound runnable with it)
    let state: Vec<(String, CVal)> = match &input {
        Value::Object(m) => m.iter().map(|(k, v)| (k.clone(), json_to_cval(v))).collect(),
        _ => Vec::new(),
    };
    let info = TaskInfo { node: name.to_string(), attempt: 1, ..Default::default() };
    let ctx = NodeCtx::new(Arc::new(info), Vec::new(), Arc::new(Mutex::new(None)), context.map(Arc::new), Arc::new(RunControl::default()), None);
    let out = f(NodeInput::State(Arc::new(state)), ctx).await?;
    fn json_of(o: NodeOut) -> Value {
        match o {
            NodeOut::Update(u) => {
                Value::Object(u.into_iter().map(|(k, v)| (k, v.to_value())).collect())
            }
            NodeOut::Command(_) => command_marker(),
            NodeOut::Many(items) => Value::Array(items.into_iter().map(json_of).collect()),
            NodeOut::Value(v) => v,
        }
    }
    Ok(json_of(out))
}

/// `GraphOutput`: what `invoke(..., version="v2")` returns: the final output and the interrupts
/// raised.
#[derive(Clone, Debug, Default)]
pub struct GraphOutput {
    /// The last `values` chunk of the output channels (a dict, or an entrypoint's bare value).
    pub value: Value,
    /// Every interrupt the `values` chunks carried, in order.
    pub interrupts: Vec<V>,
}

/// `invoke(input, config, version="v2")`: run to the end and return [`GraphOutput`]. The output
/// is the graph's output channels unless [`RunOpts::output_keys`] says otherwise.
pub async fn invoke_v2(g: &Arc<Graph>, saver: &Saver, thread: &str, input: Input, opts: &RunOpts) -> Result<GraphOutput, Fail> {
    let o = RunOpts {
        stream: StreamCfg::new(&[StreamMode::Values]),
        output_keys: opts.output_keys.clone().or_else(|| g.raw_io.is_none().then(|| g.output_keys.clone())),
        ..opts.clone()
    };
    let mut out = GraphOutput { value: Value::Null, interrupts: Vec::new() };
    invoke(g, saver, thread, input, &o, &mut |e| {
        if let Event::Values { state, interrupts } = e {
            out.value = crate::stream::state_json(&state);
            out.interrupts.extend(interrupts.unwrap_or_default());
        }
    })
    .await?;
    Ok(out)
}
