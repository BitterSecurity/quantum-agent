//! Data models (`langgraph_sdk/schema.py`).
//!
//! Upstream's response models are `TypedDict`s: plain dicts that are never validated. The
//! response types here are *views*: typed fields read leniently from the server JSON (a missing
//! or mistyped field gets its default) plus `raw`, the JSON as received. Serializing a view
//! writes `raw`, so nothing the server sent (extra keys, `null` vs. absent) is lost.
//! Request-side enums serialize to the wire strings of upstream's `Literal`s.

use indexmap::IndexMap;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

fn field<T: DeserializeOwned + Default>(raw: &Value, key: &str) -> T {
    raw.get(key).and_then(|v| T::deserialize(v).ok()).unwrap_or_default()
}

macro_rules! json_view {
    ($(#[$m:meta])* $name:ident { $( $(#[$fm:meta])* $f:ident : $t:ty = $key:literal ),* $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Debug, Default, PartialEq)]
        pub struct $name {
            $( $(#[$fm])* pub $f: $t, )*
            /// The JSON object as the server sent it.
            pub raw: Value,
        }

        impl $name {
            /// Read a view from JSON (lenient: bad fields get defaults).
            pub fn from_value(raw: Value) -> Self {
                $name { $( $f: field(&raw, $key), )* raw }
            }
        }

        impl From<Value> for $name {
            fn from(v: Value) -> Self {
                Self::from_value(v)
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                Ok(Self::from_value(Value::deserialize(d)?))
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                self.raw.serialize(s)
            }
        }
    };
}

macro_rules! wire_enum {
    ($(#[$m:meta])* $name:ident { $( $(#[$vm:meta])* $v:ident = $s:literal ),* $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub enum $name {
            $( $(#[$vm])* #[serde(rename = $s)] $v, )*
        }

        impl $name {
            /// The wire string.
            pub fn as_str(self) -> &'static str {
                match self { $( $name::$v => $s, )* }
            }

            /// Parse a wire string.
            pub fn parse(s: &str) -> Option<Self> {
                match s { $( $s => Some($name::$v), )* _ => None }
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.as_str())
            }
        }
    };
}

// ------------------------------------------------------------------------------ literals

wire_enum!(
    /// `RunStatus`.
    RunStatus { Pending = "pending", Running = "running", Error = "error", Success = "success", Timeout = "timeout", Interrupted = "interrupted" }
);
wire_enum!(
    /// `ThreadStatus`.
    ThreadStatus { Idle = "idle", Busy = "busy", Interrupted = "interrupted", Error = "error" }
);
wire_enum!(
    /// `ThreadStreamMode` (`threads.join_stream`).
    ThreadStreamMode { RunModes = "run_modes", Lifecycle = "lifecycle", StateUpdate = "state_update" }
);
wire_enum!(
    /// `StreamMode`.
    StreamMode {
        Values = "values", Messages = "messages", Updates = "updates", Events = "events", Tasks = "tasks",
        Checkpoints = "checkpoints", Debug = "debug", Custom = "custom", MessagesTuple = "messages-tuple",
        Tools = "tools", Lifecycle = "lifecycle",
    }
);
wire_enum!(
    /// `DisconnectMode`.
    DisconnectMode { Cancel = "cancel", Continue = "continue" }
);
wire_enum!(
    /// `MultitaskStrategy`.
    MultitaskStrategy { Reject = "reject", Interrupt = "interrupt", Rollback = "rollback", Enqueue = "enqueue" }
);
wire_enum!(
    /// `OnConflictBehavior` (`if_exists=`).
    OnConflictBehavior { Raise = "raise", DoNothing = "do_nothing" }
);
wire_enum!(
    /// `OnCompletionBehavior`.
    OnCompletionBehavior { Delete = "delete", Keep = "keep" }
);
wire_enum!(
    /// `Durability`.
    Durability { Sync = "sync", Async = "async", Exit = "exit" }
);
wire_enum!(
    /// `IfNotExists`.
    IfNotExists { Create = "create", Reject = "reject" }
);
wire_enum!(
    /// `PruneStrategy`.
    PruneStrategy { Delete = "delete", KeepLatest = "keep_latest" }
);
wire_enum!(
    /// `CancelAction`.
    CancelAction { Interrupt = "interrupt", Rollback = "rollback" }
);
wire_enum!(
    /// `BulkCancelRunsStatus`.
    BulkCancelRunsStatus { Pending = "pending", Running = "running", All = "all" }
);
wire_enum!(
    /// `AssistantSortBy`.
    AssistantSortBy { AssistantId = "assistant_id", GraphId = "graph_id", Name = "name", CreatedAt = "created_at", UpdatedAt = "updated_at" }
);
wire_enum!(
    /// `ThreadSortBy`.
    ThreadSortBy { ThreadId = "thread_id", Status = "status", CreatedAt = "created_at", UpdatedAt = "updated_at", StateUpdatedAt = "state_updated_at" }
);
wire_enum!(
    /// `CronSortBy`.
    CronSortBy {
        CronId = "cron_id", AssistantId = "assistant_id", ThreadId = "thread_id", CreatedAt = "created_at",
        UpdatedAt = "updated_at", NextRunDate = "next_run_date", EndTime = "end_time",
    }
);
wire_enum!(
    /// `SortOrder`.
    SortOrder { Asc = "asc", Desc = "desc" }
);

/// `stream_mode=`: one mode (sent as a string) or a list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamModes {
    One(StreamMode),
    Many(Vec<StreamMode>),
}

impl StreamModes {
    pub fn to_value(&self) -> Value {
        match self {
            StreamModes::One(m) => Value::String(m.as_str().into()),
            StreamModes::Many(ms) => Value::Array(ms.iter().map(|m| Value::String(m.as_str().into())).collect()),
        }
    }

    /// The modes as a list.
    pub fn modes(&self) -> Vec<StreamMode> {
        match self {
            StreamModes::One(m) => vec![*m],
            StreamModes::Many(ms) => ms.clone(),
        }
    }
}

impl Serialize for StreamModes {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.to_value().serialize(s)
    }
}

impl From<StreamMode> for StreamModes {
    fn from(m: StreamMode) -> Self {
        StreamModes::One(m)
    }
}

impl From<Vec<StreamMode>> for StreamModes {
    fn from(m: Vec<StreamMode>) -> Self {
        StreamModes::Many(m)
    }
}

impl<const N: usize> From<[StreamMode; N]> for StreamModes {
    fn from(m: [StreamMode; N]) -> Self {
        StreamModes::Many(m.to_vec())
    }
}

/// `interrupt_before=` / `interrupt_after=`: `"*"` (`All`) or node names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Interrupts {
    All,
    Nodes(Vec<String>),
}

impl Interrupts {
    pub fn nodes<I: IntoIterator<Item = S>, S: Into<String>>(nodes: I) -> Self {
        Interrupts::Nodes(nodes.into_iter().map(Into::into).collect())
    }
    pub fn to_value(&self) -> Value {
        match self {
            Interrupts::All => Value::String("*".into()),
            Interrupts::Nodes(n) => Value::Array(n.iter().cloned().map(Value::String).collect()),
        }
    }
}

impl Serialize for Interrupts {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.to_value().serialize(s)
    }
}

/// `LangSmithTracing` (`langsmith_tracer` in run payloads).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LangSmithTracing {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub example_id: Option<String>,
}

/// Upstream `Send(node, input)` in a `Command`'s `goto` (renamed: `Send` is a Rust trait).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SendNode {
    pub node: String,
    pub input: Option<Value>,
}

/// `Command(goto=…, update=…, resume=…)` for a run; unset fields are not sent.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Command {
    /// A node name, a [`SendNode`], or a list of them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub goto: Option<Value>,
    /// A dict, or a list of `(key, value)` pairs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub update: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume: Option<Value>,
}

impl Command {
    /// `Command(resume=value)`.
    pub fn resume(v: impl Into<Value>) -> Self {
        Command { resume: Some(v.into()), ..Default::default() }
    }
    /// `Command(update=value)`.
    pub fn update(v: impl Into<Value>) -> Self {
        Command { update: Some(v.into()), ..Default::default() }
    }
    /// `Command(goto=value)`.
    pub fn goto(v: impl Into<Value>) -> Self {
        Command { goto: Some(v.into()), ..Default::default() }
    }
    /// The payload upstream sends: only the fields that are not `None`.
    pub fn to_value(&self) -> Value {
        let mut m = Map::new();
        for (k, v) in [("goto", &self.goto), ("update", &self.update), ("resume", &self.resume)] {
            if let Some(v) = v
                && !v.is_null()
            {
                m.insert(k.into(), v.clone());
            }
        }
        Value::Object(m)
    }
}

/// `ttl=` for threads: seconds (sent as `{"ttl": n, "strategy": "delete"}`) or a full dict.
#[derive(Clone, Debug, PartialEq)]
pub enum Ttl {
    Minutes(f64),
    Raw(Value),
}

impl Ttl {
    pub(crate) fn to_value(&self) -> Value {
        match self {
            Ttl::Minutes(n) => serde_json::json!({"ttl": num(*n), "strategy": "delete"}),
            Ttl::Raw(v) => v.clone(),
        }
    }
}

/// A float that is an integer serializes as an integer (Python passes ints through).
pub(crate) fn num(n: f64) -> Value {
    if n.fract() == 0.0 && n.abs() < 9.0e15 { Value::from(n as i64) } else { Value::from(n) }
}

/// `index=` of `store.put_item`: `False` (do not index) or the fields to index.
#[derive(Clone, Debug, PartialEq)]
pub enum StoreIndex {
    Disabled,
    Fields(Vec<String>),
}

impl StoreIndex {
    pub(crate) fn to_value(&self) -> Value {
        match self {
            StoreIndex::Disabled => Value::Bool(false),
            StoreIndex::Fields(f) => Value::Array(f.iter().cloned().map(Value::String).collect()),
        }
    }
}

// ------------------------------------------------------------------------------ views

json_view!(
    /// `Checkpoint`: a checkpoint's address.
    Checkpoint {
        thread_id: String = "thread_id",
        checkpoint_ns: String = "checkpoint_ns",
        checkpoint_id: Option<String> = "checkpoint_id",
        checkpoint_map: Option<Map<String, Value>> = "checkpoint_map",
    }
);

json_view!(
    /// `GraphSchema`.
    GraphSchema {
        graph_id: String = "graph_id",
        input_schema: Option<Value> = "input_schema",
        output_schema: Option<Value> = "output_schema",
        state_schema: Option<Value> = "state_schema",
        config_schema: Option<Value> = "config_schema",
        context_schema: Option<Value> = "context_schema",
    }
);

/// `Subgraphs`: namespace → schema.
pub type Subgraphs = IndexMap<String, GraphSchema>;

json_view!(
    /// `Assistant` (also `AssistantVersion`, which has no `updated_at`).
    Assistant {
        assistant_id: String = "assistant_id",
        graph_id: String = "graph_id",
        config: Value = "config",
        context: Value = "context",
        created_at: String = "created_at",
        updated_at: Option<String> = "updated_at",
        metadata: Value = "metadata",
        version: i64 = "version",
        name: String = "name",
        description: Option<String> = "description",
    }
);

/// `AssistantVersion`.
pub type AssistantVersion = Assistant;

/// `AssistantsSearchResponse` (`search(response_format="object")`).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct AssistantsSearchResponse {
    pub assistants: Vec<Assistant>,
    /// `X-Pagination-Next` response header.
    pub next: Option<String>,
}

/// What `assistants.search` returns: a list, or the paginated object.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum AssistantsSearch {
    Array(Vec<Assistant>),
    Object(AssistantsSearchResponse),
}

impl AssistantsSearch {
    /// The assistants, whichever the format.
    pub fn assistants(&self) -> &[Assistant] {
        match self {
            AssistantsSearch::Array(a) => a,
            AssistantsSearch::Object(o) => &o.assistants,
        }
    }
}

json_view!(
    /// `Interrupt`.
    Interrupt {
        value: Value = "value",
        id: String = "id",
        response_schema: Option<Value> = "response_schema",
    }
);

json_view!(
    /// `Thread`.
    Thread {
        thread_id: String = "thread_id",
        created_at: String = "created_at",
        updated_at: String = "updated_at",
        metadata: Value = "metadata",
        status: Option<ThreadStatus> = "status",
        values: Value = "values",
        interrupts: IndexMap<String, Vec<Interrupt>> = "interrupts",
        extracted: Option<Map<String, Value>> = "extracted",
    }
);

json_view!(
    /// `ThreadTask`: a task of a thread state.
    ThreadTask {
        id: String = "id",
        name: String = "name",
        error: Option<String> = "error",
        interrupts: Vec<Interrupt> = "interrupts",
        checkpoint: Option<Checkpoint> = "checkpoint",
        state: Option<Box<ThreadState>> = "state",
        result: Option<Value> = "result",
    }
);

json_view!(
    /// `ThreadState`.
    ThreadState {
        values: Value = "values",
        next: Vec<String> = "next",
        checkpoint: Checkpoint = "checkpoint",
        metadata: Value = "metadata",
        created_at: Option<String> = "created_at",
        parent_checkpoint: Option<Checkpoint> = "parent_checkpoint",
        tasks: Vec<ThreadTask> = "tasks",
        interrupts: Vec<Interrupt> = "interrupts",
    }
);

json_view!(
    /// `ThreadUpdateStateResponse`.
    ThreadUpdateStateResponse { checkpoint: Checkpoint = "checkpoint" }
);

json_view!(
    /// `Run`.
    Run {
        run_id: String = "run_id",
        thread_id: String = "thread_id",
        assistant_id: String = "assistant_id",
        created_at: String = "created_at",
        updated_at: String = "updated_at",
        status: Option<RunStatus> = "status",
        metadata: Value = "metadata",
        multitask_strategy: Option<MultitaskStrategy> = "multitask_strategy",
        cancel_reason: Option<String> = "cancel_reason",
    }
);

json_view!(
    /// `Cron`.
    Cron {
        cron_id: String = "cron_id",
        assistant_id: String = "assistant_id",
        thread_id: Option<String> = "thread_id",
        on_run_completed: Option<OnCompletionBehavior> = "on_run_completed",
        end_time: Option<String> = "end_time",
        schedule: String = "schedule",
        timezone: Option<String> = "timezone",
        created_at: String = "created_at",
        updated_at: String = "updated_at",
        payload: Value = "payload",
        user_id: Option<String> = "user_id",
        next_run_date: Option<String> = "next_run_date",
        metadata: Value = "metadata",
        enabled: bool = "enabled",
    }
);

json_view!(
    /// `Item` / `SearchItem` (`score` is set by semantic search).
    Item {
        namespace: Vec<String> = "namespace",
        key: String = "key",
        value: Value = "value",
        created_at: String = "created_at",
        updated_at: String = "updated_at",
        score: Option<f64> = "score",
    }
);

/// `SearchItem`.
pub type SearchItem = Item;

json_view!(
    /// `SearchItemsResponse`.
    SearchItemsResponse { items: Vec<Item> = "items" }
);

json_view!(
    /// `ListNamespaceResponse`.
    ListNamespaceResponse { namespaces: Vec<Vec<String>> = "namespaces" }
);

/// `RunCreateMetadata`: parsed from a run response's `Content-Location`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunCreateMetadata {
    pub run_id: String,
    pub thread_id: Option<String>,
}

/// `StreamPartV2` (`runs.stream(version="v2")`): `{type, ns, data, interrupts}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamPartV2 {
    /// The mode (`values`, `updates`, `messages/partial`, `metadata`, …).
    #[serde(rename = "type")]
    pub kind: String,
    pub ns: Vec<String>,
    pub data: Value,
    /// For `values` parts: the `__interrupt__` entries popped out of `data`.
    pub interrupts: Value,
}

impl StreamPartV2 {
    /// `_sse_to_v2_dict`: `None` for `end`.
    pub fn from_sse(event: &str, data: Value) -> Option<Self> {
        if event == "end" {
            return None;
        }
        let mut parts = event.split('|');
        let kind = parts.next().unwrap_or_default().to_string();
        let ns: Vec<String> = parts.map(String::from).collect();
        let mut data = data;
        let interrupts = match (&*kind, &mut data) {
            ("values", Value::Object(m)) => m.shift_remove("__interrupt__").unwrap_or(Value::Array(Vec::new())),
            _ => Value::Array(Vec::new()),
        };
        Some(StreamPartV2 { kind, ns, data, interrupts })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn view_keeps_raw_and_reads_leniently() {
        let raw = json!({"thread_id": "t", "status": "weird", "metadata": null, "extra": 1});
        let t = Thread::from_value(raw.clone());
        assert_eq!(t.thread_id, "t");
        assert_eq!(t.status, None);
        assert_eq!(serde_json::to_value(&t).unwrap(), raw);
    }

    #[test]
    fn nested_views() {
        let s = ThreadState::from_value(json!({
            "values": {"a": 1}, "next": ["n"],
            "checkpoint": {"thread_id": "t", "checkpoint_ns": "", "checkpoint_id": "c"},
            "tasks": [{"id": "x", "name": "n", "interrupts": [{"value": 1, "id": "i"}], "state": {"values": {}, "next": []}}],
        }));
        assert_eq!(s.checkpoint.checkpoint_id.as_deref(), Some("c"));
        assert_eq!(s.tasks[0].interrupts[0].id, "i");
        assert!(s.tasks[0].state.is_some());
    }

    #[test]
    fn v2_parts() {
        let p = StreamPartV2::from_sse("values|sub:1", json!({"a": 1, "__interrupt__": [{"id": "i"}]})).unwrap();
        assert_eq!(p.ns, vec!["sub:1"]);
        assert_eq!(p.data, json!({"a": 1}));
        assert_eq!(p.interrupts, json!([{"id": "i"}]));
        assert!(StreamPartV2::from_sse("end", Value::Null).is_none());
        let p = StreamPartV2::from_sse("updates", json!({"__interrupt__": []})).unwrap();
        assert_eq!(p.data, json!({"__interrupt__": []}));
    }

    #[test]
    fn command_drops_unset() {
        let c = Command { resume: Some(json!("x")), update: Some(Value::Null), goto: None };
        assert_eq!(c.to_value(), json!({"resume": "x"}));
    }
}
