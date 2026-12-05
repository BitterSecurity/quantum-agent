//! Values, errors and constants shared by the whole crate. Channel values, versions and the
//! stored-write channel names belong to the checkpoint crate and are re-exported here.

use serde::Serialize;
use serde::ser::{SerializeMap, Serializer};

pub use quantum_agent_checkpoint::pycompat::{py_str_repr, py_type, truthy};
pub use quantum_agent_checkpoint::value::{CVal, ERROR, INTERRUPT, RESUME, TASKS, V, Version, next_version};
/// Writes of one task, in order: (channel, value).
pub type Writes = Vec<(String, CVal)>;
/// A task as `apply_writes` sees it: (path, name, triggers, writes).
pub(crate) type TaskWrites = (String, String, Vec<String>, Writes);
pub const START: &str = "__start__";
pub const END: &str = "__end__";
/// The one channel of a graph whose state is a single value (`StateGraph(Annotated[list, …])`).
pub const ROOT: &str = "__root__";
pub const NO_WRITES: &str = "__no_writes__";
pub const INPUT: &str = "__input__";
pub const OVERWRITE: &str = "__overwrite__";
pub const REMOVE_ALL_MESSAGES: &str = "__remove_all__";
/// `Command.PARENT`.
pub const PARENT: &str = "__parent__";
pub const NS_SEP: &str = "|";
pub const NS_END: &str = ":";
pub const NULL_TASK_ID: &str = "00000000-0000-0000-0000-000000000000";
pub(crate) const PULL: &str = "__pregel_pull";
pub(crate) const PUSH: &str = "__pregel_push";
pub(crate) const RETURN: &str = "__return__";
pub(crate) const ERROR_SOURCE_NODE: &str = "__error_source_node__";

// ------------------------------------------------------------------------------ values

pub(crate) struct Named<'a>(pub(crate) &'a [(String, CVal)]);
impl Serialize for Named<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut m = s.serialize_map(Some(self.0.len()))?;
        for (k, v) in self.0 {
            m.serialize_entry(k, v)?;
        }
        m.end()
    }
}

// ------------------------------------------------------------------------------ errors

/// A Python exception (`kind`, message) or a graph interrupt (its interrupt values).
#[derive(Clone, Debug)]
pub enum Fail {
    Py(&'static str, String),
    Interrupt(Vec<V>),
    /// `ParentCommand`: a `Command(graph=PARENT)` travelling up to the task whose namespace is `graph`.
    Parent(Box<ParentCommand>),
}

/// A command for an enclosing graph's task (`errors.ParentCommand`).
#[derive(Clone, Debug)]
pub struct ParentCommand {
    pub cmd: crate::graph::Command,
    /// Target task namespace; `PARENT` until the child's task rewrites it.
    pub graph: String,
}

pub fn fail(kind: &'static str, msg: impl Into<String>) -> Fail {
    Fail::Py(kind, msg.into())
}

impl From<quantum_agent_checkpoint::value::Error> for Fail {
    fn from(e: quantum_agent_checkpoint::value::Error) -> Self {
        let (kind, message) = e.into_parts();
        Fail::Py(kind, message)
    }
}

/// `errors.ErrorCode`: the troubleshooting guide an error message links to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ErrorCode {
    GraphRecursionLimit,
    InvalidConcurrentGraphUpdate,
    InvalidGraphNodeReturnValue,
    MultipleSubgraphs,
    InvalidChatHistory,
}

impl ErrorCode {
    /// The enum value (`ErrorCode.X.value`).
    pub fn as_str(&self) -> &'static str {
        match self {
            ErrorCode::GraphRecursionLimit => "GRAPH_RECURSION_LIMIT",
            ErrorCode::InvalidConcurrentGraphUpdate => "INVALID_CONCURRENT_GRAPH_UPDATE",
            ErrorCode::InvalidGraphNodeReturnValue => "INVALID_GRAPH_NODE_RETURN_VALUE",
            ErrorCode::MultipleSubgraphs => "MULTIPLE_SUBGRAPHS",
            ErrorCode::InvalidChatHistory => "INVALID_CHAT_HISTORY",
        }
    }
    /// Every code, in declaration order (`list(ErrorCode)`).
    pub fn all() -> [ErrorCode; 5] {
        use ErrorCode::*;
        [
            GraphRecursionLimit,
            InvalidConcurrentGraphUpdate,
            InvalidGraphNodeReturnValue,
            MultipleSubgraphs,
            InvalidChatHistory,
        ]
    }
}

/// `errors.create_error_message`: the message plus its troubleshooting link.
pub fn create_error_message(message: &str, code: ErrorCode) -> String {
    format!(
        "{message}\nFor troubleshooting, visit: https://docs.langchain.com/oss/python/langgraph/errors/{}",
        code.as_str()
    )
}

/// An exception kind as a `&'static str` (each distinct name is stored once).
pub fn intern_kind(name: &str) -> &'static str {
    static KINDS: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut g = KINDS.lock().unwrap();
    if let Some(k) = g.iter().find(|k| **k == name) {
        return k;
    }
    let k: &'static str = Box::leak(name.to_string().into_boxed_str());
    g.push(k);
    k
}

impl Fail {
    /// A checkpointer or store failure worth retrying
    /// ([`quantum_agent_checkpoint::base::is_transient`]).
    pub fn is_transient(&self) -> bool {
        match self {
            Fail::Py(kind, message) => quantum_agent_checkpoint::base::is_transient(
                &quantum_agent_checkpoint::value::Error::new(kind, message.clone()),
            ),
            Fail::Interrupt(_) | Fail::Parent(_) => false,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Fail::Py(k, _) => k,
            Fail::Interrupt(_) => "GraphInterrupt",
            Fail::Parent(_) => "ParentCommand",
        }
    }
    /// `repr(exc)`, as the facade records an error write.
    /// `str(exception)`: the message (`GraphDrained`: "Graph drained: `<reason>`", the reason
    /// being this failure's message).
    pub fn str_py(&self) -> String {
        match self {
            Fail::Py("GraphDrained", reason) => format!("Graph drained: {reason}"),
            Fail::Py(_, m) => m.clone(),
            Fail::Interrupt(_) | Fail::Parent(_) => String::new(),
        }
    }

    pub fn repr(&self) -> String {
        match self {
            Fail::Py(k @ "GraphDrained", _) => format!("{k}({})", py_str_repr(&self.str_py())),
            Fail::Py(k, m) => format!("{k}({})", py_str_repr(m)),
            Fail::Interrupt(_) => "GraphInterrupt()".into(),
            Fail::Parent(_) => "ParentCommand()".into(),
        }
    }
}

/// `KeyError(key)`; `repr()` shows the key quoted, as Python does.
pub fn key_error(k: &str) -> Fail {
    fail("KeyError", k)
}
