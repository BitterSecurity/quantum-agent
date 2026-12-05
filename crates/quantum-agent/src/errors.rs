//! `langgraph.errors`: the graph error [`Fail`] and its kinds, `ParentCommand`, error codes.

pub use crate::internal::base::{
    ErrorCode, Fail, ParentCommand, create_error_message, fail, intern_kind, key_error,
};
pub use crate::internal::graph::NodeError;

/// The last line of a Python traceback: `Kind: message`, or `Kind` alone without a message.
///
/// ```
/// use quantum_agent::errors::fail;
///
/// assert_eq!(fail("KeyError", "'city'").to_string(), "KeyError: 'city'");
/// let e: Box<dyn std::error::Error> = fail("ValueError", "").into();
/// assert_eq!(e.to_string(), "ValueError");
/// ```
impl std::fmt::Display for Fail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Fail::Py(kind, m) if m.is_empty() => f.write_str(kind),
            Fail::Py(kind, m) => write!(f, "{kind}: {m}"),
            Fail::Interrupt(v) => write!(f, "GraphInterrupt: {} interrupt(s)", v.len()),
            Fail::Parent(p) => write!(f, "ParentCommand for graph {:?}", p.graph),
        }
    }
}

impl std::error::Error for Fail {}
