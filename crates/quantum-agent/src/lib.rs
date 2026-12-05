//! QuantumAgent: a Rust port of [LangGraph](https://github.com/langchain-ai/langgraph) 1.2.24
//! (MIT) with a dynamic core that keeps the Python semantics. Modules sit at upstream's import
//! paths: `langgraph.graph` is [`graph`], `langgraph.types` is [`types`], and so on.
//!
//! - [`graph::StateGraph`] builds a graph from async node functions and path functions.
//! - [`pregel::invoke`] runs one invocation on a thread of a [`checkpoint::base::Saver`] and
//!   streams [`pregel::Event`]s.
//! - Checkpointers: in-memory here; SQLite and Postgres in the `quantum-agent-checkpoint-sqlite`
//!   and `quantum-agent-checkpoint-postgres` crates.
//! - [`prelude`] holds the names most graphs use.

#![deny(unsafe_code)]

mod internal;

pub(crate) use internal::{base, delta, draw_ascii, low_level, run_stream};
#[cfg(feature = "remote")]
pub(crate) use internal::{base::*, graph::*, pregel::*};

pub mod channels;
pub use internal::chat_stream;
pub mod constants;
pub mod draw;
pub mod errors;
pub mod func;
pub mod graph;
pub use internal::malloc;
pub mod managed;
pub mod pregel;
pub mod prelude;
pub mod runtime;
pub mod stream;
pub mod typed;
pub mod types;

/// `langgraph.checkpoint`: checkpointers (`quantum-agent-checkpoint`).
pub mod checkpoint {
    pub(crate) use quantum_agent_checkpoint::__private::merge_scalar_metadata;
    pub(crate) use quantum_agent_checkpoint::base::id::*;
    pub(crate) use quantum_agent_checkpoint::base::*;
    pub(crate) use quantum_agent_checkpoint::serde::*;
    pub(crate) use quantum_agent_checkpoint::value::{CVal, V, Version, json_to_cval};
    pub use quantum_agent_checkpoint::{base, memory, serde, time, value};
}

/// `langgraph.store`: the long-term memory store.
pub mod store {
    pub(crate) use quantum_agent_checkpoint::store::base::*;
    pub use quantum_agent_checkpoint::store::{base, memory};
}

/// `langgraph.cache`: the node cache.
pub mod cache {
    pub(crate) use quantum_agent_checkpoint::cache::base::*;
    #[cfg(feature = "redis")]
    pub use quantum_agent_checkpoint::cache::redis;
    pub use quantum_agent_checkpoint::cache::{base, memory};
}

/// Python-compatible formatting and comparison: the strings and equality upstream produces.
pub mod pycompat {
    pub use crate::internal::graph::{py_eq, py_isinstance, repr_value};
    pub use quantum_agent_checkpoint::pycompat::*;
}

pub use indexmap;

/// The upstream LangGraph (Python) release this crate ports; reported where upstream reports
/// its installed `langgraph` version.
pub const UPSTREAM_VERSION: &str = "1.2.24";

#[doc(hidden)]
pub mod __private {
    pub use crate::internal::channels::convert_message;
    pub use crate::internal::stream::ModelStreaming;
}
