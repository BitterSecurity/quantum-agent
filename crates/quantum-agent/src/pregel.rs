//! `langgraph.pregel`: running a compiled graph, reading and updating its state, and the
//! low-level [`Pregel`] graph.

pub use crate::internal::base::Writes;
/// A run's input. `Input::Resume(value)` is upstream's `Command(resume=value)`; the other
/// fields of a `Command` input go in [`RunOpts::command`] (see
/// [`types::Command`](crate::types::Command)).
#[doc(inline)]
pub use crate::internal::pregel::Input;
#[cfg(feature = "remote")]
pub use crate::internal::pregel::remote;
pub(crate) use crate::internal::pregel::*;
pub use crate::internal::pregel::{
    CheckpointConfig, Event, MetadataMerge, RunCommand, RunOpts, bulk_update_state,
    bulk_update_state_ns, bulk_update_state_with, checkpoint_config, clear_cache, command_marker,
    get_state, get_state_history, get_subgraphs, invoke, invoke_node, invoke_v2, is_command_value,
    is_tool_call_list, msgpack_len, parent_ns, recast_ns, update_state, update_state_ns,
};
pub use main::{NodeBuilder, Pregel};

/// `langgraph.pregel.main`: the low-level [`Pregel`] graph built from channels and
/// [`NodeBuilder`]s.
pub mod main {
    pub use crate::internal::low_level::{
        Bound, Channels, NodeBuilder, Pregel, RawIo, WriteEntry, invoke,
    };
}
