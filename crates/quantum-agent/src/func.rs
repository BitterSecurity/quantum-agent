//! `langgraph.func`: the functional API, [`entrypoint`] and [`task`].

pub(crate) use crate::internal::func::*;
pub use crate::internal::func::{
    EntryOpts, EntryOut, Final, TaskBuilder, TaskDef, TaskFn, TaskFuture, entrypoint, task,
};
pub use crate::internal::typed::{entrypoint_typed, task_typed};
