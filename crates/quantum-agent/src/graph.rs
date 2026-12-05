//! `langgraph.graph`: [`StateGraph`], the compiled [`Graph`], nodes, edges and branches.

pub use crate::constants::{END, START};
pub(crate) use crate::internal::graph::*;
pub use crate::internal::graph::{
    AsyncPathFn, Branch, CompileOpts, Graph, InputRef, Node, NodeDefaults, NodeFn, NodeInput,
    NodeOpts, NodeOut, OwnedStateView, PathFn, PathMap, SchemaInfo, StateGraph, StateKey,
    StateView, SubCheckpointer, SubgraphProtocol, Update, async_path_fn, node_fn, path_fn,
    strip_task_ids, subgraph,
};
pub use message::add_messages;

/// `langgraph.graph.message`: the message list reducer.
pub mod message {
    pub use crate::internal::base::REMOVE_ALL_MESSAGES;
    pub use crate::internal::channels::{
        add_messages, coerce_message, is_message_dict, messages_delta_reducer,
    };
    pub use crate::internal::stream::{is_message, is_message_object};
}

impl Graph {
    /// `graph.invoke(input)` with no checkpointer (`invoke(…, version="v2")`): run to the end
    /// and return the output and any interrupts. Nothing is saved, so an interrupted run cannot
    /// be resumed; for that, run with [`crate::pregel::invoke_v2`] and a
    /// [`Saver`](crate::checkpoint::base::Saver). Inside a node or tool, use
    /// [`NodeCtx::invoke_subgraph`](crate::runtime::NodeCtx::invoke_subgraph) instead, so the
    /// graph runs as a subgraph of that task.
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use quantum_agent::prelude::*;
    /// use serde_json::json;
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let mut g = StateGraph::new([("n", Reducer::Last)]);
    /// g.add_node(
    ///     "double",
    ///     node_fn(|s: NodeInput, _| async move {
    ///         let n = s.get("n").map_or(json!(0), |v| v.value());
    ///         Ok(NodeOut::Value(json!({"n": n.as_i64().unwrap_or(0) * 2})))
    ///     }),
    /// )?;
    /// g.add_edge(START, "double")?;
    /// let g = Arc::new(g.compile(CompileOpts::default())?);
    /// let out = g.invoke(json!({"n": 21})).await?;
    /// assert_eq!(out.value, json!({"n": 42}));
    /// # Ok::<(), Fail>(())
    /// # }).unwrap();
    /// ```
    pub async fn invoke(
        self: &std::sync::Arc<Self>,
        input: serde_json::Value,
    ) -> Result<crate::types::GraphOutput, crate::errors::Fail> {
        let saver = crate::checkpoint::base::Saver::null();
        let opts = crate::pregel::RunOpts::default();
        crate::pregel::invoke_v2(self, &saver, "", crate::pregel::Input::Value(input), &opts).await
    }

    /// `graph.get_graph(xray=…)`: the nodes and edges to draw with
    /// [`draw_mermaid`](crate::draw::DrawGraph::draw_mermaid) or
    /// [`draw_ascii`](crate::draw::DrawGraph::draw_ascii). `xray` is the number of subgraph levels
    /// drawn inline (`-1`: all).
    pub async fn get_graph(
        self: &std::sync::Arc<Self>,
        xray: i64,
    ) -> Result<crate::draw::DrawGraph, crate::errors::Fail> {
        crate::draw::get_graph(self, xray).await
    }
}
