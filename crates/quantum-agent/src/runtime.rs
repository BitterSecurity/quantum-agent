//! `langgraph.runtime`: what a running node sees ([`NodeCtx`]), run control and server info.

use std::sync::Arc;

use serde_json::Value;

use crate::errors::{Fail, fail};
use crate::graph::{Graph, NodeInput, NodeOut, SubCheckpointer, subgraph};

pub use crate::internal::graph::{
    NodeCtx, RunContext, RunControl, RunEnv, ServerInfo, TaskInfo, current_run_context,
    interrupt_id,
};

impl NodeCtx {
    /// `graph.invoke(input)` called inside a node or tool: the graph runs as a subgraph of this
    /// task, as upstream's inherited config makes it. It uses the parent's checkpointer (a
    /// history under this task's namespace), streams with `subgraphs=true`, and an interrupt
    /// inside it pauses the parent run (`Err(Fail::Interrupt)`; return it with `?`). The output
    /// is the graph's output channels as an object, or the bare value of a single-value graph.
    pub async fn invoke_subgraph(&self, graph: &Arc<Graph>, input: Value) -> Result<Value, Fail> {
        let run = subgraph(graph.clone(), SubCheckpointer::Inherit);
        match run(NodeInput::Arg(Arc::new(input)), self.clone()).await? {
            NodeOut::Update(u) => Ok(Value::Object(
                u.into_iter().map(|(k, v)| (k, v.to_value())).collect(),
            )),
            NodeOut::Value(v) => Ok(v),
            other => Err(fail(
                "TypeError",
                format!("unexpected subgraph output {other:?}"),
            )),
        }
    }
}
