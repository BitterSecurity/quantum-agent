use std::sync::Arc;

use quantum_agent_harness::agents::{Fut, HookOut};
use quantum_agent_harness::prelude::*;
use quantum_agent_harness::quantum_agent::pregel::Input;
use quantum_agent_harness::{AgentOpts, Middleware, create_quantum_agent};
use serde_json::{Map, Value, json};

struct ProtectedPin {
    omit: bool,
}

struct UnknownInputKey;

impl Middleware for UnknownInputKey {
    fn name(&self) -> String {
        "unknown_input_key".into()
    }

    fn omit_from_input(&self) -> Vec<String> {
        vec!["misspelled_snapshot".into()]
    }
}

impl Middleware for ProtectedPin {
    fn name(&self) -> String {
        "protected_pin".into()
    }

    fn channels(&self) -> Vec<(String, StateKey)> {
        vec![("workflow_snapshot".into(), Channel::LastValue.into())]
    }

    fn omit_from_input(&self) -> Vec<String> {
        if self.omit {
            vec!["workflow_snapshot".into()]
        } else {
            Vec::new()
        }
    }

    fn has_before_agent(&self) -> bool {
        true
    }

    fn before_agent<'a>(
        &'a self,
        state: &'a Map<String, Value>,
        _ctx: &'a NodeCtx,
    ) -> Fut<'a, Result<HookOut, Fail>> {
        Box::pin(async move {
            if self.omit {
                assert!(
                    state
                        .get("workflow_snapshot")
                        .is_none_or(|pin| pin == "trusted")
                );
                Ok(Some(vec![("workflow_snapshot".into(), json!("trusted"))]))
            } else {
                Ok(None)
            }
        })
    }
}

#[tokio::test]
async fn protected_state_rejects_external_input_but_accepts_middleware_update() -> Result<(), Fail>
{
    let protected = Arc::new(create_quantum_agent(
        Arc::new(GenericFakeChatModel::new([
            json!("done"),
            json!("done again"),
        ])),
        AgentOpts {
            middleware: vec![Arc::new(ProtectedPin { omit: true })],
            ..Default::default()
        },
    )?);
    let input = json!({
        "messages": [{"role": "user", "content": "hello"}],
        "workflow_snapshot": "attacker"
    });
    let saver = Saver::memory();
    let output = invoke_v2(
        &protected,
        &saver,
        "protected-thread",
        Input::Value(input.clone()),
        &RunOpts::default(),
    )
    .await?;
    assert_eq!(output.value["workflow_snapshot"], "trusted");
    let resumed = invoke_v2(
        &protected,
        &saver,
        "protected-thread",
        Input::Value(input.clone()),
        &RunOpts::default(),
    )
    .await?;
    assert_eq!(resumed.value["workflow_snapshot"], "trusted");

    let default = Arc::new(create_quantum_agent(
        Arc::new(GenericFakeChatModel::new([json!("done")])),
        AgentOpts {
            middleware: vec![Arc::new(ProtectedPin { omit: false })],
            ..Default::default()
        },
    )?);
    let output = default.invoke(input).await?;
    assert_eq!(output.value["workflow_snapshot"], "attacker");
    Ok(())
}

#[test]
fn unknown_input_exclusion_fails_graph_creation() {
    let graph = create_quantum_agent(
        Arc::new(GenericFakeChatModel::new([json!("unused")])),
        AgentOpts {
            middleware: vec![Arc::new(UnknownInputKey)],
            ..Default::default()
        },
    );
    assert!(graph.is_err());
}
