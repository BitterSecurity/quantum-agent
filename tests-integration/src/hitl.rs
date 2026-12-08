//! Upstream tutorial: human-in-the-loop for tool calls (`add_human_in_the_loop`).

use quantum_agent::errors::fail;
use quantum_agent::prelude::*;
use quantum_agent_llm::chat_model::ChatModelRef;
use quantum_agent_llm::fake_chat_models::GenericFakeChatModel;
use quantum_agent_llm::interrupt::{
    ActionRequest, HumanInterrupt, HumanInterruptConfig, HumanResponse, HumanResponseArgs,
    HumanResponseKind,
};
use quantum_agent_llm::messages::{self, ToolCall};
use quantum_agent_llm::tool::{ToolRef, tool_fn};
use serde_json::{Map, Value, json};

use crate::model::{messages_of, react_graph, transcript};

fn book_hotel(args: &Map<String, Value>) -> String {
    format!(
        "Booked a stay at {}.",
        args.get("hotel_name")
            .and_then(Value::as_str)
            .unwrap_or("?")
    )
}

fn reviewed_book_hotel() -> ToolRef {
    tool_fn(
        "book_hotel",
        "Book a hotel stay.",
        json!({"type": "object", "properties": {"hotel_name": {"type": "string"}}, "required": ["hotel_name"]}),
        |args, rt| async move {
            let request = HumanInterrupt {
                action_request: ActionRequest { action: "book_hotel".into(), args: args.clone() },
                config: HumanInterruptConfig { allow_accept: true, allow_edit: true, allow_respond: true, allow_ignore: false },
                description: Some("Please review the tool call".into()),
            };
            let answer = rt.ctx.interrupt(json!([request.to_value()]))?;
            let response = answer.get(0).and_then(HumanResponse::from_value).ok_or_else(|| fail("ValueError", format!("unexpected review answer {answer}")))?;
            Ok::<_, Fail>(match (response.kind, response.args) {
                (HumanResponseKind::Accept, _) => book_hotel(&args),
                (HumanResponseKind::Edit, HumanResponseArgs::Edit(edited)) => book_hotel(&edited.args),
                (HumanResponseKind::Response, HumanResponseArgs::Text(text)) => text,
                (kind, _) => return Err(fail("ValueError", format!("unsupported review answer {kind:?}"))),
            })
        },
    )
    .into_ref()
}

/// The model turns this tutorial replays.
pub fn recorded() -> GenericFakeChatModel {
    let book = |id| {
        let call = ToolCall::new("book_hotel", json!({"hotel_name": "McKittrick Hotel"}), id);
        messages::ai("", None, &[call])
    };
    GenericFakeChatModel::new([
        book("call_a"),
        json!("Your stay at the McKittrick Hotel is booked."),
        book("call_e"),
        json!("Your stay at the Hotel Shilla is booked."),
    ])
}

/// Books a hotel twice, pausing for review each time: once accepted, once edited.
pub async fn run(model: ChatModelRef) -> Result<Vec<String>, Fail> {
    let agent = react_graph(
        model,
        vec![reviewed_book_hotel()],
        "You book hotels with the book_hotel tool, then confirm in one sentence.",
    )?;
    let saver = Saver::memory();
    let mut out = Vec::new();
    let answers = [
        (
            "accept",
            HumanResponse {
                kind: HumanResponseKind::Accept,
                args: HumanResponseArgs::None,
            },
        ),
        (
            "edit",
            HumanResponse {
                kind: HumanResponseKind::Edit,
                args: HumanResponseArgs::Edit(ActionRequest {
                    action: "book_hotel".into(),
                    args: json!({"hotel_name": "Hotel Shilla"})
                        .as_object()
                        .cloned()
                        .unwrap_or_default(),
                }),
            },
        ),
    ];
    for (thread, answer) in answers {
        let input = json!({"messages": [{"role": "user", "content": "Please book a stay at the McKittrick Hotel."}]});
        let paused = invoke_v2(
            &agent,
            &saver,
            thread,
            Input::Value(input),
            &RunOpts::default(),
        )
        .await?;
        let state = get_state(&agent, &saver, thread, None, false).await?;
        let request = paused
            .typed_interrupts()
            .first()
            .map(|i| i.value[0]["action_request"].clone())
            .unwrap_or(Value::Null);
        out.push(format!(
            "[{thread}] paused before {:?}: {request}",
            state.next
        ));
        let resume =
            json!([serde_json::to_value(&answer).map_err(|e| fail("ValueError", e.to_string()))?]);
        let done = invoke_v2(
            &agent,
            &saver,
            thread,
            Input::Resume(resume),
            &RunOpts::default(),
        )
        .await?;
        out.extend(
            transcript(&messages_of(&done.value))
                .into_iter()
                .map(|l| format!("[{thread}] {l}")),
        );
    }
    Ok(out)
}
