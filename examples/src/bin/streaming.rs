//! Upstream how-to: [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming).
//! One run streams `updates` (what each node wrote), `custom` (data a node sends with the stream
//! writer), `messages` (chat model tokens) and `values` (the whole state after each step).

use std::sync::Arc;

use quantum_agent::prelude::*;
use quantum_agent_llm::chat_model::{ChatModel, ModelRequest};
use quantum_agent_llm::fake_chat_models::GenericFakeChatModel;
use quantum_agent_llm::messages;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(State, Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct Joke {
    topic: String,
    joke: String,
}

#[tokio::main]
async fn main() -> Result<(), Fail> {
    let model = Arc::new(GenericFakeChatModel::new([json!(
        "Why did the ice cream go to school? To get a sundae education."
    )]));

    let mut builder = TypedGraph::<Joke>::new();
    builder.add_node("refine_topic", |state: Joke, ctx: NodeCtx| async move {
        ctx.write(json!({"status": "refining the topic"}));
        Ok(JokeUpdate {
            topic: Some(format!("{} and cats", state.topic)),
            ..Default::default()
        })
    })?;
    builder.add_node("generate_joke", move |state: Joke, ctx: NodeCtx| {
        let model = model.clone();
        async move {
            let prompt = messages::human(&format!("Tell a joke about {}", state.topic), None);
            let reply = model
                .invoke(ModelRequest::new(vec![prompt], vec![]).with_stream(&ctx))
                .await?;
            Ok(JokeUpdate {
                joke: Some(messages::content_text(&reply)),
                ..Default::default()
            })
        }
    })?;
    builder.add_edge(START, "refine_topic")?;
    builder.add_edge("refine_topic", "generate_joke")?;
    builder.add_edge("generate_joke", END)?;
    let graph = builder.compile(CompileOpts::default())?;

    let stream = StreamCfg::new(&[
        StreamMode::Updates,
        StreamMode::Custom,
        StreamMode::Messages,
        StreamMode::Values,
    ]);
    let opts = RunOpts {
        stream,
        ..Default::default()
    };
    let mut tokens: Vec<String> = Vec::new();
    let input = Input::Value(json!({"topic": "ice cream"}));
    invoke(
        &graph.graph,
        &Saver::null(),
        "",
        input,
        &opts,
        &mut |event| {
            for part in event.parts(&stream) {
                match part.mode {
                    StreamMode::Messages => tokens.push(messages::content_text(&part.data[0])),
                    _ => println!("{}: {}", part.mode.as_str(), compact(&part.data)),
                }
            }
        },
    )
    .await?;
    println!("messages: {}", tokens.join("|"));
    Ok(())
}

fn compact(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_default()
}
