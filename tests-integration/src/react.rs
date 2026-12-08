//! Upstream tutorial: the [quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart)
//! agent with tools.

use std::sync::Arc;

use quantum_agent::errors::fail;
use quantum_agent::prelude::*;
use quantum_agent_llm::chat_model::ChatModelRef;
use quantum_agent_llm::fake_chat_models::GenericFakeChatModel;
use quantum_agent_llm::messages::{self, ToolCall};
use quantum_agent_llm::tool::{ToolRef, tool_fn};
use serde_json::{Value, json};

use crate::model::{messages_of, react_graph, transcript};

/// The user's question.
pub const QUESTION: &str =
    "What is the weather in Seoul right now? Give the temperature in Fahrenheit.";

/// `get_weather` and `celsius_to_fahrenheit`.
pub fn tools() -> Vec<ToolRef> {
    let get_weather = tool_fn(
        "get_weather",
        "Get the current weather for a city. Temperatures are in Celsius.",
        json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
        |args, _rt| async move {
            let city = args
                .get("city")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_lowercase();
            match city.as_str() {
                "seoul" => Ok("sunny, 21 C".to_string()),
                "busan" => Ok("rainy, 18 C".to_string()),
                _ => Err(fail("ValueError", format!("no weather for {city}"))),
            }
        },
    );
    let c_to_f = tool_fn(
        "celsius_to_fahrenheit",
        "Convert a temperature from Celsius to Fahrenheit.",
        json!({"type": "object", "properties": {"celsius": {"type": "number"}}, "required": ["celsius"]}),
        |args, _rt| async move {
            let c = args
                .get("celsius")
                .and_then(Value::as_f64)
                .ok_or_else(|| fail("ValueError", "celsius must be a number"))?;
            Ok::<_, Fail>(json!(c * 9.0 / 5.0 + 32.0))
        },
    );
    vec![get_weather.into_ref(), c_to_f.into_ref()]
}

/// The weather agent.
pub fn agent(model: ChatModelRef) -> Result<Arc<Graph>, Fail> {
    react_graph(
        model,
        tools(),
        "You are a weather assistant. Use the tools; never guess a temperature or convert it in your head.",
    )
}

/// The model turns this tutorial replays.
pub fn recorded() -> GenericFakeChatModel {
    let weather = ToolCall::new("get_weather", json!({"city": "Seoul"}), "call_1");
    let convert = ToolCall::new("celsius_to_fahrenheit", json!({"celsius": 21}), "call_2");
    GenericFakeChatModel::new([
        messages::ai("", None, &[weather]),
        messages::ai("", None, &[convert]),
        json!("It is sunny in Seoul at 69.8 F."),
    ])
}

/// Asks the question and returns the transcript.
pub async fn run(model: ChatModelRef) -> Result<Vec<String>, Fail> {
    let agent = agent(model)?;
    let input = json!({"messages": [{"role": "user", "content": QUESTION}]});
    let out = agent.invoke(input).await?;
    Ok(transcript(&messages_of(&out.value)))
}
