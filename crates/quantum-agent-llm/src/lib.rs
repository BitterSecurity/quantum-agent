//! Graph building blocks: chat model clients, messages, and tools, including
//! [`ToolNode`] and [`tools_condition`] (`tool_node`), [`ValidationNode`] (`tool_validator`),
//! human-interrupt types (`interrupt`). Tools with injected state/store/runtime are in [`tool`];
//! the [`ChatModel`](chat_model::ChatModel) interface (with
//! [`ScriptedChatModel`](chat_model::ScriptedChatModel) for tests) is in [`chat_model`].
//! Agents live in quantum-agent-harness (`create_quantum_agent`).

#[cfg(feature = "anthropic")]
pub mod anthropic;
pub mod chat_model;
#[cfg(feature = "http")]
pub mod chunks;
pub mod derive_schema;
pub mod fake_chat_models;
#[cfg(feature = "gateway")]
pub mod gateway;
#[cfg(feature = "http")]
pub mod http;
pub mod init_model;
pub mod interrupt;
pub mod message_utils;
pub mod messages;
pub mod model;
#[cfg(feature = "openai")]
pub mod openai;
pub mod pyjson;
pub mod schema;
pub mod tool;
pub mod tool_node;
pub mod tool_validator;

pub use quantum_agent::stream::ToolCallTransformer;
pub use tool::{Injected, ToolRuntime};
pub use tool_node::{ToolNode, tools_condition};
pub use tool_validator::ValidationNode;
