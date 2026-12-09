//! `use quantum_agent_harness::prelude::*;`: QuantumAgent's prelude (graphs, `invoke`, `Saver`,
//! `RunOpts`, `Fail`), the chat models (an OpenAI-compatible client and a scripted one), message
//! helpers and tool types an agent is made of, and the harness's agent, backends and middleware.

pub use quantum_agent::prelude::*;
pub use quantum_agent_llm::chat_model::ChatModel;
pub use quantum_agent_llm::fake_chat_models::GenericFakeChatModel;
pub use quantum_agent_llm::messages::{self, ToolCall};
pub use quantum_agent_llm::openai::{ChatOpenAi, OpenAiConfig};
pub use quantum_agent_llm::tool::{ToolRef, tool_fn};

pub use crate::backends::{
    Backend, BackendRef, CompositeBackend, FilesystemBackend, LocalShellBackend, SandboxBackend,
    SandboxTransport, StateBackend, StoreBackend,
};
pub use crate::browser::{BrowserCommand, BrowserTransport, browser_tool};
pub use crate::middleware::filesystem::shell_tool;
pub use crate::middleware::{
    AsyncSubAgent, AsyncSubAgentMiddleware, CompiledSubAgent, FilesystemMiddleware,
    FilesystemPermission, MemoryMiddleware, RubricMiddleware, SkillsMiddleware, SubAgent,
    SubAgentMiddleware, SummarizationMiddleware, SummarizationObserver, SummarizationStage,
};
pub use crate::{
    AgentOpts, InterruptOn, ModelInfo, QuantumAgentOpts, TodoListMiddleware, create_quantum_agent,
    create_quantum_agent_preset, run_opts,
};
