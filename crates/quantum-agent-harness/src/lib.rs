//! Quantum Agent Harness is a Rust library for building agents on Quantum Agent.
//!
//! [`create_quantum_agent`] builds a model loop with the tools and middleware you supply.
//! It adds no tools by default. [`create_quantum_agent_preset`] is a preassembled example with
//! file tools, sub-agents, and context summarization.
//! The preset has no planning tool by default. [`TodoListMiddleware`] in
//! [`QuantumAgentOpts::middleware`] adds `write_todos`.
//!
//! Use [`browser`] for an application-owned browser session, [`middleware`] for optional
//! agent behaviors, and [`backends`] for file and command execution. The agent design was
//! inspired by [Deep Agents](https://github.com/langchain-ai/deepagents). The repository's
//! `docs/harness/UPSTREAM.md` maps familiar upstream API names to this crate.
//!
//! The Quantum Agent dependencies are re-exported ([`quantum_agent`],
//! [`quantum_agent_llm`]), so a project can use their types through this crate.
//! See the repository's `PROVENANCE.md` for code origins and attribution.

#![forbid(unsafe_code)]

pub mod agents;
pub mod backends;
pub mod browser;
pub mod graph;
pub mod middleware;
pub mod prelude;
pub mod profiles;

pub use agents::hitl::InterruptOn;
pub use agents::todo::TodoListMiddleware;
pub use agents::{AgentOpts, Middleware, MiddlewareRef, ModelInfo, create_quantum_agent};
pub use backends::{Backend, BackendRef};
pub use browser::{BrowserCommand, BrowserTransport, browser_tool};
pub use graph::{QuantumAgentOpts, SubAgent, create_quantum_agent_preset, run_opts};
pub use middleware::async_subagents::{AsyncSubAgent, AsyncSubAgentMiddleware};
pub use middleware::filesystem::{FilesystemMiddleware, shell_tool};
pub use middleware::memory::MemoryMiddleware;
pub use middleware::permissions::FilesystemPermission;
pub use middleware::rubric::RubricMiddleware;
pub use middleware::subagents::{CompiledSubAgent, SubAgentMiddleware};
pub use middleware::summarization::{
    Size, SummarizationMiddleware, SummarizationObserver, SummarizationStage,
};
pub use profiles::{GeneralPurposeSubagentProfile, HarnessProfile, register_harness_profile};
pub use quantum_agent;
pub use quantum_agent_llm;
