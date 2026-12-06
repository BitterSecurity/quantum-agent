//! Quantum Agent Harness is a Rust port of Deep Agents 0.7.41
//! (<https://github.com/langchain-ai/deepagents>, MIT) on Quantum Agent.
//!
//! [`create_quantum_agent`] builds an agent with a filesystem (`ls`, `read_file`, `write_file`,
//! `edit_file`, `delete`, `glob`, `grep`), sub-agents (`task`) and context summarization, as
//! upstream `create_deep_agent` does. Like upstream 0.7.41 it has no planning tool by default;
//! [`TodoListMiddleware`] in [`QuantumAgentOpts::middleware`] adds `write_todos`. Modules follow the upstream `deepagents`
//! package:
//!
//! - [`graph`] (`deepagents.graph`): [`create_quantum_agent`], [`QuantumAgentOpts`].
//! - [`backends`] (`deepagents.backends`): where the filesystem tools keep files
//!   ([`backends::StateBackend`], [`backends::FilesystemBackend`], [`backends::StoreBackend`],
//!   [`backends::CompositeBackend`], [`backends::LocalShellBackend`], [`backends::SandboxBackend`]).
//! - [`middleware`] (`deepagents.middleware`).
//! - [`profiles`] (`deepagents.profiles`).
//! - [`agents`] (`langchain.agents`): the `create_agent` loop and its middleware hooks that the
//!   harness runs on.
//! - [`prelude`]: the names to build and run an agent, QuantumAgent's prelude included.
//!
//! The QuantumAgent crates the harness is built on are re-exported ([`quantum_agent`],
//! [`quantum_agent_llm`]), so a project depends on this crate alone and gets the same
//! QuantumAgent revision.

#![forbid(unsafe_code)]

pub mod agents;
pub mod backends;
pub mod graph;
pub mod middleware;
pub mod prelude;
pub mod profiles;

pub use agents::hitl::InterruptOn;
pub use agents::todo::TodoListMiddleware;
pub use agents::{AgentOpts, Middleware, MiddlewareRef, ModelInfo, create_agent};
pub use backends::{Backend, BackendRef};
pub use graph::{QuantumAgentOpts, SubAgent, create_quantum_agent, run_opts};
pub use middleware::async_subagents::{AsyncSubAgent, AsyncSubAgentMiddleware};
pub use middleware::filesystem::FilesystemMiddleware;
pub use middleware::memory::MemoryMiddleware;
pub use middleware::permissions::FilesystemPermission;
pub use middleware::rubric::RubricMiddleware;
pub use middleware::subagents::{CompiledSubAgent, SubAgentMiddleware};
pub use middleware::summarization::{Size, SummarizationMiddleware};
pub use profiles::{GeneralPurposeSubagentProfile, HarnessProfile, register_harness_profile};
pub use quantum_agent;
pub use quantum_agent_llm;
