//! Quantum Agent Harness is a Rust library for building agents on Quantum Agent.
//! Its agent design was inspired by [Deep Agents](https://github.com/langchain-ai/deepagents).
//!
//! [`create_quantum_agent`] builds an agent with a filesystem (`ls`, `read_file`, `write_file`,
//! `edit_file`, `delete`, `glob`, `grep`), sub-agents (`task`), and context summarization.
//! It has no planning tool by default. [`TodoListMiddleware`] in
//! [`QuantumAgentOpts::middleware`] adds `write_todos`. The modules map to familiar
//! Deep Agents 0.7.41 APIs:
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
//! The Quantum Agent dependencies are re-exported ([`quantum_agent`],
//! [`quantum_agent_llm`]), so a project can use their types through this crate.
//! See the repository's `PROVENANCE.md` for code origins and attribution.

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
