//! LangGraph tutorials rebuilt on Quantum Agent's public API.
//!
//! Each module mirrors one upstream tutorial and exposes `recorded()`, the scripted model
//! that makes the run deterministic, and `run(model)`, which returns the transcript that
//! `tests/tutorials.rs` compares with `expected/<name>.txt`. See `README.md`.

pub mod hitl;
pub mod model;
pub mod persist;
pub mod react;
pub mod stream;
