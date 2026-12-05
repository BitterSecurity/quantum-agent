//! Typed state: a serde struct as the graph state ([`TypedGraph`]), derived with
//! `#[derive(State)]`.

pub use crate::internal::typed::{Compiled, Route, State, TypedGraph, state_of, update_of};
pub use quantum_agent_derive::State;
