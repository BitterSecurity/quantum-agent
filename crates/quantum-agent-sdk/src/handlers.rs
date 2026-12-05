//! Server-side handler registries of `langgraph_sdk` that are plain data in the SDK:
//! `Priority` / `PriorityContext` / `PrioritySettings` (`langgraph_sdk/priority`, beta) and
//! `DecryptResult` (`langgraph_sdk/encryption/types.py`).
//!
//! Upstream, a server imports handler implementations from a user module named in
//! `langgraph.json`. These SDK types hold registration data. A compatible server supplies
//! and invokes the corresponding handlers.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::errors::{Error, Result};

/// `PriorityContext`: what the server passes to the `@priority.assign` function at the first
/// run on a thread with no settings.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PriorityContext {
    /// The user (`BaseUser` as a dict); without auth its `identity` is empty.
    pub user: Value,
    pub permissions: Vec<String>,
    /// `None` when the run creates its thread without an id.
    pub thread_id: Option<String>,
    pub thread_metadata: Map<String, Value>,
    pub assistant_id: String,
    pub graph_id: String,
    pub assistant_metadata: Map<String, Value>,
    pub run_metadata: Map<String, Value>,
    /// The cron that started the run, if any.
    pub cron_id: Option<String>,
}

/// `PrioritySettings` (`TypedDict(total=False)`): a missing or `None` key takes its default
/// (`priority` 0, `fairness_group` `"default"`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PrioritySettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fairness_group: Option<String>,
}

/// The future an assign handler returns.
pub type AssignFuture = Pin<Box<dyn Future<Output = Option<PrioritySettings>> + Send>>;
type AssignFn = Arc<dyn Fn(PriorityContext) -> AssignFuture + Send + Sync>;

/// `Priority()`: holds the one `@priority.assign` handler.
#[derive(Clone, Default)]
pub struct Priority {
    assign: Arc<Mutex<Option<AssignFn>>>,
}

impl std::fmt::Debug for Priority {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Priority").field("assign", &self.has_assign()).finish()
    }
}

impl Priority {
    pub fn new() -> Self {
        Self::default()
    }

    /// `@priority.assign`: register the handler. A second registration is an error
    /// (`DuplicateHandlerError("Priority assign handler already registered")`). The handler
    /// is async and takes one context: what upstream checks at runtime, the type checks here.
    pub fn assign<F, Fut>(&self, f: F) -> Result<()>
    where
        F: Fn(PriorityContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Option<PrioritySettings>> + Send + 'static,
    {
        let mut slot = self.assign.lock().unwrap();
        if slot.is_some() {
            return Err(Error::DuplicateHandler("Priority assign handler already registered".into()));
        }
        *slot = Some(Arc::new(move |ctx| Box::pin(f(ctx))));
        Ok(())
    }

    pub fn has_assign(&self) -> bool {
        self.assign.lock().unwrap().is_some()
    }

    /// Call the registered handler (what the server does); `None` without a handler or when
    /// the handler returns the defaults.
    pub async fn call_assign(&self, ctx: PriorityContext) -> Option<PrioritySettings> {
        let f = self.assign.lock().unwrap().clone()?;
        f(ctx).await
    }
}

/// `DecryptResult`: decrypted data plus optional replacement ciphertext to persist (e.g.
/// after a key rotation); a decrypt handler can return it instead of the plaintext.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecryptResult<T> {
    pub plaintext: T,
    pub replacement: Option<T>,
}

impl<T> DecryptResult<T> {
    /// `DecryptResult(plaintext, replacement=None)`.
    pub fn new(plaintext: T, replacement: Option<T>) -> Self {
        DecryptResult { plaintext, replacement }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn priority_registry() {
        let p = Priority::new();
        assert_eq!(p.call_assign(PriorityContext::default()).await, None);
        p.assign(|ctx: PriorityContext| async move { Some(PrioritySettings { priority: Some(if ctx.cron_id.is_some() { 2 } else { 0 }), fairness_group: None }) }).unwrap();
        let e = p.assign(|_| async { None }).unwrap_err();
        assert_eq!(e.python_name(), "DuplicateHandlerError");
        let s = p.call_assign(PriorityContext { cron_id: Some("c".into()), ..Default::default() }).await.unwrap();
        assert_eq!(s.priority, Some(2));
    }
}
