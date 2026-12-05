//! Jobs run one at a time, in the order they were sent, as upstream's async savers run on
//! `aiosqlite`'s connection thread.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::mpsc;
use std::thread::JoinHandle;

type Job<S> = Box<dyn FnOnce(&mut S) + Send>;

pub(crate) struct SqliteThread<S> {
    jobs: Option<mpsc::Sender<Job<S>>>,
    handle: Option<JoinHandle<()>>,
}

impl<S: Send + 'static> SqliteThread<S> {
    pub(crate) fn spawn(name: &str, mut state: S) -> std::io::Result<Self> {
        let (jobs, rx) = mpsc::channel::<Job<S>>();
        let handle = std::thread::Builder::new().name(name.into()).spawn(move || {
            for job in rx {
                job(&mut state);
            }
        })?;
        Ok(SqliteThread { jobs: Some(jobs), handle: Some(handle) })
    }

    pub(crate) async fn call<R: Send + 'static>(&self, f: impl FnOnce(&mut S) -> R + Send + 'static) -> R {
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.send(Box::new(move |s| {
            let _ = tx.send(catch_unwind(AssertUnwindSafe(|| f(s))));
        }));
        match rx.await.expect("sqlite thread exited") {
            Ok(r) => r,
            Err(p) => resume_unwind(p),
        }
    }

    pub(crate) fn call_blocking<R: Send + 'static>(&self, f: impl FnOnce(&mut S) -> R + Send + 'static) -> R {
        let (tx, rx) = mpsc::sync_channel(1);
        self.send(Box::new(move |s| {
            let _ = tx.send(catch_unwind(AssertUnwindSafe(|| f(s))));
        }));
        match rx.recv().expect("sqlite thread exited") {
            Ok(r) => r,
            Err(p) => resume_unwind(p),
        }
    }

    fn send(&self, job: Job<S>) {
        self.jobs.as_ref().expect("sqlite thread").send(job).expect("sqlite thread exited");
    }
}

/// Joins the thread so the connection is closed, and SQLite's last-close WAL checkpoint done,
/// before drop returns.
impl<S> Drop for SqliteThread<S> {
    fn drop(&mut self) {
        drop(self.jobs.take());
        if let Some(h) = self.handle.take()
            && h.thread().id() != std::thread::current().id()
        {
            let _ = h.join();
        }
    }
}
