//! SQLite backend for QuantumAgent (`langgraph-checkpoint-sqlite`): the checkpointer
//! ([`SqliteSaver`]), the long-term store ([`SqliteStore`]) and the node cache ([`SqliteCache`]).
//! Wrap them in the checkpoint crate's handles:
//! `Saver::new(SqliteSaver::from_conn_string(path)?)`, `Store::new(SqliteStore::open(path, None,
//! None)?)`.

#![forbid(unsafe_code)]

pub mod cache;
pub(crate) mod mpraw;
pub mod saver;
pub mod store;
mod thread;

pub use cache::SqliteCache;
pub use saver::SqliteSaver;
pub use store::SqliteStore;

impl SqliteSaver {
    /// `SqliteSaver.from_conn_string(conn_string)`: open (or create) the database at a path, or
    /// `":memory:"`, and its tables. A `file:` URI is a plain file name, as `sqlite3.connect`
    /// reads it without `uri=True`. A failure is an `OperationalError`
    /// ([`Error`](quantum_agent_checkpoint::value::Error)), which `?` turns into the engine's
    /// `Fail`. Upstream's context manager closes the connection on exit; here it closes when the
    /// saver (and every `Saver` handle on it) is dropped.
    ///
    /// ```
    /// use quantum_agent_checkpoint_sqlite::SqliteSaver;
    ///
    /// assert!(SqliteSaver::from_conn_string(":memory:").is_ok());
    /// let e = SqliteSaver::from_conn_string("/no/such/dir/db.sqlite").err().unwrap();
    /// assert_eq!(e.kind(), "OperationalError");
    /// ```
    pub fn from_conn_string(
        conn_string: &str,
    ) -> Result<SqliteSaver, quantum_agent_checkpoint::value::Error> {
        // the bundled SQLite reads `file:` names as URIs whatever the open flags say
        let path = match conn_string.starts_with("file:") {
            true => format!("./{conn_string}"),
            false => conn_string.to_string(),
        };
        SqliteSaver::open(&path).map_err(|e| {
            quantum_agent_checkpoint::value::Error::new("OperationalError", e.to_string())
        })
    }
}
