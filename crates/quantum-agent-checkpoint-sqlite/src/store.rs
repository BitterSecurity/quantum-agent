//! `SqliteStore` port (`langgraph-checkpoint-sqlite` 3.1.3 `store/sqlite`, MIT): the same tables
//! (`store`, `store_vectors`, `store_migrations`, `vector_migrations`) and row contents, so a
//! database written by either side reads on the other.
//!
//! Rows as upstream writes them: `prefix` is the dot-joined namespace, `value` the compact JSON
//! of the item as a BLOB (upstream binds `orjson.dumps(...)` bytes), `created_at`/`updated_at`
//! from `CURRENT_TIMESTAMP`, `expires_at` as Python's `datetime.isoformat(" ")` of an aware UTC
//! time, embeddings as little-endian f32 blobs (`sqlite_vec.serialize_float32`).
//!
//! The SQL is upstream's, run as is, except where upstream calls into Python or sqlite-vec:
//! vector scores are computed here with sqlite-vec's float arithmetic, and wildcard/suffix
//! namespace matching (upstream's regex user function) is done on the fetched prefixes.

use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use indexmap::IndexMap;
use rusqlite::types::{Value as Sql, ValueRef};
use rusqlite::{Connection, OptionalExtension, params_from_iter};
use serde_json::{Map, Value};

use crate::thread::SqliteThread;
use quantum_agent_checkpoint::base::BoxFuture;
use quantum_agent_checkpoint::store::base::{
    BaseStore, IndexConfig, IndexSpec, Item, MatchCondition, Op, OpResult, SearchItem, TtlConfig,
    get_text_at_path, py_json, tokenize_path, validate_op,
};
use quantum_agent_checkpoint::time::{iso_from_micros, now_micros};
use quantum_agent_checkpoint::value::*;

pub const MIGRATIONS: [&str; 5] = [
    "
CREATE TABLE IF NOT EXISTS store (
    -- 'prefix' represents the doc's 'namespace'
    prefix text NOT NULL,
    key text NOT NULL,
    value text NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (prefix, key)
);
",
    "
-- For faster lookups by prefix
CREATE INDEX IF NOT EXISTS store_prefix_idx ON store (prefix);
",
    "
-- Add expires_at column to store table
ALTER TABLE store
ADD COLUMN expires_at TIMESTAMP;
",
    "
-- Add ttl_minutes column to store table
ALTER TABLE store
ADD COLUMN ttl_minutes REAL;
",
    "
-- Add index for efficient TTL sweeping
CREATE INDEX IF NOT EXISTS idx_store_expires_at ON store (expires_at)
WHERE expires_at IS NOT NULL;
",
];

pub const VECTOR_MIGRATIONS: [&str; 1] = ["
CREATE TABLE IF NOT EXISTS store_vectors (
    prefix text NOT NULL,
    key text NOT NULL,
    field_name text NOT NULL,
    embedding BLOB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (prefix, key, field_name),
    FOREIGN KEY (prefix, key) REFERENCES store(prefix, key) ON DELETE CASCADE
);
"];

/// `index_config["distance_type"]` (anything else is cosine, as upstream).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DistanceType {
    #[default]
    Cosine,
    L2,
    InnerProduct,
}

impl DistanceType {
    pub fn parse(s: &str) -> Self {
        match s {
            "l2" => DistanceType::L2,
            "inner_product" => DistanceType::InnerProduct,
            _ => DistanceType::Cosine,
        }
    }
}

struct Conn {
    c: Connection,
    is_setup: bool,
}

struct Inner {
    conn: SqliteThread<Conn>,
    index: Option<IndexConfig>,
    distance: DistanceType,
    ttl: Option<TtlConfig>,
}

struct Sweeper {
    stop: mpsc::Sender<()>,
    done: mpsc::Receiver<()>,
    handle: JoinHandle<()>,
}

pub struct SqliteStore {
    inner: Arc<Inner>,
    sweeper: Mutex<Option<Sweeper>>,
}

fn sq(e: rusqlite::Error) -> Error {
    let kind = match &e {
        rusqlite::Error::SqliteFailure(f, _) if f.code == rusqlite::ErrorCode::ConstraintViolation => "IntegrityError",
        _ => "OperationalError",
    };
    Error::new(kind, e.to_string())
}

/// One search op, planned: SQL condition pieces and its query vector (vector branch).
struct SearchPlan {
    idx: usize,
    prefix: Vec<String>,
    conds: Vec<String>,
    params: Vec<Sql>,
    limit: i64,
    offset: i64,
    query_vec: Option<Vec<f32>>,
    refresh: bool,
}

/// A list-namespaces op: (index, conditions, max_depth, limit, offset).
type ListOp = (usize, Vec<MatchCondition>, Option<usize>, i64, i64);

/// A deduplicated put: (namespace, key) → (value, index spec, ttl).
type Puts = IndexMap<(Vec<String>, String), (Option<Map<String, Value>>, IndexSpec, Option<f64>)>;

impl SqliteStore {
    /// `SqliteStore.from_conn_string(path, index=…, ttl=…)`; `":memory:"` for an in-memory
    /// database. Migrations run on [`SqliteStore::setup`] or the first batch.
    pub fn open(path: &str, index: Option<IndexConfig>, ttl: Option<TtlConfig>) -> Result<Self, Error> {
        // as Python's `sqlite3.connect(path)`: a plain filename (no URI parsing) and foreign
        // keys off (the bundled SQLite defaults them on), so REPLACE/DELETE leave vectors alone
        let flags = rusqlite::OpenFlags::default() - rusqlite::OpenFlags::SQLITE_OPEN_URI;
        let c = Connection::open_with_flags(path, flags).map_err(sq)?;
        c.execute_batch("PRAGMA foreign_keys = OFF").map_err(sq)?;
        register_vec_functions(&c).map_err(sq)?;
        let conn = SqliteThread::spawn("sqlite-store", Conn { c, is_setup: false }).map_err(|e| Error::new("OSError", e.to_string()))?;
        Ok(SqliteStore {
            inner: Arc::new(Inner { conn, index, distance: DistanceType::Cosine, ttl }),
            sweeper: Mutex::new(None),
        })
    }

    /// Score vector matches with this distance (`index_config["distance_type"]`).
    pub fn with_distance_type(mut self, d: DistanceType) -> Self {
        if let Some(inner) = Arc::get_mut(&mut self.inner) {
            inner.distance = d;
        }
        self
    }

    /// Run migrations (idempotent: applied versions are recorded in `store_migrations` /
    /// `vector_migrations`).
    pub fn setup(&self) -> Result<(), Error> {
        let vector = self.inner.index.is_some();
        self.inner.conn.call_blocking(move |g| setup_conn(g, vector))
    }

    /// Delete expired items; the number deleted.
    pub fn sweep_ttl(&self) -> Result<usize, Error> {
        self.inner.sweep_ttl()
    }

    /// Sweep expired items every `interval_minutes` (else the TTL config's
    /// `sweep_interval_minutes`, else 5) on a background thread. No-op without a TTL config;
    /// true when a sweeper is running afterwards.
    pub fn start_ttl_sweeper(&self, interval_minutes: Option<f64>) -> bool {
        let Some(ttl) = &self.inner.ttl else { return false };
        let mut slot = self.sweeper.lock().unwrap();
        if slot.as_ref().is_some_and(|s| !s.handle.is_finished()) {
            return true;
        }
        // Python `or` chain: 0 falls through to the next choice
        let minutes = interval_minutes
            .filter(|m| *m != 0.0)
            .or(ttl.sweep_interval_minutes.filter(|m| *m != 0.0))
            .unwrap_or(5.0);
        let every = Duration::try_from_secs_f64((minutes * 60.0).max(0.0)).unwrap_or(Duration::from_secs(300));
        let (stop, stop_rx) = mpsc::channel::<()>();
        let (done_tx, done) = mpsc::channel::<()>();
        let inner = self.inner.clone();
        let spawned = std::thread::Builder::new().name("ttl-sweeper".into()).spawn(move || {
            while let Err(RecvTimeoutError::Timeout) = stop_rx.recv_timeout(every) {
                // upstream logs and keeps going on a failed sweep
                let _ = inner.sweep_ttl();
            }
            let _ = done_tx.send(());
        });
        match spawned {
            Ok(handle) => {
                *slot = Some(Sweeper { stop, done, handle });
                true
            }
            Err(_) => false,
        }
    }

    /// Stop the sweeper, waiting up to `timeout` (forever when `None`). True when it stopped
    /// or was not running.
    pub fn stop_ttl_sweeper(&self, timeout: Option<Duration>) -> bool {
        let mut slot = self.sweeper.lock().unwrap();
        let Some(s) = slot.take() else { return true };
        if s.handle.is_finished() {
            let _ = s.handle.join();
            return true;
        }
        let _ = s.stop.send(());
        let stopped = match timeout {
            Some(t) => s.done.recv_timeout(t).is_ok(),
            None => s.done.recv().is_ok(),
        };
        if stopped {
            let _ = s.handle.join();
        } else {
            *slot = Some(s);
        }
        stopped
    }

    /// Run raw SQL on the store's connection (the Python adapter's `conn` shim): result rows
    /// as JSON (BLOBs as `{"$blob": hex}`) and the number of rows changed.
    pub fn query(&self, sql: &str, params: &[Value]) -> Result<(Vec<Vec<Value>>, usize), Error> {
        let args: Vec<Sql> = params
            .iter()
            .map(|p| match p {
                Value::Null => Sql::Null,
                Value::Bool(b) => Sql::Integer(*b as i64),
                Value::Number(n) => n.as_i64().map(Sql::Integer).unwrap_or_else(|| Sql::Real(n.as_f64().unwrap_or(0.0))),
                Value::String(s) => Sql::Text(s.clone()),
                other => Sql::Text(other.to_string()),
            })
            .collect();
        let sql = sql.to_string();
        self.inner.conn.call_blocking(move |g| {
            let mut st = g.c.prepare(&sql).map_err(sq)?;
            if st.column_count() == 0 {
                let n = st.execute(params_from_iter(args)).map_err(sq)?;
                return Ok((Vec::new(), n));
            }
            let ncol = st.column_count();
            let mut rows = st.query(params_from_iter(args)).map_err(sq)?;
            let mut out = Vec::new();
            while let Some(r) = rows.next().map_err(sq)? {
                let mut row = Vec::with_capacity(ncol);
                for i in 0..ncol {
                    row.push(match r.get_ref(i).map_err(sq)? {
                        ValueRef::Null => Value::Null,
                        ValueRef::Integer(i) => Value::from(i),
                        ValueRef::Real(f) => serde_json::Number::from_f64(f).map_or(Value::Null, Value::Number),
                        ValueRef::Text(t) => Value::String(String::from_utf8_lossy(t).into_owned()),
                        ValueRef::Blob(b) => serde_json::json!({ "$blob": hex(b) }),
                    });
                }
                out.push(row);
            }
            Ok((out, g.c.changes() as usize))
        })
    }

    pub async fn batch(&self, ops: Vec<Op>) -> Result<Vec<OpResult>, Error> {
        // `_group_ops`: the whole batch is rejected before any SQL runs
        for op in &ops {
            validate_op(op)?;
        }
        let inner = &self.inner;
        let refresh_on_read = inner.ttl.as_ref().is_some_and(|t| t.refresh_on_read.unwrap_or(false));
        let n = ops.len();
        let mut gets: Vec<(usize, Vec<String>, String, bool)> = Vec::new();
        let mut searches: Vec<SearchPlan> = Vec::new();
        let mut search_texts: Vec<(usize, String)> = Vec::new();
        let mut lists: Vec<ListOp> = Vec::new();
        // last write wins, at the first write's position (a Python dict update)
        let mut puts: Puts = IndexMap::new();
        for (idx, op) in ops.into_iter().enumerate() {
            match op {
                Op::Get { namespace, key, refresh_ttl } => gets.push((idx, namespace, key, refresh_ttl)),
                Op::Search { namespace_prefix, filter, limit, offset, query, refresh_ttl } => {
                    let (conds, params) = filter_conditions(filter.as_ref())?;
                    let vector = inner.index.is_some() && query.as_ref().is_some_and(|q| !q.is_empty());
                    if vector {
                        search_texts.push((searches.len(), query.unwrap_or_default()));
                    }
                    searches.push(SearchPlan {
                        idx,
                        prefix: namespace_prefix,
                        conds,
                        params,
                        limit,
                        offset,
                        query_vec: None,
                        refresh: refresh_ttl && refresh_on_read,
                    });
                }
                Op::ListNamespaces { match_conditions, max_depth, limit, offset } => {
                    lists.push((idx, match_conditions, max_depth, limit, offset))
                }
                Op::Put { namespace, key, value, index, ttl } => {
                    puts.insert((namespace, key), (value, index, ttl));
                }
            }
        }
        // Embeddings first (they need no database state), in upstream's call order: search
        // queries (`embed_documents`, one call), then put texts.
        let mut vector_mode: Vec<bool> = vec![false; searches.len()];
        if let (Some(ix), false) = (&inner.index, search_texts.is_empty()) {
            let vecs = ix.embed.embed_documents(search_texts.iter().map(|(_, q)| q.clone()).collect()).await?;
            for (i, _) in &search_texts {
                vector_mode[*i] = true;
            }
            for ((i, _), v) in search_texts.iter().zip(vecs) {
                searches[*i].query_vec = Some(v);
            }
            if let Some((i, _)) = search_texts.iter().find(|(i, _)| searches[*i].query_vec.is_none()) {
                // upstream would bind its placeholder object here
                return Err(Error::new("ProgrammingError", format!("Error binding parameter 1: missing embedding for search {i}")));
            }
        }
        let mut vector_rows: Vec<(String, String, String, Vec<u8>)> = Vec::new();
        if let Some(ix) = &inner.index {
            let mut requests: Vec<(String, String, String, String)> = Vec::new();
            // `index_config.get("text_fields") or ["$"]` (not `fields`)
            let default_fields = ix.text_fields.clone().filter(|f| !f.is_empty()).unwrap_or_else(|| vec!["$".into()]);
            for ((ns, key), (value, index, _)) in &puts {
                let Some(value) = value else { continue };
                let texts = match index {
                    IndexSpec::Off => continue,
                    IndexSpec::Default => put_texts(value, &default_fields, false),
                    IndexSpec::Fields(f) => put_texts(value, f, true),
                };
                let ns_text = ns.join(".");
                for (path, text) in texts {
                    requests.push((ns_text.clone(), key.clone(), path, text));
                }
            }
            if !requests.is_empty() {
                let vecs = ix.embed.embed_documents(requests.iter().map(|r| r.3.clone()).collect()).await?;
                // `zip(..., strict=False)`: missing vectors drop their rows
                for ((ns, key, path, _), v) in requests.into_iter().zip(vecs) {
                    vector_rows.push((ns, key, path, f32_blob(&v)));
                }
            }
        }
        let (vector, distance) = (inner.index.is_some(), inner.distance);
        inner
            .conn
            .call(move |g| {
                setup_conn(g, vector)?;
                g.c.execute_batch("BEGIN").map_err(sq)?;
                let mut results: Vec<OpResult> = (0..n).map(|_| OpResult::None).collect();
                let out = run(&g.c, distance, &mut results, gets, searches, &vector_mode, lists, puts, vector_rows, refresh_on_read);
                // upstream commits in a `finally`, failed or not
                let commit = g.c.execute_batch("COMMIT").map_err(sq);
                out?;
                commit?;
                Ok(results)
            })
            .await
    }
}

impl Drop for SqliteStore {
    fn drop(&mut self) {
        self.stop_ttl_sweeper(Some(Duration::from_millis(100)));
    }
}

fn setup_conn(g: &mut Conn, vector: bool) -> Result<(), Error> {
    if g.is_setup {
        return Ok(());
    }
    apply_migrations(&g.c, "store_migrations", &MIGRATIONS)?;
    if vector {
        apply_migrations(&g.c, "vector_migrations", &VECTOR_MIGRATIONS)?;
    }
    g.is_setup = true;
    Ok(())
}

impl Inner {
    fn sweep_ttl(&self) -> Result<usize, Error> {
        let vector = self.index.is_some();
        self.conn.call_blocking(move |g| {
            setup_conn(g, vector)?;
            g.c.execute_batch("BEGIN").map_err(sq)?;
            let out = g.c.execute(
                "
                DELETE FROM store
                WHERE expires_at IS NOT NULL AND expires_at < CURRENT_TIMESTAMP
                ",
                [],
            );
            let commit = g.c.execute_batch("COMMIT").map_err(sq);
            let n = out.map_err(sq)?;
            commit?;
            Ok(n)
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run(
    c: &Connection,
    distance: DistanceType,
    results: &mut [OpResult],
    gets: Vec<(usize, Vec<String>, String, bool)>,
    searches: Vec<SearchPlan>,
    vector_mode: &[bool],
    lists: Vec<ListOp>,
    puts: Puts,
    vector_rows: Vec<(String, String, String, Vec<u8>)>,
    refresh_on_read: bool,
) -> Result<(), Error> {
    batch_get(c, results, gets, refresh_on_read)?;
    for (plan, vector) in searches.into_iter().zip(vector_mode) {
        let idx = plan.idx;
        let items = if *vector { vector_search(c, distance, plan)? } else { regular_search(c, plan)? };
        results[idx] = OpResult::Items(items);
    }
    for (idx, conds, max_depth, limit, offset) in lists {
        results[idx] = OpResult::Namespaces(list_namespaces(c, &conds, max_depth, limit, offset)?);
    }
    if !puts.is_empty() {
        apply_puts(c, puts, vector_rows)?;
    }
    Ok(())
}

fn batch_get(c: &Connection, results: &mut [OpResult], gets: Vec<(usize, Vec<String>, String, bool)>, refresh_on_read: bool) -> Result<(), Error> {
    let mut groups: IndexMap<Vec<String>, Vec<(usize, String, bool)>> = IndexMap::new();
    for (idx, ns, key, refresh) in gets {
        groups.entry(ns).or_default().push((idx, key, refresh));
    }
    for (ns, items) in groups {
        let ns_text = ns.join(".");
        let marks = vec!["?"; items.len()].join(",");
        let mut args: Vec<Sql> = vec![Sql::Text(ns_text.clone())];
        args.extend(items.iter().map(|(_, k, _)| Sql::Text(k.clone())));
        // the refresh runs before the read
        if refresh_on_read && items.iter().any(|(_, _, r)| *r) {
            let q = format!(
                "
                UPDATE store
                SET expires_at = DATETIME(CURRENT_TIMESTAMP, '+' || ttl_minutes || ' minutes')
                WHERE prefix = ?
                AND key IN ({marks})
                AND ttl_minutes IS NOT NULL
            "
            );
            c.execute(&q, params_from_iter(args.iter())).map_err(|e| Error::new("ValueError", format!("Error executing TTL refresh: \n{q}\n{e}")))?;
        }
        let q = format!(
            "
            SELECT key, value, created_at, updated_at, expires_at, ttl_minutes
            FROM store
            WHERE prefix = ? AND key IN ({marks})
        "
        );
        let mut st = c.prepare(&q).map_err(sq)?;
        let mut rows = st.query(params_from_iter(args.iter())).map_err(sq)?;
        let mut by_key: std::collections::HashMap<String, Item> = std::collections::HashMap::new();
        while let Some(r) = rows.next().map_err(sq)? {
            let key = text(r.get_ref(0).map_err(sq)?);
            let item = Item {
                namespace: ns.clone(),
                key: key.clone(),
                value: json_value(r.get_ref(1).map_err(sq)?)?,
                created_at: text(r.get_ref(2).map_err(sq)?),
                updated_at: text(r.get_ref(3).map_err(sq)?),
            };
            by_key.insert(key, item);
        }
        for (idx, key, _) in items {
            results[idx] = OpResult::Item(by_key.get(&key).cloned());
        }
    }
    Ok(())
}

/// The vector branch of `_prepare_batch_search_queries`, upstream's SQL as is: SQLite scores
/// every (item, field) row with sqlite-vec's distance functions (registered on the
/// connection, [`register_vec_functions`]), keeps the best `limit * 2`, one per item, then
/// `LIMIT`/`OFFSET` by score. Only those rows are read back.
fn vector_search(c: &Connection, distance: DistanceType, plan: SearchPlan) -> Result<Vec<SearchItem>, Error> {
    let qv = plan.query_vec.clone().unwrap_or_default();
    let score_expr = match distance {
        DistanceType::Cosine => "1.0 - vec_distance_cosine(sv.embedding, ?)",
        DistanceType::L2 => "vec_distance_L2(sv.embedding, ?)",
        DistanceType::InnerProduct => "-1 * vec_distance_L1(sv.embedding, ?)",
    };
    let mut wheres: Vec<String> = Vec::new();
    let mut args: Vec<Sql> = vec![Sql::Blob(f32_blob(&qv))];
    if !plan.prefix.is_empty() {
        let (cond, a) = namespace_prefix_condition(&plan.prefix, "s.prefix");
        wheres.push(cond);
        args.extend(a);
    }
    wheres.extend(plan.conds.iter().cloned());
    args.extend(plan.params.iter().cloned());
    let where_sql = if wheres.is_empty() { String::new() } else { format!("WHERE {}", wheres.join(" AND ")) };
    args.push(Sql::Integer(plan.limit.saturating_mul(2)));
    args.push(Sql::Integer(plan.limit));
    args.push(Sql::Integer(plan.offset));
    let q = format!(
        "
                WITH scored AS (
                    SELECT s.prefix, s.key, s.value, s.created_at, s.updated_at, s.expires_at, s.ttl_minutes,
                        {score_expr} AS score
                    FROM store s
                    JOIN store_vectors sv ON s.prefix = sv.prefix AND s.key = sv.key
                    {where_sql}
                        ORDER BY score DESC
                    LIMIT ?
                ),
                ranked AS (
                    SELECT prefix, key, value, created_at, updated_at, expires_at, ttl_minutes, score,
                            ROW_NUMBER() OVER (PARTITION BY prefix, key ORDER BY score DESC) as rn
                    FROM scored
                )
                SELECT prefix, key, value, created_at, updated_at, expires_at, ttl_minutes, score
                FROM ranked
                WHERE rn = 1
                    ORDER BY score DESC
                LIMIT ?
                OFFSET ?
                "
    );
    let mut st = c.prepare_cached(&q).map_err(sq)?;
    let mut rows = st.query(params_from_iter(args.iter())).map_err(sq)?;
    let mut page: Vec<(Option<f64>, String, String, Item)> = Vec::new();
    while let Some(r) = rows.next().map_err(sq)? {
        let prefix = text(r.get_ref(0).map_err(sq)?);
        let key = text(r.get_ref(1).map_err(sq)?);
        let sc = match r.get_ref(7).map_err(sq)? {
            ValueRef::Real(f) => Some(f),
            ValueRef::Integer(i) => Some(i as f64),
            _ => None,
        };
        let item = Item {
            namespace: decode_ns(&prefix),
            key: key.clone(),
            value: json_value(r.get_ref(2).map_err(sq)?)?,
            created_at: text(r.get_ref(3).map_err(sq)?),
            updated_at: text(r.get_ref(4).map_err(sq)?),
        };
        page.push((sc, prefix, key, item));
    }
    drop(rows);
    drop(st);
    if plan.refresh {
        refresh_rows(c, page.iter().map(|(_, p, k, _)| (p.as_str(), k.as_str())));
    }
    Ok(page.into_iter().map(|(score, _, _, item)| SearchItem { item, score }).collect())
}

/// sqlite-vec's `vec_distance_cosine` / `vec_distance_L2` / `vec_distance_L1` over float32 blobs,
/// with its arithmetic (f32 accumulation for cosine and L2), so upstream's vector query runs as
/// is. NaN (a zero vector under cosine) is NULL in SQLite.
fn register_vec_functions(c: &Connection) -> rusqlite::Result<()> {
    use rusqlite::functions::{Context, FunctionFlags};
    let flags = FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC;
    let pair = |ctx: &Context<'_>| -> rusqlite::Result<(Vec<f32>, Vec<f32>)> {
        let blob = |i: usize| -> rusqlite::Result<Vec<f32>> {
            match ctx.get_raw(i) {
                ValueRef::Blob(b) => blob_f32(b).map_err(|e| rusqlite::Error::UserFunctionError(e.repr().into())),
                _ => Err(rusqlite::Error::UserFunctionError("Input must have type BLOB (compact format) or TEXT (JSON)".into())),
            }
        };
        let (a, b) = (blob(0)?, blob(1)?);
        if a.len() != b.len() {
            return Err(rusqlite::Error::UserFunctionError(
                format!("Vector dimension mistmatch. First vector has {} dimensions, while the second has {} dimensions.", a.len(), b.len()).into(),
            ));
        }
        Ok((a, b))
    };
    c.create_scalar_function("vec_distance_cosine", 2, flags, move |ctx| {
        let (a, b) = pair(ctx)?;
        let (mut dot, mut am, mut bm) = (0f32, 0f32, 0f32);
        for (x, y) in a.iter().zip(&b) {
            dot += x * y;
            am += x * x;
            bm += y * y;
        }
        let d = (1.0 - (dot as f64 / ((am as f64).sqrt() * (bm as f64).sqrt()))) as f32 as f64;
        Ok((!d.is_nan()).then_some(d))
    })?;
    c.create_scalar_function("vec_distance_L2", 2, flags, move |ctx| {
        let (a, b) = pair(ctx)?;
        let mut acc = 0f32;
        for (x, y) in a.iter().zip(&b) {
            let t = x - y;
            acc += t * t;
        }
        let d = (acc as f64).sqrt() as f32 as f64;
        Ok((!d.is_nan()).then_some(d))
    })?;
    c.create_scalar_function("vec_distance_L1", 2, flags, move |ctx| {
        let (a, b) = pair(ctx)?;
        let d: f64 = a.iter().zip(&b).map(|(x, y)| (*x as f64 - *y as f64).abs()).sum();
        Ok((!d.is_nan()).then_some(d))
    })
}

fn apply_migrations(c: &Connection, table: &str, migrations: &[&str]) -> Result<(), Error> {
    c.execute_batch(&format!(
        "
                CREATE TABLE IF NOT EXISTS {table} (
                    v INTEGER PRIMARY KEY
                )
                "
    ))
    .map_err(sq)?;
    let version: i64 = c
        .query_row(&format!("SELECT v FROM {table} ORDER BY v DESC LIMIT 1"), [], |r| r.get(0))
        .optional()
        .map_err(sq)?
        .unwrap_or(-1);
    for (v, sql) in migrations.iter().enumerate().skip((version + 1).max(0) as usize) {
        c.execute_batch(sql).map_err(sq)?;
        c.execute(&format!("INSERT INTO {table} (v) VALUES (?)"), [v as i64]).map_err(sq)?;
    }
    Ok(())
}

/// The regular (non-vector) search branch.
fn regular_search(c: &Connection, plan: SearchPlan) -> Result<Vec<SearchItem>, Error> {
    let (ns_cond, ns_args) = namespace_prefix_condition(&plan.prefix, "prefix");
    let mut q = format!(
        "
                    SELECT prefix, key, value, created_at, updated_at, expires_at, ttl_minutes, NULL as score
                    FROM store
                    WHERE {ns_cond}
                "
    );
    let mut args = ns_args;
    if !plan.conds.is_empty() {
        args.extend(plan.params.iter().cloned());
        q.push_str(" AND ");
        q.push_str(&plan.conds.join(" AND "));
    }
    q.push_str(" ORDER BY updated_at DESC LIMIT ? OFFSET ?");
    args.push(Sql::Integer(plan.limit));
    args.push(Sql::Integer(plan.offset));
    let mut st = c.prepare(&q).map_err(sq)?;
    let mut rows = st.query(params_from_iter(args.iter())).map_err(sq)?;
    let mut out: Vec<(String, String, Item)> = Vec::new();
    while let Some(r) = rows.next().map_err(sq)? {
        let prefix = text(r.get_ref(0).map_err(sq)?);
        let key = text(r.get_ref(1).map_err(sq)?);
        let item = Item {
            namespace: decode_ns(&prefix),
            key: key.clone(),
            value: json_value(r.get_ref(2).map_err(sq)?)?,
            created_at: text(r.get_ref(3).map_err(sq)?),
            updated_at: text(r.get_ref(4).map_err(sq)?),
        };
        out.push((prefix, key, item));
    }
    drop(rows);
    if plan.refresh {
        refresh_rows(c, out.iter().map(|(p, k, _)| (p.as_str(), k.as_str())));
    }
    Ok(out.into_iter().map(|(_, _, item)| SearchItem { item, score: None }).collect())
}

/// Refresh the TTL of searched rows, per prefix (errors are only logged upstream).
fn refresh_rows<'a>(c: &Connection, rows: impl Iterator<Item = (&'a str, &'a str)>) {
    let mut by_prefix: IndexMap<&str, Vec<&str>> = IndexMap::new();
    for (p, k) in rows {
        by_prefix.entry(p).or_default().push(k);
    }
    for (prefix, keys) in by_prefix {
        let marks = vec!["?"; keys.len()].join(",");
        let q = format!(
            "
                            UPDATE store
                            SET expires_at = DATETIME(CURRENT_TIMESTAMP, '+' || ttl_minutes || ' minutes')
                            WHERE prefix = ? AND key IN ({marks}) AND ttl_minutes IS NOT NULL
                        "
        );
        let args = std::iter::once(prefix).chain(keys);
        let _ = c.execute(&q, params_from_iter(args));
    }
}

/// `_get_batch_list_namespaces_queries`. Plain prefixes use upstream's indexable SQL; suffix
/// and wildcard paths (upstream's regex user function) match on the fetched prefixes.
fn list_namespaces(c: &Connection, conds: &[MatchCondition], max_depth: Option<usize>, limit: i64, offset: i64) -> Result<Vec<Vec<String>>, Error> {
    let mut wheres: Vec<String> = Vec::new();
    let mut args: Vec<Sql> = Vec::new();
    let mut in_rust: Vec<&MatchCondition> = Vec::new();
    for cond in conds {
        if cond.path.is_empty() {
            continue;
        }
        if !cond.suffix && !cond.path.iter().any(|p| p == "*") {
            let (w, a) = namespace_prefix_condition(&cond.path, "prefix");
            wheres.push(w);
            args.extend(a);
        } else {
            in_rust.push(cond);
        }
    }
    let where_sql = if wheres.is_empty() { String::new() } else { format!("WHERE {}", wheres.join(" AND ")) };
    let mut st = c.prepare(&format!("SELECT DISTINCT prefix FROM store {where_sql}")).map_err(sq)?;
    let mut rows = st.query(params_from_iter(args.iter())).map_err(sq)?;
    let mut prefixes: Vec<String> = Vec::new();
    while let Some(r) = rows.next().map_err(sq)? {
        let p = text(r.get_ref(0).map_err(sq)?);
        if in_rust.iter().all(|c| segment_match(c, &p)) {
            prefixes.push(p);
        }
    }
    if let Some(d) = max_depth {
        prefixes = prefixes.iter().map(|p| truncate_prefix(p, d)).collect();
    }
    // `SELECT DISTINCT … ORDER BY prefix` (BINARY collation: byte order)
    prefixes.sort();
    prefixes.dedup();
    Ok(sql_page(prefixes, limit, offset).iter().map(|p| decode_ns(p)).collect())
}

/// `_namespace_match_pattern` + `re.search`: `*` is exactly one non-empty segment; a prefix
/// match ends on a separator, a suffix match begins on one.
fn segment_match(c: &MatchCondition, prefix: &str) -> bool {
    let segs: Vec<&str> = prefix.split('.').collect();
    if segs.len() < c.path.len() {
        return false;
    }
    let ok = |s: &str, p: &String| if p == "*" { !s.is_empty() } else { s == p };
    if c.suffix {
        segs.iter().rev().zip(c.path.iter().rev()).all(|(s, p)| ok(s, p))
    } else {
        segs.iter().zip(c.path.iter()).all(|(s, p)| ok(s, p))
    }
}

/// The recursive `split` CTE of the `max_depth` query, step for step.
fn truncate_prefix(prefix: &str, max_depth: usize) -> String {
    let (mut truncated, mut remainder, mut depth) = (String::new(), prefix.to_string(), 0usize);
    loop {
        if depth == max_depth || remainder.is_empty() {
            return truncated;
        }
        let (head, rest) = match remainder.find('.') {
            Some(i) => (remainder[..i].to_string(), remainder[i + 1..].to_string()),
            None => (remainder.clone(), String::new()),
        };
        truncated = if depth == 0 { head } else { format!("{truncated}.{head}") };
        remainder = rest;
        depth += 1;
    }
}

/// `_prepare_batch_PUT_queries` + `_batch_put_ops`: deletes, then upserts, then vectors.
fn apply_puts(c: &Connection, puts: Puts, vector_rows: Vec<(String, String, String, Vec<u8>)>) -> Result<(), Error> {
    let mut deletes: IndexMap<String, Vec<String>> = IndexMap::new();
    let mut inserts: Vec<Vec<Sql>> = Vec::new();
    let now = now_micros() as i64;
    for ((ns, key), (value, _, ttl)) in puts {
        match value {
            None => deletes.entry(ns.join(".")).or_default().push(key),
            Some(v) => {
                let expires = ttl.map(|t| py_datetime_str(now + (t * 60_000_000.0).round() as i64)).map_or(Sql::Null, Sql::Text);
                let json = serde_json::to_vec(&Value::Object(v)).map_err(|e| Error::new("TypeError", e.to_string()))?;
                inserts.push(vec![Sql::Text(ns.join(".")), Sql::Text(key), Sql::Blob(json), expires, ttl.map_or(Sql::Null, Sql::Real)]);
            }
        }
    }
    for (prefix, keys) in deletes {
        let marks = vec!["?"; keys.len()].join(",");
        let args = std::iter::once(prefix).chain(keys);
        c.execute(&format!("DELETE FROM store WHERE prefix = ? AND key IN ({marks})"), params_from_iter(args)).map_err(sq)?;
    }
    // upstream sends one multi-row statement; chunk to stay under SQLite's variable limit
    for chunk in inserts.chunks(4000) {
        let values = vec!["(?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, ?, ?)"; chunk.len()].join(",");
        let q = format!(
            "
                INSERT OR REPLACE INTO store (prefix, key, value, created_at, updated_at, expires_at, ttl_minutes)
                VALUES {values}
            "
        );
        c.execute(&q, params_from_iter(chunk.iter().flatten())).map_err(sq)?;
    }
    for chunk in vector_rows.chunks(8000) {
        let values = vec!["(?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"; chunk.len()].join(",");
        let q = format!(
            "
                    INSERT OR REPLACE INTO store_vectors (prefix, key, field_name, embedding, created_at, updated_at)
                    VALUES {values}
                "
        );
        let args = chunk.iter().flat_map(|(p, k, f, e)| [Sql::Text(p.clone()), Sql::Text(k.clone()), Sql::Text(f.clone()), Sql::Blob(e.clone())]);
        c.execute(&q, params_from_iter(args)).map_err(sq)?;
    }
    Ok(())
}

/// The texts to embed for one put, with their field names (`path.{i}` when a path yields
/// several). Configured `"$"` is the whole value; op-level paths are always tokenized, so
/// an op-level `"$"` selects a key named `$` (as upstream).
fn put_texts(value: &Map<String, Value>, fields: &[String], op_level: bool) -> Vec<(String, String)> {
    let obj = Value::Object(value.clone());
    let mut out = Vec::new();
    for path in fields {
        let texts = if path == "$" && !op_level { vec![py_json(&obj)] } else { get_text_at_path(&obj, &tokenize_path(path)) };
        let many = texts.len() > 1;
        for (i, t) in texts.into_iter().enumerate() {
            out.push((if many { format!("{path}.{i}") } else { path.clone() }, t));
        }
    }
    out
}

// ------------------------------------------------------------------------------ filters

/// `_validate_filter_key` (`^[a-zA-Z0-9_.-]+$`; Python's `$` also matches before one
/// trailing newline).
fn validate_filter_key(key: &str) -> Result<(), Error> {
    let body = key.strip_suffix('\n').unwrap_or(key);
    if body.is_empty() || !body.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')) {
        return Err(Error::new(
            "ValueError",
            format!("Invalid filter key: '{key}'. Filter keys must contain only alphanumeric characters, underscores, dots, and hyphens."),
        ));
    }
    Ok(())
}

/// `orjson.dumps(value)` bytes (compact, keys in order).
fn orjson(v: &Value) -> Vec<u8> {
    serde_json::to_vec(v).unwrap_or_default()
}

/// JSON cannot carry inf/nan, so callers bridging from Python pass a non-finite float filter
/// operand as `{"$nonfinite": "inf" | "-inf" | "nan"}`.
fn nonfinite(v: &Value) -> Option<f64> {
    let m = v.as_object().filter(|m| m.len() == 1)?;
    match m.get("$nonfinite")?.as_str()? {
        "inf" => Some(f64::INFINITY),
        "-inf" => Some(f64::NEG_INFINITY),
        "nan" => Some(f64::NAN),
        _ => None,
    }
}

/// A Python `int`/`float` operand as `float(value)`.
fn num(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        other => nonfinite(other),
    }
}

/// The filter conditions of one search (`_prepare_batch_search_queries`).
fn filter_conditions(filter: Option<&Map<String, Value>>) -> Result<(Vec<String>, Vec<Sql>), Error> {
    let (mut conds, mut params) = (Vec::new(), Vec::new());
    for (key, value) in filter.into_iter().flatten() {
        validate_filter_key(key)?;
        let path = format!("json_extract(value, '$.{key}')");
        if let Some(f) = nonfinite(value) {
            conds.push(format!("{path} = ?"));
            params.push(Sql::Real(f));
            continue;
        }
        match value {
            Value::Object(ops) => {
                for (op, v) in ops {
                    let (cond, p) = filter_condition(key, op, v)?;
                    conds.push(cond);
                    params.extend(p);
                }
            }
            Value::String(s) => {
                conds.push(format!("{path} = ?"));
                params.push(Sql::Text(s.clone()));
            }
            Value::Null => conds.push(format!("{path} IS NULL")),
            Value::Bool(b) => conds.push(format!("{path} = {}", if *b { 1 } else { 0 })),
            Value::Number(n) => {
                conds.push(format!("{path} = ?"));
                params.push(Sql::Real(n.as_f64().unwrap_or(0.0)));
            }
            // compared as JSON text (decoded to str upstream)
            other => {
                conds.push(format!("{path} = ?"));
                params.push(Sql::Text(String::from_utf8_lossy(&orjson(other)).into_owned()));
            }
        }
    }
    Ok((conds, params))
}

/// `_get_filter_condition`. Non-scalar operands bind as `orjson.dumps` bytes (a BLOB), as
/// upstream does; Python bools are ints for the ordering operators.
fn filter_condition(key: &str, op: &str, value: &Value) -> Result<(String, Vec<Sql>), Error> {
    validate_filter_key(key)?;
    let path = format!("json_extract(value, '$.{key}')");
    let blob = || vec![Sql::Blob(orjson(value))];
    let ordering = |sym: &str| match (value, num(value)) {
        (_, Some(f)) => (format!("CAST({path} AS REAL) {sym} ?"), vec![Sql::Real(f)]),
        (Value::Bool(b), _) => (format!("CAST({path} AS REAL) {sym} ?"), vec![Sql::Real(*b as i64 as f64)]),
        (Value::String(s), _) => (format!("{path} {sym} ?"), vec![Sql::Text(s.clone())]),
        _ => (format!("{path} {sym} ?"), blob()),
    };
    let equality = |sym: &str, null: &str| match (value, num(value)) {
        (Value::String(s), _) => (format!("{path} {sym} ?"), vec![Sql::Text(s.clone())]),
        (Value::Null, _) => (format!("{path} {null}"), vec![]),
        (Value::Bool(b), _) => (format!("{path} {sym} {}", if *b { 1 } else { 0 }), vec![]),
        (_, Some(f)) => (format!("{path} {sym} ?"), vec![Sql::Real(f)]),
        _ => (format!("{path} {sym} ?"), blob()),
    };
    Ok(match op {
        "$eq" => equality("=", "IS NULL"),
        "$ne" => equality("!=", "IS NOT NULL"),
        "$gt" => ordering(">"),
        "$gte" => ordering(">="),
        "$lt" => ordering("<"),
        "$lte" => ordering("<="),
        other => return Err(Error::new("ValueError", format!("Unsupported operator: {other}"))),
    })
}

/// `_namespace_prefix_condition`: the namespace or its descendants (`GLOB`: case-sensitive,
/// metacharacters escaped).
fn namespace_prefix_condition(prefix: &[String], column: &str) -> (String, Vec<Sql>) {
    if prefix.is_empty() {
        return ("TRUE".into(), Vec::new());
    }
    let path = prefix.join(".");
    let glob = format!("{}.*", path.replace('[', "[[]").replace('*', "[*]").replace('?', "[?]"));
    (format!("({column} = ? OR {column} GLOB ?)"), vec![Sql::Text(path), Sql::Text(glob)])
}

// ------------------------------------------------------------------------------ vectors

/// `sqlite_vec.serialize_float32`: little-endian f32s.
pub fn f32_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn blob_f32(b: &[u8]) -> Result<Vec<f32>, Error> {
    if b.is_empty() {
        return Err(Error::new("OperationalError", "zero-length vectors are not supported."));
    }
    if !b.len().is_multiple_of(4) {
        return Err(Error::new("OperationalError", format!("Invalid float32 vector BLOB length. Must be divisible by 4, found {}", b.len())));
    }
    Ok(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

// ------------------------------------------------------------------------------ helpers

/// SQLite `LIMIT n`: a negative limit is no limit.
fn sql_limit(n: i64) -> Option<usize> {
    (n >= 0).then_some(n as usize)
}

/// SQLite `LIMIT limit OFFSET offset` (a negative offset counts as 0).
fn sql_page<T>(xs: Vec<T>, limit: i64, offset: i64) -> Vec<T> {
    let it = xs.into_iter().skip(offset.max(0) as usize);
    match sql_limit(limit) {
        Some(n) => it.take(n).collect(),
        None => it.collect(),
    }
}

fn decode_ns(text: &str) -> Vec<String> {
    text.split('.').map(String::from).collect()
}

fn text(v: ValueRef<'_>) -> String {
    match v {
        ValueRef::Null => String::new(),
        ValueRef::Integer(i) => i.to_string(),
        ValueRef::Real(f) => f.to_string(),
        ValueRef::Text(t) | ValueRef::Blob(t) => String::from_utf8_lossy(t).into_owned(),
    }
}

/// An item value: JSON as TEXT or (as upstream writes it) BLOB.
fn json_value(v: ValueRef<'_>) -> Result<Map<String, Value>, Error> {
    let bytes = match v {
        ValueRef::Text(t) | ValueRef::Blob(t) => t,
        _ => return Err(Error::new("TypeError", "store value is not JSON text")),
    };
    match serde_json::from_slice(bytes) {
        Ok(Value::Object(m)) => Ok(m),
        Ok(_) => Err(Error::new("TypeError", "store value is not a JSON object")),
        Err(e) => Err(Error::new("JSONDecodeError", e.to_string())),
    }
}

/// How Python's sqlite3 stores an aware UTC `datetime`: `isoformat(" ")`, fraction only when
/// non-zero.
fn py_datetime_str(us: i64) -> String {
    let iso = iso_from_micros(us.max(0) as u64).replacen('T', " ", 1);
    if us.rem_euclid(1_000_000) == 0 { iso.replacen(".000000", "", 1) } else { iso }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

impl BaseStore for SqliteStore {
    fn batch<'a>(&'a self, ops: Vec<Op>) -> BoxFuture<'a, Result<Vec<OpResult>, Error>> {
        Box::pin(SqliteStore::batch(self, ops))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quantum_agent_checkpoint::value::BoxFut;
    use quantum_agent_checkpoint::store::base::Embeddings;

    struct Fake;
    impl Embeddings for Fake {
        fn embed_documents(&self, texts: Vec<String>) -> BoxFut<Result<Vec<Vec<f32>>, Error>> {
            Box::pin(async move { Ok(texts.iter().map(|t| vec![t.len() as f32, t.chars().filter(|c| *c == 'a').count() as f32, 1.0]).collect()) })
        }
        fn embed_query(&self, text: String) -> BoxFut<Result<Vec<f32>, Error>> {
            Box::pin(async move { Ok(vec![text.len() as f32, 0.0, 1.0]) })
        }
    }

    fn ns(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| s.to_string()).collect()
    }

    fn put(n: &[&str], key: &str, v: Value, ttl: Option<f64>) -> Op {
        Op::Put { namespace: ns(n), key: key.into(), value: v.as_object().cloned(), index: IndexSpec::Default, ttl }
    }

    #[tokio::test]
    async fn roundtrip_search_list_ttl() {
        let s = SqliteStore::open(":memory:", None, Some(TtlConfig { refresh_on_read: Some(true), ..Default::default() })).unwrap();
        s.setup().unwrap();
        s.setup().unwrap();
        s.batch(vec![
            put(&["a", "b"], "k1", serde_json::json!({"x": 1, "t": "hi"}), None),
            put(&["a", "c"], "k2", serde_json::json!({"x": 5}), Some(-1.0)),
            put(&["ab"], "k3", serde_json::json!({"x": 9}), None),
        ])
        .await
        .unwrap();
        let r = s
            .batch(vec![
                Op::Get { namespace: ns(&["a", "b"]), key: "k1".into(), refresh_ttl: true },
                Op::Search {
                    namespace_prefix: ns(&["a"]),
                    filter: serde_json::json!({"x": {"$gt": 2}}).as_object().cloned(),
                    limit: 10,
                    offset: 0,
                    query: None,
                    refresh_ttl: false,
                },
                Op::ListNamespaces { match_conditions: vec![MatchCondition { suffix: true, path: ns(&["*"]) }], max_depth: Some(1), limit: 100, offset: 0 },
            ])
            .await
            .unwrap();
        let OpResult::Item(Some(i)) = &r[0] else { panic!("{r:?}") };
        assert_eq!(i.value["t"], "hi");
        assert_eq!(i.created_at.len(), 19);
        let OpResult::Items(found) = &r[1] else { panic!() };
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].item.key, "k2");
        assert_eq!(r[2], OpResult::Namespaces(vec![ns(&["a"]), ns(&["ab"])]));
        assert_eq!(s.sweep_ttl().unwrap(), 1);
        assert_eq!(s.sweep_ttl().unwrap(), 0);
        assert!(s.start_ttl_sweeper(Some(0.001)));
        assert!(s.stop_ttl_sweeper(None));
    }

    #[tokio::test]
    async fn vector_search_scores() {
        let ix = IndexConfig { dims: 3, embed: Arc::new(Fake), fields: None, text_fields: Some(vec!["t".into()]) };
        let s = SqliteStore::open(":memory:", Some(ix), None).unwrap();
        s.batch(vec![
            put(&["d"], "1", serde_json::json!({"t": "aaaa"}), None),
            put(&["d"], "2", serde_json::json!({"t": "bb"}), None),
            Op::Put { namespace: ns(&["d"]), key: "3".into(), value: serde_json::json!({"t": "c"}).as_object().cloned(), index: IndexSpec::Off, ttl: None },
        ])
        .await
        .unwrap();
        let r = s
            .batch(vec![Op::Search { namespace_prefix: ns(&["d"]), filter: None, limit: 10, offset: 0, query: Some("aaaa".into()), refresh_ttl: false }])
            .await
            .unwrap();
        let OpResult::Items(found) = &r[0] else { panic!() };
        // unindexed items are not candidates; best match first
        assert_eq!(found.iter().map(|x| x.item.key.as_str()).collect::<Vec<_>>(), vec!["1", "2"]);
        assert!((found[0].score.unwrap() - 1.0).abs() < 1e-6);
        assert_eq!(py_datetime_str(1_000_000), "1970-01-01 00:00:01+00:00");
        assert_eq!(py_datetime_str(1_000_005), "1970-01-01 00:00:01.000005+00:00");
        assert_eq!(truncate_prefix("a.b.c", 2), "a.b");
        assert_eq!(truncate_prefix("a", 3), "a");
    }
}
