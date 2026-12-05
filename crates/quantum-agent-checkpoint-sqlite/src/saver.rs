//! `SqliteSaver` port (`langgraph-checkpoint-sqlite` 3.1.3, MIT): the same two tables
//! (`checkpoints`, `writes`) and row contents. A checkpoint row holds the whole checkpoint,
//! channel values included, as one msgpack map; metadata is JSON text; a write row holds one
//! typed value. Typed values are spliced into the checkpoint map as raw msgpack, so a database
//! written by either side reads on the other.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::thread::SqliteThread;

use indexmap::IndexMap;
use rusqlite::{Connection, params, params_from_iter};
use serde_json::{Map, Value};

use crate::mpraw::{map_entries, write_map_header, write_str};
use quantum_agent_checkpoint::__private::saver_error;
use quantum_agent_checkpoint::base::{
    Checkpoint, CheckpointConfig, CheckpointTuple, Ckpt, DeltaHistory, Loaded, PendingWrite,
    PruneStrategy, special_idx,
};
use quantum_agent_checkpoint::serde::encrypted::Cipher;
use quantum_agent_checkpoint::serde::{Serde, Typed, b64, jsonplus, ser};
use quantum_agent_checkpoint::value::*;
use quantum_agent_checkpoint::*;

const SETUP: &str = "
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint BLOB,
    metadata BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);
CREATE TABLE IF NOT EXISTS writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    task_path TEXT NOT NULL DEFAULT '',
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    value BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);";

const ROW: &str = "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata FROM checkpoints";

pub struct SqliteSaver {
    db: SqliteThread<Db>,
    pub(crate) serde: Serde,
    /// The checkpoint documents being written (encoded, then sealed in place), reused from put to
    /// put: a put allocates only what it stores, not a document-sized buffer freed again at the
    /// end (the heap's top then shrank and grew back every call: minor page faults). Puts wait for
    /// the saver's thread holding their buffer, so concurrent puts each take one from this list.
    write_scratch: Mutex<Vec<Vec<u8>>>,
}

struct Db {
    conn: Connection,
    read_scratch: Vec<u8>,
}

/// Scratch kept after a call is at most this many bytes (one huge checkpoint does not pin its
/// size for the saver's life).
const SCRATCH_KEEP: usize = 4 << 20;

/// A row as read: (thread, ns, id, parent, checkpoint fields (JSON), channel values (raw
/// msgpack), metadata JSON).
type Row = (String, String, String, Option<String>, Map<String, Value>, Vec<(String, Vec<u8>)>, Value);

type Fetched = (Row, Vec<PendingWrite>);

fn keep_scratch(slot: &mut Vec<u8>, mut buf: Vec<u8>) {
    if buf.capacity() <= SCRATCH_KEEP {
        buf.clear();
        *slot = buf;
    }
}
/// msgpack (`rmpv`) → JSON; extension types become `{"$ext": code, "b64": …}`.
fn mp_json(v: rmpv::Value) -> Value {
    use rmpv::Value as M;
    match v {
        M::Nil => Value::Null,
        M::Boolean(b) => Value::Bool(b),
        M::Integer(i) => i.as_i64().map(Value::from).or_else(|| i.as_u64().map(Value::from)).unwrap_or(Value::Null),
        M::F32(f) => serde_json::Number::from_f64(f as f64).map_or(Value::Null, Value::Number),
        M::F64(f) => serde_json::Number::from_f64(f).map_or(Value::Null, Value::Number),
        M::String(s) => Value::String(s.into_str().unwrap_or_default()),
        M::Binary(b) => serde_json::json!({"$bytes": b64(&b)}),
        M::Array(a) => Value::Array(a.into_iter().map(mp_json).collect()),
        M::Map(m) => Value::Object(
            m.into_iter()
                .map(|(k, v)| (k.as_str().map(String::from).unwrap_or_else(|| k.to_string()), mp_json(v)))
                .collect(),
        ),
        M::Ext(code, data) => serde_json::json!({"$ext": code, "b64": b64(&data)}),
    }
}

fn decode(raw: &[u8]) -> Value {
    rmpv::decode::read_value(&mut &raw[..]).map(mp_json).unwrap_or(Value::Null)
}

/// A typed value as raw msgpack for the checkpoint map.
fn splice(t: &Typed, out: &mut Vec<u8>) {
    match &*t.kind {
        "msgpack" => out.extend_from_slice(&t.data),
        "null" => out.push(0xc0),
        "bytes" | "bytearray" => rmp::encode::write_bin(out, &t.data).expect("bin"),
        "json" => out.extend_from_slice(&ser(&serde_json::from_slice::<Value>(&t.data).unwrap_or(Value::Null))),
        other => {
            write_map_header(out, 2);
            write_str(out, "__typed__");
            write_str(out, other);
            write_str(out, "data");
            rmp::encode::write_bin(out, &t.data).expect("bin");
        }
    }
}

/// Encode a checkpoint map into `out`: scalar fields as JSON → msgpack, then the `n_values`
/// channel values that `values` writes straight into the document (no per-value buffer copied
/// in). `size_hint`: the values' bytes when known, so the document needs at most one grow, with
/// room for the 32 bytes a cipher's in-place seal adds.
fn encode(out: &mut Vec<u8>, fields: &[(&str, Value)], extra: &Map<String, Value>, n_values: usize, size_hint: usize, values: impl FnOnce(&mut Vec<u8>)) {
    out.reserve(size_hint + 512 + 32);
    write_map_header(out, fields.len() + 1 + extra.len());
    for (k, v) in extra.iter().map(|(k, v)| (k.as_str(), v)).chain(fields.iter().map(|(k, v)| (*k, v))) {
        write_str(out, k);
        rmp_serde::encode::write_named(out, v).expect("msgpack serialise");
    }
    write_str(out, "channel_values");
    write_map_header(out, n_values);
    values(out);
}

/// A checkpoint map split: (fields as JSON, channel values as raw msgpack slices of `raw`).
fn split(raw: &[u8]) -> Option<(Map<String, Value>, Vec<(String, &[u8])>)> {
    let mut fields = Map::new();
    let mut values = Vec::new();
    for (k, v) in map_entries(raw, 0)? {
        if k == "channel_values" {
            values = map_entries(v, 0)?;
        } else {
            fields.insert(k, decode(v));
        }
    }
    Some((fields, values))
}

/// A stored column that does not decode, as the driver's conversion error (upstream's
/// `loads_typed` / `json.loads` raise).
fn undecodable(col: usize, e: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> rusqlite::Error {
    rusqlite::Error::FromSqlConversionFailure(col, rusqlite::types::Type::Blob, e.into())
}

/// `_metadata_predicate`: one `json_extract` comparison per filter key.
fn metadata_predicate(filter: &Map<String, Value>) -> (Vec<String>, Vec<rusqlite::types::Value>) {
    use rusqlite::types::Value as S;
    let mut wheres = Vec::new();
    let mut vals = Vec::new();
    for (k, v) in filter {
        let key: String = k.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')).collect();
        let (op, val) = match v {
            Value::Null => ("IS ?", S::Null),
            Value::Bool(b) => ("= ?", S::Integer(*b as i64)),
            Value::Number(n) => ("= ?", n.as_i64().map(S::Integer).unwrap_or_else(|| S::Real(n.as_f64().unwrap_or(0.0)))),
            Value::String(s) => ("= ?", S::Text(s.clone())),
            other => ("= ?", S::Text(serde_json::to_string(other).unwrap_or_default())),
        };
        wheres.push(format!("json_extract(CAST(metadata AS TEXT), '$.{key}') {op}"));
        vals.push(val);
    }
    (wheres, vals)
}

/// One `ROW` result: the stored document into the scratch buffer, decrypted there; only the
/// channel values leave it (copied at their size).
fn row(serde: &Serde, r: &rusqlite::Row, scratch: &mut Vec<u8>) -> rusqlite::Result<Row> {
    let meta = match r.get_ref(6)?.as_bytes_or_null()? {
        None | Some([]) => Value::Null,
        Some(b) => serde_json::from_slice(b).map_err(|e| undecodable(6, e))?,
    };
    let kind: Option<String> = r.get(4)?;
    let mut buf = std::mem::take(scratch);
    buf.extend_from_slice(r.get_ref(5)?.as_bytes_or_null()?.unwrap_or_default());
    let body = serde.open_owned(Typed::new(kind.unwrap_or_else(|| "msgpack".into()), buf)).data;
    let (fields, values) = split(&body).ok_or_else(|| undecodable(5, "checkpoint is not a msgpack map"))?;
    let values = values.into_iter().map(|(k, v)| (k, v.to_vec())).collect();
    keep_scratch(scratch, body);
    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, fields, values, meta))
}

impl Db {
    fn rows(&mut self, serde: &Serde, sql: &str, args: Vec<rusqlite::types::Value>) -> rusqlite::Result<Vec<Row>> {
        let Db { conn, read_scratch: scratch } = self;
        let mut st = conn.prepare_cached(sql)?;
        st.query_map(params_from_iter(args), |r| row(serde, r, scratch))?.collect()
    }

    /// The rows a `SELECT rowid … ORDER BY …` names, in its order. The ordering query reads the
    /// primary-key index only: ordered whole (a list across namespaces, a metadata filter —
    /// `USE TEMP B-TREE FOR ORDER BY`), the rows themselves went through SQLite's sorter,
    /// every checkpoint document copied into a temporary b-tree. Same rows, same order.
    fn rows_ordered(&mut self, serde: &Serde, sql: &str, args: Vec<rusqlite::types::Value>) -> rusqlite::Result<Vec<Row>> {
        let Db { conn, read_scratch: scratch } = self;
        let tx = conn.transaction()?;
        let ids: Vec<i64> = {
            let mut st = tx.prepare_cached(sql)?;
            st.query_map(params_from_iter(args), |r| r.get(0))?.collect::<rusqlite::Result<_>>()?
        };
        let mut out = Vec::with_capacity(ids.len());
        {
            let mut st = tx.prepare_cached(&format!("{ROW} WHERE rowid = ?"))?;
            for id in ids {
                let mut rows = st.query([id])?;
                if let Some(r) = rows.next()? {
                    out.push(row(serde, r, scratch)?);
                }
            }
        }
        tx.commit()?;
        Ok(out)
    }

    /// Writes of a checkpoint in `writes_sort_key` order.
    fn writes(&self, thread: &str, ns: &str, id: &str) -> rusqlite::Result<Vec<PendingWrite>> {
        let mut st = self
            .conn
            .prepare_cached("SELECT task_id, channel, type, value, task_path, idx FROM writes WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?")?;
        let mut rows: Vec<(String, String, i64, PendingWrite)> = st
            .query_map(params![thread, ns, id], |r| {
                let task: String = r.get(0)?;
                let kind: Option<String> = r.get(2)?;
                let data: Option<Vec<u8>> = r.get(3)?;
                Ok((
                    r.get::<_, String>(4)?,
                    task.clone(),
                    r.get::<_, i64>(5)?,
                    PendingWrite { task_id: task, channel: r.get(1)?, value: Typed::new(kind.unwrap_or_default(), data.unwrap_or_default()) },
                ))
            })?
            .collect::<rusqlite::Result<_>>()?;
        rows.sort_by(|a, b| (&a.0, &a.1, a.2).cmp(&(&b.0, &b.1, b.2)));
        Ok(rows.into_iter().map(|r| r.3).collect())
    }

    fn with_writes(&self, rows: Vec<Row>) -> rusqlite::Result<Vec<Fetched>> {
        rows.into_iter()
            .map(|r| {
                let w = self.writes(&r.0, &r.1, &r.2)?;
                Ok((r, w))
            })
            .collect()
    }

    /// Upstream runs both deletes in one `cursor()` block: one transaction, one commit (one WAL
    /// sync), committed in its `finally` even when the second delete fails.
    fn delete_thread(&mut self, thread: &str) -> rusqlite::Result<()> {
        let tx = self.conn.transaction()?;
        let first = tx.execute("DELETE FROM checkpoints WHERE thread_id = ?", [thread]);
        let second = first.as_ref().ok().map(|_| tx.execute("DELETE FROM writes WHERE thread_id = ?", [thread]));
        tx.commit()?;
        first?;
        second.transpose()?;
        Ok(())
    }
}

impl SqliteSaver {
    /// Open (or create) a database file and its tables (`setup`); ":memory:" works too.
    pub fn open(path: &str) -> rusqlite::Result<Self> {
        Self::from_conn(Connection::open(path)?)
    }

    /// A saver on a connection the caller opened (`SqliteSaver(conn)`), e.g. with its own
    /// `PRAGMA synchronous`; creates the tables (`setup`).
    pub fn from_conn(conn: Connection) -> rusqlite::Result<Self> {
        conn.execute_batch(SETUP)?;
        let _ = conn.execute("ALTER TABLE writes ADD COLUMN task_path TEXT NOT NULL DEFAULT ''", []);
        let db = SqliteThread::spawn("sqlite-saver", Db { conn, read_scratch: Vec::new() })
            .map_err(|e| rusqlite::Error::SqliteFailure(rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_CANTOPEN), Some(format!("spawn the SQLite saver thread: {e}"))))?;
        Ok(SqliteSaver { db, serde: Serde::default(), write_scratch: Mutex::default() })
    }

    /// Encrypt checkpoints and writes (`SqliteSaver(conn, serde=EncryptedSerializer(…))`).
    pub fn with_cipher(mut self, cipher: Arc<dyn Cipher>) -> Self {
        self.serde = Serde { cipher: Some(cipher) };
        self
    }

    async fn fetch(&self, sql: String, args: Vec<rusqlite::types::Value>, read: fn(&mut Db, &Serde, &str, Vec<rusqlite::types::Value>) -> rusqlite::Result<Vec<Row>>) -> Result<Vec<Fetched>, Error> {
        let serde = self.serde.clone();
        self.db
            .call(move |db| {
                let rows = read(db, &serde, &sql, args)?;
                db.with_writes(rows)
            })
            .await
            .map_err(saver_error)
    }

    async fn select(&self, thread: &str, ns: &str, id: Option<&str>) -> Result<Option<Fetched>, Error> {
        use rusqlite::types::Value as S;
        let (sql, args) = match id {
            Some(id) => (
                format!("{ROW} WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?"),
                vec![S::Text(thread.into()), S::Text(ns.into()), S::Text(id.into())],
            ),
            None => (
                format!("{ROW} WHERE thread_id = ? AND checkpoint_ns = ? ORDER BY checkpoint_id DESC LIMIT 1"),
                vec![S::Text(thread.into()), S::Text(ns.into())],
            ),
        };
        Ok(self.fetch(sql, args, Db::rows).await?.into_iter().next())
    }

    fn loaded(&self, (row, writes): Fetched) -> Loaded {
        let (_, _, id, parent, fields, raw_values, meta) = row;
        let ckpt = Ckpt::from_stored(
            id,
            fields.get("ts").and_then(Value::as_str).unwrap_or_default().to_string(),
            fields.get("channel_versions"),
            fields.get("versions_seen"),
            fields.get("updated_channels").and_then(|u| serde_json::from_value(u.clone()).ok()),
        );
        let values = raw_values.into_iter().map(|(k, r)| (k, jsonplus::decode(&r))).collect();
        let pending = writes.into_iter().map(|w| (w.task_id, w.channel, self.serde.load(&w.value))).collect();
        Loaded { parent, ckpt, meta, values, pending }
    }

    fn tuple((row, writes): Fetched) -> CheckpointTuple {
        let (thread, ns, id, parent, mut fields, raw_values, meta) = row;
        let mut cp = Checkpoint { id: id.clone(), ..Default::default() };
        let take_map = |v: Option<Value>| -> IndexMap<String, Value> { v.and_then(|x| x.as_object().cloned()).unwrap_or_default().into_iter().collect() };
        cp.v = fields.remove("v").and_then(|v| v.as_i64()).unwrap_or(1);
        if let Some(Value::String(s)) = fields.remove("id") {
            cp.id = s;
        }
        cp.ts = fields.remove("ts").and_then(|v| v.as_str().map(String::from)).unwrap_or_default();
        cp.channel_versions = take_map(fields.remove("channel_versions"));
        cp.versions_seen = take_map(fields.remove("versions_seen")).into_iter().map(|(n, s)| (n, take_map(Some(s)))).collect();
        cp.updated_channels = fields.remove("updated_channels").and_then(|u| serde_json::from_value(u).ok());
        cp.extra = fields;
        cp.channel_values = raw_values.into_iter().map(|(k, r)| (k, Typed::new("msgpack", r))).collect();
        CheckpointTuple {
            config: CheckpointConfig::new(&thread, &ns, Some(&id)),
            checkpoint: cp,
            metadata: meta,
            parent_config: parent.as_deref().map(|p| CheckpointConfig::new(&thread, &ns, Some(p))),
            pending_writes: writes,
        }
    }

    async fn insert(&self, thread: &str, ns: &str, id: &str, parent: Option<&str>, body: impl FnOnce(&mut Vec<u8>), meta: &Value) -> Result<(), String> {
        let meta = serde_json::to_vec(meta).map_err(|e| e.to_string())?;
        let mut buf = self.write_scratch.lock().unwrap().pop().unwrap_or_default();
        body(&mut buf);
        // sealed in place (AES-EAX: the same buffer, 32 bytes longer)
        let body = self.serde.seal(Typed::new("msgpack", buf));
        let (thread, ns, id, parent) = (thread.to_string(), ns.to_string(), id.to_string(), parent.map(String::from));
        let (r, mut buf) = self
            .db
            .call(move |db| {
                let r = db
                    .conn
                    .prepare_cached("INSERT OR REPLACE INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata) VALUES (?, ?, ?, ?, ?, ?, ?)")
                    .and_then(|mut st| st.execute(params![thread, ns, id, parent, &*body.kind, &body.data, meta]))
                    .map(|_| ())
                    .map_err(|e| e.to_string());
                (r, body.data)
            })
            .await;
        let mut pool = self.write_scratch.lock().unwrap();
        if pool.iter().map(Vec::capacity).sum::<usize>() + buf.capacity() <= SCRATCH_KEEP {
            buf.clear();
            pool.push(buf);
        }
        r
    }

    async fn insert_writes(&self, thread: &str, ns: &str, id: &str, task_id: &str, task_path: &str, writes: Vec<(String, Typed)>) -> Result<(), String> {
        let all_special = writes.iter().all(|(c, _)| special_idx(c).is_some());
        let sql = if all_special {
            "INSERT OR REPLACE INTO writes (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, value) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
        } else {
            "INSERT OR IGNORE INTO writes (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, value) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
        };
        let (thread, ns, id, task_id, task_path) = (thread.to_string(), ns.to_string(), id.to_string(), task_id.to_string(), task_path.to_string());
        self.db
            .call(move |db| {
                let tx = db.conn.transaction().map_err(|e| e.to_string())?;
                {
                    let mut st = tx.prepare_cached(sql).map_err(|e| e.to_string())?;
                    for (i, (c, v)) in writes.iter().enumerate() {
                        let idx = special_idx(c).unwrap_or(i as i64);
                        st.execute(params![thread, ns, id, task_id, task_path, idx, c, &*v.kind, v.data]).map_err(|e| e.to_string())?;
                    }
                }
                tx.commit().map_err(|e| e.to_string())
            })
            .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn put(&self, thread: &str, ns: &str, ck: &Ckpt, meta: &Value, values: &[(String, CVal)], _new: &[(String, Version)], parent: Option<&str>) -> Result<(), Error> {
        let fields = [
            ("v", Value::from(4)),
            ("ts", Value::String(ck.ts.text())),
            ("id", Value::String(ck.id.clone())),
            ("channel_versions", Value::Object(ck.versions_json())),
            ("versions_seen", Value::Object(ck.seen_json())),
            ("updated_channels", serde_json::to_value(&ck.updated).unwrap_or(Value::Null)),
        ];
        let body = |out: &mut Vec<u8>| {
            encode(out, &fields, &Map::new(), values.len(), 0, |out| {
                for (k, v) in values {
                    write_str(out, k);
                    jsonplus::encode_cval_into(out, k, v);
                }
            })
        };
        self.insert(thread, ns, &ck.id, parent, body, meta).await.map_err(saver_error)
    }

    pub(crate) async fn put_writes(&self, thread: &str, ns: &str, id: &str, task_id: &str, writes: &[(String, CVal)], task_path: &str) -> Result<(), Error> {
        let enc: Vec<(String, Typed)> = writes.iter().map(|(c, v)| (c.clone(), self.serde.dump(c, v))).collect();
        self.insert_writes(thread, ns, id, task_id, task_path, enc).await.map_err(saver_error)
    }

    pub(crate) async fn get(&self, thread: &str, ns: &str, id: &str) -> Result<Option<Loaded>, Error> {
        Ok(self.select(thread, ns, Some(id)).await?.map(|f| self.loaded(f)))
    }

    pub(crate) async fn latest(&self, thread: &str, ns: &str) -> Result<Option<Loaded>, Error> {
        Ok(self.select(thread, ns, None).await?.map(|f| self.loaded(f)))
    }

    pub(crate) async fn list(&self, thread: &str, ns: &str, filter: Option<&Map<String, Value>>, before: Option<&str>, limit: Option<usize>) -> Result<Vec<Loaded>, Error> {
        let cfg = CheckpointConfig::new(thread, ns, None);
        let b = before.map(|id| CheckpointConfig::new(thread, ns, Some(id)));
        Ok(self.query(Some(&cfg), filter, b.as_ref(), limit).await?.into_iter().map(|f| self.loaded(f)).collect())
    }

    // ---- public face

    async fn query(&self, config: Option<&CheckpointConfig>, filter: Option<&Map<String, Value>>, before: Option<&CheckpointConfig>, limit: Option<usize>) -> Result<Vec<Fetched>, Error> {
        use rusqlite::types::Value as S;
        let mut wheres: Vec<String> = Vec::new();
        let mut args: Vec<S> = Vec::new();
        if let Some(c) = config {
            wheres.push("thread_id = ?".into());
            args.push(S::Text(c.thread_id.clone()));
            if !c.any_ns {
                wheres.push("checkpoint_ns = ?".into());
                args.push(S::Text(c.checkpoint_ns.clone()));
            }
            if let Some(id) = &c.checkpoint_id {
                wheres.push("checkpoint_id = ?".into());
                args.push(S::Text(id.clone()));
            }
        }
        if let Some(f) = filter {
            let (w, a) = metadata_predicate(f);
            wheres.extend(w);
            args.extend(a);
        }
        // a `before` without a checkpoint id compares with NULL and matches no row, as in upstream's `SqliteSaver`
        if let Some(b) = before {
            wheres.push("checkpoint_id < ?".into());
            args.push(b.checkpoint_id.clone().map_or(S::Null, S::Text));
        }
        let mut sql = "SELECT rowid FROM checkpoints".to_string();
        if !wheres.is_empty() {
            sql.push_str(&format!(" WHERE {}", wheres.join(" AND ")));
        }
        sql.push_str(" ORDER BY checkpoint_id DESC");
        if let Some(n) = limit {
            sql.push_str(&format!(" LIMIT {n}"));
        }
        self.fetch(sql, args, Db::rows_ordered).await
    }

    pub(crate) async fn get_tuple(&self, config: &CheckpointConfig) -> Result<Option<CheckpointTuple>, Error> {
        Ok(self.select(&config.thread_id, &config.checkpoint_ns, config.checkpoint_id.as_deref()).await?.map(Self::tuple))
    }

    pub(crate) async fn list_tuples(&self, config: Option<&CheckpointConfig>, filter: Option<&Map<String, Value>>, before: Option<&CheckpointConfig>, limit: Option<usize>) -> Result<Vec<CheckpointTuple>, Error> {
        Ok(self.query(config, filter, before, limit).await?.into_iter().map(Self::tuple).collect())
    }

    pub(crate) async fn put_checkpoint(&self, config: &CheckpointConfig, checkpoint: Checkpoint, meta: Value, _new: &IndexMap<String, Value>) -> Result<CheckpointConfig, Error> {
        let fields = [
            ("v", Value::from(checkpoint.v)),
            ("ts", Value::String(checkpoint.ts.clone())),
            ("id", Value::String(checkpoint.id.clone())),
            ("channel_versions", serde_json::to_value(&checkpoint.channel_versions).unwrap_or_default()),
            ("versions_seen", serde_json::to_value(&checkpoint.versions_seen).unwrap_or_default()),
            ("updated_channels", serde_json::to_value(&checkpoint.updated_channels).unwrap_or(Value::Null)),
        ];
        let stored = || checkpoint.channel_values.iter().filter(|(_, t)| !t.is_empty_marker());
        let hint: usize = stored().map(|(k, t)| k.len() + 5 + t.data.len() + 5).sum();
        let body = |out: &mut Vec<u8>| {
            encode(out, &fields, &checkpoint.extra, stored().count(), hint, |out| {
                for (k, t) in stored() {
                    write_str(out, k);
                    splice(t, out);
                }
            })
        };
        let (thread, ns) = (&config.thread_id, &config.checkpoint_ns);
        self.insert(thread, ns, &checkpoint.id, config.checkpoint_id.as_deref(), body, &meta).await.map_err(saver_error)?;
        Ok(CheckpointConfig::new(thread, ns, Some(&checkpoint.id)))
    }

    pub(crate) async fn put_writes_typed(&self, config: &CheckpointConfig, writes: &[(String, Typed)], task_id: &str, task_path: &str) -> Result<(), Error> {
        let Some(id) = &config.checkpoint_id else { return Ok(()) };
        self.insert_writes(&config.thread_id, &config.checkpoint_ns, id, task_id, task_path, writes.to_vec()).await.map_err(saver_error)
    }

    pub(crate) async fn delete_thread(&self, thread: &str) -> Result<(), Error> {
        let thread = thread.to_string();
        self.db.call(move |db| db.delete_thread(&thread)).await.map_err(saver_error)
    }

    pub(crate) async fn delete_for_runs(&self, run_ids: &[String]) -> Result<(), Error> {
        if run_ids.is_empty() {
            return Ok(());
        }
        let run_ids = run_ids.to_vec();
        self.db
            .call(move |db| {
                let marks = vec!["?"; run_ids.len()].join(", ");
                let tx = db.conn.transaction()?;
                tx.execute(
                    &format!(
                        "DELETE FROM writes WHERE (thread_id, checkpoint_ns, checkpoint_id) IN (
                    SELECT thread_id, checkpoint_ns, checkpoint_id FROM checkpoints WHERE json_extract(CAST(metadata AS TEXT), '$.run_id') IN ({marks}))"
                    ),
                    params_from_iter(&run_ids),
                )?;
                tx.execute(&format!("DELETE FROM checkpoints WHERE json_extract(CAST(metadata AS TEXT), '$.run_id') IN ({marks})"), params_from_iter(&run_ids))?;
                tx.commit()
            })
            .await
            .map_err(saver_error)
    }

    pub(crate) async fn copy_thread(&self, source: &str, target: &str) -> Result<(), Error> {
        let (source, target) = (source.to_string(), target.to_string());
        self.db
            .call(move |db| {
                let tx = db.conn.transaction()?;
                tx.execute(
                    "INSERT OR IGNORE INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata)
             SELECT ?2, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata FROM checkpoints WHERE thread_id = ?1",
                    params![source, target],
                )?;
                tx.execute(
                    "INSERT OR IGNORE INTO writes (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, value)
             SELECT ?2, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, value FROM writes WHERE thread_id = ?1",
                    params![source, target],
                )?;
                tx.commit()
            })
            .await
            .map_err(saver_error)
    }

    pub(crate) async fn prune(&self, thread_ids: &[String], strategy: PruneStrategy) -> Result<(), Error> {
        let thread_ids = thread_ids.to_vec();
        self.db
            .call(move |db| {
                for t in &thread_ids {
                    match strategy {
                        PruneStrategy::Delete => db.delete_thread(t)?,
                        PruneStrategy::KeepLatest => {
                            let tx = db.conn.transaction()?;
                            let keep = "SELECT thread_id, checkpoint_ns, MAX(checkpoint_id) FROM checkpoints WHERE thread_id = ?1 GROUP BY thread_id, checkpoint_ns";
                            tx.execute(&format!("DELETE FROM writes WHERE thread_id = ?1 AND (thread_id, checkpoint_ns, checkpoint_id) NOT IN ({keep})"), [t])?;
                            tx.execute(&format!("DELETE FROM checkpoints WHERE thread_id = ?1 AND (thread_id, checkpoint_ns, checkpoint_id) NOT IN ({keep})"), [t])?;
                            tx.commit()?;
                        }
                    }
                }
                Ok::<_, rusqlite::Error>(())
            })
            .await
            .map_err(saver_error)
    }

    pub(crate) async fn delta_channel_history(&self, config: &CheckpointConfig, channels: &[String]) -> Result<IndexMap<String, DeltaHistory>, Error> {
        let mut out: IndexMap<String, DeltaHistory> = channels.iter().map(|c| (c.clone(), DeltaHistory::default())).collect();
        if channels.is_empty() {
            return Ok(out);
        }
        let Some(target) = self.get_tuple(config).await? else { return Ok(out) };
        let mut remaining: Vec<String> = channels.to_vec();
        let mut collected: HashMap<String, Vec<PendingWrite>> = HashMap::new();
        let mut cur = target.parent_config;
        while let Some(pc) = cur {
            if remaining.is_empty() {
                break;
            }
            let Some(t) = self.get_tuple(&pc).await? else { break };
            for w in t.pending_writes.iter().rev() {
                if remaining.contains(&w.channel) {
                    collected.entry(w.channel.clone()).or_default().push(w.clone());
                }
            }
            remaining.retain(|ch| match t.checkpoint.channel_values.get(ch) {
                Some(v) => {
                    out[ch.as_str()].seed = Some(v.clone());
                    false
                }
                None => true,
            });
            cur = t.parent_config;
        }
        for (ch, mut w) in collected {
            w.reverse();
            out[ch.as_str()].writes = w;
        }
        Ok(out)
    }
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SqliteSaver>();
};

quantum_agent_checkpoint::async_checkpoint_saver!(SqliteSaver);

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// `delete_thread` deletes both tables' rows in one transaction, one commit (upstream's one
    /// `cursor()` block): one WAL sync per call, not one per table.
    #[tokio::test]
    async fn delete_thread_is_one_transaction() {
        let s = SqliteSaver::open(":memory:").unwrap();
        let cfg = CheckpointConfig::new("t", "", None);
        let ck = Checkpoint { id: "c1".into(), ..Default::default() };
        let saved = s.put_checkpoint(&cfg, ck, serde_json::json!({}), &IndexMap::new()).await.unwrap();
        s.put_writes_typed(&saved, &[("a".into(), Typed::new("msgpack", vec![0xc0]))], "task", "").await.unwrap();
        let commits = Arc::new(AtomicUsize::new(0));
        let n = commits.clone();
        s.db.call(move |db| {
            db.conn.commit_hook(Some(move || {
                n.fetch_add(1, Ordering::SeqCst);
                false
            }))
        })
        .await;
        s.delete_thread("t").await.unwrap();
        assert_eq!(commits.load(Ordering::SeqCst), 1);
        let left: i64 = s.db.call(|db| db.conn.query_row("SELECT (SELECT count(*) FROM checkpoints) + (SELECT count(*) FROM writes)", [], |r| r.get(0)).unwrap()).await;
        assert_eq!(left, 0);
    }

    /// `from_conn` keeps the caller's connection settings and creates the tables.
    #[tokio::test]
    async fn from_conn_keeps_connection_pragmas() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch("PRAGMA synchronous=OFF").unwrap();
        let s = SqliteSaver::from_conn(conn).unwrap();
        let cfg = CheckpointConfig::new("t", "", None);
        s.put_checkpoint(&cfg, Checkpoint { id: "c1".into(), ..Default::default() }, serde_json::json!({}), &IndexMap::new()).await.unwrap();
        let got: (i64, i64) = s
            .db
            .call(|db| {
                let sync: i64 = db.conn.query_row("PRAGMA synchronous", [], |r| r.get(0)).unwrap();
                let rows: i64 = db.conn.query_row("SELECT count(*) FROM checkpoints", [], |r| r.get(0)).unwrap();
                (sync, rows)
            })
            .await;
        assert_eq!(got, (0, 1));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_blocked_write_does_not_stop_the_runtime() {
        let dir = std::env::temp_dir().join(format!("lg-sqlite-blocked-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ck.db");
        let _ = std::fs::remove_file(&path);
        let s = Arc::new(SqliteSaver::open(path.to_str().unwrap()).unwrap());
        let lock = Connection::open(&path).unwrap();
        lock.execute_batch("BEGIN EXCLUSIVE").unwrap();
        let saver = s.clone();
        let put = tokio::spawn(async move {
            let cfg = CheckpointConfig::new("t", "", None);
            saver.put_checkpoint(&cfg, Checkpoint { id: "c1".into(), ..Default::default() }, serde_json::json!({}), &IndexMap::new()).await
        });
        let ticks = Arc::new(AtomicUsize::new(0));
        let t = ticks.clone();
        let other = tokio::spawn(async move {
            for _ in 0..100 {
                t.fetch_add(1, Ordering::SeqCst);
                tokio::task::yield_now().await;
            }
        });
        other.await.unwrap();
        assert_eq!(ticks.load(Ordering::SeqCst), 100);
        assert!(!put.is_finished(), "the save waits for the lock");
        lock.execute_batch("COMMIT").unwrap();
        put.await.unwrap().unwrap();
        let tuple = s.get_tuple(&CheckpointConfig::new("t", "", None)).await.unwrap();
        assert_eq!(tuple.map(|t| t.checkpoint.id), Some("c1".to_string()));
        drop(s);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
