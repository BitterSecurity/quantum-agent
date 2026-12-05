//! `langgraph.cache.sqlite`: [`SqliteCache`], a node cache in a SQLite table.

use std::sync::Mutex;

use quantum_agent_checkpoint::__private::{decode_writes, encode_writes};
use quantum_agent_checkpoint::cache::base::BaseCache;
use quantum_agent_checkpoint::value::CVal;

fn now_ts() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// `SqliteCache(path=…)` (`langgraph.cache.sqlite`): upstream's table (`ns, key, expiry,
/// encoding, val`), WAL journal, expired rows purged on read.
pub struct SqliteCache {
    conn: Mutex<rusqlite::Connection>,
}

impl SqliteCache {
    pub fn open(path: &str) -> rusqlite::Result<Self> {
        let c = rusqlite::Connection::open(path)?;
        c.query_row("PRAGMA journal_mode=WAL;", [], |_| Ok(()))?;
        c.execute_batch(
            "CREATE TABLE IF NOT EXISTS cache (
                ns TEXT,
                key TEXT,
                expiry REAL,
                encoding TEXT NOT NULL,
                val BLOB NOT NULL,
                PRIMARY KEY (ns, key)
            )",
        )?;
        Ok(SqliteCache {
            conn: Mutex::new(c),
        })
    }
}

impl BaseCache for SqliteCache {
    fn get(&self, ns: &str, key: &str) -> Option<Vec<(String, CVal)>> {
        let c = self.conn.lock().unwrap();
        let row: Option<(Option<f64>, Vec<u8>)> = c
            .query_row(
                "SELECT expiry, val FROM cache WHERE (ns, key) IN ((?, ?))",
                rusqlite::params![ns, key],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .ok();
        let (expiry, raw) = row?;
        if expiry.is_some_and(|e| now_ts() > e) {
            let _ = c.execute(
                "DELETE FROM cache WHERE (ns, key) = (?, ?)",
                rusqlite::params![ns, key],
            );
            return None;
        }
        decode_writes(&raw)
    }
    fn set(&self, ns: &str, key: &str, writes: Vec<(String, CVal)>, ttl: Option<u64>) {
        let expiry = ttl.map(|t| now_ts() + t as f64);
        let _ = self.conn.lock().unwrap().execute(
            "INSERT OR REPLACE INTO cache (ns, key, expiry, encoding, val) VALUES (?, ?, ?, ?, ?)",
            rusqlite::params![ns, key, expiry, "msgpack", encode_writes(&writes)],
        );
    }
    fn clear(&self, namespaces: Option<&[String]>) {
        let c = self.conn.lock().unwrap();
        match namespaces {
            None => {
                let _ = c.execute("DELETE FROM cache", []);
            }
            Some(ns) => {
                for n in ns {
                    let _ = c.execute("DELETE FROM cache WHERE (ns) IN (?)", [n]);
                }
            }
        }
    }
}
