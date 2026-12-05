use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use quantum_agent::errors::fail;
use quantum_agent::prelude::*;
use quantum_agent_checkpoint_sqlite::SqliteSaver;
use serde_json::json;

const MODES: [&str; 2] = ["error", "crash"];

fn charge(dir: &Path) {
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("effects.log")).expect("effects.log");
    f.write_all(b"charge\n").and_then(|_| f.sync_all()).expect("write effect");
}

fn charges(dir: &Path) -> usize {
    std::fs::read_to_string(dir.join("effects.log")).map(|s| s.lines().count()).unwrap_or(0)
}

fn graph(dir: PathBuf, mode: &'static str, phase: u8, grace: Duration) -> Graph {
    let mut g = StateGraph::new([("charged", Reducer::Last), ("flaky", Reducer::Last)]);
    let d1 = dir.clone();
    g.add_node(
        "charge",
        node_fn(move |_, _ctx: NodeCtx| {
            let d = d1.clone();
            async move {
                charge(&d);
                Ok(vec![("charged".to_string(), CVal::json(json!(true)))])
            }
        }),
    )
    .unwrap();
    g.add_node(
        "flaky",
        node_fn(move |_, _ctx: NodeCtx| {
            let d = dir.clone();
            async move {
                if phase == 1 {
                    let t = Instant::now();
                    while charges(&d) == 0 && t.elapsed() < Duration::from_secs(5) {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                    tokio::time::sleep(grace).await;
                    if mode == "crash" {
                        std::process::abort();
                    }
                    return Err(fail("RuntimeError", "transient failure"));
                }
                Ok(vec![("flaky".to_string(), CVal::json(json!("ok")))])
            }
        }),
    )
    .unwrap();
    for n in ["charge", "flaky"] {
        g.add_edge(START, n).unwrap();
        g.add_edge(n, END).unwrap();
    }
    g.compile(CompileOpts::default()).unwrap()
}

async fn phase(mode: &'static str, dir: PathBuf, phase: u8, grace: Duration, durability: Durability) -> Result<(), String> {
    let saver = Saver::new(SqliteSaver::open(dir.join("ck.sqlite").to_str().unwrap()).map_err(|e| e.to_string())?);
    let input = if phase == 1 { Input::Value(json!({})) } else { Input::None };
    let opts = RunOpts { durability, ..Default::default() };
    invoke(&Arc::new(graph(dir, mode, phase, grace)), &saver, "t1", input, &opts, &mut |_| {}).await.map_err(|e| format!("{e:?}"))
}

/// What phase 1 left on disk: whether the latest checkpoint has a `charged` write (Python's `saved`).
fn charge_saved(dir: &Path) -> bool {
    let db = rusqlite::Connection::open(dir.join("ck.sqlite")).expect("db");
    let Ok(cid) = db.query_row::<String, _, _>(
        "SELECT checkpoint_id FROM checkpoints WHERE thread_id='t1' AND checkpoint_ns='' ORDER BY checkpoint_id DESC LIMIT 1",
        [],
        |r| r.get(0),
    ) else {
        return false;
    };
    db.query_row("SELECT count(*) FROM writes WHERE thread_id='t1' AND checkpoint_id=?1 AND channel='charged'", [cid], |r| r.get::<_, i64>(0))
        .expect("writes")
        > 0
}

fn durability(s: &str) -> Durability {
    match s {
        "async" => Durability::Async,
        "sync" => Durability::Sync,
        other => panic!("durability {other}: async|sync"),
    }
}

/// `resume_effects [reps] [grace_ms] [async|sync]` (default 1, 200, async): each mode `reps` times,
/// one JSON line each with the tally of charges per run. `grace_ms` is how long `flaky` waits after
/// the charge is on disk before it fails.
#[tokio::main]
async fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("--phase") {
        let mode = MODES.into_iter().find(|m| *m == a[2]).expect("mode");
        let grace = Duration::from_millis(a[5].parse().expect("grace"));
        let r = phase(mode, PathBuf::from(&a[3]), a[4].parse().expect("phase"), grace, durability(&a[6])).await;
        if let Err(e) = &r {
            eprintln!("{e}");
        }
        std::process::exit(r.is_err() as i32);
    }
    let reps: usize = a.get(1).map_or(1, |x| x.parse().expect("reps"));
    let grace_ms: u64 = a.get(2).map_or(200, |x| x.parse().expect("grace_ms"));
    let dur = a.get(3).cloned().unwrap_or_else(|| "async".into());
    durability(&dur);
    let me = std::env::current_exe().expect("exe");
    let root = std::env::temp_dir().join(format!("lgrs-effects-{}", std::process::id()));
    for mode in MODES {
        let (mut tally, mut saved, mut resume_failed) = (BTreeMap::<usize, usize>::new(), BTreeMap::<bool, usize>::new(), 0);
        for i in 0..reps {
            let dir = root.join(format!("{mode}-{i}"));
            std::fs::create_dir_all(&dir).expect("dir");
            let run = |p: &str| Command::new(&me).args(["--phase", mode, dir.to_str().unwrap(), p, &grace_ms.to_string(), &dur]).output().expect("spawn");
            run("1");
            *saved.entry(charge_saved(&dir)).or_default() += 1;
            let p2 = run("2");
            *tally.entry(charges(&dir)).or_default() += 1;
            resume_failed += !p2.status.success() as usize;
        }
        println!("{}", json!({"runtime": format!("quantum-agent (SqliteSaver, durability {dur})"), "shape": "parallel", "mode": mode, "grace_ms": grace_ms,
                              "reps": reps, "charges": tally, "charge_write_saved": saved, "resume_failed": resume_failed}));
    }
    let _ = std::fs::remove_dir_all(&root);
}
