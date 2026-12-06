//! The agent against recorded runs of the Python twin (`tests/cassettes/<task>.py.1.jsonl`,
//! written by `python/proxy.py`): a local server answers the n-th request with the n-th recorded
//! response, and every request the agent sends must be the bytes the twin sent: the recorded
//! body as openai-python serializes it (`openapi_dumps`: keys in order, `separators=(",", ":")`,
//! `ensure_ascii=False`).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

fn app() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

type Seen = Arc<Mutex<Vec<Vec<u8>>>>;

/// One HTTP/1.1 exchange: record the body, answer with the next recorded response.
async fn exchange(mut sock: TcpStream, recorded: &[Value], seen: &Seen) -> std::io::Result<()> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let head_end = loop {
        let n = sock.read(&mut chunk).await?;
        if n == 0 {
            return Ok(());
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).to_lowercase();
    let len: usize = head
        .lines()
        .find_map(|l| l.strip_prefix("content-length:"))
        .map_or(0, |v| v.trim().parse().unwrap());
    while buf.len() < head_end + len {
        let n = sock.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let body = buf[head_end..head_end + len].to_vec();
    let i = {
        let mut seen = seen.lock().unwrap();
        seen.push(body);
        seen.len() - 1
    };
    let (status, ctype, payload) = match recorded.get(i) {
        Some(r) => (
            r["status"].as_u64().unwrap(),
            if r["stream"] == true {
                "text/event-stream"
            } else {
                "application/json"
            },
            r["response"].as_str().unwrap().to_string(),
        ),
        None => (
            500,
            "text/plain",
            format!("the cassette has {} exchanges", recorded.len()),
        ),
    };
    let reply = format!(
        "HTTP/1.1 {status} X\r\ncontent-type: {ctype}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
        payload.len()
    );
    sock.write_all(reply.as_bytes()).await?;
    sock.shutdown().await
}

async fn replay(task: &str) {
    let text =
        std::fs::read_to_string(app().join(format!("tests/cassettes/{task}.py.1.jsonl"))).unwrap();
    let recorded: Arc<Vec<Value>> = Arc::new(
        text.lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect(),
    );
    let tasks: Value =
        serde_json::from_str(&std::fs::read_to_string(app().join("tasks/tasks.json")).unwrap())
            .unwrap();
    let question = tasks["tasks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["id"] == task)
        .unwrap()["question"]
        .as_str()
        .unwrap()
        .to_string();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let seen: Seen = Arc::default();
    let server = {
        let (recorded, seen) = (recorded.clone(), seen.clone());
        tokio::spawn(async move {
            while let Ok((sock, _)) = listener.accept().await {
                exchange(sock, &recorded, &seen).await.unwrap();
            }
        })
    };

    let tmp = std::env::temp_dir().join(format!("fs-agent-replay-{task}-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(tmp.join("key"), "replay\n").unwrap();
    let ask = fs_agent::Ask {
        root: app().join("tasks/fixture"),
        thread: None,
        db: tmp.join("threads.sqlite"),
        question,
    };
    let model_name = recorded[0]["request"]["model"]
        .as_str()
        .unwrap()
        .to_string();
    let key = tmp.join("key").to_string_lossy().into_owned();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let model = || fs_agent::model(&format!("http://127.0.0.1:{port}/v1"), &model_name, &key);
    fs_agent::run(model, &ask, &mut out, &mut err)
        .await
        .unwrap();
    server.abort();
    let _ = std::fs::remove_dir_all(&tmp);

    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), recorded.len(), "requests sent");
    for (i, (sent, rec)) in seen.iter().zip(recorded.iter()).enumerate() {
        let parsed: Value = serde_json::from_slice(sent).unwrap();
        assert_eq!(
            parsed, rec["request"],
            "request {i} differs from the twin's"
        );
        let twin = serde_json::to_vec(&rec["request"]).unwrap();
        assert!(
            *sent == twin,
            "request {i} has the twin's fields but not its bytes"
        );
    }
    let streamed: String = recorded
        .iter()
        .map(|r| r["assistant"]["content"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(String::from_utf8(out).unwrap(), format!("{streamed}\n"));
    let calls: Vec<String> = recorded
        .iter()
        .flat_map(|r| {
            r["assistant"]["tool_calls"]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
        .map(|c| format!("-> {}", c["name"].as_str().unwrap()))
        .collect();
    let err = String::from_utf8(err).unwrap();
    assert!(err.starts_with("thread "), "{err}");
    assert_eq!(
        err.lines()
            .filter(|l| l.starts_with("-> "))
            .map(String::from)
            .collect::<Vec<_>>(),
        calls
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn find_def_sends_the_twins_requests() {
    replay("find-def").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn cli_commands_sends_the_twins_requests() {
    replay("cli-commands").await;
}
