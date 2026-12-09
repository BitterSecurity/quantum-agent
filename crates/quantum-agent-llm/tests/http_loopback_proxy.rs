//! A loopback endpoint bypasses a system proxy. The environment is process-wide, so this file
//! holds the only test that sets it.
#![cfg(feature = "openai")]

mod common;

use std::time::Duration;

use common::{FakeServer, Reply};
use quantum_agent_llm::http::build_client;

#[tokio::test]
async fn loopback_is_never_sent_to_the_system_proxy() {
    let dead_proxy = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", l.local_addr().unwrap())
    };
    // SAFETY: this is the only test in the binary, and it sets the variables before any client exists.
    unsafe {
        for k in ["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"] {
            std::env::set_var(k, &dead_proxy);
        }
        for k in ["NO_PROXY", "no_proxy"] {
            std::env::remove_var(k);
        }
    }
    let srv = FakeServer::start(vec![Reply::json(200, r#"{"ok":true}"#)]);
    let c = build_client(&srv.base, Duration::from_secs(2), Duration::from_secs(2)).unwrap();
    let r = c
        .get(format!("{}/ping", srv.base))
        .send()
        .await
        .expect("loopback must not use the proxy");
    assert_eq!(r.status().as_u16(), 200);
    assert_eq!(srv.requests()[0].path, "/ping");
}
