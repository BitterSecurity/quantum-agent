//! One POST with openai-python's retry policy.

use std::time::Duration;

use super::retry::{retry_after_duration, retry_delay, should_retry, should_retry_header};
use crate::model::{LlmError, Wire};

/// A request that did not end in a success status.
#[derive(Debug)]
pub enum Failure {
    /// No response: a timeout or a connection error, after the retries.
    Transport {
        /// The failure was a timeout.
        timeout: bool,
    },
    /// An error status the policy does not retry (or no retries are left); the response is
    /// unread.
    Status(reqwest::Response),
}

/// POST `body` to `url`, retrying timeouts, connection errors and retryable statuses up to
/// `max_retries` times. `headers(attempt)` are the headers of attempt `attempt` (0 for the
/// first). The success response and the retries taken.
pub async fn post_with_retry(
    client: &reqwest::Client,
    url: &str,
    body: &[u8],
    max_retries: usize,
    headers: impl Fn(usize) -> Vec<(String, String)>,
) -> Result<(reqwest::Response, usize), Failure> {
    let mut attempt = 0;
    loop {
        let remaining = max_retries - attempt;
        let mut rb = client.post(url);
        for (k, v) in headers(attempt) {
            rb = rb.header(k, v);
        }
        match rb.body(body.to_vec()).send().await {
            Err(e) => {
                if remaining > 0 {
                    tokio::time::sleep(retry_delay(attempt, None)).await;
                    attempt += 1;
                    continue;
                }
                return Err(Failure::Transport {
                    timeout: e.is_timeout(),
                });
            }
            Ok(resp) if !resp.status().is_success() => {
                if remaining > 0 && should_retry(resp.status(), resp.headers()) {
                    let d: Duration = retry_delay(attempt, Some(resp.headers()));
                    drop(resp);
                    tokio::time::sleep(d).await;
                    attempt += 1;
                    continue;
                }
                return Err(Failure::Status(resp));
            }
            Ok(resp) => return Ok((resp, attempt)),
        }
    }
}

/// The [`LlmError`] of a reply with an error status: its body classified (OpenAI, Anthropic,
/// FastAPI and plain-text shapes, a gateway's nested provider message unwrapped), with the
/// `retry-after` and `x-should-retry` the service sent.
pub async fn status_error(wire: Wire, resp: reqwest::Response) -> LlmError {
    let status = resp.status().as_u16();
    let retry_after = retry_after_duration(resp.headers());
    let verdict = should_retry_header(resp.headers());
    let text = resp.text().await.unwrap_or_default();
    LlmError::from_status(wire, status, retry_after, &text).with_should_retry(verdict)
}
