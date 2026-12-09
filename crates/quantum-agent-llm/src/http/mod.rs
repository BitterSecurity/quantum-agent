//! What every HTTP provider wire shares: the client builder, the retry policy, the SSE
//! decoder and one POST with retries. Wire-specific parts (headers, bodies, error names) stay
//! with the wire.

pub mod client;
pub mod post;
pub mod retry;
pub mod sse;

pub use client::{BuildError, build_client, is_loopback_host};
pub use post::{Failure, post_with_retry, status_error};
pub use retry::{
    retry_after, retry_after_duration, retry_delay, should_retry, should_retry_header,
};
pub use sse::{Sse, SseEvent};

/// What a LiteLLM gateway's response headers say about the call ([`Served`](crate::model::Served)).
pub fn served(headers: &reqwest::header::HeaderMap) -> Option<crate::model::Served> {
    crate::model::Served::from_headers(
        headers
            .iter()
            .filter_map(|(k, v)| v.to_str().ok().map(|v| (k.as_str(), v))),
    )
}
