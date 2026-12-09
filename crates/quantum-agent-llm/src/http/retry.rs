//! openai-python's retry policy (`_should_retry`, `_parse_retry_after_header`,
//! `_calculate_retry_timeout`), which the other wires follow as well.

use std::time::Duration;

use reqwest::StatusCode;
use reqwest::header::HeaderMap;

/// `_parse_retry_after_header` (seconds; dates are not parsed).
///
/// A LiteLLM proxy does not pass a provider's `retry-after` on as its own header: it arrives as
/// `llm_provider-retry-after` (measured on v1.113.0 with an upstream 429), so those names are
/// read after the plain ones.
pub fn retry_after(h: &HeaderMap) -> Option<f64> {
    for (name, div) in [
        ("retry-after-ms", 1000.0),
        ("retry-after", 1.0),
        ("llm_provider-retry-after-ms", 1000.0),
        ("llm_provider-retry-after", 1.0),
    ] {
        if let Some(v) = h.get(name).and_then(|v| v.to_str().ok())
            && let Ok(d) = v.trim().parse::<f64>()
        {
            return Some(
                if d.is_infinite()
                    && !matches!(
                        v.trim().to_lowercase().as_str(),
                        "inf" | "+inf" | "infinity" | "+infinity"
                    )
                {
                    121.0
                } else {
                    d / div
                },
            );
        }
    }
    None
}

/// [`retry_after`] as a duration: a finite, non-negative wait.
pub fn retry_after_duration(h: &HeaderMap) -> Option<Duration> {
    retry_after(h)
        .filter(|s| s.is_finite() && *s >= 0.0)
        .map(Duration::from_secs_f64)
}

/// The `x-should-retry` verdict of a reply (`true` / `false`), when it carries one.
pub fn should_retry_header(h: &HeaderMap) -> Option<bool> {
    match h.get("x-should-retry").and_then(|v| v.to_str().ok()) {
        Some("true") => Some(true),
        Some("false") => Some(false),
        _ => None,
    }
}

/// `_should_retry`: `x-should-retry` decides when present, else 408, 409, 429 and 5xx; a
/// `retry-after` beyond 120 s never retries.
pub fn should_retry(status: StatusCode, headers: &HeaderMap) -> bool {
    if let Some(ra) = retry_after(headers)
        && ra.is_finite()
        && ra > 120.0
    {
        return false;
    }
    if let Some(v) = should_retry_header(headers) {
        return v;
    }
    let s = status.as_u16();
    matches!(s, 408 | 409 | 429) || s >= 500
}

/// `_calculate_retry_timeout`: the `retry-after` (0 to 120 s) when the response has one, else
/// `0.5·2ⁿ` s capped at 8 s with 0 to 25 % jitter.
pub fn retry_delay(retries_taken: usize, h: Option<&HeaderMap>) -> Duration {
    if let Some(ra) = h.and_then(retry_after)
        && ra.is_finite()
        && ra > 0.0
        && ra <= 120.0
    {
        return Duration::from_secs_f64(ra);
    }
    let sleep = (0.5 * 2f64.powi(retries_taken.min(1000) as i32)).min(8.0);
    let rand = (uuid::Uuid::new_v4().as_u128() >> 64) as f64 / u64::MAX as f64;
    Duration::from_secs_f64((sleep * (1.0 - 0.25 * rand)).max(0.0))
}
