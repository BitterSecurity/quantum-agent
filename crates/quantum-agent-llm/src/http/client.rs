//! The `reqwest` client of a provider wire: rustls on the `ring` provider with the platform
//! verifier, and no proxy for a loopback endpoint.

use std::sync::Arc;
use std::time::Duration;

/// The client could not be built (TLS roots, TLS configuration, `reqwest`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildError(pub String);

impl std::fmt::Display for BuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BuildError {}

/// A host that names this machine: `localhost`, `127.0.0.0/8`, `::1`. The host may carry the
/// brackets of an IPv6 literal.
pub fn is_loopback_host(host: &str) -> bool {
    let h = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    h == "localhost"
        || h.ends_with(".localhost")
        || h.parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// The client for requests to `base_url`. A loopback base never goes through a system proxy:
/// `reqwest` (and `hyper-util` under it) read `HTTP_PROXY`/`ALL_PROXY` for every host and
/// honour only `NO_PROXY` as an exception, so a local gateway or test server would be sent to
/// the proxy. Any other base uses the system proxy settings.
pub fn build_client(
    base_url: &str,
    connect_timeout: Duration,
    read_timeout: Duration,
) -> Result<reqwest::Client, BuildError> {
    let mut b = reqwest::Client::builder()
        .connect_timeout(connect_timeout)
        .read_timeout(read_timeout)
        .tls_backend_preconfigured(tls_config()?);
    let loopback = reqwest::Url::parse(base_url)
        .ok()
        .and_then(|u| u.host_str().map(is_loopback_host))
        .unwrap_or(false);
    if loopback {
        b = b.no_proxy();
    }
    b.build()
        .map_err(|e| BuildError(format!("cannot build the HTTP client: {e}")))
}

/// The client's TLS configuration: what reqwest builds for rustls (the platform verifier over
/// the system roots, TLS 1.2/1.3, SNI, no client auth; ALPN `http/1.1`, as httpx without
/// HTTP/2), on the `ring` provider instead of reqwest's default `aws-lc-rs`. aws-lc seeds its
/// DRBG from CPU-jitter entropy on first use, ~50 ms of CPU in the first handshake of each
/// process; ring takes its randomness from the OS, as OpenSSL does under openai-python.
fn tls_config() -> Result<rustls::ClientConfig, BuildError> {
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let verifier = rustls_platform_verifier::Verifier::new(provider.clone())
        .map_err(|e| BuildError(format!("cannot load the TLS roots: {e}")))?;
    let mut tls = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| BuildError(format!("TLS configuration: {e}")))?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(verifier))
        .with_no_client_auth();
    tls.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(tls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_hosts() {
        for h in [
            "localhost",
            "LocalHost",
            "127.0.0.1",
            "127.1.2.3",
            "::1",
            "[::1]",
            "app.localhost",
        ] {
            assert!(is_loopback_host(h), "{h}");
        }
        for h in [
            "example.com",
            "10.0.0.1",
            "192.168.1.5",
            "127.0.0.1.example.com",
            "[2001:db8::1]",
            "",
        ] {
            assert!(!is_loopback_host(h), "{h}");
        }
    }
}
