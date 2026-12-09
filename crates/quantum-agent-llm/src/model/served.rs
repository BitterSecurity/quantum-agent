//! Who answered, as a LiteLLM gateway reports it in response headers.
//!
//! The reply's own `model` field echoes the alias that was sent (measured on v1.113.0), so
//! capability lookups never use it; the deployment that served the call is in
//! `x-litellm-model-name` (e.g. `openai/glm-5.3-flash`), the alias's group in
//! `x-litellm-model-group` and the deployment's id in `x-litellm-model-id`
//! (`litellm/proxy/common_request_processing.py:3086`; the group header is set by the router,
//! `litellm/router_rust/surface/model_info.py:996`). The cost of a non-streamed call is
//! `x-litellm-response-cost`, and the retries and fallbacks the gateway made are
//! `x-litellm-attempted-retries` and `x-litellm-attempted-fallbacks`
//! (`litellm/litellm_core_utils/add_retry_fallback_headers.py:326`, `:353`).

use serde_json::{Map, Value, json};

/// What the gateway's response headers say about one call.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Served {
    /// `x-litellm-model-name`: the deployment that answered, with its provider prefix.
    pub deployment: Option<String>,
    /// `x-litellm-model-group`: the alias, or the group a fallback moved the call to.
    pub group: Option<String>,
    /// `x-litellm-model-id`: the deployment's id.
    pub id: Option<String>,
    /// `x-litellm-call-id`.
    pub call_id: Option<String>,
    /// `x-litellm-response-cost`, in USD. Absent on streams; zero when the price is known to
    /// be none (a subscription) or not known at all.
    pub cost: Option<f64>,
    /// `x-litellm-attempted-retries`.
    pub attempted_retries: Option<u32>,
    /// `x-litellm-attempted-fallbacks`.
    pub attempted_fallbacks: Option<u32>,
}

impl Served {
    /// The gateway's headers of a reply; `None` when it sent none of them (not a LiteLLM
    /// gateway). Names compare case-insensitively.
    pub fn from_headers<'a>(
        headers: impl IntoIterator<Item = (&'a str, &'a str)>,
    ) -> Option<Served> {
        let mut s = Served::default();
        for (k, v) in headers {
            let v = v.trim();
            if v.is_empty() {
                continue;
            }
            match k.to_ascii_lowercase().as_str() {
                "x-litellm-model-name" => s.deployment = Some(v.into()),
                "x-litellm-model-group" => s.group = Some(v.into()),
                "x-litellm-model-id" => s.id = Some(v.into()),
                "x-litellm-call-id" => s.call_id = Some(v.into()),
                "x-litellm-response-cost" => {
                    s.cost = v.parse().ok().filter(|c: &f64| c.is_finite())
                }
                "x-litellm-attempted-retries" => s.attempted_retries = v.parse().ok(),
                "x-litellm-attempted-fallbacks" => s.attempted_fallbacks = v.parse().ok(),
                _ => {}
            }
        }
        (s != Served::default()).then_some(s)
    }

    /// The name of what answered: the deployment, else the group.
    pub fn model(&self) -> Option<&str> {
        self.deployment.as_deref().or(self.group.as_deref())
    }

    /// The fields as `response_metadata["gateway"]` carries them (only those the gateway sent).
    pub fn to_json(&self) -> Value {
        let mut m = Map::new();
        let mut put = |k: &str, v: Option<Value>| {
            if let Some(v) = v {
                m.insert(k.into(), v);
            }
        };
        put("model_name", self.deployment.as_ref().map(|v| json!(v)));
        put("model_group", self.group.as_ref().map(|v| json!(v)));
        put("model_id", self.id.as_ref().map(|v| json!(v)));
        put("call_id", self.call_id.as_ref().map(|v| json!(v)));
        put("response_cost", self.cost.map(|v| json!(v)));
        put(
            "attempted_retries",
            self.attempted_retries.map(|v| json!(v)),
        );
        put(
            "attempted_fallbacks",
            self.attempted_fallbacks.map(|v| json!(v)),
        );
        Value::Object(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_headers_of_a_litellm_reply_are_read_in_any_case() {
        let s = Served::from_headers([
            ("X-LiteLLM-Model-Name", "openai/glm-5.3-flash"),
            ("x-litellm-model-group", "gw-chat"),
            ("x-litellm-model-id", "6497ee39"),
            ("x-litellm-response-cost", "5.1375e-05"),
            ("x-litellm-attempted-retries", "0"),
            ("x-litellm-attempted-fallbacks", "1"),
            ("content-type", "application/json"),
        ])
        .unwrap();
        assert_eq!(s.model(), Some("openai/glm-5.3-flash"));
        assert_eq!(
            (s.cost, s.attempted_retries, s.attempted_fallbacks),
            (Some(5.1375e-05), Some(0), Some(1))
        );
        assert_eq!(
            s.to_json(),
            json!({"model_name": "openai/glm-5.3-flash", "model_group": "gw-chat", "model_id": "6497ee39",
                "response_cost": 5.1375e-05, "attempted_retries": 0, "attempted_fallbacks": 1})
        );
    }

    #[test]
    fn a_reply_without_the_headers_has_no_served_and_a_bad_cost_is_not_a_cost() {
        assert_eq!(Served::from_headers([("content-type", "text/plain")]), None);
        assert_eq!(
            Served::from_headers([("x-litellm-response-cost", "None")]),
            None
        );
        let g = Served::from_headers([
            ("x-litellm-model-group", "a"),
            ("x-litellm-response-cost", "nan"),
        ])
        .unwrap();
        assert_eq!((g.model(), g.cost), (Some("a"), None));
    }
}
