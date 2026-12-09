//! What one call used and what it cost.

use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::Value;

use super::served::Served;

/// Who reported a cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CostSource {
    /// The gateway (a response header such as `x-litellm-response-cost`).
    Gateway,
    /// The provider's reply (a `usage.cost` field).
    Provider,
}

/// How a client reads the price of a call. A gateway computes it (LiteLLM's
/// `x-litellm-response-cost` header and `usage.cost`); a provider reports its own `usage.cost`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CostPolicy {
    /// Who a `usage.cost` in the reply body is credited to.
    pub source: CostSource,
    /// A call with no reported price costs a known zero: LiteLLM's `chatgpt/` subscription
    /// reports none because the plan bills nothing, which is not an unknown price.
    pub zero_if_unreported: bool,
}

impl Default for CostPolicy {
    fn default() -> Self {
        CostPolicy {
            source: CostSource::Provider,
            zero_if_unreported: false,
        }
    }
}

/// A reported price for one call.
#[derive(Clone, Debug, PartialEq)]
pub struct Cost {
    /// The amount, in `unit`.
    pub amount: f64,
    /// The currency or credit unit, e.g. `USD`.
    pub unit: String,
    /// Who said so.
    pub source: CostSource,
}

/// Token counts of one call (or the sum of several), the model that answered and the reported
/// cost. `input_tokens` counts every input token, cached ones included, whichever wire reported.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Usage {
    /// All input tokens: uncached, cache reads and cache writes.
    pub input_tokens: u64,
    /// All output tokens, reasoning included.
    pub output_tokens: u64,
    /// Input tokens read from the prompt cache.
    pub cache_read_tokens: u64,
    /// Input tokens written to the prompt cache.
    pub cache_write_tokens: u64,
    /// Output tokens spent on reasoning, when the wire reports them.
    pub reasoning_tokens: u64,
    /// The model the reply says answered; it can differ from the one requested (a gateway may
    /// route an unknown name to another model). Behind a LiteLLM gateway the reply's own `model`
    /// echoes the alias that was sent, so this is the deployment the gateway names in
    /// `x-litellm-model-name` instead ([`Usage::routed`]).
    pub served_model: Option<String>,
    /// [`Usage::served_model`] is the gateway's deployment of the alias, so it differs from the
    /// requested name by routing, not by substitution.
    pub routed: bool,
    /// The cost the provider or gateway reported.
    pub cost: Option<Cost>,
}

fn n(v: Option<&Value>) -> u64 {
    v.and_then(Value::as_u64).unwrap_or(0)
}

impl Usage {
    /// `input_tokens + output_tokens`.
    pub fn total_tokens(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }

    /// From an OpenAI `usage` object, Chat Completions (`prompt_tokens`, `completion_tokens`) or
    /// Responses (`input_tokens`, `output_tokens`).
    pub fn from_openai(u: &Value) -> Self {
        let input = u.get("prompt_tokens").or_else(|| u.get("input_tokens"));
        let output = u
            .get("completion_tokens")
            .or_else(|| u.get("output_tokens"));
        let ind = u
            .get("prompt_tokens_details")
            .or_else(|| u.get("input_tokens_details"));
        let outd = u
            .get("completion_tokens_details")
            .or_else(|| u.get("output_tokens_details"));
        Usage {
            input_tokens: n(input),
            output_tokens: n(output),
            cache_read_tokens: n(ind.and_then(|d| d.get("cached_tokens"))),
            cache_write_tokens: n(ind.and_then(|d| d.get("cache_write_tokens"))),
            reasoning_tokens: n(outd.and_then(|d| d.get("reasoning_tokens"))),
            served_model: None,
            routed: false,
            cost: u.get("cost").and_then(Value::as_f64).map(|amount| Cost {
                amount,
                unit: "USD".into(),
                source: CostSource::Provider,
            }),
        }
    }

    /// From an Anthropic `usage` object, whose `input_tokens` leaves out the cached ones.
    pub fn from_anthropic(u: &Value) -> Self {
        let read = n(u.get("cache_read_input_tokens"));
        let write = n(u.get("cache_creation_input_tokens"));
        Usage {
            input_tokens: n(u.get("input_tokens")) + read + write,
            output_tokens: n(u.get("output_tokens")),
            cache_read_tokens: read,
            cache_write_tokens: write,
            cost: u.get("cost").and_then(Value::as_f64).map(|amount| Cost {
                amount,
                unit: "USD".into(),
                source: CostSource::Provider,
            }),
            ..Usage::default()
        }
    }

    /// Add another call's usage; costs in one unit add, a differing unit keeps the first.
    pub fn add(&mut self, o: &Usage) {
        self.input_tokens += o.input_tokens;
        self.output_tokens += o.output_tokens;
        self.cache_read_tokens += o.cache_read_tokens;
        self.cache_write_tokens += o.cache_write_tokens;
        self.reasoning_tokens += o.reasoning_tokens;
        if self.served_model.is_none() {
            self.served_model.clone_from(&o.served_model);
            self.routed = o.routed;
        }
        match (&mut self.cost, &o.cost) {
            (Some(a), Some(b)) if a.unit == b.unit => a.amount += b.amount,
            (None, Some(b)) => self.cost = Some(b.clone()),
            _ => {}
        }
    }

    /// The reply came from a model other than the requested one (not counting the gateway
    /// routing an alias to its deployment).
    pub fn served_other_than(&self, requested: &str) -> bool {
        !self.routed
            && self
                .served_model
                .as_deref()
                .is_some_and(|s| !s.is_empty() && s != requested)
    }

    /// Fold in what the gateway's headers say (`served`) under the client's [`CostPolicy`]:
    /// the deployment becomes the served model, a cost in the body is credited to the policy's
    /// source, the header's cost fills in when the body has none, and a call with no price at
    /// all is a known zero when the policy says so.
    pub fn apply_gateway(&mut self, served: Option<&Served>, policy: CostPolicy) {
        if let Some(c) = self.cost.as_mut() {
            c.source = policy.source;
        }
        if let Some(model) = served.and_then(Served::model) {
            self.served_model = Some(model.to_string());
            self.routed = true;
        }
        if self.cost.is_none()
            && let Some(amount) = served.and_then(|s| s.cost)
        {
            self.cost = Some(Cost {
                amount,
                unit: "USD".into(),
                source: CostSource::Gateway,
            });
        }
        if self.cost.is_none() && policy.zero_if_unreported {
            self.cost = Some(Cost {
                amount: 0.0,
                unit: "USD".into(),
                source: CostSource::Gateway,
            });
        }
    }
}

/// Usage summed over the calls of one model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UsageTotals {
    /// Calls made.
    pub calls: usize,
    /// Calls that failed.
    pub failed_calls: usize,
    /// HTTP attempts beyond the first (retries).
    pub retries: usize,
    /// Input tokens, cached ones included.
    pub input_tokens: u64,
    /// Output tokens.
    pub output_tokens: u64,
    /// Input tokens read from the prompt cache.
    pub cache_read_tokens: u64,
    /// Input tokens written to the prompt cache.
    pub cache_write_tokens: u64,
    /// Output tokens spent on reasoning, when reported.
    pub reasoning_tokens: u64,
    /// The cost the provider or gateway reported, in its own unit.
    pub cost: f64,
    /// Calls by the model that answered, when it differs from the one requested.
    pub substituted: BTreeMap<String, usize>,
    /// Wall time of each successful call.
    pub latencies: Vec<Duration>,
    /// Time to the first streamed chunk of each streamed call.
    pub first_chunk: Vec<Duration>,
    /// The usage of the last successful call, with the model that served it and its price.
    pub last: Option<Usage>,
}

impl UsageTotals {
    /// Count one finished call of `requested`.
    pub fn record(
        &mut self,
        requested: &str,
        ok: bool,
        elapsed: Duration,
        first: Option<Duration>,
        usage: Option<Usage>,
        retries: usize,
    ) {
        self.calls += 1;
        self.retries += retries;
        if !ok {
            self.failed_calls += 1;
            return;
        }
        self.latencies.push(elapsed);
        self.first_chunk.extend(first);
        let Some(u) = usage else { return };
        self.last = Some(u.clone());
        self.input_tokens += u.input_tokens;
        self.output_tokens += u.output_tokens;
        self.cache_read_tokens += u.cache_read_tokens;
        self.cache_write_tokens += u.cache_write_tokens;
        self.reasoning_tokens += u.reasoning_tokens;
        self.cost += u.cost.as_ref().map_or(0.0, |c| c.amount);
        if u.served_other_than(requested) {
            *self
                .substituted
                .entry(u.served_model.unwrap_or_default())
                .or_default() += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn openai_chat_and_responses_usage() {
        let chat = Usage::from_openai(&json!({
            "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 64, "cache_write_tokens": 8},
            "completion_tokens_details": {"reasoning_tokens": 5}, "cost": 0.002
        }));
        assert_eq!(
            (
                chat.input_tokens,
                chat.output_tokens,
                chat.cache_read_tokens,
                chat.cache_write_tokens,
                chat.reasoning_tokens
            ),
            (100, 20, 64, 8, 5)
        );
        assert_eq!(
            chat.cost,
            Some(Cost {
                amount: 0.002,
                unit: "USD".into(),
                source: CostSource::Provider
            })
        );
        let resp = Usage::from_openai(&json!({
            "input_tokens": 7, "output_tokens": 3,
            "input_tokens_details": {"cached_tokens": 4}, "output_tokens_details": {"reasoning_tokens": 1}
        }));
        assert_eq!(
            (
                resp.input_tokens,
                resp.output_tokens,
                resp.cache_read_tokens,
                resp.reasoning_tokens
            ),
            (7, 3, 4, 1)
        );
        assert_eq!(resp.total_tokens(), 10);
    }

    #[test]
    fn anthropic_input_includes_the_cached_tokens() {
        let u = Usage::from_anthropic(&json!({
            "input_tokens": 10, "output_tokens": 4,
            "cache_read_input_tokens": 90, "cache_creation_input_tokens": 5
        }));
        assert_eq!(
            (
                u.input_tokens,
                u.cache_read_tokens,
                u.cache_write_tokens,
                u.total_tokens()
            ),
            (105, 90, 5, 109)
        );
    }

    #[test]
    fn the_gateways_headers_name_the_deployment_and_price_the_call() {
        let served = Served::from_headers([
            ("x-litellm-model-name", "openai/glm-5.3-flash"),
            ("x-litellm-response-cost", "0.002"),
        ]);
        let gateway = CostPolicy {
            source: CostSource::Gateway,
            zero_if_unreported: false,
        };
        // no cost in the body: the header's
        let mut u = Usage {
            served_model: Some("gw-chat".into()),
            ..Usage::default()
        };
        u.apply_gateway(served.as_ref(), gateway);
        assert_eq!(u.served_model.as_deref(), Some("openai/glm-5.3-flash"));
        assert!(u.routed && !u.served_other_than("gw-chat"));
        assert_eq!(
            u.cost,
            Some(Cost {
                amount: 0.002,
                unit: "USD".into(),
                source: CostSource::Gateway
            })
        );
        // a cost in the body is the gateway's under a gateway policy, the provider's otherwise
        let body = json!({"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.5});
        let mut u = Usage::from_openai(&body);
        u.apply_gateway(served.as_ref(), gateway);
        assert_eq!(
            u.cost.as_ref().map(|c| (c.amount, c.source)),
            Some((0.5, CostSource::Gateway))
        );
        let mut u = Usage::from_openai(&body);
        u.apply_gateway(None, CostPolicy::default());
        assert_eq!(
            u.cost.as_ref().map(|c| c.source),
            Some(CostSource::Provider)
        );
        // a subscription reports no price: a known zero, not an unknown
        let sub = CostPolicy {
            source: CostSource::Gateway,
            zero_if_unreported: true,
        };
        let mut u = Usage::default();
        u.apply_gateway(None, sub);
        assert_eq!(
            u.cost.as_ref().map(|c| (c.amount, c.source)),
            Some((0.0, CostSource::Gateway))
        );
        let mut u = Usage::default();
        u.apply_gateway(None, gateway);
        assert_eq!(u.cost, None);
    }

    #[test]
    fn usage_adds_and_names_a_substituted_model() {
        let mut a = Usage {
            input_tokens: 1,
            served_model: Some("m".into()),
            ..Usage::default()
        };
        a.add(&Usage {
            input_tokens: 2,
            cost: Some(Cost {
                amount: 0.5,
                unit: "USD".into(),
                source: CostSource::Gateway,
            }),
            ..Usage::default()
        });
        assert_eq!(a.input_tokens, 3);
        assert_eq!(a.cost.as_ref().map(|c| c.amount), Some(0.5));
        assert!(a.served_other_than("requested") && !a.served_other_than("m"));
        assert!(!Usage::default().served_other_than("x"));
    }
}
