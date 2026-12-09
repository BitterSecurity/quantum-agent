//! What one call used and what it cost.

use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::Value;

/// Who reported a cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CostSource {
    /// The gateway (a response header such as `x-litellm-response-cost`).
    Gateway,
    /// The provider's reply (a `usage.cost` field).
    Provider,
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
    /// route an unknown name to another model).
    pub served_model: Option<String>,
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
        }
        match (&mut self.cost, &o.cost) {
            (Some(a), Some(b)) if a.unit == b.unit => a.amount += b.amount,
            (None, Some(b)) => self.cost = Some(b.clone()),
            _ => {}
        }
    }

    /// The reply came from a model other than the requested one.
    pub fn served_other_than(&self, requested: &str) -> bool {
        self.served_model
            .as_deref()
            .is_some_and(|s| !s.is_empty() && s != requested)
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
