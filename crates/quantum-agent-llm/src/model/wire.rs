//! The wire protocols a request can speak.

/// One request/response protocol. A gateway or provider serves a model over one or more of
/// them; the client builds the request body and parses the reply for the chosen one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Wire {
    /// OpenAI Chat Completions (`POST /chat/completions`).
    ChatCompletions,
    /// OpenAI Responses (`POST /responses`).
    Responses,
    /// Anthropic Messages (`POST /v1/messages`).
    AnthropicMessages,
}

impl Wire {
    /// The name used in settings and logs: `chat`, `responses`, `messages`.
    pub fn as_str(self) -> &'static str {
        match self {
            Wire::ChatCompletions => "chat",
            Wire::Responses => "responses",
            Wire::AnthropicMessages => "messages",
        }
    }

    /// The inverse of [`Wire::as_str`].
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "chat" => Some(Wire::ChatCompletions),
            "responses" => Some(Wire::Responses),
            "messages" => Some(Wire::AnthropicMessages),
            _ => None,
        }
    }

    /// The request path below the API base.
    pub fn path(self) -> &'static str {
        match self {
            Wire::ChatCompletions => "/chat/completions",
            Wire::Responses => "/responses",
            Wire::AnthropicMessages => "/v1/messages",
        }
    }
}

/// The wires a gateway serves. A gateway fronting one OpenAI-compatible provider (a vLLM or an
/// OpenRouter-style endpoint) serves Chat Completions and perhaps Responses, but no Messages;
/// a LiteLLM proxy serves all three. Never empty.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WireSet(u8);

impl WireSet {
    /// Every wire.
    pub const ALL: WireSet = WireSet(0b111);

    fn bit(w: Wire) -> u8 {
        match w {
            Wire::ChatCompletions => 0b001,
            Wire::Responses => 0b010,
            Wire::AnthropicMessages => 0b100,
        }
    }

    /// The set of `wires`; `None` for no wire.
    pub fn of(wires: &[Wire]) -> Option<WireSet> {
        let bits = wires.iter().fold(0, |b, w| b | Self::bit(*w));
        (bits != 0).then_some(WireSet(bits))
    }

    /// Parse `chat,responses` (the names of [`Wire::as_str`], comma separated).
    pub fn parse(s: &str) -> Result<WireSet, String> {
        let mut wires = Vec::new();
        for name in s.split(',').map(str::trim).filter(|n| !n.is_empty()) {
            wires.push(Wire::parse(name).ok_or_else(|| {
                format!("unknown wire {name:?} (expected chat, responses or messages)")
            })?);
        }
        WireSet::of(&wires).ok_or_else(|| "a gateway serves at least one wire".to_string())
    }

    /// Whether the gateway serves `w`.
    pub fn contains(self, w: Wire) -> bool {
        self.0 & Self::bit(w) != 0
    }

    /// The wires both sets serve; `None` when they share none.
    pub fn intersect(self, other: WireSet) -> Option<WireSet> {
        (self.0 & other.0 != 0).then_some(WireSet(self.0 & other.0))
    }

    /// The served wires, Chat first.
    pub fn wires(self) -> Vec<Wire> {
        [
            Wire::ChatCompletions,
            Wire::Responses,
            Wire::AnthropicMessages,
        ]
        .into_iter()
        .filter(|w| self.contains(*w))
        .collect()
    }

    /// The wire a request for `wanted` takes here: `wanted` when served, else the nearest
    /// served one. Messages and Responses fall back to Chat first (every OpenAI-compatible
    /// gateway serves it, and a gateway that does not serve Messages bridges Claude to it);
    /// Chat falls back to Responses.
    pub fn constrain(self, wanted: Wire) -> Wire {
        let order = match wanted {
            Wire::ChatCompletions => [
                Wire::ChatCompletions,
                Wire::Responses,
                Wire::AnthropicMessages,
            ],
            Wire::Responses => [
                Wire::Responses,
                Wire::ChatCompletions,
                Wire::AnthropicMessages,
            ],
            Wire::AnthropicMessages => [
                Wire::AnthropicMessages,
                Wire::ChatCompletions,
                Wire::Responses,
            ],
        };
        order
            .into_iter()
            .find(|w| self.contains(*w))
            .unwrap_or(wanted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wire_set_constrains_to_what_the_gateway_serves() {
        let mlapi = WireSet::parse("chat, responses").unwrap();
        assert_eq!(mlapi.wires(), [Wire::ChatCompletions, Wire::Responses]);
        assert_eq!(
            mlapi.constrain(Wire::AnthropicMessages),
            Wire::ChatCompletions
        );
        assert_eq!(mlapi.constrain(Wire::Responses), Wire::Responses);
        let chat_only = WireSet::of(&[Wire::ChatCompletions]).unwrap();
        assert_eq!(chat_only.constrain(Wire::Responses), Wire::ChatCompletions);
        let no_chat = WireSet::of(&[Wire::Responses, Wire::AnthropicMessages]).unwrap();
        assert_eq!(no_chat.constrain(Wire::ChatCompletions), Wire::Responses);
        assert_eq!(
            WireSet::ALL.constrain(Wire::AnthropicMessages),
            Wire::AnthropicMessages
        );
        assert!(WireSet::parse("").is_err() && WireSet::parse("chat,grpc").is_err());
        assert_eq!(WireSet::of(&[]), None);
    }

    #[test]
    fn names_round_trip() {
        for w in [
            Wire::ChatCompletions,
            Wire::Responses,
            Wire::AnthropicMessages,
        ] {
            assert_eq!(Wire::parse(w.as_str()), Some(w));
        }
        assert_eq!(Wire::parse("grpc"), None);
    }
}
