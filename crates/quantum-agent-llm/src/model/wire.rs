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

#[cfg(test)]
mod tests {
    use super::*;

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
