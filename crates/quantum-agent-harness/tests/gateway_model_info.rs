//! A model built through the gateway tells the harness who is behind its alias, and what the
//! gateway says it can take.

use std::sync::Arc;

use quantum_agent_harness::backends::FilesystemBackend;
use quantum_agent_harness::middleware::summarization::{Size, SummarizationMiddleware};
use quantum_agent_harness::{BackendRef, ModelInfo};
use quantum_agent_llm::gateway::Gateway;
use quantum_agent_llm::model::{Catalog, ModelInfo as Entry, WireSet};
use serde_json::json;

fn entry(alias: &str, provider: &str, upstream: &str, window: u64) -> Entry {
    Entry::from_listing(&json!({
        "model_name": alias, "litellm_params": {"model": upstream},
        "model_info": {"litellm_provider": provider, "mode": "chat", "max_input_tokens": window}
    }))
    .unwrap()
}

fn gateway(wires: &str) -> Gateway {
    let mut c = Catalog::empty();
    c.insert(entry(
        "gw-claude",
        "anthropic",
        "anthropic/claude-opus-5-5",
        1_000_000,
    ));
    c.insert(entry("gw-glm", "hosted_vllm", "hosted_vllm/glm", 200_000));
    Gateway::new("http://127.0.0.1:1")
        .wires(WireSet::parse(wires).unwrap())
        .with_catalog(c)
}

#[test]
fn the_vendor_behind_an_alias_and_the_gateways_window_reach_the_harness() {
    // Claude over Messages, and Claude over Chat when the gateway serves no Messages
    for wires in ["chat,responses,messages", "chat"] {
        let m = gateway(wires).chat_model("gw-claude").unwrap();
        let info = ModelInfo::from_model(m.as_ref());
        assert_eq!(info.name.as_deref(), Some("gw-claude"), "{wires}");
        assert_eq!(info.provider.as_deref(), Some("anthropic"), "{wires}");
        assert_eq!(info.max_input_tokens(), Some(1_000_000), "{wires}");
        assert_eq!(info.openai_compatible, wires == "chat", "{wires}");
    }
    let info = ModelInfo::from_model(gateway("chat").chat_model("gw-glm").unwrap().as_ref());
    assert_eq!(
        (info.provider.as_deref(), info.max_input_tokens()),
        (Some("openai"), Some(200_000))
    );
}

#[test]
fn summarization_sizes_itself_from_the_gateways_limit_and_the_vendor() {
    let backend: BackendRef = Arc::new(FilesystemBackend::new(std::env::temp_dir(), true));
    let m = gateway("chat,responses,messages")
        .chat_model("gw-claude")
        .unwrap();
    let s = SummarizationMiddleware::for_model(backend, &ModelInfo::from_model(m.as_ref()));
    assert_eq!(s.max_input_tokens, Some(1_000_000));
    assert_eq!(s.provider.as_deref(), Some("anthropic"));
    assert!(matches!(s.trigger[0][0], Size::Fraction(f) if f == 0.85));
}

#[test]
fn the_openai_constructor_names_the_vendor_of_an_alias_too() {
    use quantum_agent_llm::model::Vendor;
    use quantum_agent_llm::openai::{ChatOpenAi, OpenAiConfig};
    let plain = ChatOpenAi::new(OpenAiConfig::new("http://127.0.0.1:1/v1", "gpt-6")).unwrap();
    assert_eq!(
        ModelInfo::openai(&plain, None).provider.as_deref(),
        Some("openai")
    );
    let alias = ChatOpenAi::new(
        OpenAiConfig::new("http://127.0.0.1:1/v1", "gw").upstream(Vendor::Anthropic),
    )
    .unwrap();
    assert_eq!(
        ModelInfo::openai(&alias, None).provider.as_deref(),
        Some("anthropic")
    );
}
