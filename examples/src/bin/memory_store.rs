//! Upstream how-to: [Stores](https://docs.langchain.com/oss/python/langgraph/stores) and [long-term memory](https://docs.langchain.com/oss/python/langgraph/add-memory).
//! A store keeps data across threads. Nodes reach it with `ctx.store()` and read the user id
//! from the run context, so a memory saved in one conversation is found in the next.

use quantum_agent::prelude::*;
use quantum_agent::store::base::IndexSpec;
use quantum_agent::store::memory::InMemoryStore;
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(State, Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct Chat {
    message: String,
    reply: String,
}

fn namespace(ctx: &NodeCtx) -> Vec<String> {
    let user = ctx
        .context()
        .and_then(|c| c["user_id"].as_str())
        .unwrap_or("anonymous");
    vec!["memories".to_string(), user.to_string()]
}

#[tokio::main]
async fn main() -> Result<(), Fail> {
    let mut builder = TypedGraph::<Chat>::new();
    builder.add_node("remember", |state: Chat, ctx: NodeCtx| async move {
        let store = ctx.store().expect("the graph is compiled with a store");
        if let Some(fact) = state.message.strip_prefix("remember: ") {
            let value = json!({"fact": fact})
                .as_object()
                .cloned()
                .unwrap_or_default();
            store
                .put(&namespace(&ctx), fact, value, IndexSpec::Default, None)
                .await?;
        }
        let memories = store.search(&namespace(&ctx), None, None, 10, 0).await?;
        let facts: Vec<&str> = memories
            .iter()
            .filter_map(|m| m.item.value["fact"].as_str())
            .collect();
        let reply = if facts.is_empty() {
            "I know nothing about you yet".to_string()
        } else {
            format!("I know: {}", facts.join("; "))
        };
        Ok(ChatUpdate {
            reply: Some(reply),
            ..Default::default()
        })
    })?;
    builder.add_edge(START, "remember")?;
    let store = Store::new(InMemoryStore::new(None));
    let graph = builder.compile(CompileOpts {
        store: Some(store.clone()),
        ..Default::default()
    })?;
    let saver = Saver::memory();

    let turns = [
        ("thread-1", "user-1", "remember: I like pizza"),
        ("thread-2", "user-1", "what do you know about me?"),
        ("thread-3", "user-2", "what do you know about me?"),
    ];
    for (thread, user, message) in turns {
        let opts = RunOpts {
            context: Some(json!({"user_id": user})),
            ..Default::default()
        };
        let input = Input::Value(json!({"message": message}));
        let out = graph.run(&saver, thread, input, &opts).await?;
        println!("[{thread} {user}] {message} -> {}", out.reply);
    }

    let saved = store
        .search(&["memories".to_string()], None, None, 10, 0)
        .await?;
    for item in saved {
        println!(
            "store: {:?} {} = {}",
            item.item.namespace,
            item.item.key,
            json!(item.item.value)
        );
    }
    Ok(())
}
