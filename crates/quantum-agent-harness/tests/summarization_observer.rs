use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use quantum_agent_harness::agents::ModelCall;
use quantum_agent_harness::middleware::summarization::Size;
use quantum_agent_harness::prelude::*;
use quantum_agent_harness::quantum_agent::checkpoint::value::BoxFut;
use quantum_agent_harness::quantum_agent::errors::fail;
use quantum_agent_harness::quantum_agent_llm::chat_model::ModelRequest;
use serde_json::{Value, json};

struct RecordingModel {
    calls: Arc<AtomicUsize>,
    fail: bool,
}

struct ConcurrentModel(Arc<tokio::sync::Barrier>);

impl ChatModel for ConcurrentModel {
    fn invoke(&self, _request: ModelRequest) -> BoxFut<Result<Value, Fail>> {
        let barrier = self.0.clone();
        Box::pin(async move {
            barrier.wait().await;
            Ok(messages::ai("reply", None, &[]))
        })
    }
}

impl ChatModel for RecordingModel {
    fn invoke(&self, _request: ModelRequest) -> BoxFut<Result<Value, Fail>> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        let fail_main = self.fail;
        Box::pin(async move {
            if fail_main {
                Err(fail("TestModelError", "main model failed"))
            } else {
                Ok(messages::ai(format!("reply {call}"), None, &[]))
            }
        })
    }
}

fn graph(
    trigger: Size,
    summarizer_fails: bool,
    model_fails: bool,
) -> (
    Arc<Graph>,
    Arc<Mutex<Vec<SummarizationStage>>>,
    Arc<AtomicUsize>,
) {
    let stages = Arc::new(Mutex::new(Vec::new()));
    let calls = Arc::new(AtomicUsize::new(0));
    let mut middleware =
        SummarizationMiddleware::new(Arc::new(StateBackend), trigger, Size::Messages(1));
    let observed = stages.clone();
    middleware.observer = Some(Arc::new(move |stage, _request: &ModelCall| {
        observed.lock().unwrap().push(stage);
    }));
    if summarizer_fails {
        middleware.summarizer = Some(Arc::new(|_| {
            Box::pin(async { Err(fail("TestSummaryError", "summary failed")) })
        }));
    }
    let agent = create_quantum_agent(
        Arc::new(RecordingModel {
            calls: calls.clone(),
            fail: model_fails,
        }),
        AgentOpts {
            middleware: vec![Arc::new(middleware)],
            ..Default::default()
        },
    )
    .expect("agent");
    (Arc::new(agent), stages, calls)
}

fn history() -> Value {
    json!({"messages": [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "second"},
        {"role": "user", "content": "third"}
    ]})
}

#[tokio::test]
async fn stage_order_covers_no_compaction_and_successful_summary() {
    let (plain, stages, calls) = graph(Size::Messages(100), false, false);
    plain.invoke(history()).await.expect("ordinary turn");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        *stages.lock().unwrap(),
        [
            SummarizationStage::CheckStarted,
            SummarizationStage::MainGenerationStarted
        ]
    );

    let (compacting, stages, calls) = graph(Size::Messages(2), false, false);
    compacting.invoke(history()).await.expect("compacted turn");
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        *stages.lock().unwrap(),
        [
            SummarizationStage::CheckStarted,
            SummarizationStage::MainGenerationStarted
        ]
    );
}

#[tokio::test]
async fn only_a_pre_generation_summary_error_reports_summarizer_failed() {
    let (summarizer, stages, calls) = graph(Size::Messages(2), true, false);
    assert!(summarizer.invoke(history()).await.is_err());
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        *stages.lock().unwrap(),
        [
            SummarizationStage::CheckStarted,
            SummarizationStage::SummarizerFailed
        ]
    );

    let (main, stages, calls) = graph(Size::Messages(100), false, true);
    assert!(main.invoke(history()).await.is_err());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        *stages.lock().unwrap(),
        [
            SummarizationStage::CheckStarted,
            SummarizationStage::MainGenerationStarted
        ]
    );
}

#[tokio::test]
async fn concurrent_calls_keep_each_runs_stage_order() {
    let observed = Arc::new(Mutex::new(Vec::<(String, SummarizationStage)>::new()));
    let sink = observed.clone();
    let mut middleware = SummarizationMiddleware::new(
        Arc::new(StateBackend),
        Size::Messages(100),
        Size::Messages(1),
    );
    middleware.observer = Some(Arc::new(move |stage, request: &ModelCall| {
        let label = request
            .messages
            .last()
            .and_then(|message| message.get("content"))
            .and_then(Value::as_str)
            .expect("labelled last message")
            .to_owned();
        sink.lock().unwrap().push((label, stage));
    }));
    let agent = Arc::new(
        create_quantum_agent(
            Arc::new(ConcurrentModel(Arc::new(tokio::sync::Barrier::new(2)))),
            AgentOpts {
                middleware: vec![Arc::new(middleware)],
                ..Default::default()
            },
        )
        .expect("agent"),
    );
    let first = json!({"messages": [{"role": "user", "content": "first run"}]});
    let second = json!({"messages": [{"role": "user", "content": "second run"}]});
    let (a, b) = tokio::join!(agent.invoke(first), agent.invoke(second));
    a.expect("first run");
    b.expect("second run");

    let records = observed.lock().unwrap();
    for label in ["first run", "second run"] {
        let stages: Vec<_> = records
            .iter()
            .filter(|(run, _)| run == label)
            .map(|(_, stage)| *stage)
            .collect();
        assert_eq!(
            stages,
            [
                SummarizationStage::CheckStarted,
                SummarizationStage::MainGenerationStarted
            ]
        );
    }
}
