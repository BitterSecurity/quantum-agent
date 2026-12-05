use quantum_agent_checkpoint::base::Saver;
use quantum_agent_checkpoint_conformance::{Capability, ValidateOpts, validate_saver};
use quantum_agent_checkpoint_postgres::PgSaver;

#[tokio::test(flavor = "multi_thread")]
async fn postgres_saver_delta_channel_history() {
    let Ok(uri) = std::env::var("LG_PG_URI") else {
        eprintln!("LG_PG_URI not set: skipped");
        return;
    };
    let pg = PgSaver::connect(&uri, 2).await.expect("connect");
    pg.setup().await.expect("setup");
    let saver = Saver::new(pg);
    let opts = ValidateOpts {
        name: "PostgresSaver".into(),
        capabilities: Some([Capability::DeltaChannelHistory].into()),
        ..Default::default()
    };
    let report = validate_saver(&saver, opts).await;
    report.print_report();
    let delta = report.get(Capability::DeltaChannelHistory).unwrap();
    assert_eq!(
        (delta.passed, delta.tests_passed),
        (Some(true), 10),
        "{report}"
    );
}
