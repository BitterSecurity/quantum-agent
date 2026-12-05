//! `client.crons` (`_async/cron.py`): scheduled runs.

use serde_json::Value;

use crate::errors::Result;
use crate::http::{HttpClient, quote_path_param as q};
use crate::schema::*;
use crate::util::*;

/// Keyword arguments of `crons.create` and `crons.create_for_thread`.
#[derive(Clone, Debug, Default)]
pub struct CronCreate {
    pub input: Option<Value>,
    pub metadata: Option<Value>,
    pub config: Option<Value>,
    pub context: Option<Value>,
    /// Deprecated upstream (use `durability`).
    pub checkpoint_during: Option<bool>,
    pub interrupt_before: Option<Interrupts>,
    pub interrupt_after: Option<Interrupts>,
    pub webhook: Option<String>,
    /// `create` only.
    pub on_run_completed: Option<OnCompletionBehavior>,
    pub multitask_strategy: Option<String>,
    /// ISO-8601 (upstream takes a `datetime` and sends `isoformat()`).
    pub end_time: Option<String>,
    pub enabled: Option<bool>,
    /// IANA name.
    pub timezone: Option<String>,
    pub stream_mode: Option<StreamModes>,
    pub stream_subgraphs: Option<bool>,
    pub stream_resumable: Option<bool>,
    pub durability: Option<Durability>,
    pub request: RequestOptions,
}

/// Keyword arguments of `crons.update`.
#[derive(Clone, Debug, Default)]
pub struct CronUpdate {
    pub schedule: Option<String>,
    /// `None`: not sent; `Some(None)`: sent as `null` (clear); `Some(Some(t))`: set.
    pub end_time: Option<Option<String>>,
    pub input: Option<Value>,
    pub metadata: Option<Value>,
    pub config: Option<Value>,
    pub context: Option<Value>,
    pub webhook: Option<String>,
    pub interrupt_before: Option<Interrupts>,
    pub interrupt_after: Option<Interrupts>,
    pub on_run_completed: Option<OnCompletionBehavior>,
    pub enabled: Option<bool>,
    pub timezone: Option<String>,
    pub stream_mode: Option<StreamModes>,
    pub stream_subgraphs: Option<bool>,
    pub stream_resumable: Option<bool>,
    pub durability: Option<Durability>,
    pub request: RequestOptions,
}

/// Keyword arguments of `crons.search`.
#[derive(Clone, Debug, Default)]
pub struct CronSearch {
    pub assistant_id: Option<String>,
    pub thread_id: Option<String>,
    pub enabled: Option<bool>,
    pub metadata: Option<Value>,
    /// Default 10.
    pub limit: Option<i64>,
    /// Default 0.
    pub offset: Option<i64>,
    pub sort_by: Option<CronSortBy>,
    pub sort_order: Option<SortOrder>,
    pub select: Option<Vec<String>>,
    pub request: RequestOptions,
}

/// Keyword arguments of `crons.count`.
#[derive(Clone, Debug, Default)]
pub struct CronCount {
    pub assistant_id: Option<String>,
    pub thread_id: Option<String>,
    pub metadata: Option<Value>,
    pub request: RequestOptions,
}

/// Client for crons (`CronClient`).
#[derive(Clone)]
pub struct CronClient {
    pub http: HttpClient,
}

impl CronClient {
    pub fn new(http: HttpClient) -> Self {
        CronClient { http }
    }

    fn create_payload(schedule: &str, assistant_id: &str, o: &CronCreate, with_completed: bool) -> Value {
        let mut b = Payload::new();
        b.set("schedule", schedule)
            .set("input", &o.input)
            .set("config", &o.config)
            .set("metadata", &o.metadata)
            .set("context", &o.context)
            .set("assistant_id", assistant_id)
            .set("checkpoint_during", o.checkpoint_during)
            .set("interrupt_before", &o.interrupt_before)
            .set("interrupt_after", &o.interrupt_after)
            .set("webhook", &o.webhook);
        if with_completed {
            b.set("on_run_completed", o.on_run_completed);
        }
        b.set("end_time", &o.end_time)
            .set("enabled", o.enabled)
            .set("timezone", &o.timezone)
            .set("stream_mode", &o.stream_mode)
            .set("stream_subgraphs", o.stream_subgraphs)
            .set("stream_resumable", o.stream_resumable)
            .set("durability", o.durability);
        b.truthy("multitask_strategy", &o.multitask_strategy);
        b.drop_nulls().value()
    }

    /// `POST /threads/{id}/runs/crons`: a cron on a thread.
    pub async fn create_for_thread(&self, thread_id: &str, assistant_id: &str, schedule: &str, o: CronCreate) -> Result<Run> {
        let body = Self::create_payload(schedule, assistant_id, &o, false);
        conv(self.http.post(&format!("/threads/{}/runs/crons", q(thread_id)), Some(&body), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None).await?)
    }

    /// `POST /runs/crons`: a cron that runs on a new thread each time.
    pub async fn create(&self, assistant_id: &str, schedule: &str, o: CronCreate) -> Result<Run> {
        let body = Self::create_payload(schedule, assistant_id, &o, true);
        conv(self.http.post("/runs/crons", Some(&body), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None).await?)
    }

    /// `DELETE /runs/crons/{id}`.
    pub async fn delete(&self, cron_id: &str, o: RequestOptions) -> Result<()> {
        self.http.delete(&format!("/runs/crons/{}", q(cron_id)), None, &o.params.unwrap_or_default(), o.headers.as_ref(), None).await
    }

    /// `PATCH /runs/crons/{id}`.
    pub async fn update(&self, cron_id: &str, o: CronUpdate) -> Result<Cron> {
        let mut b = Payload::new();
        b.set("schedule", &o.schedule)
            .set("input", &o.input)
            .set("metadata", &o.metadata)
            .set("config", &o.config)
            .set("context", &o.context)
            .set("webhook", &o.webhook)
            .set("interrupt_before", &o.interrupt_before)
            .set("interrupt_after", &o.interrupt_after)
            .set("on_run_completed", o.on_run_completed)
            .set("enabled", o.enabled)
            .set("timezone", &o.timezone)
            .set("stream_mode", &o.stream_mode)
            .set("stream_subgraphs", o.stream_subgraphs)
            .set("stream_resumable", o.stream_resumable)
            .set("durability", o.durability);
        let mut b = b.drop_nulls();
        if let Some(end) = &o.end_time {
            b.set("end_time", end);
        }
        conv(self.http.patch(&format!("/runs/crons/{}", q(cron_id)), &b.value(), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None).await?)
    }

    /// `POST /runs/crons/search`.
    pub async fn search(&self, o: CronSearch) -> Result<Vec<Cron>> {
        let mut b = Payload::new();
        b.set("assistant_id", &o.assistant_id)
            .set("thread_id", &o.thread_id)
            .set("enabled", o.enabled)
            .set("limit", o.limit.unwrap_or(10))
            .set("offset", o.offset.unwrap_or(0));
        b.truthy("metadata", &o.metadata).truthy("sort_by", &o.sort_by).truthy("sort_order", &o.sort_order).truthy("select", &o.select);
        let body = b.drop_nulls().value();
        conv(self.http.post("/runs/crons/search", Some(&body), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None).await?)
    }

    /// `POST /runs/crons/count`.
    pub async fn count(&self, o: CronCount) -> Result<i64> {
        let mut b = Payload::new();
        b.truthy("assistant_id", &o.assistant_id).truthy("thread_id", &o.thread_id).truthy("metadata", &o.metadata);
        conv(self.http.post("/runs/crons/count", Some(&b.value()), &o.request.params.unwrap_or_default(), o.request.headers.as_ref(), None).await?)
    }
}
