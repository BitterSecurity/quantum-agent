//! Channels (`langgraph/channels/*`), `Overwrite` (`types.py`), and the message reducer
//! (`graph/message.py`).
//!
//! A state key is backed by one [`Channel`]. Values are [`CVal`]s; lists written to list
//! reducers keep their elements shared so a reducer step copies pointers, not bodies.

use std::collections::{BTreeSet, HashSet};
use std::fmt;
use std::sync::Arc;

use serde_json::{Map, Value, json};

use crate::base::*;
pub use crate::checkpoint::base::delta_snapshot_of;

/// Binary reducer `(current, update) -> new` (`BinaryOperatorAggregate.operator`).
pub type ReducerFn = Arc<dyn Fn(&CVal, &CVal) -> Result<CVal, Fail> + Send + Sync>;

/// Batch reducer `(state, [write, …]) -> state` (`DeltaChannel.reducer`); must be
/// batching-invariant: `r(r(s, xs), ys) == r(s, xs + ys)`.
pub type BatchReducerFn = Arc<dyn Fn(&CVal, &[CVal]) -> Result<CVal, Fail> + Send + Sync>;

/// `DELTA_MAX_SUPERSTEPS_SINCE_SNAPSHOT`: a delta channel snapshots at least this often.
pub const DELTA_MAX_SUPERSTEPS_SINCE_SNAPSHOT: i64 = 5000;

/// Shorthand for the common state-key kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reducer {
    /// `LastValue`: one write per step, last value kept.
    Last,
    /// `Annotated[list, operator.add]`.
    Add,
    /// `Annotated[list, add_messages]`.
    Messages,
}

/// A channel kind (upstream `langgraph.channels`).
#[derive(Clone)]
pub enum Channel {
    LastValue,
    LastValueAfterFinish,
    AnyValue,
    Ephemeral {
        guard: bool,
    },
    Untracked {
        guard: bool,
    },
    Topic {
        accumulate: bool,
    },
    /// `BinaryOperatorAggregate(typ, operator)`; `init` is `typ()` (None when `typ` has no
    /// zero value, e.g. `Any`: the channel starts empty and takes the first write as is).
    BinOp {
        reducer: ReducerFn,
        init: Option<CVal>,
    },
    NamedBarrier(BTreeSet<String>),
    NamedBarrierAfterFinish(BTreeSet<String>),
    /// `DeltaChannel(reducer, typ, snapshot_frequency=…)` (beta upstream): checkpoints store a
    /// `_DeltaSnapshot` only every `snapshot_frequency` updates; otherwise the value is rebuilt
    /// from ancestor writes. `init` is `typ()`.
    Delta {
        reducer: BatchReducerFn,
        init: CVal,
        snapshot_frequency: i64,
        /// The reducer is [`messages_delta_reducer`] (`spec.reducer is _messages_delta_reducer`):
        /// every message-like written gets a stable id (`ensure_message_ids`).
        messages: bool,
    },
}

impl fmt::Debug for Channel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Channel::LastValue => "LastValue",
            Channel::LastValueAfterFinish => "LastValueAfterFinish",
            Channel::AnyValue => "AnyValue",
            Channel::Ephemeral { .. } => "EphemeralValue",
            Channel::Untracked { .. } => "UntrackedValue",
            Channel::Topic { .. } => "Topic",
            Channel::BinOp { .. } => "BinaryOperatorAggregate",
            Channel::NamedBarrier(_) => "NamedBarrierValue",
            Channel::NamedBarrierAfterFinish(_) => "NamedBarrierValueAfterFinish",
            Channel::Delta { .. } => "DeltaChannel",
        };
        f.write_str(s)
    }
}

impl Channel {
    pub fn binop(reducer: ReducerFn, init: Option<CVal>) -> Self {
        Channel::BinOp { reducer, init }
    }
    /// `Annotated[list, operator.add]`.
    pub fn list_add() -> Self {
        Channel::binop(LIST_ADD.clone(), Some(CVal::Seq(Arc::new(Vec::new()))))
    }
    /// `Annotated[list, add_messages]`.
    pub fn messages() -> Self {
        Channel::binop(ADD_MESSAGES.clone(),
            Some(CVal::Seq(Arc::new(Vec::new()))))
    }
    /// A `BinaryOperatorAggregate` whose reducer is [`add_messages`] (as built by
    /// [`Channel::messages`]).
    pub fn is_add_messages(&self) -> bool {
        matches!(self, Channel::BinOp { reducer, .. } if Arc::ptr_eq(reducer, &ADD_MESSAGES))
    }
    /// `Annotated[typ, operator.add]` for a value type with zero `init` (e.g. `int` → 0).
    pub fn py_add(init: Option<Value>) -> Self {
        Channel::binop(Arc::new(py_add), init.map(CVal::json))
    }
    /// `Annotated[dict, operator.or_]`.
    pub fn dict_merge() -> Self {
        Channel::binop(Arc::new(dict_or), Some(CVal::json(json!({}))))
    }
    pub fn is_untracked(&self) -> bool {
        matches!(self, Channel::Untracked { .. })
    }
    /// `DeltaChannel(reducer, typ, snapshot_frequency=…)`; `snapshot_frequency` must be positive.
    pub fn delta(reducer: BatchReducerFn, init: CVal, snapshot_frequency: i64) -> Result<Self, Fail> {
        if snapshot_frequency <= 0 {
            return Err(fail(
                "ValueError",
                format!("snapshot_frequency must be a positive int, got {snapshot_frequency}"),
            ));
        }
        Ok(Channel::Delta { reducer, init, snapshot_frequency, messages: false })
    }
    /// `DeltaChannel(_messages_delta_reducer, snapshot_frequency=…)`: a message list kept as
    /// deltas (dedup by id, `RemoveMessage` tombstones).
    pub fn delta_messages(snapshot_frequency: i64) -> Result<Self, Fail> {
        let mut c = Channel::delta(Arc::new(messages_delta_reducer), CVal::Seq(Arc::new(Vec::new())), snapshot_frequency)?;
        if let Channel::Delta { messages, .. } = &mut c {
            *messages = true;
        }
        Ok(c)
    }
    /// `DeltaChannel(list_append_batch)` over lists: every write's elements appended.
    pub fn delta_list_add(snapshot_frequency: i64) -> Result<Self, Fail> {
        Channel::delta(Arc::new(delta_list_add), CVal::Seq(Arc::new(Vec::new())), snapshot_frequency)
    }
    pub fn is_delta(&self) -> bool {
        matches!(self, Channel::Delta { .. })
    }
    /// The snapshot cadence of a delta channel.
    pub fn snapshot_frequency(&self) -> Option<i64> {
        match self {
            Channel::Delta { snapshot_frequency, .. } => Some(*snapshot_frequency),
            _ => None,
        }
    }
}

impl From<Reducer> for Channel {
    fn from(r: Reducer) -> Self {
        match r {
            Reducer::Last => Channel::LastValue,
            Reducer::Add => Channel::list_add(),
            Reducer::Messages => Channel::messages(),
        }
    }
}

// ------------------------------------------------------------------------------ runtime state

#[derive(Clone)]
pub(crate) enum Chan {
    Last(Option<CVal>),
    LastAF(Option<CVal>, bool),
    Any(Option<CVal>),
    Eph(Option<CVal>, bool),
    Untracked(Option<CVal>, bool),
    Topic(Vec<V>, bool),
    BinOp(Option<CVal>, ReducerFn),
    Barrier(BTreeSet<String>, BTreeSet<String>),
    BarrierAF(BTreeSet<String>, BTreeSet<String>, bool),
    /// value (`None` is MISSING), reducer, `typ()`.
    Delta(Option<CVal>, BatchReducerFn, CVal),
}

fn invalid(msg: impl Into<String>) -> Fail {
    fail("InvalidUpdateError", msg)
}

fn names_list(s: &BTreeSet<String>) -> Value {
    Value::Array(s.iter().map(|x| Value::String(x.clone())).collect())
}

fn names_of(v: &Value) -> BTreeSet<String> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|e| e.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default()
}

fn list_of(v: &Value) -> Vec<V> {
    v.as_array()
        .map(|a| a.iter().map(|e| Arc::new(e.clone())).collect())
        .unwrap_or_default()
}

/// A stored value back into a channel value: lists keep shared elements.
pub(crate) fn cval_of(v: &Value) -> CVal {
    match v {
        Value::Array(a) => CVal::Seq(Arc::new(a.iter().map(|e| Arc::new(e.clone())).collect())),
        other => CVal::json(other.clone()),
    }
}

/// `_get_overwrite`: `{"__overwrite__": v}` or `{"type": "__overwrite__", "value": v}`.
pub fn overwrite_of(v: &CVal) -> Option<CVal> {
    let CVal::One(o) = v else { return None };
    let Value::Object(m) = &**o else { return None };
    if m.len() == 1
        && let Some(x) = m.get(OVERWRITE)
    {
        return Some(cval_of(x));
    }
    if m.get("type").and_then(Value::as_str) == Some(OVERWRITE)
        && let Some(x) = m.get("value")
    {
        return Some(cval_of(x));
    }
    None
}

/// The value form of `Overwrite(value)`.
pub fn overwrite(v: Value) -> CVal {
    CVal::json(json!({ OVERWRITE: v }))
}

impl Chan {
    pub(crate) fn new(spec: &Channel) -> Self {
        match spec {
            Channel::LastValue => Chan::Last(None),
            Channel::LastValueAfterFinish => Chan::LastAF(None, false),
            Channel::AnyValue => Chan::Any(None),
            Channel::Ephemeral { guard } => Chan::Eph(None, *guard),
            Channel::Untracked { guard } => Chan::Untracked(None, *guard),
            Channel::Topic { accumulate } => Chan::Topic(Vec::new(), *accumulate),
            Channel::BinOp { reducer, init } => Chan::BinOp(init.clone(), reducer.clone()),
            Channel::NamedBarrier(n) => Chan::Barrier(n.clone(), BTreeSet::new()),
            Channel::NamedBarrierAfterFinish(n) => {
                Chan::BarrierAF(n.clone(), BTreeSet::new(), false)
            }
            Channel::Delta { reducer, init, .. } => {
                Chan::Delta(None, reducer.clone(), init.clone())
            }
        }
    }

    /// `from_checkpoint(checkpoint())`; `None` is MISSING.
    pub(crate) fn from_checkpoint(spec: &Channel, v: Option<&Value>) -> Self {
        let mut c = Chan::new(spec);
        // `DeltaChannel.from_checkpoint(MISSING | None)`: `typ()`; the caller replays writes.
        // A stored `None` is e.g. a `LastValue` blob from before the annotation changed.
        let v = match (v, &c) {
            (Some(Value::Null), Chan::Delta(..)) => None,
            _ => v,
        };
        let Some(v) = v else {
            if let Chan::Delta(x, _, init) = &mut c {
                *x = Some(init.clone());
            }
            return c;
        };
        match &mut c {
            Chan::Last(x) | Chan::Any(x) | Chan::Eph(x, _) => *x = Some(cval_of(v)),
            Chan::Untracked(..) => {}
            Chan::LastAF(x, f) => {
                if let Some([val, fin]) = v.as_array().map(Vec::as_slice) {
                    *x = Some(cval_of(val));
                    *f = fin.as_bool() == Some(true);
                }
            }
            Chan::Topic(x, _) => *x = list_of(v),
            // (a `_DeltaSnapshot` blob: written as a delta channel before)
            Chan::BinOp(x, _) => *x = Some(cval_of(delta_snapshot_of(v).unwrap_or(v))),
            // a `_DeltaSnapshot` blob, or a plain value (migration from a reducer channel)
            Chan::Delta(x, _, _) => *x = Some(cval_of(delta_snapshot_of(v).unwrap_or(v))),
            Chan::Barrier(_, seen) => *seen = names_of(v),
            Chan::BarrierAF(_, seen, f) => {
                if let Some([s, fin]) = v.as_array().map(Vec::as_slice) {
                    *seen = names_of(s);
                    *f = fin.as_bool() == Some(true);
                }
            }
        }
        c
    }

    pub(crate) fn is_available(&self) -> bool {
        match self {
            Chan::Last(x)
            | Chan::Any(x)
            | Chan::Eph(x, _)
            | Chan::Untracked(x, _)
            | Chan::BinOp(x, _)
            | Chan::Delta(x, _, _) => x.is_some(),
            Chan::LastAF(x, f) => x.is_some() && *f,
            Chan::Topic(x, _) => !x.is_empty(),
            Chan::Barrier(names, seen) => names == seen,
            Chan::BarrierAF(names, seen, f) => *f && names == seen,
        }
    }

    /// `get()`; `None` is `EmptyChannelError`.
    pub(crate) fn get(&self) -> Option<CVal> {
        match self {
            Chan::Last(x)
            | Chan::Any(x)
            | Chan::Eph(x, _)
            | Chan::Untracked(x, _)
            | Chan::BinOp(x, _)
            | Chan::Delta(x, _, _) => x.clone(),
            Chan::LastAF(x, f) => x.clone().filter(|_| *f),
            Chan::Topic(x, _) => (!x.is_empty()).then(|| CVal::Seq(Arc::new(x.clone()))),
            Chan::Barrier(..) | Chan::BarrierAF(..) => {
                self.is_available().then(|| CVal::json(Value::Null))
            }
        }
    }

    /// `checkpoint()`; `None` is MISSING.
    pub(crate) fn checkpoint(&self) -> Option<CVal> {
        match self {
            Chan::Last(x) | Chan::Any(x) | Chan::Eph(x, _) | Chan::BinOp(x, _) => x.clone(),
            // always MISSING: the snapshot decision is the checkpoint's (`create_checkpoint`)
            Chan::Untracked(..) | Chan::Delta(..) => None,
            Chan::LastAF(x, f) => x.as_ref().map(|v| CVal::json(json!([v.to_value(), *f]))),
            Chan::Topic(x, _) => Some(CVal::Seq(Arc::new(x.clone()))),
            Chan::Barrier(_, seen) => Some(CVal::json(names_list(seen))),
            Chan::BarrierAF(_, seen, f) => Some(CVal::json(json!([names_list(seen), *f]))),
        }
    }

    pub(crate) fn update(&mut self, key: &str, values: Vec<CVal>) -> Result<bool, Fail> {
        let n = values.len();
        match self {
            Chan::Last(x) => {
                if n == 0 {
                    return Ok(false);
                }
                if n != 1 {
                    return Err(invalid(crate::base::create_error_message(
                        &format!("At key '{key}': Can receive only one value per step. Use an Annotated key to handle multiple values."),
                        crate::base::ErrorCode::InvalidConcurrentGraphUpdate,
                    )));
                }
                *x = values.into_iter().next();
                Ok(true)
            }
            Chan::LastAF(x, f) => {
                if n == 0 {
                    return Ok(false);
                }
                *f = false;
                *x = values.into_iter().last();
                Ok(true)
            }
            Chan::Any(x) => {
                if n == 0 {
                    return Ok(x.take().is_some());
                }
                *x = values.into_iter().last();
                Ok(true)
            }
            Chan::Eph(x, guard) => {
                if n == 0 {
                    return Ok(x.take().is_some());
                }
                if n != 1 && *guard {
                    return Err(invalid(format!(
                        "EphemeralValue(guard=True) can receive only one value per step. At key '{key}'"
                    )));
                }
                *x = values.into_iter().last();
                Ok(true)
            }
            Chan::Untracked(x, guard) => {
                if n == 0 {
                    return Ok(false);
                }
                if n != 1 && *guard {
                    return Err(invalid(format!(
                        "UntrackedValue(guard=True) can receive only one value per step. At key '{key}'"
                    )));
                }
                *x = values.into_iter().last();
                Ok(true)
            }
            Chan::Topic(x, accumulate) => {
                let mut updated = false;
                if !*accumulate {
                    updated = !x.is_empty();
                    x.clear();
                }
                let mut flat: Vec<V> = Vec::new();
                for v in values {
                    match v {
                        CVal::Seq(s) => flat.extend(s.iter().cloned()),
                        CVal::One(o) => match &*o {
                            Value::Array(a) => flat.extend(a.iter().map(|e| Arc::new(e.clone()))),
                            _ => flat.push(o),
                        },
                    }
                }
                if !flat.is_empty() {
                    x.extend(flat);
                    updated = true;
                }
                Ok(updated)
            }
            Chan::BinOp(cur, reducer) => {
                if n == 0 {
                    return Ok(false);
                }
                // list concatenation of a whole step at once (fan-in of W writers: one copy, not W)
                if Arc::ptr_eq(reducer, &LIST_ADD)
                    && let Some(base) = cur.as_ref().and_then(seq_slice_len)
                    && values.iter().all(|v| overwrite_of(v).is_none() && seq_slice_len(v).is_some())
                {
                    let total = base + values.iter().filter_map(seq_slice_len).sum::<usize>();
                    let mut out: Vec<V> = Vec::with_capacity(total);
                    for v in std::iter::once(cur.as_ref().unwrap()).chain(values.iter()) {
                        push_elements(&mut out, v);
                    }
                    *cur = Some(CVal::Seq(Arc::new(out)));
                    return Ok(true);
                }
                let mut it = values.into_iter();
                if cur.is_none() {
                    *cur = it.next();
                }
                let mut seen_overwrite = false;
                for v in it {
                    if let Some(ov) = overwrite_of(&v) {
                        if seen_overwrite {
                            return Err(invalid(
                                crate::base::create_error_message("Can receive only one Overwrite value per super-step.", crate::base::ErrorCode::InvalidConcurrentGraphUpdate),
                            ));
                        }
                        *cur = Some(ov);
                        seen_overwrite = true;
                        continue;
                    }
                    if !seen_overwrite {
                        let base = cur.take().unwrap_or_else(|| CVal::json(Value::Null));
                        *cur = Some(reducer(&base, &v)?);
                    }
                }
                Ok(true)
            }
            Chan::Delta(cur, reducer, init) => {
                if n == 0 {
                    return Ok(false);
                }
                let mut ow: Option<CVal> = None;
                for v in &values {
                    if let Some(o) = overwrite_of(v) {
                        if ow.is_some() {
                            return Err(invalid(
                                crate::base::create_error_message("Can receive only one Overwrite value per super-step.", crate::base::ErrorCode::InvalidConcurrentGraphUpdate),
                            ));
                        }
                        ow = Some(o);
                    }
                }
                *cur = Some(match ow {
                    Some(o) if o.as_one().is_some_and(Value::is_null) => init.clone(),
                    Some(o) => o,
                    None => {
                        let base = cur.clone().unwrap_or_else(|| init.clone());
                        reducer(&base, &values)?
                    }
                });
                Ok(true)
            }
            Chan::Barrier(names, seen) | Chan::BarrierAF(names, seen, _) => {
                let mut updated = false;
                for v in values {
                    let name = v
                        .as_one()
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    if !names.contains(&name) {
                        return Err(invalid(format!(
                            "At key '{key}': Value {name} not in {names:?}"
                        )));
                    }
                    updated |= seen.insert(name);
                }
                Ok(updated)
            }
        }
    }

    /// `DeltaChannel.replay_writes`: ancestor writes, oldest first, in one reducer call; the
    /// last `Overwrite` among them is the new base.
    pub(crate) fn replay_writes(&mut self, values: Vec<CVal>) -> Result<(), Fail> {
        let Chan::Delta(cur, reducer, init) = self else {
            // other reducer channels: one update per write (`_replay`)
            for v in values {
                self.update("", vec![v])?;
            }
            return Ok(());
        };
        if values.is_empty() {
            return Ok(());
        }
        let mut base = cur.clone().unwrap_or_else(|| init.clone());
        let mut start = 0;
        for (i, v) in values.iter().enumerate() {
            if let Some(o) = overwrite_of(v) {
                base = if o.as_one().is_some_and(Value::is_null) { init.clone() } else { o };
                start = i + 1;
            }
        }
        let rest = &values[start..];
        *cur = Some(if rest.is_empty() { base } else { reducer(&base, rest)? });
        Ok(())
    }

    pub(crate) fn consume(&mut self) -> bool {
        match self {
            Chan::Barrier(names, seen) if names == seen => {
                seen.clear();
                true
            }
            Chan::BarrierAF(names, seen, f) if *f && names == seen => {
                *f = false;
                seen.clear();
                true
            }
            Chan::LastAF(x, f) if *f => {
                *f = false;
                *x = None;
                true
            }
            _ => false,
        }
    }

    pub(crate) fn finish(&mut self) -> bool {
        match self {
            Chan::LastAF(x, f) if !*f && x.is_some() => {
                *f = true;
                true
            }
            Chan::BarrierAF(names, seen, f) if !*f && names == seen => {
                *f = true;
                true
            }
            _ => false,
        }
    }
}

// ------------------------------------------------------------------------------ reducers

/// Batch list append: `state + [x for w in writes for x in (w if list else [w])]`.
pub fn delta_list_add(cur: &CVal, writes: &[CVal]) -> Result<CVal, Fail> {
    let mut out = cur.elements().ok_or_else(|| {
        let t = cur.as_one().map(py_type).unwrap_or("list");
        fail("TypeError", format!("unsupported operand type(s) for +: '{t}' and 'list'"))
    })?;
    for w in writes {
        match w.elements() {
            Some(e) => out.extend(e),
            None => out.push(w.as_one().cloned().map(Arc::new).unwrap_or_default()),
        }
    }
    Ok(CVal::Seq(Arc::new(out)))
}

/// The reducer `Channel::list_add` uses (recognized by identity for batch concatenation).
static LIST_ADD: std::sync::LazyLock<ReducerFn> = std::sync::LazyLock::new(|| Arc::new(py_list_add));
static ADD_MESSAGES: std::sync::LazyLock<ReducerFn> =
    std::sync::LazyLock::new(|| Arc::new(add_messages));

/// `add_messages` gives a message object (a `BaseMessage`, [`crate::stream::is_message_object`])
/// without an id its id in place, so the write the task made (its `updates` payload) and the
/// state share it; a plain message dict is converted to a new message and keeps no id. Returns
/// the write with the ids, or `None` when nothing changed.
pub(crate) fn assign_message_object_ids(v: &CVal) -> Option<CVal> {
    let fix = |x: &V| {
        (crate::stream::is_message_object(x) && x["type"] != "remove" && !has_id(x))
            .then(|| with_new_id(x))
    };
    match v {
        CVal::Seq(items) => {
            if !items
                .iter()
                .any(|x| crate::stream::is_message_object(x) && !has_id(x))
            {
                return None;
            }
            Some(CVal::Seq(Arc::new(
                items
                    .iter()
                    .map(|x| fix(x).unwrap_or_else(|| x.clone()))
                    .collect(),
            )))
        }
        CVal::One(x) => match &**x {
            Value::Array(a)
                if a.iter()
                    .any(|m| crate::stream::is_message_object(m) && !has_id(m)) =>
            {
                Some(CVal::One(Arc::new(Value::Array(
                    a.iter()
                        .map(|m| {
                            fix(&Arc::new(m.clone()))
                                .map(|n| (*n).clone())
                                .unwrap_or_else(|| m.clone())
                        })
                        .collect(),
                ))))
            }
            _ => fix(x).map(CVal::One),
        },
    }
}

/// The length of a list value without copying it.
fn seq_slice_len(v: &CVal) -> Option<usize> {
    match v {
        CVal::Seq(s) => Some(s.len()),
        CVal::One(x) => x.as_array().map(Vec::len),
    }
}

/// Append a list value's elements (shared, not copied).
fn push_elements(out: &mut Vec<V>, v: &CVal) {
    match v {
        CVal::Seq(s) => out.extend(s.iter().cloned()),
        CVal::One(x) => {
            if let Some(a) = x.as_array() {
                out.extend(a.iter().map(|e| Arc::new(e.clone())));
            }
        }
    }
}

pub fn py_list_add(cur: &CVal, v: &CVal) -> Result<CVal, Fail> {
    if let (Some(a), Some(b)) = (seq_slice_len(cur), seq_slice_len(v)) {
        let mut out = Vec::with_capacity(a + b);
        push_elements(&mut out, cur);
        push_elements(&mut out, v);
        return Ok(CVal::Seq(Arc::new(out)));
    }
    let left = cur.elements().ok_or_else(|| {
        let t = cur.as_one().map(py_type).unwrap_or("list");
        fail(
            "TypeError",
            format!("unsupported operand type(s) for +: '{t}' and 'list'"),
        )
    })?;
    let add = v.elements().ok_or_else(|| {
        let t = v.as_one().map(py_type).unwrap_or("list");
        fail(
            "TypeError",
            format!("can only concatenate list (not \"{t}\") to list"),
        )
    })?;
    let mut out = Vec::with_capacity(left.len() + add.len());
    out.extend(left);
    out.extend(add);
    Ok(CVal::Seq(Arc::new(out)))
}

fn num(v: &Value) -> Option<(Option<i64>, f64)> {
    match v {
        Value::Bool(b) => Some((Some(*b as i64), *b as u8 as f64)),
        Value::Number(n) => Some((n.as_i64(), n.as_f64().unwrap_or(0.0))),
        _ => None,
    }
}

/// Python `a + b` over JSON values: numbers, strings, lists.
pub fn py_add(a: &CVal, b: &CVal) -> Result<CVal, Fail> {
    if let (Some(_), Some(_)) = (a.elements(), b.elements()) {
        return py_list_add(a, b);
    }
    let (x, y) = (a.to_value(), b.to_value());
    match (&x, &y) {
        (Value::String(s), Value::String(t)) => Ok(CVal::json(Value::String(format!("{s}{t}")))),
        _ => match (num(&x), num(&y)) {
            (Some((Some(i), _)), Some((Some(j), _))) => Ok(CVal::json(json!(i + j))),
            (Some((_, f)), Some((_, g))) => Ok(CVal::json(json!(f + g))),
            _ => Err(fail(
                "TypeError",
                format!(
                    "unsupported operand type(s) for +: '{}' and '{}'",
                    py_type(&x),
                    py_type(&y)
                ),
            )),
        },
    }
}

/// Python `a | b` over dicts.
pub fn dict_or(a: &CVal, b: &CVal) -> Result<CVal, Fail> {
    match (a.to_value(), b.to_value()) {
        (Value::Object(mut x), Value::Object(y)) => {
            for (k, v) in y {
                x.insert(k, v);
            }
            Ok(CVal::json(Value::Object(x)))
        }
        (x, y) => Err(fail(
            "TypeError",
            format!(
                "unsupported operand type(s) for |: '{}' and '{}'",
                py_type(&x),
                py_type(&y)
            ),
        )),
    }
}

/// Normalise one message-like value to `{type, content, id[, tool_call_id]}`.
/// A message of type "remove" is a `RemoveMessage`.
pub fn coerce_message(m: &V) -> Result<V, Fail> {
    coerce_message_with(m, true)
}

/// [`coerce_message`]; without `assign_id` a message without an id keeps `id: null`.
fn coerce_message_with(m: &V, assign_id: bool) -> Result<V, Fail> {
    match &**m {
        Value::Object(o) => {
            let typ = o
                .get("type")
                .or_else(|| o.get("role"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let typ = match typ {
                "human" | "user" => "human",
                "ai" | "assistant" => "ai",
                "tool" => "tool",
                "system" => "system",
                "remove" => "remove",
                other => {
                    return Err(fail(
                        "ValueError",
                        format!("Unexpected message type: '{other}'."),
                    ));
                }
            };
            let needs_id = !matches!(o.get("id"), Some(Value::String(_)));
            if typ == "tool" && !o.contains_key("tool_call_id") {
                return Err(fail("ValidationError", "tool_call_id is required"));
            }
            // a converted message is a message object (`BaseMessage`): it carries the fields every
            // message dump has, so the serializer and the `messages` stream tell it from a dict
            let canonical = o.get("type").and_then(Value::as_str) == Some(typ)
                && (!needs_id || (!assign_id && o.contains_key("id")))
                && !o.contains_key("role")
                && o.contains_key("content")
                && o.contains_key("response_metadata")
                && o.contains_key("additional_kwargs");
            if canonical {
                return Ok(m.clone());
            }
            let mut out = Map::new();
            out.insert("type".into(), Value::String(typ.into()));
            out.insert(
                "content".into(),
                o.get("content")
                    .cloned()
                    .unwrap_or(Value::String(String::new())),
            );
            out.insert(
                "id".into(),
                if needs_id && !assign_id {
                    o.get("id").cloned().unwrap_or(Value::Null)
                } else if needs_id {
                    Value::String(uuid::Uuid::new_v4().to_string())
                } else {
                    o["id"].clone()
                },
            );
            if typ == "tool" {
                out.insert("tool_call_id".into(), o["tool_call_id"].clone());
            }
            // other message fields (tool_calls, name, status, artifact, …) are kept
            for (k, v) in o {
                if !matches!(k.as_str(), "type" | "role" | "content" | "id" | "tool_call_id") {
                    out.insert(k.clone(), v.clone());
                }
            }
            out.entry("additional_kwargs").or_insert_with(|| json!({}));
            out.entry("response_metadata").or_insert_with(|| json!({}));
            Ok(Arc::new(Value::Object(out)))
        }
        Value::String(s) if !assign_id => Ok(Arc::new(json!({"type": "human", "content": s, "id": null, "additional_kwargs": {}, "response_metadata": {}}))),
        Value::String(s) => Ok(Arc::new(
            json!({"type": "human", "content": s, "id": uuid::Uuid::new_v4().to_string(), "additional_kwargs": {}, "response_metadata": {}}),
        )),
        other => Err(fail(
            "NotImplementedError",
            format!("Unsupported message type: {}", py_type(other)),
        )),
    }
}

fn msg_id(m: &V) -> &str {
    m["id"].as_str().unwrap_or_default()
}

/// Message id → position, for a message list `add_messages` produced (every message canonical).
type MsgIndex = rustc_hash::FxHashMap<Box<str>, usize>;

/// The index of each live message list a reducer returned, keyed by the list's address (the
/// `Weak` keeps the address from being reused while the entry exists). The reducer's next call
/// takes it instead of converting every message and hashing every id again.
struct IndexCache(std::sync::LazyLock<std::sync::Mutex<(rustc_hash::FxHashMap<usize, (std::sync::Weak<Vec<V>>, MsgIndex)>, usize)>>);

impl IndexCache {
    const fn new() -> Self {
        IndexCache(std::sync::LazyLock::new(|| {
            std::sync::Mutex::new((rustc_hash::FxHashMap::default(), 64))
        }))
    }

    fn take(&self, list: &Arc<Vec<V>>) -> Option<MsgIndex> {
        let mut g = self.0.lock().unwrap();
        match g.0.remove(&(Arc::as_ptr(list) as usize)) {
            Some((w, ix)) if w.upgrade().is_some_and(|a| Arc::ptr_eq(&a, list)) => Some(ix),
            _ => None,
        }
    }

    fn keep(&self, list: &Arc<Vec<V>>, ix: MsgIndex) {
        let mut g = self.0.lock().unwrap();
        g.0.insert(Arc::as_ptr(list) as usize, (Arc::downgrade(list), ix));
        if g.0.len() > g.1 {
            g.0.retain(|_, (w, _)| w.strong_count() > 0);
            g.1 = (g.0.len() * 2).max(64);
        }
    }
}

static ADD_MESSAGES_INDEX: IndexCache = IndexCache::new();
static DELTA_MESSAGES_INDEX: IndexCache = IndexCache::new();

fn take_index(list: &Arc<Vec<V>>) -> Option<MsgIndex> {
    ADD_MESSAGES_INDEX.take(list)
}

fn keep_index(list: &Arc<Vec<V>>, ix: MsgIndex) {
    ADD_MESSAGES_INDEX.keep(list, ix)
}

/// `add_messages(left, right)` (`graph/message.py#L189-L238`).
pub fn add_messages(left: &CVal, right: &CVal) -> Result<CVal, Fail> {
    let as_list = |c: &CVal| {
        c.elements()
            .unwrap_or_else(|| vec![c.as_one().map(|v| Arc::new(v.clone())).unwrap_or_default()])
    };
    let right: Vec<V> = as_list(right)
        .iter()
        .map(coerce_message)
        .collect::<Result<_, _>>()?;
    if let Some(i) = right
        .iter()
        .rposition(|m| m["type"] == "remove" && m["id"] == REMOVE_ALL_MESSAGES)
    {
        return Ok(CVal::Seq(Arc::new(right[i + 1..].to_vec())));
    }
    // a list this function returned is canonical and indexed already
    let cached = match left {
        CVal::Seq(a) => take_index(a).map(|ix| (a, ix)),
        CVal::One(_) => None,
    };
    let (mut merged, mut by_id): (Vec<V>, MsgIndex) = match cached {
        Some((a, ix)) => {
            let mut v = Vec::with_capacity(a.len() + right.len());
            v.extend(a.iter().cloned());
            (v, ix)
        }
        None => {
            let left: Vec<V> = as_list(left).iter().map(coerce_message).collect::<Result<_, _>>()?;
            let mut ix = MsgIndex::with_capacity_and_hasher(left.len() + right.len(), Default::default());
            for (i, m) in left.iter().enumerate() {
                ix.insert(msg_id(m).into(), i);
            }
            (left, ix)
        }
    };
    let mut remove: HashSet<String> = HashSet::new();
    for m in right {
        let is_remove = m["type"] == "remove";
        match by_id.get(msg_id(&m)).copied() {
            Some(i) => {
                if is_remove {
                    remove.insert(msg_id(&m).to_string());
                } else {
                    remove.remove(msg_id(&m));
                    merged[i] = m;
                }
            }
            None => {
                if is_remove {
                    return Err(fail(
                        "ValueError",
                        format!(
                            "Attempting to delete a message with an ID that doesn't exist ('{}')",
                            msg_id(&m)
                        ),
                    ));
                }
                by_id.insert(msg_id(&m).into(), merged.len());
                merged.push(m);
            }
        }
    }
    if !remove.is_empty() {
        merged.retain(|m| !remove.contains(msg_id(m)));
        by_id.clear();
        for (i, m) in merged.iter().enumerate() {
            by_id.insert(msg_id(m).into(), i);
        }
    }
    let out = Arc::new(merged);
    keep_index(&out, by_id);
    Ok(CVal::Seq(out))
}

// ------------------------------------------------------------------------------ message deltas

/// `_MESSAGE_ROLES` / `_MESSAGE_TYPES` (`pregel/_messages.py`): a dict that is a message.
pub fn is_message_dict(m: &Map<String, Value>) -> bool {
    matches!(m.get("role").and_then(Value::as_str), Some("user" | "human" | "assistant" | "ai" | "tool" | "system" | "function"))
        || matches!(m.get("type").and_then(Value::as_str), Some("human" | "ai" | "tool" | "system" | "function" | "remove"))
}

/// `convert_to_messages([v])[0]` without assigning an id: a message dict, a string (a human
/// message) or a `[role, content]` pair. `None` when `v` cannot be a message.
pub fn convert_message(v: &V) -> Result<V, Fail> {
    match &**v {
        Value::Object(o) => {
            if !(o.contains_key("role") || o.contains_key("type")) || !o.contains_key("content") {
                return Err(fail("ValueError", "Message dict must contain 'role' and 'content' keys"));
            }
            coerce_message_with(v, false)
        }
        Value::String(s) => Ok(Arc::new(json!({"type": "human", "content": s, "id": null}))),
        Value::Array(a) if a.len() == 2 && a[0].is_string() => {
            coerce_message_with(&Arc::new(json!({"type": a[0], "content": a[1]})), false)
        }
        other => Err(fail("NotImplementedError", format!("Unsupported message type: {}", py_type(other)))),
    }
}

fn has_id(m: &Value) -> bool {
    matches!(m.get("id"), Some(Value::String(s)) if !s.is_empty())
}

fn with_new_id(m: &V) -> V {
    let mut o = m.as_object().cloned().unwrap_or_default();
    o.insert("id".into(), Value::String(uuid::Uuid::new_v4().to_string()));
    Arc::new(Value::Object(o))
}

/// `_message_with_id`: the item as a message with an id; `strict` raises when it cannot be one,
/// otherwise it is left as it is.
fn message_with_id(item: &V, strict: bool) -> Result<V, Fail> {
    match convert_message(item) {
        Ok(m) if has_id(&m) => Ok(m),
        Ok(m) => Ok(with_new_id(&m)),
        Err(e) if strict => Err(e),
        Err(_) => Ok(item.clone()),
    }
}

/// `ensure_message_ids` for one write to a delta channel (`messages`: the channel's reducer is
/// [`messages_delta_reducer`]). Returns the replacement value, or `None` when it is unchanged.
pub(crate) fn ensure_message_ids_value(v: &CVal, messages: bool) -> Result<Option<CVal>, Fail> {
    let is_msg_dict = |x: &Value| x.as_object().is_some_and(is_message_dict);
    if let Some(ow) = overwrite_of(v) {
        // `Overwrite(list)`: every message-like gets an id (other delta channels: only message
        // objects, which a JSON value never is)
        if !messages {
            return Ok(None);
        }
        let Some(items) = ow.elements() else { return Ok(None);
        };
        let mapped: Vec<V> = items.iter().map(|x| message_with_id(x, false)).collect::<Result<_, _>>()?;
        if mapped.iter().zip(&items).all(|(a, b)| Arc::ptr_eq(a, b)) {
            return Ok(None);
        }
        return Ok(Some(overwrite(Value::Array(mapped.iter().map(|x| (**x).clone()).collect()))));
    }
    if let Some(items) = v.elements() {
        let mapped: Vec<V> = items
            .iter()
            .map(|x| {
                if is_msg_dict(x) {
                    message_with_id(x, true)
                } else if messages {
                    message_with_id(x, false)
                } else {
                    Ok(x.clone())
                }
            })
            .collect::<Result<_, _>>()?;
        if mapped.iter().zip(&items).all(|(a, b)| Arc::ptr_eq(a, b)) {
            return Ok(None);
        }
        return Ok(Some(CVal::Seq(Arc::new(mapped))));
    }
    let CVal::One(x) = v else { return Ok(None) };
    if messages {
        let m = message_with_id(x, false)?;
        return Ok((!Arc::ptr_eq(&m, x)).then_some(CVal::One(m)));
    }
    if is_msg_dict(x) && !has_id(x) {
        return Ok(Some(CVal::One(with_new_id(x))));
    }
    Ok(None)
}

/// `_messages_delta_reducer` (`pregel/_messages.py`): a batch reducer for a message
/// `DeltaChannel`. Every write is a list of message-likes or one; messages replace those with
/// the same id, a `RemoveMessage` drops its id (unknown ids are ignored), and messages without
/// an id are appended; the last `RemoveMessage(id=REMOVE_ALL_MESSAGES)` drops the state and every
/// write before it. Batching-invariant. Unlike `add_messages`: no error for unknown removals, no
/// id assignment.
pub fn messages_delta_reducer(state: &CVal, writes: &[CVal]) -> Result<CVal, Fail> {
    let mut flat: Vec<V> = Vec::new();
    for w in writes {
        match w {
            CVal::Seq(s) => flat.extend(s.iter().cloned()),
            CVal::One(x) => match &**x {
                Value::Array(a) => flat.extend(a.iter().map(|e| Arc::new(e.clone()))),
                _ => flat.push(x.clone()),
            },
        }
    }
    // the reducer's own output is converted and indexed already (upstream skips converting a
    // state of message objects too)
    let cached = match state {
        CVal::Seq(a) => DELTA_MESSAGES_INDEX.take(a).map(|ix| (a, ix)),
        CVal::One(_) => None,
    };
    let mut removed = false;
    let (mut result, mut index): (Vec<Option<V>>, MsgIndex) = match cached {
        Some((a, ix)) => {
            let mut r = Vec::with_capacity(a.len() + flat.len());
            r.extend(a.iter().cloned().map(Some));
            (r, ix)
        }
        None => {
            let state = state.elements().unwrap_or_else(|| {
                state.as_one().map(|v| vec![Arc::new(v.clone())]).unwrap_or_default()
            });
            let mut r: Vec<Option<V>> = Vec::with_capacity(state.len() + flat.len());
            let mut ix = MsgIndex::with_capacity_and_hasher(state.len() + flat.len(), Default::default());
            for m in &state {
                let m = convert_message(m)?;
                if let Some(Value::String(id)) = m.get("id") {
                    ix.insert(id.as_str().into(), r.len());
                }
                r.push(Some(m));
            }
            (r, ix)
        }
    };
    let mut msgs: Vec<V> = flat.iter().map(convert_message).collect::<Result<_, _>>()?;
    // the last REMOVE_ALL_MESSAGES: the state and every write before it are dropped
    if let Some(i) = msgs.iter().rposition(|m| m["type"] == "remove" && m["id"] == REMOVE_ALL_MESSAGES) {
        result.clear();
        index.clear();
        msgs.drain(..=i);
    }
    for m in msgs {
        let id: Box<str> = match m.get("id") {
            Some(Value::String(id)) => id.as_str().into(),
            _ => {
                result.push(Some(m));
                continue;
            }
        };
        if m["type"] == "remove" {
            if let Some(i) = index.remove(&id) {
                result[i] = None;
                removed = true;
            }
        } else if let Some(&i) = index.get(&id) {
            result[i] = Some(m);
        } else {
            index.insert(id, result.len());
            result.push(Some(m));
        }
    }
    let out: Vec<V> = result.into_iter().flatten().collect();
    if removed {
        index.clear();
        for (i, m) in out.iter().enumerate() {
            if let Some(Value::String(id)) = m.get("id") {
                index.insert(id.as_str().into(), i);
            }
        }
    }
    let out = Arc::new(out);
    DELTA_MESSAGES_INDEX.keep(&out, index);
    Ok(CVal::Seq(out))
}
