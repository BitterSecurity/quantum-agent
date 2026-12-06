//! `langchain.agents.structured_output` (langchain 1.5.2): the `response_format` strategies of
//! `create_quantum_agent` (`ToolStrategy`, `ProviderStrategy`, `AutoStrategy`), the artificial output
//! tool a `ToolStrategy` binds, and the structured-output errors.
//!
//! A schema is a JSON schema. Upstream also takes Pydantic models, dataclasses and `TypedDict`s
//! and validates the model's output into an instance; here such a schema carries its own
//! [`SchemaSpec::parse`] (validate + coerce, `Err` = the validation error's text) and
//! [`SchemaSpec::display`] (`str(instance)`), so a typed schema behaves like its Python class.
//! A plain JSON schema is returned as-is, unvalidated, as upstream does for a dict schema.

use std::sync::Arc;

use quantum_agent::errors::fail;
use quantum_agent::prelude::*;
use quantum_agent::pycompat::py_repr;
use quantum_agent_llm::chat_model::ToolSpec;
use serde_json::{Map, Value, json};

/// `STRUCTURED_OUTPUT_ERROR_TEMPLATE`.
pub fn structured_output_error_message(error: &str) -> String {
    format!("Error: {error}\n Please fix your mistakes.")
}

/// Validate and coerce one structured value (`TypeAdapter(schema).validate_python`); `Err`
/// carries the validation error's `str()`.
pub type ParseFn = Arc<dyn Fn(&Value) -> Result<Value, String> + Send + Sync>;
/// `str(instance)` of a parsed value.
pub type DisplayFn = Arc<dyn Fn(&Value) -> String + Send + Sync>;

/// `_SchemaSpec`.
#[derive(Clone)]
pub struct SchemaSpec {
    pub name: String,
    pub description: String,
    pub json_schema: Value,
    pub strict: Option<bool>,
    /// `None`: a raw JSON schema (`schema_kind == "json_schema"`), not validated.
    pub parse: Option<ParseFn>,
    /// `None`: Python `repr` of the dict.
    pub display: Option<DisplayFn>,
}

impl SchemaSpec {
    /// A raw JSON-schema dict: name from `title` (else `response_format_<4 hex>`), description
    /// from `description`.
    pub fn json(schema: Value) -> Self {
        let name = schema
            .get("title")
            .map(|t| match t {
                Value::String(s) => s.clone(),
                other => py_repr(other),
            })
            .unwrap_or_else(|| {
                format!("response_format_{}", &uuid::Uuid::new_v4().to_string()[..4])
            });
        let description = schema
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        SchemaSpec {
            name,
            description,
            json_schema: schema,
            strict: None,
            parse: None,
            display: None,
        }
    }

    /// A typed schema (Pydantic model / dataclass / `TypedDict`): its JSON schema, name
    /// (`__name__`), description (`__doc__`), validator and `str()`.
    pub fn typed(
        name: impl Into<String>,
        description: impl Into<String>,
        json_schema: Value,
        parse: ParseFn,
        display: DisplayFn,
    ) -> Self {
        SchemaSpec {
            name: name.into(),
            description: description.into(),
            json_schema,
            strict: None,
            parse: Some(parse),
            display: Some(display),
        }
    }

    /// `_parse_with_schema`.
    pub fn parse_value(&self, data: &Value) -> Result<Value, String> {
        match &self.parse {
            None => Ok(data.clone()),
            Some(p) => p(data).map_err(|e| format!("Failed to parse data to {}: {e}", self.name)),
        }
    }

    pub fn display_value(&self, v: &Value) -> String {
        match &self.display {
            Some(d) => d(v),
            None => py_repr(v),
        }
    }

    /// `OutputToolBinding.from_schema_spec(...).tool`, as `bind_tools` sends it
    /// (`_convert_json_schema_to_openai_function`): `$ref`s resolved, `$defs`, `title` and
    /// `description` popped, titles removed.
    pub fn tool_spec(&self) -> ToolSpec {
        let f = json_schema_to_openai_function(&self.json_schema, &self.name, &self.description);
        ToolSpec {
            name: f["name"].as_str().unwrap_or_default().to_string(),
            description: f["description"].as_str().unwrap_or_default().to_string(),
            parameters: f["parameters"].clone(),
        }
    }
}

/// A `handle_errors` callable: the retry message, or `None` to raise.
pub type ErrorHandlerFn = Arc<dyn Fn(&StructuredOutputError) -> Option<String> + Send + Sync>;

/// `ToolStrategy(handle_errors=…)`.
#[derive(Clone)]
pub enum HandleErrors {
    /// `True` (default template) / `False` (raise).
    Bool(bool),
    /// A fixed retry message.
    Message(String),
    /// A callable (exception types are a callable returning `None` for a type it doesn't catch).
    Func(ErrorHandlerFn),
}

/// `ToolStrategy`.
#[derive(Clone)]
pub struct ToolStrategy {
    /// One spec per variant (a `Union` / JSON-schema `oneOf` gives several).
    pub schema_specs: Vec<SchemaSpec>,
    pub tool_message_content: Option<String>,
    pub handle_errors: HandleErrors,
}

impl ToolStrategy {
    pub fn new(spec: SchemaSpec) -> Self {
        ToolStrategy {
            schema_specs: vec![spec],
            tool_message_content: None,
            handle_errors: HandleErrors::Bool(true),
        }
    }

    /// `ToolStrategy(json_schema)`: a `oneOf` splits into its variants.
    pub fn from_json(schema: Value) -> Self {
        fn variants(s: &Value, out: &mut Vec<SchemaSpec>) {
            if let Some(subs) = s.get("oneOf").and_then(Value::as_array) {
                for sub in subs {
                    variants(sub, out);
                }
            } else {
                out.push(SchemaSpec::json(s.clone()));
            }
        }
        let mut specs = Vec::new();
        variants(&schema, &mut specs);
        ToolStrategy {
            schema_specs: specs,
            tool_message_content: None,
            handle_errors: HandleErrors::Bool(true),
        }
    }
}

/// `ProviderStrategy`.
#[derive(Clone)]
pub struct ProviderStrategy {
    pub schema_spec: SchemaSpec,
}

impl ProviderStrategy {
    /// `to_model_kwargs`.
    pub fn to_model_kwargs(&self) -> Map<String, Value> {
        let mut js = Map::new();
        js.insert("name".into(), json!(self.schema_spec.name));
        js.insert("schema".into(), self.schema_spec.json_schema.clone());
        if self.schema_spec.strict == Some(true) {
            js.insert("strict".into(), json!(true));
        }
        let mut kw = Map::new();
        kw.insert(
            "response_format".into(),
            json!({"type": "json_schema", "json_schema": Value::Object(js)}),
        );
        kw
    }

    /// `ProviderStrategyBinding.parse`.
    pub fn parse(&self, message: &Value) -> Result<Value, String> {
        let raw = extract_text(message);
        let data: Value = serde_json::from_str(&raw).map_err(|e| {
            let name = if self.schema_spec.parse.is_some() {
                self.schema_spec.name.as_str()
            } else {
                "response_format"
            };
            format!(
                "Native structured output expected valid JSON for {name}, but parsing failed: {}.",
                json_decode_error(&raw, &e)
            )
        })?;
        self.schema_spec.parse_value(&data)
    }
}

/// `json.JSONDecodeError` text for the common cases (`Expecting value: line 1 column 1 (char 0)`).
fn json_decode_error(raw: &str, e: &serde_json::Error) -> String {
    let (line, col) = (e.line(), e.column());
    let char_idx: usize = raw
        .split('\n')
        .take(line.saturating_sub(1))
        .map(|l| l.chars().count() + 1)
        .sum::<usize>()
        + col.saturating_sub(1);
    let what = if raw.trim().is_empty()
        || e.is_eof()
        || e.classify() == serde_json::error::Category::Syntax
    {
        "Expecting value"
    } else {
        "Extra data"
    };
    format!("{what}: line {line} column {col} (char {char_idx})")
}

/// `ProviderStrategyBinding._extract_text_content_from_message`.
fn extract_text(m: &Value) -> String {
    match m.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|c| match c {
                Value::Object(o) => {
                    if o.get("type").and_then(Value::as_str) == Some("text")
                        && o.contains_key("text")
                    {
                        match &o["text"] {
                            Value::String(s) => s.clone(),
                            other => py_repr(other),
                        }
                    } else if let Some(Value::String(s)) = o.get("content") {
                        s.clone()
                    } else {
                        String::new()
                    }
                }
                Value::String(s) => s.clone(),
                other => py_repr(other),
            })
            .collect(),
        _ => String::new(),
    }
}

/// `response_format=`.
#[derive(Clone)]
pub enum ResponseFormat {
    Tool(ToolStrategy),
    Provider(ProviderStrategy),
    /// A bare schema (`AutoStrategy`): provider strategy when the model supports it, else tools.
    Auto(SchemaSpec),
}

/// `StructuredOutputError` (`MultipleStructuredOutputsError` / `StructuredOutputValidationError`).
#[derive(Clone, Debug)]
pub enum StructuredOutputError {
    Multiple {
        tool_names: Vec<String>,
        ai_message: Value,
    },
    Validation {
        tool_name: String,
        source: String,
        ai_message: Value,
    },
}

impl StructuredOutputError {
    pub fn message(&self) -> String {
        match self {
            StructuredOutputError::Multiple { tool_names, .. } => format!(
                "Model incorrectly returned multiple structured responses ({}) when only one is expected.",
                tool_names.join(", ")
            ),
            StructuredOutputError::Validation {
                tool_name, source, ..
            } => format!("Failed to parse structured output for tool '{tool_name}': {source}."),
        }
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            StructuredOutputError::Multiple { .. } => "MultipleStructuredOutputsError",
            StructuredOutputError::Validation { .. } => "StructuredOutputValidationError",
        }
    }

    pub fn ai_message(&self) -> &Value {
        match self {
            StructuredOutputError::Multiple { ai_message, .. }
            | StructuredOutputError::Validation { ai_message, .. } => ai_message,
        }
    }

    pub fn to_fail(&self) -> Fail {
        fail(self.type_name(), self.message())
    }
}

/// `_handle_structured_output_error`: `(should_retry, message)`.
pub fn handle_structured_output_error(
    e: &StructuredOutputError,
    strategy: &ToolStrategy,
) -> Option<String> {
    match &strategy.handle_errors {
        HandleErrors::Bool(false) => None,
        HandleErrors::Bool(true) => Some(structured_output_error_message(&e.message())),
        HandleErrors::Message(m) => Some(m.clone()),
        HandleErrors::Func(f) => f(e),
    }
}

/// `FALLBACK_MODELS_WITH_STRUCTURED_OUTPUT` (langchain 1.5.2).
const FALLBACK_MODELS: &[&str] = &[
    r"(^|[/:.])gpt-4\.1($|[-/:])",
    r"(^|[/:.])gpt-4o($|[-/:])",
    r"(^|[/:.])gpt-5($|[-/:])",
    r"(^|[/:.])gpt-5\.1($|[-/:])",
    r"(^|[/:.])gpt-5\.2(-\d{4}-\d{2}-\d{2})?($|[/:])",
    r"(^|[/:.])gpt-5\.2-(chat|codex)($|[-/:])",
    r"(^|[/:.])gpt-5\.3($|[-/:])",
    r"(^|[/:.])gpt-5\.4(-\d{4}-\d{2}-\d{2})?($|[/:])",
    r"(^|[/:.])gpt-5\.4-(mini|nano)($|[-/:])",
    r"(^|[/:.])gpt-5\.5($|[-/:])",
    r"(^|[/:.])gpt-6-(astra|luna|sol)($|[-/:])",
    r"(^|[/:.])claude-(fable|mythos)-5(?:-\d{8})?(?:-v\d(?::\d)?)?($|[/:])",
    r"(^|[/:.])claude-haiku-4-5(?:-\d{8})?(?:-v\d(?::\d)?)?($|[/:])",
    r"(^|[/:.])claude-opus-4-(5|6|7|8)(?:-\d{8})?(?:-v\d(?::\d)?)?($|[/:])",
    r"(^|[/:.])claude-sonnet-4-(5|6)(?:-\d{8})?(?:-v\d(?::\d)?)?($|[/:])",
    r"(^|[/:.])grok-4($|[-.:/])",
    r"(^|[/:.])grok-build($|[-/:])",
];

/// `_supports_provider_strategy`.
pub fn supports_provider_strategy(
    model_name: Option<&str>,
    profile: Option<&Map<String, Value>>,
    has_tools: bool,
) -> bool {
    if let Some(p) = profile
        && p.get("structured_output").is_some_and(truthy)
        && !(has_tools
            && model_name.is_some_and(|n| {
                let l = n.to_lowercase();
                l.contains("gemini") && !l.contains("gemini-3")
            }))
    {
        return true;
    }
    match model_name {
        Some(n) if !n.is_empty() => {
            let l = n.to_lowercase();
            FALLBACK_MODELS
                .iter()
                .any(|p| regex::Regex::new(p).is_ok_and(|r| r.is_match(&l)))
        }
        _ => false,
    }
}

pub(crate) fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `_convert_json_schema_to_openai_function(schema, name=…, description=…)` (langchain-core).
pub fn json_schema_to_openai_function(schema: &Value, name: &str, description: &str) -> Value {
    let mut defs = Map::new();
    for k in ["$defs", "definitions"] {
        if let Some(Value::Object(d)) = schema.get(k) {
            defs.extend(d.clone());
        }
    }
    let mut s = dereference(schema.clone(), &defs, 0);
    let o = s.as_object_mut();
    let (mut title, mut desc) = (json!(""), json!(""));
    if let Some(o) = o {
        o.shift_remove("definitions");
        o.shift_remove("$defs");
        title = o.shift_remove("title").unwrap_or(json!(""));
        desc = o.shift_remove("description").unwrap_or(json!(""));
    }
    let pick = |given: &str, dflt: Value| if given.is_empty() { dflt } else { json!(given) };
    json!({"name": pick(name, title), "description": pick(description, desc), "parameters": rm_titles(&s, "")})
}

/// `dereference_refs`: a local `$ref` replaced by its definition (sibling keys kept).
fn dereference(v: Value, defs: &Map<String, Value>, depth: usize) -> Value {
    if depth > 64 {
        return v;
    }
    match v {
        Value::Object(mut o) => {
            if let Some(r) = o.get("$ref").and_then(Value::as_str).map(String::from) {
                let name = r
                    .strip_prefix("#/$defs/")
                    .or_else(|| r.strip_prefix("#/definitions/"));
                if let Some(def) = name.and_then(|n| defs.get(n)) {
                    o.shift_remove("$ref");
                    let mut d = dereference(def.clone(), defs, depth + 1)
                        .as_object()
                        .cloned()
                        .unwrap_or_default();
                    for (k, x) in o {
                        d.insert(k, dereference(x, defs, depth + 1));
                    }
                    return Value::Object(d);
                }
            }
            Value::Object(
                o.into_iter()
                    .map(|(k, x)| (k, dereference(x, defs, depth + 1)))
                    .collect(),
            )
        }
        Value::Array(a) => Value::Array(
            a.into_iter()
                .map(|x| dereference(x, defs, depth + 1))
                .collect(),
        ),
        other => other,
    }
}

/// `_rm_titles`: drop `title` keys (lists are not entered), except a property named `title`.
fn rm_titles(v: &Value, prev_key: &str) -> Value {
    match v {
        Value::Object(o) => {
            let mut out = Map::new();
            for (k, x) in o {
                if k == "title" {
                    if x.is_object() && prev_key == "properties" {
                        out.insert(k.clone(), rm_titles(x, k));
                    }
                    continue;
                }
                out.insert(
                    k.clone(),
                    if x.is_object() {
                        rm_titles(x, k)
                    } else {
                        x.clone()
                    },
                );
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}
