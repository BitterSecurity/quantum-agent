//! JSON schemas from Rust types, shaped like pydantic's `model_json_schema()` — what upstream
//! gets from passing a pydantic class to `with_structured_output`, `response_format=` or a
//! tool's `args_schema`. Derive [`JsonSchema`] (schemars) on the type and call
//! [`pydantic_schema`]:
//!
//! ```ignore
//! /// Which specialist should handle the request.
//! #[derive(JsonSchema, Deserialize)]
//! struct Route {
//!     /// The specialist to use
//!     route: RouteKind,
//!     /// One short sentence explaining the choice
//!     reason: String,
//! }
//! #[derive(JsonSchema, Deserialize)]
//! #[serde(rename_all = "lowercase")]
//! enum RouteKind { Math, Weather, General }
//! ```
//!
//! gives the schema of `class Route(BaseModel)` with `route: Literal["math", "weather",
//! "general"] = Field(description=…)`: per-field `title`s ("Route", "Max Tokens"), doc comments
//! as `description`, `Option<T>` as `anyOf [T, null]` with `default: null`, unit enums inlined as
//! `enum` (a `Literal`), nested structs as `$defs` + `$ref`, keys sorted as pydantic writes them.
//!
//! No direct `schemars` dependency is needed: the derive's generated code names `schemars::…`,
//! which resolves to the re-exported crate when it is in scope —
//! `use quantum_agent_llm::*;` (or `use quantum_agent_llm::{schemars, JsonSchema};`).

pub use schemars;
pub use schemars::JsonSchema;
use serde_json::{Map, Value, json};

/// `Model.model_json_schema()` for a Rust type.
pub fn pydantic_schema<T: JsonSchema>() -> Value {
    to_pydantic(schemars::schema_for!(T).to_value())
}

/// pydantic's `title` for a field name: `max_tokens` → `Max Tokens`.
pub fn field_title(name: &str) -> String {
    name.split('_')
        .filter(|w| !w.is_empty())
        .map(|w| {
            let mut c = w.chars();
            match c.next() {
                Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// A `$defs` entry that is a plain string enum (a Rust unit enum): inlined like a `Literal`.
fn literal_def(def: &Value) -> Option<Value> {
    let o = def.as_object()?;
    let allowed = ["type", "enum", "title", "description"];
    if o.get("type").and_then(Value::as_str) == Some("string") && o.get("enum").is_some() && o.keys().all(|k| allowed.contains(&k.as_str())) {
        Some(json!({"enum": o["enum"], "type": "string"}))
    } else {
        None
    }
}

/// schemars (draft 2020-12) output → pydantic's JSON schema.
pub fn to_pydantic(mut v: Value) -> Value {
    let Some(root) = v.as_object_mut() else { return v };
    root.remove("$schema");
    let defs: Map<String, Value> = root.remove("$defs").and_then(|d| d.as_object().cloned()).unwrap_or_default();
    let literals: Map<String, Value> = defs.iter().filter_map(|(k, d)| literal_def(d).map(|l| (k.clone(), l))).collect();
    let mut out = convert(&Value::Object(root.clone()), &literals);
    // a nested model's schema carries its class name as `title`
    let kept: Map<String, Value> = defs
        .iter()
        .filter(|(k, _)| !literals.contains_key(*k))
        .map(|(k, d)| {
            let mut c = convert(d, &literals);
            if let Some(o) = c.as_object_mut() {
                o.entry("title").or_insert(json!(k));
            }
            (k.clone(), c)
        })
        .collect();
    if !kept.is_empty()
        && let Some(o) = out.as_object_mut()
    {
        o.insert("$defs".into(), Value::Object(kept));
    }
    sort_keys(out)
}

fn convert(s: &Value, literals: &Map<String, Value>) -> Value {
    let Some(o) = s.as_object() else { return s.clone() };
    let mut out = Map::new();
    for (k, v) in o {
        match k.as_str() {
            "properties" => {
                let props = v.as_object().cloned().unwrap_or_default();
                let mut p2 = Map::new();
                for (name, p) in props {
                    p2.insert(name.clone(), property(&name, &p, literals));
                }
                out.insert(k.clone(), Value::Object(p2));
            }
            "format" => {}
            "items" | "additionalProperties" => {
                out.insert(k.clone(), inline(v, literals));
            }
            "$ref" => {
                out.insert(k.clone(), json!(ref_path(v)));
            }
            _ => {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    // unsigned integers carry `minimum: 0` from their format; a pydantic int has none
    if o.get("format").and_then(Value::as_str).is_some_and(|f| f.starts_with("uint")) {
        out.remove("minimum");
    }
    Value::Object(out)
}

fn ref_path(v: &Value) -> String {
    v.as_str().unwrap_or_default().replace("#/definitions/", "#/$defs/")
}

/// A schema used inside another (array items, nullable members): literals inlined.
fn inline(v: &Value, literals: &Map<String, Value>) -> Value {
    if let Some(r) = v.get("$ref").and_then(Value::as_str)
        && let Some(l) = literals.get(r.rsplit('/').next().unwrap_or(""))
    {
        let mut l = l.clone();
        if let (Some(lo), Some(vo)) = (l.as_object_mut(), v.as_object()) {
            for (k, x) in vo {
                if k != "$ref" {
                    lo.insert(k.clone(), x.clone());
                }
            }
        }
        return l;
    }
    convert(v, literals)
}

/// A field schema: nullable → `anyOf` + `default: null`, literal enums inlined, a `title`
/// (not on a bare `$ref`).
fn property(name: &str, p: &Value, literals: &Map<String, Value>) -> Value {
    let mut p = inline(p, literals);
    let Some(o) = p.as_object_mut() else { return p };
    // `"type": ["T", "null"]` (an `Option<T>`)
    if let Some(Value::Array(ts)) = o.get("type").cloned()
        && ts.iter().any(|t| t == "null")
    {
        let non_null: Vec<Value> = ts.into_iter().filter(|t| t != "null").collect();
        o.remove("type");
        let mut member = Map::new();
        if let [t] = non_null.as_slice() {
            member.insert("type".into(), t.clone());
        }
        for k in ["items", "enum", "properties", "required", "additionalProperties"] {
            if let Some(x) = o.remove(k) {
                member.insert(k.into(), x);
            }
        }
        o.insert("anyOf".into(), json!([Value::Object(member), {"type": "null"}]));
        o.entry("default").or_insert(Value::Null);
    }
    // `anyOf: [{$ref}, {type: null}]`
    if let Some(Value::Array(members)) = o.get("anyOf").cloned() {
        let members: Vec<Value> = members.iter().map(|m| inline(m, literals)).collect();
        if members.iter().any(|m| m.get("type").and_then(Value::as_str) == Some("null")) {
            o.entry("default").or_insert(Value::Null);
        }
        o.insert("anyOf".into(), Value::Array(members));
    }
    let bare_ref = o.len() == 1 && o.contains_key("$ref");
    if !bare_ref {
        o.insert("title".into(), json!(field_title(name)));
    }
    p
}

/// pydantic writes schema keys sorted (field order inside `properties` kept).
fn sort_keys(v: Value) -> Value {
    match v {
        Value::Object(o) => {
            let mut items: Vec<(String, Value)> = o.into_iter().collect();
            items.sort_by(|a, b| a.0.cmp(&b.0));
            Value::Object(
                items
                    .into_iter()
                    .map(|(k, v)| {
                        let v = if k == "properties" {
                            match v {
                                Value::Object(p) => Value::Object(p.into_iter().map(|(n, s)| (n, sort_keys(s))).collect()),
                                other => other,
                            }
                        } else {
                            sort_keys(v)
                        };
                        (k, v)
                    })
                    .collect(),
            )
        }
        Value::Array(a) => Value::Array(a.into_iter().map(sort_keys).collect()),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Which specialist should handle the request.
    #[allow(dead_code)]
    #[derive(JsonSchema)]
    struct Route {
        /// The specialist to use
        route: Kind,
        /// One short sentence explaining the choice
        reason: String,
        max_tokens: Option<u32>,
    }

    #[allow(dead_code)]
    #[derive(JsonSchema)]
    #[serde(rename_all = "lowercase")]
    enum Kind {
        Math,
        Weather,
    }

    #[test]
    fn route_like_pydantic() {
        let s = pydantic_schema::<Route>();
        assert_eq!(s["title"], "Route");
        assert_eq!(s["description"], "Which specialist should handle the request.");
        assert_eq!(s["properties"]["route"], json!({"description": "The specialist to use", "enum": ["math", "weather"], "title": "Route", "type": "string"}));
        assert_eq!(s["properties"]["max_tokens"], json!({"anyOf": [{"type": "integer"}, {"type": "null"}], "default": null, "title": "Max Tokens"}));
        assert_eq!(s["required"], json!(["route", "reason"]));
        assert!(s.get("$defs").is_none());
    }
}

/// What langchain makes of a pydantic class for OpenAI (`_convert_pydantic_to_openai_function`):
/// `{name: title, description, parameters}` with `$ref`s resolved and titles removed — pass it
/// where a dict schema goes (`convert_to_openai_tool`, `with_structured_output`, a tool's
/// parameters) to send what passing the class sends upstream.
pub fn openai_function_schema<T: JsonSchema>() -> Value {
    let mut s = pydantic_schema::<T>();
    let defs = s.as_object_mut().and_then(|o| o.remove("$defs")).and_then(|d| d.as_object().cloned()).unwrap_or_default();
    let mut s = dereference(s, &defs);
    let o = s.as_object_mut().expect("object schema");
    let title = o.remove("title").unwrap_or(json!(""));
    let description = o.remove("description").unwrap_or(json!(""));
    json!({"name": title, "description": description, "parameters": rm_titles(&s, "")})
}

/// `dereference_refs`: `$ref` to `#/$defs/X` replaced by the definition (other keys kept).
fn dereference(v: Value, defs: &Map<String, Value>) -> Value {
    match v {
        Value::Object(mut o) => {
            if let Some(r) = o.get("$ref").and_then(Value::as_str).map(String::from)
                && let Some(def) = r.strip_prefix("#/$defs/").and_then(|n| defs.get(n))
            {
                o.remove("$ref");
                let mut d = dereference(def.clone(), defs).as_object().cloned().unwrap_or_default();
                for (k, x) in o {
                    d.insert(k, dereference(x, defs));
                }
                return Value::Object(d);
            }
            Value::Object(o.into_iter().map(|(k, x)| (k, dereference(x, defs))).collect())
        }
        Value::Array(a) => Value::Array(a.into_iter().map(|x| dereference(x, defs)).collect()),
        other => other,
    }
}

/// `_rm_titles`: drop `title` keys, except a property literally named `title`.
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
                out.insert(k.clone(), if x.is_object() { rm_titles(x, k) } else { x.clone() });
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// What the openai client sends for `response_format=<pydantic class>` (langchain-openai passes
/// the class to `client.beta.chat.completions.parse`, whose `type_to_response_format_param` uses
/// `to_strict_json_schema`): pass it to `with_structured_output` as the schema.
pub fn openai_response_format<T: JsonSchema>() -> Value {
    let s = pydantic_schema::<T>();
    let name = s.get("title").cloned().unwrap_or(json!(""));
    let root = s.clone();
    json!({"type": "json_schema", "json_schema": {"schema": ensure_strict(s, &root), "name": name, "strict": true}})
}

/// `_ensure_strict_json_schema` (openai-python `lib/_pydantic.py`).
pub fn ensure_strict(v: Value, root: &Value) -> Value {
    let Value::Object(mut o) = v else { return v };
    for key in ["$defs", "definitions"] {
        if let Some(Value::Object(defs)) = o.get(key).cloned() {
            let fixed: Map<String, Value> = defs.into_iter().map(|(n, d)| (n, ensure_strict(d, root))).collect();
            o.insert(key.into(), Value::Object(fixed));
        }
    }
    if o.get("type").and_then(Value::as_str) == Some("object") && !o.contains_key("additionalProperties") {
        o.insert("additionalProperties".into(), json!(false));
    }
    if let Some(Value::Object(props)) = o.get("properties").cloned() {
        o.insert("required".into(), json!(props.keys().cloned().collect::<Vec<_>>()));
        o.insert("properties".into(), Value::Object(props.into_iter().map(|(k, p)| (k, ensure_strict(p, root))).collect()));
    }
    if let Some(items) = o.get("items").filter(|i| i.is_object()).cloned() {
        o.insert("items".into(), ensure_strict(items, root));
    }
    if let Some(Value::Array(any)) = o.get("anyOf").cloned() {
        o.insert("anyOf".into(), Value::Array(any.into_iter().map(|x| ensure_strict(x, root)).collect()));
    }
    if let Some(Value::Array(all)) = o.get("allOf").cloned() {
        if all.len() == 1 {
            o.remove("allOf");
            if let Value::Object(x) = ensure_strict(all[0].clone(), root) {
                for (k, v) in x {
                    o.insert(k, v);
                }
            }
        } else {
            o.insert("allOf".into(), Value::Array(all.into_iter().map(|x| ensure_strict(x, root)).collect()));
        }
    }
    if o.get("default").is_some_and(Value::is_null) {
        o.remove("default");
    }
    if let Some(r) = o.get("$ref").and_then(Value::as_str).map(String::from)
        && o.len() > 1
        && let Some(Value::Object(resolved)) = r.strip_prefix("#/").map(|p| format!("/{p}")).and_then(|p| root.pointer(&p)).cloned()
    {
        let mut merged = resolved;
        for (k, v) in o {
            merged.insert(k, v);
        }
        merged.remove("$ref");
        return ensure_strict(Value::Object(merged), root);
    }
    Value::Object(o)
}
