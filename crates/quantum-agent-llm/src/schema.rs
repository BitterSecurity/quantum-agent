//! Tool-argument validation against a JSON schema, with pydantic v2's lax-mode coercions and
//! error texts (what upstream gets from a tool's pydantic `args_schema`).
//!
//! Approach: a small built-in validator instead of a JSON-schema crate. Upstream validation is
//! pydantic, which coerces (`"5"` → 5 for an integer, `1` → `1.0` for a number, `"yes"` → true),
//! fills defaults, drops unknown keys, and reports errors in its own format; the model reads
//! those messages, so they are part of the behavior. The subset covers what tool schemas use:
//! `type` (integer, number, string, boolean, array, object, null; or a list of types),
//! `properties`, `required`, `default`, `items`, `enum`, numeric bounds (`minimum`,
//! `exclusiveMinimum`, `maximum`, `exclusiveMaximum`), nested objects, no `type` (any),
//! `$ref` into `$defs` (nested models), and `anyOf` (`X | None` as nullable; other unions in
//! pydantic's smart mode: a strict match first, then lax, errors tagged per member).

use serde_json::{Map, Value, json};

use quantum_agent::pycompat::{py_repr, py_type_name};

/// pydantic version in error URLs (upstream environment: pydantic 2.14).
pub const PYDANTIC_URL_VERSION: &str = "2.14";

/// One validation error (`pydantic_core.ErrorDetails`).
#[derive(Clone, Debug, PartialEq)]
pub struct FieldError {
    /// Location: field names and list indexes.
    pub loc: Vec<Value>,
    /// pydantic error type (`missing`, `int_parsing`, …).
    pub kind: &'static str,
    pub msg: String,
    /// The value that failed.
    pub input: Value,
}

impl FieldError {
    fn new(loc: &[Value], kind: &'static str, msg: &str, input: &Value) -> Self {
        FieldError { loc: loc.to_vec(), kind, msg: msg.to_string(), input: input.clone() }
    }

    /// `".".join(str(x) for x in loc)`.
    pub fn loc_str(&self) -> String {
        self.loc
            .iter()
            .map(|l| match l {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })
            .collect::<Vec<_>>()
            .join(".")
    }
}

/// `str(ValidationError)`: `"N validation error(s) for Title"`, then per error its location,
/// message, `[type=…, input_value=…, input_type=…]` and the docs URL.
pub fn format_validation_error(title: &str, errors: &[FieldError]) -> String {
    let n = errors.len();
    let mut s = format!("{n} validation error{} for {title}", if n == 1 { "" } else { "s" });
    for e in errors {
        if !e.loc.is_empty() {
            s.push('\n');
            s.push_str(&e.loc_str());
        }
        s.push_str(&format!(
            "\n  {} [type={}, input_value={}, input_type={}]\n    For further information visit https://errors.pydantic.dev/{PYDANTIC_URL_VERSION}/v/{}",
            e.msg,
            e.kind,
            py_repr(&e.input),
            py_type_name(&e.input),
            e.kind
        ));
    }
    s
}

/// The schema's `title` (pydantic: the model name).
pub fn title(schema: &Value) -> &str {
    schema.get("title").and_then(Value::as_str).unwrap_or("Model")
}

/// Validate `input` against an object schema: the coerced object (schema property order,
/// defaults filled, unknown keys dropped), or every error found.
pub fn validate(schema: &Value, input: &Value) -> Result<Map<String, Value>, Vec<FieldError>> {
    let mut errors = Vec::new();
    let Some(obj) = input.as_object() else {
        let msg = format!("Input should be a valid dictionary or instance of {}", title(schema));
        return Err(vec![FieldError::new(&[], "model_type", &msg, input)]);
    };
    let out = validate_object(schema, schema, obj, input, &[], &mut errors);
    if errors.is_empty() { Ok(out) } else { Err(errors) }
}

fn validate_object(root: &Value, schema: &Value, obj: &Map<String, Value>, whole: &Value, loc: &[Value], errors: &mut Vec<FieldError>) -> Map<String, Value> {
    let required: Vec<&str> = schema.get("required").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).collect();
    let mut out = Map::new();
    let Some(props) = schema.get("properties").and_then(Value::as_object) else {
        // no declared properties: any object passes through
        return if schema.get("properties").is_none() && schema.get("additionalProperties").is_none_or(|a| a != &json!(false)) {
            obj.clone()
        } else {
            out
        };
    };
    for (name, p) in props {
        let mut here = loc.to_vec();
        here.push(json!(name));
        match obj.get(name) {
            Some(v) => {
                if let Some(c) = coerce(root, p, v, &here, errors) {
                    out.insert(name.clone(), c);
                }
            }
            None if required.contains(&name.as_str()) => errors.push(FieldError::new(&here, "missing", "Field required", whole)),
            None => {
                if let Some(d) = p.get("default") {
                    out.insert(name.clone(), d.clone());
                }
            }
        }
    }
    out
}

fn types(p: &Value) -> Vec<&str> {
    match p.get("type") {
        Some(Value::String(t)) => vec![t.as_str()],
        Some(Value::Array(ts)) => ts.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    }
}

fn int_of(v: &Value) -> Result<Value, (&'static str, &'static str)> {
    const T: (&str, &str) = ("int_type", "Input should be a valid integer");
    match v {
        Value::Bool(b) => Ok(json!(*b as i64)),
        Value::Number(n) if n.is_i64() || n.is_u64() => Ok(v.clone()),
        Value::Number(n) => {
            let f = n.as_f64().unwrap_or(f64::NAN);
            if f.fract() == 0.0 && f.is_finite() {
                Ok(json!(f as i64))
            } else {
                Err(("int_from_float", "Input should be a valid integer, got a number with a fractional part"))
            }
        }
        Value::String(s) => {
            let t = s.trim().replace('_', "");
            t.parse::<i64>().map(|i| json!(i)).map_err(|_| ("int_parsing", "Input should be a valid integer, unable to parse string as an integer"))
        }
        _ => Err(T),
    }
}

fn float_of(v: &Value) -> Result<Value, (&'static str, &'static str)> {
    let f = match v {
        Value::Bool(b) => *b as u8 as f64,
        Value::Number(n) => n.as_f64().unwrap_or(0.0),
        Value::String(s) => s
            .trim()
            .parse::<f64>()
            .map_err(|_| ("float_parsing", "Input should be a valid number, unable to parse string as a number"))?,
        _ => return Err(("float_type", "Input should be a valid number")),
    };
    Ok(serde_json::Number::from_f64(f).map_or(Value::Null, Value::Number))
}

fn bool_of(v: &Value) -> Result<Value, (&'static str, &'static str)> {
    const P: (&str, &str) = ("bool_parsing", "Input should be a valid boolean, unable to interpret input");
    match v {
        Value::Bool(_) => Ok(v.clone()),
        Value::Number(n) => {
            let x = n.as_f64().unwrap_or(f64::NAN);
            if x == 0.0 {
                Ok(json!(false))
            } else if x == 1.0 {
                Ok(json!(true))
            } else {
                Err(P)
            }
        }
        Value::String(s) => match s.trim().to_lowercase().as_str() {
            "0" | "off" | "f" | "false" | "n" | "no" => Ok(json!(false)),
            "1" | "on" | "t" | "true" | "y" | "yes" => Ok(json!(true)),
            _ => Err(P),
        },
        _ => Err(("bool_type", "Input should be a valid boolean")),
    }
}

/// `#/$defs/Name` in the root schema.
fn resolve<'a>(root: &'a Value, r: &str) -> Option<&'a Value> {
    r.strip_prefix("#/").and_then(|path| root.pointer(&format!("/{path}")))
}

/// pydantic's union member tag (`int`, `str`, `list[int]`, a model's name, …).
fn member_tag(root: &Value, p: &Value) -> String {
    if let Some(r) = p.get("$ref").and_then(Value::as_str) {
        return resolve(root, r).map(|d| title(d).to_string()).unwrap_or_else(|| "any".into());
    }
    match types(p).first().copied() {
        Some("integer") => "int".into(),
        Some("number") => "float".into(),
        Some("string") => "str".into(),
        Some("boolean") => "bool".into(),
        Some("null") => "none".into(),
        Some("array") => format!("list[{}]", p.get("items").filter(|i| i.as_object().is_some_and(|o| !o.is_empty())).map_or("any".into(), |i| member_tag(root, i))),
        Some("object") => p.get("title").and_then(Value::as_str).map_or("dict[str,any]".into(), String::from),
        _ => "any".into(),
    }
}

/// pydantic strict mode: the exact JSON type.
fn strict_fits(root: &Value, p: &Value, v: &Value) -> bool {
    if let Some(r) = p.get("$ref").and_then(Value::as_str) {
        return resolve(root, r).is_some_and(|d| strict_fits(root, d, v));
    }
    types(p).iter().any(|t| match *t {
        "integer" => v.is_i64() || v.is_u64(),
        "number" => v.is_number(),
        "string" => v.is_string(),
        "boolean" => v.is_boolean(),
        "null" => v.is_null(),
        "array" => v.is_array(),
        "object" => v.is_object(),
        _ => true,
    })
}

/// Coerce one value to a property schema; `None` (with errors recorded) when it does not fit.
fn coerce(root: &Value, p: &Value, v: &Value, loc: &[Value], errors: &mut Vec<FieldError>) -> Option<Value> {
    if let Some(r) = p.get("$ref").and_then(Value::as_str) {
        let Some(def) = resolve(root, r) else { return Some(v.clone()) };
        // a nested model: a dict (or the model) is required
        if types(def).contains(&"object") && !v.is_object() {
            let msg = format!("Input should be a valid dictionary or instance of {}", title(def));
            errors.push(FieldError::new(loc, "model_type", &msg, v));
            return None;
        }
        return coerce(root, def, v, loc, errors);
    }
    if let Some(members) = p.get("anyOf").and_then(Value::as_array) {
        let non_null: Vec<&Value> = members.iter().filter(|m| types(m) != ["null"]).collect();
        let nullable = non_null.len() < members.len();
        if nullable && v.is_null() {
            return Some(Value::Null);
        }
        // `X | None`: nullable X (no union tags)
        if nullable && non_null.len() == 1 {
            return coerce(root, non_null[0], v, loc, errors);
        }
        // smart union: the first member matching strictly, else the first validating laxly
        if let Some(m) = members.iter().find(|m| strict_fits(root, m, v)) {
            let mut errs = Vec::new();
            if let Some(x) = coerce(root, m, v, loc, &mut errs) {
                return Some(x);
            }
        }
        let mut all = Vec::new();
        for m in members {
            let mut errs = Vec::new();
            let mut here = loc.to_vec();
            here.push(json!(member_tag(root, m)));
            if let Some(x) = coerce(root, m, v, &here, &mut errs) {
                return Some(x);
            }
            all.extend(errs);
        }
        errors.extend(all);
        return None;
    }
    if let Some(allowed) = p.get("enum").and_then(Value::as_array) {
        if allowed.contains(v) {
            return Some(v.clone());
        }
        let opts = allowed.iter().map(py_repr).collect::<Vec<_>>();
        let msg = match opts.len() {
            0 => "Input should be one of: ".to_string(),
            1 => format!("Input should be {}", opts[0]),
            n => format!("Input should be {} or {}", opts[..n - 1].join(", "), opts[n - 1]),
        };
        errors.push(FieldError::new(loc, "enum", &msg, v));
        return None;
    }
    let ts = types(p);
    if ts.is_empty() {
        return Some(v.clone());
    }
    if v.is_null() && ts.contains(&"null") {
        return Some(Value::Null);
    }
    let mut first_err = None;
    for t in ts.iter().filter(|t| **t != "null") {
        let r = match *t {
            "integer" => int_of(v),
            "number" => float_of(v),
            "boolean" => bool_of(v),
            "string" => match v {
                Value::String(_) => Ok(v.clone()),
                _ => Err(("string_type", "Input should be a valid string")),
            },
            "array" => match v {
                Value::Array(a) => {
                    let item = p.get("items").cloned().unwrap_or(json!({}));
                    let before = errors.len();
                    let out: Vec<Value> = a
                        .iter()
                        .enumerate()
                        .filter_map(|(i, x)| {
                            let mut here = loc.to_vec();
                            here.push(json!(i));
                            coerce(root, &item, x, &here, errors)
                        })
                        .collect();
                    return (errors.len() == before).then_some(Value::Array(out));
                }
                _ => Err(("list_type", "Input should be a valid list")),
            },
            "object" => match v {
                Value::Object(o) => {
                    let before = errors.len();
                    let out = validate_object(root, p, o, v, loc, errors);
                    return (errors.len() == before).then_some(Value::Object(out));
                }
                _ => Err(("dict_type", "Input should be a valid dictionary")),
            },
            "null" => Err(("none_required", "Input should be None")),
            _ => Ok(v.clone()),
        };
        match r {
            Ok(x) => {
                if matches!(*t, "integer" | "number")
                    && let Some((kind, msg)) = out_of_bounds(p, &x)
                {
                    errors.push(FieldError::new(loc, kind, &msg, v));
                    return None;
                }
                return Some(x);
            }
            Err(e) => {
                first_err.get_or_insert(e);
            }
        }
    }
    if let Some((kind, msg)) = first_err {
        errors.push(FieldError::new(loc, kind, msg, v));
    }
    None
}

/// pydantic's numeric constraints: `gt`, `ge`, `lt`, `le` (`exclusiveMinimum`, `minimum`,
/// `exclusiveMaximum`, `maximum` in the schema).
fn out_of_bounds(p: &Value, x: &Value) -> Option<(&'static str, String)> {
    const CHECKS: [(&str, &str, &str); 4] = [
        ("exclusiveMinimum", "greater_than", "greater than"),
        ("minimum", "greater_than_equal", "greater than or equal to"),
        ("exclusiveMaximum", "less_than", "less than"),
        ("maximum", "less_than_equal", "less than or equal to"),
    ];
    let x = x.as_f64()?;
    CHECKS.iter().find_map(|&(key, kind, words)| {
        let bound = p.get(key)?;
        let b = bound.as_f64()?;
        let ok = match key {
            "exclusiveMinimum" => x > b,
            "minimum" => x >= b,
            "exclusiveMaximum" => x < b,
            _ => x <= b,
        };
        let msg = format!("Input should be {words} {}", py_repr(bound));
        (!ok).then_some((kind, msg))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pt() -> Value {
        json!({"title": "Pt", "type": "object", "required": ["a"], "properties": {
            "a": {"type": "integer"}, "b": {"type": "string", "default": "d"},
            "c": {"type": "number", "default": 1.0}, "d": {"type": "boolean", "default": false}}})
    }

    #[test]
    fn coerces_like_pydantic() {
        let ok = validate(&pt(), &json!({"a": "5", "c": 2, "d": "yes", "zz": 1})).unwrap();
        assert_eq!(serde_json::to_string(&ok).unwrap(), r#"{"a":5,"b":"d","c":2.0,"d":true}"#);
        let e = validate(&pt(), &json!({"b": 3})).unwrap_err();
        assert_eq!(
            format_validation_error("Pt", &e),
            "2 validation errors for Pt\na\n  Field required [type=missing, input_value={'b': 3}, input_type=dict]\n    For further information visit https://errors.pydantic.dev/2.14/v/missing\nb\n  Input should be a valid string [type=string_type, input_value=3, input_type=int]\n    For further information visit https://errors.pydantic.dev/2.14/v/string_type"
        );
    }

    #[test]
    fn checks_numeric_bounds_like_pydantic() {
        // `max_count: int | None = Field(default=None, gt=0)` (deepagents' GrepSchema)
        let s = json!({"title": "GrepSchema", "type": "object", "properties": {
            "max_count": {"anyOf": [{"exclusiveMinimum": 0, "type": "integer"}, {"type": "null"}], "default": null},
            "limit": {"type": "number", "minimum": 0.5, "maximum": 2}}});
        let ok = validate(&s, &json!({"max_count": "3"})).unwrap();
        assert_eq!(ok["max_count"], 3);
        let ok = validate(&s, &json!({"max_count": null})).unwrap();
        assert_eq!(ok["max_count"], Value::Null);
        let e = validate(&s, &json!({"max_count": 0})).unwrap_err();
        assert_eq!(
            format_validation_error("GrepSchema", &e),
            "1 validation error for GrepSchema\nmax_count\n  Input should be greater than 0 [type=greater_than, input_value=0, input_type=int]\n    For further information visit https://errors.pydantic.dev/2.14/v/greater_than"
        );
        let e = validate(&s, &json!({"limit": 0.25})).unwrap_err();
        let msg = "Input should be greater than or equal to 0.5";
        assert_eq!((e[0].kind, e[0].msg.as_str()), ("greater_than_equal", msg));
        let e = validate(&s, &json!({"limit": 3})).unwrap_err();
        let msg = "Input should be less than or equal to 2";
        assert_eq!((e[0].kind, e[0].msg.as_str()), ("less_than_equal", msg));
    }
}
