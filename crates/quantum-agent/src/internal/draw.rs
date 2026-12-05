//! `graph.get_graph(xray=…)` and its renderings (`pregel/_draw.py`, `langchain_core.runnables.graph`
//! `to_json`/`draw_mermaid`).

use std::sync::Arc;

use indexmap::IndexMap;
use serde_json::{Map, Value, json};

use crate::base::*;
use crate::graph::Graph;

/// A drawn node.
#[derive(Clone, Debug, PartialEq)]
pub struct DrawNode {
    pub id: String,
    /// The label (a subgraph's nodes keep their own names under prefixed ids).
    pub name: String,
    pub metadata: Option<Map<String, Value>>,
}

/// A drawn edge.
#[derive(Clone, Debug, PartialEq)]
pub struct DrawEdge {
    pub source: String,
    pub target: String,
    pub data: Option<String>,
    pub conditional: bool,
}

/// `langchain_core.runnables.graph.Graph`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DrawGraph {
    pub nodes: IndexMap<String, DrawNode>,
    pub edges: Vec<DrawEdge>,
    /// The LangChain serialization id (`lc_id()`) of the runnable behind each node, for
    /// [`DrawGraph::to_json_full`]; nodes without data (`__end__`) are absent.
    pub node_data: IndexMap<String, Vec<String>>,
}

const RUNNABLE_CALLABLE: [&str; 4] = ["langgraph", "_internal", "_runnable", "RunnableCallable"];
const RUNNABLE_BINDING: [&str; 4] = ["langchain", "schema", "runnable", "RunnableBinding"];
const COMPILED_STATE_GRAPH: [&str; 4] = ["langgraph", "graph", "state", "CompiledStateGraph"];
/// A sub-graph that is not a `StateGraph` (an entrypoint, a low-level graph).
const PREGEL: [&str; 4] = ["langgraph", "pregel", "main", "Pregel"];

impl DrawGraph {
    fn add_node(&mut self, id: &str, metadata: Option<Map<String, Value>>) {
        self.nodes.insert(id.into(), DrawNode { id: id.into(), name: id.into(), metadata });
    }

    /// `_draw.add_edge`: one edge per (source, target); `END` appears with its first edge.
    fn add_edge(&mut self, source: &str, target: &str, data: Option<String>, conditional: bool) {
        if self.edges.iter().any(|e| e.source == source && e.target == target) {
            return;
        }
        if target == END && !self.nodes.contains_key(END) {
            self.add_node(END, None);
        }
        self.edges.push(DrawEdge { source: source.into(), target: target.into(), data, conditional });
    }

    fn first_excluding(&self, exclude: &[&str]) -> Option<&DrawNode> {
        let targets: std::collections::HashSet<&str> =
            self.edges.iter().filter(|e| !exclude.contains(&e.source.as_str())).map(|e| e.target.as_str()).collect();
        let found: Vec<&DrawNode> = self.nodes.values().filter(|n| !exclude.contains(&n.id.as_str()) && !targets.contains(n.id.as_str())).collect();
        if found.len() == 1 { Some(found[0]) } else { None }
    }

    fn last_excluding(&self, exclude: &[&str]) -> Option<&DrawNode> {
        let sources: std::collections::HashSet<&str> =
            self.edges.iter().filter(|e| !exclude.contains(&e.target.as_str())).map(|e| e.source.as_str()).collect();
        let found: Vec<&DrawNode> = self.nodes.values().filter(|n| !exclude.contains(&n.id.as_str()) && !sources.contains(n.id.as_str())).collect();
        if found.len() == 1 { Some(found[0]) } else { None }
    }

    /// The single node no edge enters.
    pub fn first_node(&self) -> Option<&DrawNode> {
        self.first_excluding(&[])
    }

    /// The single node no edge leaves.
    pub fn last_node(&self) -> Option<&DrawNode> {
        self.last_excluding(&[])
    }

    fn remove_node(&mut self, id: &str) {
        self.nodes.shift_remove(id);
        self.node_data.shift_remove(id);
        self.edges.retain(|e| e.source != id && e.target != id);
    }

    fn trim_first_node(&mut self) {
        let Some(first) = self.first_node().map(|n| n.id.clone()) else { return };
        if self.first_excluding(&[&first]).is_some() && self.edges.iter().filter(|e| e.source == first).count() == 1 {
            self.remove_node(&first);
        }
    }

    fn trim_last_node(&mut self) {
        let Some(last) = self.last_node().map(|n| n.id.clone()) else { return };
        if self.last_excluding(&[&last]).is_some() && self.edges.iter().filter(|e| e.target == last).count() == 1 {
            self.remove_node(&last);
        }
    }

    /// `extend(graph, prefix=…)`: add a graph's nodes and edges under `prefix:`; its first and
    /// last node ids.
    fn extend(&mut self, g: &DrawGraph, prefix: &str) -> (Option<String>, Option<String>) {
        let p = |id: &str| format!("{prefix}:{id}");
        for (k, n) in &g.nodes {
            self.nodes.insert(p(k), DrawNode { id: p(k), ..n.clone() });
            if let Some(d) = g.node_data.get(k) {
                self.node_data.insert(p(k), d.clone());
            }
        }
        for e in &g.edges {
            self.edges.push(DrawEdge { source: p(&e.source), target: p(&e.target), ..e.clone() });
        }
        (g.first_node().map(|n| p(&n.id)), g.last_node().map(|n| p(&n.id)))
    }

    /// `to_json()` without the runnables' data: node ids, names, metadata, and edges.
    pub fn to_json(&self) -> Value {
        json!({
            "nodes": self.nodes.values().map(|n| {
                let mut m = Map::new();
                m.insert("id".into(), json!(n.id));
                m.insert("name".into(), json!(n.name));
                if let Some(md) = &n.metadata {
                    m.insert("metadata".into(), Value::Object(md.clone()));
                }
                Value::Object(m)
            }).collect::<Vec<_>>(),
            "edges": self.edges.iter().map(|e| {
                let mut m = Map::new();
                m.insert("source".into(), json!(e.source));
                m.insert("target".into(), json!(e.target));
                if let Some(d) = &e.data {
                    m.insert("data".into(), json!(d));
                }
                if e.conditional {
                    m.insert("conditional".into(), json!(true));
                }
                Value::Object(m)
            }).collect::<Vec<_>>(),
        })
    }

    /// `to_json()` as upstream returns it: nodes with their runnable data
    /// (`{"type": "runnable", "data": {"id": lc_id, "name": id}}`) and metadata.
    pub fn to_json_full(&self) -> Value {
        let mut v = self.to_json();
        if let Some(nodes) = v.get_mut("nodes").and_then(Value::as_array_mut) {
            for n in nodes.iter_mut() {
                let id = n["id"].as_str().unwrap_or_default().to_string();
                let mut m = Map::new();
                m.insert("id".into(), json!(id));
                if let Some(d) = self.node_data.get(&id) {
                    m.insert("type".into(), json!("runnable"));
                    m.insert("data".into(), json!({"id": d, "name": id}));
                }
                if let Some(md) = n.get("metadata") {
                    m.insert("metadata".into(), md.clone());
                }
                *n = Value::Object(m);
            }
        }
        v
    }

    /// `draw_mermaid()` (default styles, linear curves, labels wrapped every 9 words).
    pub fn draw_mermaid(&self) -> Result<String, Fail> {
        self.draw_mermaid_with(&MermaidOpts::default())
    }

    /// `draw_ascii()`: the graph laid out by grandalf's Sugiyama algorithm on an ASCII canvas.
    pub fn draw_ascii(&self) -> Result<String, Fail> {
        let vertices: Vec<(String, String)> = self.nodes.values().map(|n| (n.id.clone(), n.name.clone())).collect();
        let edges: Vec<(String, String, bool)> = self.edges.iter().map(|e| (e.source.clone(), e.target.clone(), e.conditional)).collect();
        crate::draw_ascii::draw_ascii(&vertices, &edges)
    }

    /// `print_ascii()`.
    pub fn print_ascii(&self) -> Result<(), Fail> {
        println!("{}", self.draw_ascii()?);
        Ok(())
    }

    /// `draw_mermaid(with_styles=…, curve_style=…, node_colors=…, wrap_label_n_words=…,
    /// frontmatter_config=…)`.
    pub fn draw_mermaid_with(&self, opts: &MermaidOpts) -> Result<String, Fail> {
        let first = self.first_node().map(|n| n.id.clone());
        let last = self.last_node().map(|n| n.id.clone());
        let with_styles = opts.with_styles;
        let wrap = opts.wrap_label_n_words;
        let mut out = if with_styles { format!("---\n{}---\ngraph TD;\n", frontmatter_yaml(opts)) } else { "graph TD;\n".to_string() };
        let mut subgraph_nodes: IndexMap<String, Vec<&DrawNode>> = IndexMap::new();
        let mut regular: Vec<&DrawNode> = Vec::new();
        for (k, n) in &self.nodes {
            match k.rsplit_once(':') {
                Some((prefix, _)) => subgraph_nodes.entry(prefix.to_string()).or_default().push(n),
                None => regular.push(n),
            }
        }
        let render = |n: &DrawNode| -> String {
            let name = n.name.rsplit(':').next().unwrap_or(&n.name);
            let special = |c: char| "*_`".contains(c);
            let mut label = if name.starts_with(special) && name.ends_with(special) { format!("<p>{name}</p>") } else { name.to_string() };
            let lines = metadata_lines(n.metadata.as_ref());
            if !lines.is_empty() {
                label = format!("{label}<hr/><small><em>{}</em></small>", lines.join("\n"));
            }
            let id = safe_id(&n.id);
            if Some(&n.id) == first.as_ref() {
                format!("\t{id}([{label}]):::first\n")
            } else if Some(&n.id) == last.as_ref() {
                format!("\t{id}([{label}]):::last\n")
            } else {
                format!("\t{id}({label})\n")
            }
        };
        if with_styles {
            for n in &regular {
                out.push_str(&render(n));
            }
        }
        let mut groups: IndexMap<String, Vec<&DrawEdge>> = IndexMap::new();
        for e in &self.edges {
            let sp: Vec<&str> = e.source.split(':').collect();
            let tp: Vec<&str> = e.target.split(':').collect();
            let common: Vec<&str> = sp.iter().zip(&tp).filter(|(a, b)| a == b).map(|(a, _)| *a).collect();
            groups.entry(common.join(":")).or_default().push(e);
        }
        let mut seen: Vec<String> = Vec::new();
        #[allow(clippy::too_many_arguments)]
        fn add_subgraph(
            out: &mut String,
            edges: &[&DrawEdge],
            prefix: &str,
            groups: &IndexMap<String, Vec<&DrawEdge>>,
            subgraph_nodes: &IndexMap<String, Vec<&DrawNode>>,
            seen: &mut Vec<String>,
            render: &dyn Fn(&DrawNode) -> String,
            style: (bool, usize),
        ) -> Result<(), Fail> {
            let (with_styles, wrap) = style;
            let self_loop = edges.len() == 1 && edges[0].source == edges[0].target;
            if !prefix.is_empty() && !self_loop {
                let sub = prefix.rsplit(':').next().unwrap_or(prefix).to_string();
                if seen.contains(&sub) {
                    return Err(Fail::Py(
                        "ValueError",
                        format!("Found duplicate subgraph '{sub}' -- this likely means that you're reusing a subgraph node with the same name. Please adjust your graph to have subgraph nodes with unique names."),
                    ));
                }
                seen.push(sub.clone());
                out.push_str(&format!("\tsubgraph {sub}\n"));
                if with_styles {
                    for n in subgraph_nodes.get(prefix).into_iter().flatten() {
                        out.push_str(&render(n));
                    }
                }
            }
            for e in edges {
                let label = match &e.data {
                    Some(d) => {
                        let words: Vec<&str> = d.split_whitespace().collect();
                        if wrap == 0 && !words.is_empty() {
                            return Err(Fail::Py("ValueError", "range() arg 3 must not be zero".into()));
                        }
                        let d = if words.len() > wrap {
                            words.chunks(wrap.max(1)).map(|c| c.join(" ")).collect::<Vec<_>>().join("&nbsp<br>&nbsp")
                        } else {
                            d.clone()
                        };
                        if e.conditional { format!(" -. &nbsp;{d}&nbsp; .-> ") } else { format!(" -- &nbsp;{d}&nbsp; --> ") }
                    }
                    None => if e.conditional { " -.-> " } else { " --> " }.to_string(),
                };
                out.push_str(&format!("\t{}{label}{};\n", safe_id(&e.source), safe_id(&e.target)));
            }
            for (nested, es) in groups {
                if !nested.starts_with(&format!("{prefix}:")) || nested == prefix {
                    continue;
                }
                if nested[prefix.len() + 1..].contains(':') {
                    continue;
                }
                add_subgraph(out, es, nested, groups, subgraph_nodes, seen, render, style)?;
            }
            if !prefix.is_empty() && !self_loop {
                out.push_str("\tend\n");
            }
            Ok(())
        }
        let top: Vec<&DrawEdge> = groups.get("").cloned().unwrap_or_default();
        add_subgraph(&mut out, &top, "", &groups, &subgraph_nodes, &mut seen, &render, (with_styles, wrap))?;
        for (prefix, es) in &groups {
            if prefix.is_empty() || prefix.contains(':') {
                continue;
            }
            add_subgraph(&mut out, es, prefix, &groups, &subgraph_nodes, &mut seen, &render, (with_styles, wrap))?;
            seen.push(prefix.clone());
        }
        for (prefix, ns) in subgraph_nodes.iter().filter(|_| with_styles) {
            if !prefix.contains(':') && !seen.contains(prefix) {
                out.push_str(&format!("\tsubgraph {prefix}\n"));
                for n in ns {
                    out.push_str(&render(n));
                }
                out.push_str("\tend\n");
                seen.push(prefix.clone());
            }
        }
        if with_styles {
            let st = &opts.node_styles;
            out.push_str(&format!("\tclassDef default {}\n\tclassDef first {}\n\tclassDef last {}\n", st.default, st.first, st.last));
        }
        Ok(out)
    }
}

/// `CurveStyle`: the edges' curve in the Mermaid frontmatter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CurveStyle {
    Basis,
    BumpX,
    BumpY,
    Cardinal,
    CatmullRom,
    #[default]
    Linear,
    MonotoneX,
    MonotoneY,
    Natural,
    Step,
    StepAfter,
    StepBefore,
}

impl CurveStyle {
    pub fn value(self) -> &'static str {
        match self {
            CurveStyle::Basis => "basis",
            CurveStyle::BumpX => "bumpX",
            CurveStyle::BumpY => "bumpY",
            CurveStyle::Cardinal => "cardinal",
            CurveStyle::CatmullRom => "catmullRom",
            CurveStyle::Linear => "linear",
            CurveStyle::MonotoneX => "monotoneX",
            CurveStyle::MonotoneY => "monotoneY",
            CurveStyle::Natural => "natural",
            CurveStyle::Step => "step",
            CurveStyle::StepAfter => "stepAfter",
            CurveStyle::StepBefore => "stepBefore",
        }
    }

    /// The style named by its Mermaid value (`CurveStyle("basis")`).
    pub fn from_value(v: &str) -> Option<Self> {
        use CurveStyle::*;
        [Basis, BumpX, BumpY, Cardinal, CatmullRom, Linear, MonotoneX, MonotoneY, Natural, Step, StepAfter, StepBefore].into_iter().find(|c| c.value() == v)
    }
}

/// `NodeStyles`: the `classDef` styles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeStyles {
    pub default: String,
    pub first: String,
    pub last: String,
}

impl Default for NodeStyles {
    fn default() -> Self {
        NodeStyles { default: "fill:#f2f0ff,line-height:1.2".into(), first: "fill-opacity:0".into(), last: "fill:#bfb6fc".into() }
    }
}

/// `draw_mermaid` keyword arguments.
#[derive(Clone, Debug, PartialEq)]
pub struct MermaidOpts {
    pub with_styles: bool,
    pub curve_style: CurveStyle,
    /// `node_colors=` (`None` = the defaults).
    pub node_styles: NodeStyles,
    pub wrap_label_n_words: usize,
    /// `frontmatter_config=`: a JSON object, rendered as YAML (`yaml.dump`, sorted keys).
    pub frontmatter_config: Option<Value>,
}

impl Default for MermaidOpts {
    fn default() -> Self {
        MermaidOpts { with_styles: true, curve_style: CurveStyle::Linear, node_styles: NodeStyles::default(), wrap_label_n_words: 9, frontmatter_config: None }
    }
}

/// The frontmatter (`{**config, "config": {**config.config, "flowchart": {…, "curve": style}}}`).
fn frontmatter_yaml(opts: &MermaidOpts) -> String {
    let orig = opts.frontmatter_config.as_ref().and_then(Value::as_object).cloned().unwrap_or_default();
    let config = orig.get("config").and_then(Value::as_object).cloned().unwrap_or_default();
    let mut flow = config.get("flowchart").and_then(Value::as_object).cloned().unwrap_or_default();
    flow.insert("curve".into(), json!(opts.curve_style.value()));
    let mut config = config;
    config.insert("flowchart".into(), Value::Object(flow));
    let mut top = orig;
    top.insert("config".into(), Value::Object(config));
    yaml_dump(&Value::Object(top))
}

/// `yaml.dump(v, default_flow_style=False)` (PyYAML defaults: sorted keys, block style,
/// indentless sequences under mappings, plain scalars when they read back as the same string).
pub fn yaml_dump(v: &Value) -> String {
    let mut out = String::new();
    match v {
        Value::Object(m) if !m.is_empty() => yaml_map(m, 0, &mut out),
        Value::Array(a) if !a.is_empty() => yaml_seq(a, 0, &mut out),
        other => {
            out.push_str(&yaml_scalar(other));
            out.push('\n');
            if !matches!(other, Value::Object(_) | Value::Array(_)) {
                out.push_str("...\n");
            }
        }
    }
    out
}

fn yaml_map(m: &Map<String, Value>, indent: usize, out: &mut String) {
    let mut keys: Vec<&String> = m.keys().collect();
    keys.sort();
    for k in keys {
        let v = &m[k];
        out.push_str(&" ".repeat(indent));
        out.push_str(&yaml_str(k));
        out.push(':');
        match v {
            Value::Object(o) if !o.is_empty() => {
                out.push('\n');
                yaml_map(o, indent + 2, out);
            }
            Value::Array(a) if !a.is_empty() => {
                out.push('\n');
                yaml_seq(a, indent, out);
            }
            other => {
                out.push(' ');
                out.push_str(&yaml_scalar(other));
                out.push('\n');
            }
        }
    }
}

fn yaml_seq(a: &[Value], indent: usize, out: &mut String) {
    for v in a {
        out.push_str(&" ".repeat(indent));
        out.push('-');
        match v {
            Value::Object(o) if !o.is_empty() => {
                // the first key on the dash line, the rest indented under it
                let mut inner = String::new();
                yaml_map(o, indent + 2, &mut inner);
                out.push(' ');
                out.push_str(inner.trim_start_matches(' '));
            }
            Value::Array(x) if !x.is_empty() => {
                let mut inner = String::new();
                yaml_seq(x, indent + 2, &mut inner);
                out.push(' ');
                out.push_str(inner.trim_start_matches(' '));
            }
            other => {
                out.push(' ');
                out.push_str(&yaml_scalar(other));
                out.push('\n');
            }
        }
    }
}

fn yaml_scalar(v: &Value) -> String {
    match v {
        Value::Null => "null".into(),
        Value::Bool(b) => if *b { "true" } else { "false" }.into(),
        Value::Number(n) => match n.as_f64() {
            Some(f) if !(n.is_i64() || n.is_u64()) => {
                if f.is_nan() {
                    ".nan".into()
                } else if f.is_infinite() {
                    if f > 0.0 { ".inf".into() } else { "-.inf".into() }
                } else {
                    // `repr(f).lower()`, with `.0` before an exponent that has no dot
                    let s = crate::pycompat::py_float(f).to_lowercase();
                    if !s.contains('.') && s.contains('e') { s.replacen('e', ".0e", 1) } else { s }
                }
            }
            _ => n.to_string(),
        },
        Value::String(s) => yaml_str(s),
        Value::Array(_) => "[]".into(),
        Value::Object(_) => "{}".into(),
    }
}

/// Would PyYAML's implicit resolvers read this plain scalar as something other than a string?
fn yaml_implicit(s: &str) -> bool {
    const WORDS: [&str; 22] = [
        "yes", "Yes", "YES", "no", "No", "NO", "true", "True", "TRUE", "false", "False", "FALSE", "on", "On", "ON", "off", "Off", "OFF", "~", "null", "Null", "NULL",
    ];
    if s.is_empty() || WORDS.contains(&s) || s == "=" || s == "<<" {
        return true;
    }
    let body = s.strip_prefix(['-', '+']).unwrap_or(s);
    let digits_us = |t: &str| !t.is_empty() && t.chars().all(|c| c.is_ascii_digit() || c == '_');
    // ints: decimal, 0b, 0x, octal, sexagesimal
    if digits_us(body) && body.starts_with(|c: char| c.is_ascii_digit()) {
        return true;
    }
    if let Some(h) = body.strip_prefix("0x") {
        if !h.is_empty() && h.chars().all(|c| c.is_ascii_hexdigit() || c == '_') {
            return true;
        }
    }
    if let Some(b) = body.strip_prefix("0b") {
        if !b.is_empty() && b.chars().all(|c| c == '0' || c == '1' || c == '_') {
            return true;
        }
    }
    // floats: [0-9][0-9_]*\.[0-9_]*([eE][-+][0-9]+)? | \.[0-9_]+… | .inf / .nan
    if matches!(body, ".inf" | ".Inf" | ".INF") || matches!(s, ".nan" | ".NaN" | ".NAN") {
        return true;
    }
    if let Some((a, rest)) = body.split_once('.') {
        let (frac, exp) = match rest.find(['e', 'E']) {
            Some(i) => (&rest[..i], Some(&rest[i + 1..])),
            None => (rest, None),
        };
        let exp_ok = exp.is_none_or(|e| e.len() > 1 && e.starts_with(['-', '+']) && e[1..].chars().all(|c| c.is_ascii_digit()));
        let frac_ok = frac.chars().all(|c| c.is_ascii_digit() || c == '_');
        if exp_ok && frac_ok && ((a.starts_with(|c: char| c.is_ascii_digit()) && digits_us(a)) || (a.is_empty() && !frac.is_empty() && body == s)) {
            return true;
        }
    }
    // sexagesimal ints and floats: [1-9][0-9_]*(:[0-5]?[0-9])+(\.[0-9_]*)?
    if let Some((head, tail)) = body.split_once(':') {
        let (tail, frac) = match tail.split_once('.') {
            Some((t, f)) => (t, Some(f)),
            None => (tail, None),
        };
        let head_ok = head.starts_with(|c: char| ('1'..='9').contains(&c)) && digits_us(head);
        let parts_ok = tail.split(':').all(|p| {
            let b = p.as_bytes();
            match b.len() {
                1 => b[0].is_ascii_digit(),
                2 => (b'0'..=b'5').contains(&b[0]) && b[1].is_ascii_digit(),
                _ => false,
            }
        });
        if head_ok && parts_ok && frac.is_none_or(|f| f.chars().all(|c| c.is_ascii_digit() || c == '_')) {
            return true;
        }
    }
    // timestamps: YYYY-MM-DD…
    let b = s.as_bytes();
    if b.len() >= 8 && b[..4].iter().all(u8::is_ascii_digit) && b[4] == b'-' {
        return true;
    }
    false
}

/// A string as PyYAML writes it: plain, single-quoted, or double-quoted (non-printable or
/// non-ASCII text, since `allow_unicode` is off).
fn yaml_str(s: &str) -> String {
    let printable_ascii = s.chars().all(|c| (' '..='~').contains(&c));
    if !printable_ascii {
        let mut o = String::from("\"");
        for c in s.chars() {
            match c {
                '"' => o.push_str("\\\""),
                '\\' => o.push_str("\\\\"),
                '\n' => o.push_str("\\n"),
                '\t' => o.push_str("\\t"),
                '\r' => o.push_str("\\r"),
                '\0' => o.push_str("\\0"),
                c if (' '..='~').contains(&c) => o.push(c),
                c if (c as u32) <= 0xff => o.push_str(&format!("\\x{:02X}", c as u32)),
                c if (c as u32) <= 0xffff => o.push_str(&format!("\\u{:04X}", c as u32)),
                c => o.push_str(&format!("\\U{:08X}", c as u32)),
            }
        }
        o.push('"');
        return o;
    }
    let first = s.chars().next();
    let indicator_start = first.is_some_and(|c| "#,[]{}&*!|>'\"%@`".contains(c));
    let dash_like = first.is_some_and(|c| "-?:".contains(c)) && (s.len() == 1 || s.as_bytes()[1] == b' ');
    let plain = !s.is_empty()
        && !indicator_start
        && !dash_like
        && !s.starts_with(' ')
        && !s.ends_with(' ')
        && !s.contains(": ")
        && !s.contains(" #")
        && !s.ends_with(':')
        && !s.starts_with("---")
        && !s.starts_with("...")
        && !yaml_implicit(s);
    if plain { s.to_string() } else { format!("'{}'", s.replace('\'', "''")) }
}

/// Mermaid.INK `/img/` URL for a diagram (`_render_mermaid_using_api`).
pub fn mermaid_ink_url(mermaid: &str, base_url: Option<&str>, background_color: Option<&str>, file_type: &str) -> String {
    let base = base_url.unwrap_or("https://mermaid.ink");
    let enc = base64_std(mermaid.as_bytes());
    let bg = match background_color {
        None => "None".to_string(),
        Some(c) => {
            let hex = c.strip_prefix('#').is_some_and(|h| (h.len() == 3 || h.len() == 6) && h.chars().all(|x| x.is_ascii_hexdigit()));
            if hex { c.to_string() } else { format!("!{c}") }
        }
    };
    format!("{base}/img/{enc}?type={file_type}&bgColor={}", url_quote(&bg))
}

fn base64_std(b: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut o = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        o.push(T[(n >> 18) as usize & 63] as char);
        o.push(T[(n >> 12) as usize & 63] as char);
        o.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        o.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    o
}

/// `urllib.parse.quote(s, safe="")`.
fn url_quote(s: &str) -> String {
    s.bytes()
        .map(|b| if b.is_ascii_alphanumeric() || b"_.-~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") })
        .collect()
}

/// `draw_png` options (`PngDrawer(fontname, labels)`).
#[derive(Clone, Debug, Default)]
pub struct PngOpts {
    /// Default `"arial"`.
    pub fontname: Option<String>,
    /// Label overrides by node id (default: the node's name).
    pub node_labels: IndexMap<String, String>,
    /// Label overrides by original edge label.
    pub edge_labels: IndexMap<String, String>,
    /// Also write the PNG here (`output_file_path`).
    pub output_file_path: Option<std::path::PathBuf>,
}

/// A DOT id or string, quoted.
fn dot_quote(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

impl DrawGraph {
    /// The DOT graph `PngDrawer.draw` builds with pygraphviz: `AGraph(directed=True, nodesep=0.9,
    /// ranksep=1.0)`; nodes (`<<B>label</B>>`, filled yellow, 15pt), edges (`<<U>label</U>>`,
    /// 12pt, dotted when conditional), `cluster_<prefix>` subgraphs for `prefix:` node ids, the
    /// first node light blue and the last orange.
    pub fn draw_dot(&self, opts: &PngOpts) -> String {
        let font = opts.fontname.clone().unwrap_or_else(|| "arial".into());
        let first = self.first_node().map(|n| n.id.clone());
        let last = self.last_node().map(|n| n.id.clone());
        // `AGraph` is strict by default (one edge per node pair)
        let mut out = String::from("strict digraph \"\" {\n\tgraph [nodesep=0.9, ranksep=1.0];\n");
        for (id, node) in &self.nodes {
            // `Graph.draw_png`: node names, then the overrides
            let label = opts.node_labels.get(id).unwrap_or(&node.name);
            let fill = if Some(id) == last.as_ref() { "orange" } else if Some(id) == first.as_ref() { "lightblue" } else { "yellow" };
            out += &format!(
                "\t{} [label=<<B>{label}</B>>, style=filled, fillcolor={fill}, fontsize=15, fontname={}];\n",
                dot_quote(id),
                dot_quote(&font)
            );
        }
        for e in &self.edges {
            // (`label=""` is graphviz's default: not stored)
            let label = match &e.data {
                Some(d) => format!("label=<<U>{}</U>>, ", opts.edge_labels.get(d).unwrap_or(d)),
                None => String::new(),
            };
            out += &format!(
                "\t{} -> {} [{label}fontsize=12, fontname={}, style={}];\n",
                dot_quote(&e.source),
                dot_quote(&e.target),
                dot_quote(&font),
                if e.conditional { "dotted" } else { "solid" }
            );
        }
        let ids: Vec<Vec<String>> = self.nodes.keys().map(|n| n.split(':').map(String::from).collect()).collect();
        dot_subgraphs(&mut out, ids, &[], 1);
        out += "}\n";
        out
    }

    /// `draw_png()`: the PNG Graphviz's `dot` renders for [`Self::draw_dot`] (upstream lays out
    /// the same graph in-process through pygraphviz). Needs the `dot` binary on `PATH`.
    pub fn draw_png(&self, opts: &PngOpts) -> Result<Vec<u8>, Fail> {
        use std::io::Write;
        let dot = self.draw_dot(opts);
        let mut child = std::process::Command::new("dot")
            .arg("-Tpng")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|_| fail("ImportError", "Install Graphviz to draw graphs: the `dot` binary was not found on PATH."))?;
        child.stdin.take().expect("stdin").write_all(dot.as_bytes()).map_err(|e| fail("OSError", e.to_string()))?;
        let out = child.wait_with_output().map_err(|e| fail("OSError", e.to_string()))?;
        if !out.status.success() {
            return Err(fail("ValueError", String::from_utf8_lossy(&out.stderr).trim().to_string()));
        }
        if let Some(p) = &opts.output_file_path {
            std::fs::write(p, &out.stdout).map_err(|e| fail("OSError", e.to_string()))?;
        }
        Ok(out.stdout)
    }
}

/// `PngDrawer.add_subgraph`: group the (split) node ids by their first part; a group of more
/// than one becomes `cluster_<prefix>` holding its nodes, recursively.
fn dot_subgraphs(out: &mut String, mut ids: Vec<Vec<String>>, parent: &[String], depth: usize) {
    ids.sort();
    let mut i = 0;
    while i < ids.len() {
        if ids[i].is_empty() {
            i += 1;
            continue;
        }
        let prefix = ids[i][0].clone();
        let mut group = Vec::new();
        while i < ids.len() && ids[i].first() == Some(&prefix) {
            group.push(ids[i][1..].to_vec());
            i += 1;
        }
        if group.len() > 1 {
            let mut cur = parent.to_vec();
            cur.push(prefix);
            let tabs = "\t".repeat(depth);
            *out += &format!("{tabs}subgraph {} {{\n", dot_quote(&format!("cluster_{}", cur.join(":"))));
            for n in &group {
                let mut full = cur.clone();
                full.extend(n.iter().cloned());
                *out += &format!("{tabs}\t{};\n", dot_quote(&full.join(":")));
            }
            dot_subgraphs(out, group, &cur, depth + 1);
            *out += &format!("{tabs}}}\n");
        }
    }
}

/// `draw_mermaid_png(draw_method=MermaidDrawMethod.PYPPETEER, background_color=…, padding=…)`
/// options: render locally in a headless Chromium.
#[derive(Clone, Debug)]
pub struct MermaidLocalOpts {
    pub background_color: Option<String>,
    /// Pixels added to the drawing's width and height (`padding=10`).
    pub padding: u32,
    /// `device_scale_factor=3`.
    pub device_scale_factor: u32,
    /// Where to write the PNG too (`output_file_path`).
    pub output_file_path: Option<std::path::PathBuf>,
    /// The Chromium binary; default: `$QUANTUM_AGENT_CHROMIUM`, then `chromium`/`google-chrome` on
    /// PATH, then a Playwright install (`~/.cache/ms-playwright/chromium-*`).
    pub chromium: Option<std::path::PathBuf>,
    /// The Mermaid script (`addScriptTag(url=…)`).
    pub mermaid_js_url: String,
}

impl Default for MermaidLocalOpts {
    fn default() -> Self {
        MermaidLocalOpts {
            background_color: Some("white".into()),
            padding: 10,
            device_scale_factor: 3,
            output_file_path: None,
            chromium: None,
            mermaid_js_url: "https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js".into(),
        }
    }
}

fn find_chromium() -> Option<std::path::PathBuf> {
    if let Some(p) = std::env::var_os("QUANTUM_AGENT_CHROMIUM") {
        return Some(p.into());
    }
    for name in ["chromium", "chromium-browser", "google-chrome", "google-chrome-stable"] {
        for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let home = std::env::var_os("HOME")?;
    let base = std::path::Path::new(&home).join(".cache/ms-playwright");
    let mut dirs: Vec<_> = std::fs::read_dir(&base).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("chromium-"))).collect();
    dirs.sort();
    dirs.into_iter().rev().map(|d| d.join("chrome-linux64/chrome")).find(|p| p.is_file())
}

impl DrawGraph {
    /// `draw_mermaid_png(draw_method=MermaidDrawMethod.PYPPETEER, …)`: render the Mermaid
    /// syntax in a headless browser and screenshot the drawing (its size plus `padding`, at
    /// `device_scale_factor`), as upstream's Pyppeteer method does. Without a browser:
    /// `ImportError`.
    pub fn draw_mermaid_png_local(&self, opts: &MermaidOpts, o: &MermaidLocalOpts) -> Result<Vec<u8>, Fail> {
        let mermaid = self.draw_mermaid_with(&MermaidOpts { with_styles: true, ..opts.clone() })?;
        render_mermaid_png_local(&mermaid, o)
    }
}

/// [`DrawGraph::draw_mermaid_png_local`] on Mermaid syntax (`_render_mermaid_using_pyppeteer`).
pub fn render_mermaid_png_local(mermaid: &str, o: &MermaidLocalOpts) -> Result<Vec<u8>, Fail> {
    let chrome = o.chromium.clone().or_else(find_chromium).ok_or_else(|| {
        fail("ImportError", "Install Chromium (or set QUANTUM_AGENT_CHROMIUM) to use the local rendering method.")
    })?;
    let dir = std::env::temp_dir().join(format!("lg-mermaid-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).map_err(|e| fail("OSError", e.to_string()))?;
    let run = |args: &[String]| -> Result<std::process::Output, Fail> {
        std::process::Command::new(&chrome)
            .args(["--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--virtual-time-budget=15000"])
            .args(args)
            .output()
            .map_err(|e| fail("OSError", format!("{}: {e}", chrome.display())))
    };
    let syntax = serde_json::to_string(mermaid).unwrap_or_default();
    let bg = serde_json::to_string(&o.background_color.clone().unwrap_or_default()).unwrap_or_default();
    // the page upstream builds: mermaid renders the SVG into the body, the body gets the
    // background; the title reports the SVG's size for the viewport
    let page = format!(
        "<!doctype html><html><head><title>pending</title><script src={url}></script></head><body><script>\n\
         mermaid.initialize({{startOnLoad:true}});\n\
         mermaid.mermaidAPI.render('mermaid', {syntax}).then(r => {{\n\
           document.body.innerHTML = r.svg; document.body.style.background = {bg};\n\
           const b = document.querySelector('svg').getBoundingClientRect();\n\
           document.title = b.width + 'x' + b.height; }});\n\
         </script></body></html>",
        url = serde_json::to_string(&o.mermaid_js_url).unwrap_or_default(),
    );
    let html = dir.join("graph.html");
    std::fs::write(&html, page).map_err(|e| fail("OSError", e.to_string()))?;
    let url = format!("file://{}", html.display());
    let dom = run(&["--dump-dom".into(), url.clone()])?;
    let dom = String::from_utf8_lossy(&dom.stdout);
    let size = dom.split("<title>").nth(1).and_then(|t| t.split("</title>").next()).unwrap_or_default().to_string();
    let (w, h) = size
        .split_once('x')
        .and_then(|(w, h)| Some((w.parse::<f64>().ok()?, h.parse::<f64>().ok()?)))
        .ok_or_else(|| fail("ValueError", format!("Mermaid did not render the graph (page title {size:?})")))?;
    let png = dir.join("graph.png");
    let out = run(&[
        format!("--screenshot={}", png.display()),
        format!("--window-size={},{}", w as u32 + o.padding, h as u32 + o.padding),
        format!("--force-device-scale-factor={}", o.device_scale_factor),
        url,
    ])?;
    let bytes = std::fs::read(&png).map_err(|e| fail("OSError", format!("{e}: {}", String::from_utf8_lossy(&out.stderr))))?;
    let _ = std::fs::remove_dir_all(&dir);
    if let Some(p) = &o.output_file_path {
        std::fs::write(p, &bytes).map_err(|e| fail("OSError", e.to_string()))?;
    }
    Ok(bytes)
}

#[cfg(feature = "mermaid-png")]
impl DrawGraph {
    /// `draw_mermaid_png(draw_method=API)`: render through Mermaid.INK (10 s per request; 5xx
    /// and connection errors retried `max_retries` times with jittered exponential backoff).
    pub async fn draw_mermaid_png(&self, opts: &MermaidOpts, png: &MermaidPngOpts) -> Result<Vec<u8>, Fail> {
        let mermaid = self.draw_mermaid_with(&MermaidOpts { with_styles: true, ..opts.clone() })?;
        render_mermaid_png(&mermaid, png).await
    }
}

/// `draw_mermaid_png` options for the API method.
#[derive(Clone, Debug)]
pub struct MermaidPngOpts {
    pub background_color: Option<String>,
    pub max_retries: u32,
    pub retry_delay: f64,
    pub base_url: Option<String>,
    pub output_file_path: Option<std::path::PathBuf>,
}

impl Default for MermaidPngOpts {
    fn default() -> Self {
        MermaidPngOpts { background_color: Some("white".into()), max_retries: 1, retry_delay: 1.0, base_url: None, output_file_path: None }
    }
}

/// Fetch a PNG for Mermaid syntax from Mermaid.INK (`_render_mermaid_using_api`).
#[cfg(feature = "mermaid-png")]
pub async fn render_mermaid_png(mermaid: &str, o: &MermaidPngOpts) -> Result<Vec<u8>, Fail> {
    let base = o.base_url.clone().unwrap_or_else(|| "https://mermaid.ink".into());
    let url = mermaid_ink_url(mermaid, Some(&base), o.background_color.as_deref(), "png");
    let suffix = "To resolve this issue:\n1. Check your internet connection and try again\n2. Try with higher retry settings: `draw_mermaid_png(..., max_retries=5, retry_delay=2.0)`\n3. Use the Pyppeteer rendering method which will render your graph locally in a browser: `draw_mermaid_png(..., draw_method=MermaidDrawMethod.PYPPETEER)`";
    let client = reqwest::Client::builder().timeout(std::time::Duration::from_secs(10)).build().map_err(|e| fail("ValueError", e.to_string()))?;
    let backoff = |attempt: u32| {
        let jitter = 0.5 + 0.5 * (uuid::Uuid::new_v4().as_u128() as u64 as f64 / u64::MAX as f64);
        std::time::Duration::from_secs_f64(o.retry_delay * 2f64.powi(attempt as i32) * jitter)
    };
    for attempt in 0..=o.max_retries {
        match client.get(&url).send().await {
            Ok(resp) => {
                let status = resp.status().as_u16();
                if status == 200 {
                    let bytes = resp.bytes().await.map_err(|e| fail("ValueError", e.to_string()))?.to_vec();
                    if let Some(p) = &o.output_file_path {
                        std::fs::write(p, &bytes).map_err(|e| fail("OSError", e.to_string()))?;
                    }
                    return Ok(bytes);
                }
                if status >= 500 && attempt < o.max_retries {
                    tokio::time::sleep(backoff(attempt)).await;
                    continue;
                }
                return Err(fail("ValueError", format!("Failed to reach {base} API while trying to render your graph. Status code: {status}.\n\n{suffix}")));
            }
            Err(_) if attempt < o.max_retries => tokio::time::sleep(backoff(attempt)).await,
            Err(_) => {
                return Err(fail("ValueError", format!("Failed to reach {base} API while trying to render your graph after {} retries. {suffix}", o.max_retries)));
            }
        }
    }
    Err(fail("ValueError", format!("Failed to reach {base} API while trying to render your graph after {} retries. {suffix}", o.max_retries)))
}

/// `_to_safe_id`: `[A-Za-z0-9_-]` kept, every other character as `\` + hex code point.
fn safe_id(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c.to_string() } else { format!("\\{:x}", c as u32) })
        .collect()
}

fn metadata_lines(md: Option<&Map<String, Value>>) -> Vec<String> {
    let scalar = |v: &Value| -> Option<String> {
        match v {
            Value::String(s) => Some(s.clone()),
            Value::Bool(b) => Some(if *b { "True" } else { "False" }.into()),
            Value::Number(n) => Some(n.to_string()),
            _ => None,
        }
    };
    let escape = |t: String| -> String {
        let mut t = t.replace('#', "#35;");
        for (c, e) in [("[", "#91;"), ("]", "#93;"), ("(", "#40;"), (")", "#41;"), ("{", "#123;"), ("}", "#125;"), ("\"", "#quot;"), ("<", "#60;"), (">", "#62;"), ("|", "#124;")] {
            t = t.replace(c, e);
        }
        t
    };
    md.into_iter()
        .flatten()
        .filter_map(|(k, v)| {
            let f = match v {
                Value::Array(a) => a.iter().map(scalar).collect::<Option<Vec<_>>>().map(|xs| xs.join(", ")),
                other => scalar(other),
            }?;
            Some(escape(format!("{k} = {f}")))
        })
        .collect()
}

/// `graph.get_graph(xray=…)`: `xray` levels of subgraphs drawn inline (`-1`: all).
pub async fn get_graph(g: &Arc<Graph>, xray: i64) -> Result<DrawGraph, Fail> {
    let (edges, _start, deferred, last_sources) = crate::pregel::simulate_edges(g, 250).await?;
    let mut out = DrawGraph::default();
    // upstream registers a node's own error handler (`add_node(error_handler=…)`) right before
    // that node, the shared default handler after the user nodes
    let own = |n: &str| n.starts_with("__error_handler__");
    let shared = |n: &str| n == "__default_error_handler__";
    let mut order: Vec<&String> = g.nodes.keys().filter(|n| *n == START).collect();
    for n in g.nodes.keys().filter(|n| *n != START && !own(n) && !shared(n)) {
        if let Some((h, _)) = g.nodes.get_key_value(format!("__error_handler__{n}").as_str()) {
            order.push(h);
        }
        order.push(n);
    }
    // a handler whose node is not in the graph (not expected) keeps its place after `__start__`
    let placed: std::collections::HashSet<&String> = order.iter().copied().collect();
    let orphans: Vec<&String> = g.nodes.keys().filter(|n| own(n) && !placed.contains(n)).collect();
    order.splice(1.min(order.len())..1.min(order.len()), orphans);
    order.extend(g.nodes.keys().filter(|n| shared(n)));
    for name in order {
        // `dict(node.metadata or {})`, then defer / __interrupt / __tools
        let node = g.nodes.get(name.as_str());
        let mut md = node.and_then(|n| n.metadata.clone()).unwrap_or_default();
        if deferred.contains(name) {
            md.insert("defer".into(), json!(true));
        }
        let before = g.interrupt_before.iter().any(|n| n == name);
        let after = g.interrupt_after.iter().any(|n| n == name);
        match (before, after) {
            (true, true) => {
                md.insert("__interrupt".into(), json!("before,after"));
            }
            (true, false) => {
                md.insert("__interrupt".into(), json!("before"));
            }
            (false, true) => {
                md.insert("__interrupt".into(), json!("after"));
            }
            _ => {}
        }
        if let Some(tools) = node.and_then(|n| n.tools.as_ref()).filter(|t| !t.is_empty()) {
            md.insert("__tools".into(), json!(tools));
        }
        out.add_node(name, (!md.is_empty()).then_some(md));
        let sub = g.nodes.get(name.as_str()).is_some_and(|n| n.subgraph.is_some());
        let plain_pregel = node.and_then(|n| n.subgraph.as_ref()).is_some_and(|(sg, _)| sg.single_io || sg.raw_io.is_some());
        let lc_id: Vec<String> = match node {
            Some(n) if n.lc_id.is_some() => n.lc_id.clone().unwrap_or_default(),
            // a `with_config(tags=…)` runnable is a `RunnableBinding`
            Some(n) if !n.tags.is_empty() && !sub => RUNNABLE_BINDING.iter().map(|s| s.to_string()).collect(),
            _ => if plain_pregel { &PREGEL } else if sub { &COMPILED_STATE_GRAPH } else { &RUNNABLE_CALLABLE }.iter().map(|s| s.to_string()).collect(),
        };
        out.node_data.insert(name.clone(), lc_id);
    }
    // an entrypoint has no `__start__` node: the input channel is drawn as one, with an edge to
    // the node it triggers (`draw_graph`'s input-channel start)
    if g.single_io && !g.nodes.contains_key(START) {
        out.add_node(START, None);
        for (name, n) in &g.nodes {
            if n.triggers.iter().any(|t| t == START) {
                out.add_edge(START, name, None, false);
            }
        }
    }
    for (src, dst, cond, label) in &edges {
        let data = label.clone().filter(|l| l != dst);
        out.add_edge(src, dst, data, *cond);
    }
    let targets: std::collections::BTreeSet<&String> = edges.iter().map(|e| &e.1).filter(|d| *d != END).collect();
    let sources: std::collections::BTreeSet<&String> = edges.iter().map(|e| &e.0).collect();
    let termini: Vec<&&String> = targets.iter().filter(|d| !sources.contains(**d)).collect();
    let end_edge = edges.iter().any(|e| e.1 == END);
    if !termini.is_empty() {
        for t in termini {
            out.add_edge(t, END, None, false);
        }
    } else if last_sources.len() == 1 && !end_edge {
        out.add_edge(&last_sources[0], END, None, true);
    }
    if xray != 0 {
        for (name, node) in &g.nodes {
            // a subgraph with checkpointing off is not one (`find_subgraph_pregel`)
            let Some((sub, mode)) = &node.subgraph else { continue };
            if *mode == crate::graph::SubCheckpointer::Off {
                continue;
            }
            let mut sg = Box::pin(get_graph(sub, if xray < 0 { xray } else { xray - 1 })).await?;
            if sg.nodes.len() > 1 && out.nodes.contains_key(name) && sg.first_node().is_some() && sg.last_node().is_some() {
                sg.trim_first_node();
                sg.trim_last_node();
                out.nodes.shift_remove(name);
                out.node_data.shift_remove(name);
                let (first, last) = out.extend(&sg, name);
                for e in out.edges.iter_mut() {
                    if &e.source == name
                        && let Some(l) = &last
                    {
                        e.source = l.clone();
                    }
                    if &e.target == name
                        && let Some(f) = &first
                    {
                        e.target = f.clone();
                    }
                }
            }
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------------------ JSON schemas

/// pydantic's field title: `my_key` → `My Key` (`str.title()` per word).
fn field_title(name: &str) -> String {
    name.replace('_', " ")
        .split(' ')
        .map(|w| {
            let mut c = w.chars();
            match c.next() {
                Some(f) => f.to_uppercase().collect::<String>() + &c.as_str().to_lowercase(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// A channel's JSON schema, from the value type its reducer implies: a list (`[]` init), an
/// int (`0`), a dict (`{}`), else any.
fn channel_schema(ch: &crate::channels::Channel) -> Map<String, Value> {
    use crate::channels::Channel;
    let mut m = Map::new();
    // `Topic` takes a value or a list of them
    if let Channel::Topic { .. } = ch {
        m.insert("anyOf".into(), json!([{}, {"items": {}, "type": "array"}]));
    }
    // a reducer channel's value type comes from its initial value (`typ()`); so does a
    // `DeltaChannel`'s (`Annotated[list, DeltaChannel(...)]`)
    let init = match ch {
        Channel::BinOp { init: Some(init), .. } => Some(init.to_value()),
        Channel::Delta { init, .. } => Some(init.to_value()),
        _ => None,
    };
    if let Some(init) = init {
        match init {
            Value::Array(_) => {
                m.insert("items".into(), json!({}));
                m.insert("type".into(), json!("array"));
            }
            Value::Object(_) => {
                m.insert("additionalProperties".into(), json!(true));
                m.insert("type".into(), json!("object"));
            }
            Value::Number(n) if n.is_i64() || n.is_u64() => {
                m.insert("type".into(), json!("integer"));
            }
            Value::Number(_) => {
                m.insert("type".into(), json!("number"));
            }
            _ => {}
        }
    }
    m
}

fn object_schema(g: &Graph, keys: &[String], title: &str) -> Value {
    // a graph whose state is one root value: that value's schema
    if let [k] = keys
        && k == crate::base::ROOT
    {
        let mut s = g.state.get(k).map(channel_schema).unwrap_or_default();
        s.insert("default".into(), Value::Null);
        s.insert("title".into(), json!(title));
        let mut sorted: Vec<(String, Value)> = s.into_iter().collect();
        sorted.sort_by(|a, b| a.0.cmp(&b.0));
        return Value::Object(sorted.into_iter().collect());
    }
    // the state schema's class (not a separate input/output schema)
    let info = g.schema_info.as_deref().filter(|_| keys == g.state_keys.as_slice());
    let mut props = Map::new();
    let mut required = Vec::new();
    for k in keys {
        if let Some(m) = g.managed.get(k) {
            if !info.is_some_and(|i| i.include_managed) {
                continue;
            }
            // `RemainingSteps` = `Annotated[int, …]`, `IsLastStep` = `Annotated[bool, …]`
            let t = if matches!(m, crate::graph::Managed::IsLastStep) { "boolean" } else { "integer" };
            props.insert(k.clone(), json!({"title": field_title(k), "type": t}));
            if !info.is_some_and(|i| i.not_required.contains(k)) {
                required.push(k.clone());
            }
            continue;
        }
        if let Some(f) = info.and_then(|i| i.fields.get(k)) {
            props.insert(k.clone(), f.clone());
            if !info.is_some_and(|i| i.not_required.contains(k)) {
                required.push(k.clone());
            }
            continue;
        }
        let mut s = g.state.get(k).map(channel_schema).unwrap_or_default();
        // pydantic orders `title` among the keys alphabetically
        s.insert("title".into(), json!(field_title(k)));
        let mut sorted: Vec<(String, Value)> = s.into_iter().collect();
        sorted.sort_by(|a, b| a.0.cmp(&b.0));
        props.insert(k.clone(), Value::Object(sorted.into_iter().collect()));
        if !info.is_some_and(|i| i.not_required.contains(k)) {
            required.push(k.clone());
        }
    }
    let mut out = Map::new();
    if let Some(defs) = info.and_then(|i| i.defs.clone()) {
        out.insert("$defs".into(), Value::Object(defs));
    }
    if info.is_some_and(|i| i.deprecated) {
        out.insert("deprecated".into(), json!(true));
    }
    if let Some(d) = info.and_then(|i| i.description.clone()) {
        out.insert("description".into(), json!(d));
    }
    out.insert("properties".into(), Value::Object(props));
    out.insert("required".into(), json!(required));
    out.insert("title".into(), json!(info.and_then(|i| i.title.clone()).unwrap_or_else(|| title.to_string())));
    out.insert("type".into(), json!("object"));
    Value::Object(out)
}

/// `get_input_jsonschema()`.
pub fn input_jsonschema(g: &Graph) -> Value {
    // an entrypoint (input channel `START`, untyped) or a low-level graph with one input
    // channel: the bare value's schema (`Any`)
    if g.single_io || matches!(&g.raw_io, Some(r) if matches!(r.input, crate::low_level::Channels::One(_))) {
        return serde_json::json!({"title": "LangGraphInput"});
    }
    object_schema(g, &g.input_keys, "LangGraphInput")
}

/// `get_output_jsonschema()`.
pub fn output_jsonschema(g: &Graph) -> Value {
    if g.single_io || matches!(&g.raw_io, Some(r) if matches!(r.output, crate::low_level::Channels::One(_))) {
        return serde_json::json!({"title": "LangGraphOutput"});
    }
    object_schema(g, &g.output_keys, "LangGraphOutput")
}

#[cfg(test)]
mod png_tests {
    use super::*;

    #[test]
    fn draw_png_via_dot() {
        let mut g = DrawGraph::default();
        for n in ["__start__", "a", "sub:x", "sub:y", "__end__"] {
            g.add_node(n, None);
        }
        g.add_edge("__start__", "a", None, false);
        g.add_edge("a", "sub:x", Some("go".into()), true);
        g.add_edge("sub:x", "sub:y", None, false);
        g.add_edge("sub:y", "__end__", None, false);
        let dot = g.draw_dot(&PngOpts::default());
        assert!(dot.starts_with("strict digraph \"\" {"));
        assert!(dot.contains("subgraph \"cluster_sub\" {"));
        assert!(dot.contains("label=<<U>go</U>>") && dot.contains("style=dotted"));
        assert!(dot.contains("\"__start__\" [label=<<B>__start__</B>>, style=filled, fillcolor=lightblue"));
        assert!(dot.contains("\"__end__\" [label=<<B>__end__</B>>, style=filled, fillcolor=orange"));
        match g.draw_png(&PngOpts::default()) {
            Ok(png) => assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n"),
            // no Graphviz on this machine
            Err(e) => assert_eq!(e.kind(), "ImportError"),
        }
    }
}
