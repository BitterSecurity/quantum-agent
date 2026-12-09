//! `FilesystemMiddleware` (`deepagents/middleware/filesystem.py`): `ls`, `read_file`,
//! `write_file`, `edit_file`, `delete`, `glob`, `grep` over a
//! [`Backend`](crate::backends::Backend), with deepagents'
//! descriptions, schemas, result texts and error texts. Writes a state backend queues come back
//! as the tool's `files` update. The model receives `execute` only when the backend supports
//! command execution.

use std::sync::Arc;

use quantum_agent::prelude::*;
use quantum_agent::pycompat::py_repr;
use quantum_agent_llm::*;
use serde_json::{Map, Value, json};

use crate::agents::messages::{plen, tool_message};
use crate::agents::{Middleware, ModelCall, ModelResult, Next};
use crate::backends::utils::{self as backend, Files};
use crate::backends::{BackendCx, BackendRef, ReadResult};
use crate::middleware::permissions as perm;
use quantum_agent::errors::fail;
use quantum_agent_llm::tool::{ToolOutput, ToolRef, tool_fn};
use quantum_agent_llm::tool_node::{ToolCallRequest, ToolCallWrapper, ToolExecute};

pub const LIST_FILES_TOOL_DESCRIPTION: &str = "Lists all files in a directory.\n\nThis is useful for exploring the filesystem and finding the right file to read or edit.\nYou should almost ALWAYS use this tool before using the read_file or edit_file tools.";

pub const READ_FILE_TOOL_DESCRIPTION: &str = "Reads a file from the filesystem. Assume any path the user provides is valid; reading a missing file returns an error.\n\nUsage:\n- By default, it reads up to 100 lines starting from the beginning of the file. Use `offset`/`limit` to page through large files instead of reading them whole.\n- A status header, `@@ field | field | ... @@`, sits above the file content, and every line after it is verbatim file content. When content is truncated, there may be an explanation before the header. Never include the header when editing.\n- Speculatively batch multiple `read_file` calls in one response when several files may be useful.\n- An empty file returns a system-reminder warning in place of contents.\n- Large tool results may be offloaded to a file; the tool message gives the path. Read that path here, paging with `offset`/`limit`.\n- Images (`.png`, `.jpg`, etc.), audio, video, and PDFs return multimodal content blocks (https://docs.langchain.com/oss/python/langchain/messages#multimodal).\n- For images and PDFs, pagination via `offset`/`limit` is text-only - supply `file_path` only\n- Always read a file before editing it.";

pub const WRITE_FILE_TOOL_DESCRIPTION: &str = "Writes content to a file. Creates the file if it does not exist; replaces it entirely if it does.\n\nUsage:\n- Use this tool when you intend to create a new file or replace the whole file. You do not need to read the file first.\n- Prefer to edit existing files (with the edit_file tool) over creating new ones when possible.";

pub const EDIT_FILE_TOOL_DESCRIPTION: &str = "Performs exact string replacements in files.\n\nUsage:\n- You must read the file before editing.\n- Preserve the exact source indentation from the read output, and never include the read status header in old_string or new_string.\n- Prefer editing an existing file over creating a new one.\n- Only use emojis if the user explicitly requests it.";

pub const DELETE_TOOL_DESCRIPTION: &str = "Deletes a file or directory from the filesystem.\n\nUsage:\n- Permanently removes the file or directory at the given absolute path.\n- Deleting a directory removes it and everything inside it, recursively. Prefer\n  deleting a directory in one call over deleting each file individually.\n- This cannot be undone, so only delete paths you are sure are no longer needed.";

pub const GLOB_TOOL_DESCRIPTION: &str = "Find files matching a glob pattern, returning absolute paths.\n\nSupports `*` (any characters within a path segment), `**` (any directories), `?` (single character), `[abc]` (one character from a set), and `{a,b}` (alternatives), e.g. `*.py`, `src/**/*.py`, `*.{yml,yaml}`.\n\nA pattern without `/` matches the file name at any depth under the search root (`*.py` matches `src/app/main.py`). A pattern containing `/` matches the search-root-relative path (`src/**/*.py`). A leading `/` anchors to the search root (`/*.py` matches only top-level Python files).\n\nLeading-dot names are only matched when the pattern segment itself starts with `.` (use `.env`, or `.github/**/*.yml`). Because `**` will not descend into dot-directories, the bare form `*.yml` is *broader* than `**/*.yml` and is usually what you want.";

/// The grep description without the `execute` fallback (the state backend has no `execute`).
pub const GREP_TOOL_DESCRIPTION: &str = "Search for a LITERAL text pattern across files (NOT regex).\n\nThe pattern is matched verbatim: regex metacharacters are ordinary characters, not operators. To match any of several strings, run a separate grep for each; `grep(pattern=\"foo|bar\")` searches for the literal text \"foo|bar\", and `.*` or `\\.` match those characters literally.\n\nReturns matching files or content per `output_mode`. Offloaded large tool results live under the artifacts root (`/large_tool_results/` by default); grep that directory to search them when you do not know the exact path.";

const GREP_GLOB_DESCRIPTION: &str = "Glob pattern (NOT regex) limiting which files are searched (e.g. '*.py', '*.ts'). A pattern without '/' matches the file name at any depth; a pattern containing '/' matches the search-root-relative path (e.g. 'src/**/*.py'). This is an in-tool file filter, not a call to the separate glob tool. Brace expansion (e.g. '*.{ts,tsx}') is not supported on all backends; run a separate search per extension for reliable results.";
const GREP_OUTPUT_MODE_DESCRIPTION: &str = "Shape of the returned text. 'files_with_matches' (default): newline-separated matching file paths. 'content': matching lines grouped by file under a '<path>:' header, each line indented and formatted '<line_number>: <line text>' (only the matched line, no surrounding context). 'count': one '<path>: <match_count>' line per file.";
const GLOB_PATTERN_DESCRIPTION: &str = "Glob pattern to match files (e.g., '*.py', '**/*.py', '/subdir/**/*.md'). A pattern without '/' matches the file name at any depth; a pattern containing '/' matches the search-root-relative path; a leading '/' anchors to the search root ('/*.py' matches only top-level files). Leading-dot names are excluded unless the pattern segment starts with '.', so prefer the bare form '*.py' over '**/*.py' -- '**' will not descend into dot-directories like '.github'.";

const GLOB_TRUNCATION_NOTE: &str = "Note: the search stopped early because it hit its time or size limit. The paths above are valid but incomplete. Narrow the search (a more specific pattern or a narrower path) to see the rest.";
const GREP_TRUNCATION_NOTE: &str = "Note: the search stopped early (it hit its time limit or the maximum match count). The matches above are valid but incomplete. Narrow the search (a more specific pattern or a narrower path), or raise max_count, to see the rest.";
const READ_FILE_TRUNCATION_MSG: &str = "[Output was truncated due to size limits. The file content is very large. Consider reformatting the file to make it easier to navigate. For example, if this is JSON, use execute(command='jq . {file_path}') to pretty-print it with line breaks. For other formats, you can use appropriate formatting tools to split long lines.]";
const CORE_READ_FILE_TRUNCATION_MSG: &str = "[Output was truncated due to size limits. Read a smaller section with offset and limit. For long lines, use a formatter if your application provides one.]";
const NO_LINES_REQUESTED_WARNING: &str = "System reminder: no lines were read because `limit` was {limit}. The file was not inspected and may have contents; retry with `limit` >= 1 to read it.";
const GREP_LINE_CHAR_LIMIT: usize = 2000;
const NUM_CHARS_PER_TOKEN: usize = 4;
const FILE_MUTATION_TOOLS: [&str; 3] = ["write_file", "edit_file", "delete"];

/// The backend context of a tool call: its state, the run's store and context.
pub fn cx_of(rt: &ToolRuntime) -> BackendCx {
    BackendCx::new(&rt.state, rt.ctx.store(), rt.ctx.context().cloned())
}

/// The tool's message, with the call's queued `files` writes as a state update.
fn finish(cx: BackendCx, msg: ToolOutput) -> ToolOutput {
    if cx.pending.is_empty() {
        return msg;
    }
    match msg {
        ToolOutput::Message(m) => with_files(cx.pending, m),
        other => other,
    }
}

fn s(a: &Map<String, Value>, k: &str) -> String {
    a.get(k)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

fn opt_s(a: &Map<String, Value>, k: &str) -> Option<String> {
    a.get(k).and_then(Value::as_str).map(String::from)
}

fn err(content: String, id: &str, name: &str) -> ToolOutput {
    ToolOutput::Message(tool_message(content, id, Some(name), "error"))
}

fn ok(content: String, id: &str, name: &str) -> ToolOutput {
    ToolOutput::Message(tool_message(content, id, Some(name), "success"))
}

fn media_read_message(path: &str, content: &str, id: &str) -> Value {
    let (file_type, mime_type, _) = backend::read_media(path);
    // The current OpenAI adapter accepts image, audio and file blocks. Video
    // frame extraction is separate, so preserve the bytes as a generic file.
    let block_type = if matches!(file_type, "text" | "video") {
        "file"
    } else {
        file_type
    };
    let mut message = tool_message(
        json!([{"type": block_type, "base64": content, "mime_type": mime_type}]),
        id,
        Some("read_file"),
        "success",
    );
    message["additional_kwargs"] =
        json!({"read_file_path": path, "read_file_media_type": mime_type});
    message
}

/// A `Command(update={"files": …, "messages": [ToolMessage]})`: the backend's `files` write
/// (`CONFIG_KEY_SEND` upstream) and the tool's message.
fn with_files(update: Files, msg: Value) -> ToolOutput {
    ToolOutput::Command(Command {
        update: vec![
            ("files".into(), CVal::json(Value::Object(update))),
            ("messages".into(), CVal::Seq(Arc::new(vec![Arc::new(msg)]))),
        ],
        update_dict: true,
        ..Default::default()
    })
}

fn schema(title: &str, props: Value, required: &[&str]) -> Value {
    json!({"properties": props, "required": required, "title": title, "type": "object"})
}

/// `_window_fields`.
fn window_fields(r: &ReadResult) -> Vec<String> {
    let (Some(s), Some(e)) = (r.start_line, r.end_line) else {
        return Vec::new();
    };
    let mut span = format!("lines {s}-{e}");
    if let Some(t) = r.total_lines {
        span.push_str(&format!(" of {t}"));
    }
    let mut f = vec![span];
    if let Some(n) = r.next_offset
        && r.total_lines.is_none_or(|t| e < t)
    {
        f.push(format!("next offset {n}"));
    }
    f
}

fn assemble_read(body: &str, fields: &[String], notices: &[String]) -> String {
    let mut parts: Vec<String> = notices.to_vec();
    parts.push(format!("@@ {} @@", fields.join(" | ")));
    parts.push(body.to_string());
    parts.join("\n")
}

/// `_pad_blank_rows` + `_format_source_block`.
fn source_body(content: &str, r: &ReadResult) -> String {
    let mut rows: Vec<&str> = content.split('\n').collect();
    if rows.last() == Some(&"") {
        rows.pop();
    }
    let mut rows: Vec<String> = rows.into_iter().map(String::from).collect();
    if let (Some(s), Some(e)) = (r.start_line, r.end_line) {
        let want = e + 1 - s;
        while rows.len() < want {
            rows.push(String::new());
        }
    }
    rows.join("\n")
}

/// `_truncate_paginated_read` (char budget `4 * token_limit`).
fn truncate_paginated_read(
    body: &str,
    file_path: &str,
    r: &ReadResult,
    token_limit: usize,
    notices: &[String],
    truncation_note: &str,
) -> String {
    let result = assemble_read(body, &window_fields(r), notices);
    if token_limit == 0 || plen(&result) < NUM_CHARS_PER_TOKEN * token_limit {
        return result;
    }
    let msg = truncation_note.replace("{file_path}", file_path);
    let threshold = NUM_CHARS_PER_TOKEN * token_limit;
    let mut notes = notices.to_vec();
    notes.push(msg);
    if let (Some(start), Some(end)) = (r.start_line, r.end_line) {
        let rows: Vec<&str> = body.split('\n').collect();
        let mut pos = 0usize;
        let mut bounds = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            let line = start + i;
            if line > end {
                break;
            }
            pos += plen(row);
            bounds.push((pos, line));
            pos += 1;
        }
        for (b, e) in bounds.into_iter().rev() {
            let adj = ReadResult {
                total_lines: r.total_lines,
                start_line: r.start_line,
                end_line: Some(e),
                next_offset: Some(e),
                ..Default::default()
            };
            let mut fields = window_fields(&adj);
            fields.push("truncated due to size".into());
            let cand = assemble_read(&body.chars().take(b).collect::<String>(), &fields, &notes);
            if plen(&cand) <= threshold {
                return cand;
            }
        }
    }
    let first = body.split('\n').next().unwrap_or("");
    let oversized = plen(first);
    let clipped = ReadResult {
        total_lines: r.total_lines,
        start_line: r.start_line,
        end_line: r.start_line,
        ..Default::default()
    };
    let fields = |shown: usize| {
        let mut f = window_fields(&clipped);
        f.push("truncated mid-line".into());
        f.push(format!("{shown} of {oversized} chars"));
        f
    };
    let reserved = plen(&assemble_read("", &fields(oversized), &notes));
    let shown = oversized.min(threshold.saturating_sub(reserved));
    assemble_read(
        &body.chars().take(shown).collect::<String>(),
        &fields(shown),
        &notes,
    )
}

/// `_clip_grep_line`.
fn clip_grep_line(text: &str, pattern: &str) -> String {
    let n = plen(text);
    if n <= GREP_LINE_CHAR_LIMIT {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let found = text
        .find(pattern)
        .map(|b| text[..b].chars().count())
        .unwrap_or(0);
    let center = found + plen(pattern) / 2;
    let start = center
        .saturating_sub(GREP_LINE_CHAR_LIMIT / 2)
        .min(n - GREP_LINE_CHAR_LIMIT);
    let end = start + GREP_LINE_CHAR_LIMIT;
    let before = if start > 0 {
        format!("[{start} chars clipped] ")
    } else {
        String::new()
    };
    let after = if end < n {
        format!(" [{} chars clipped]", n - end)
    } else {
        String::new()
    };
    format!(
        "{before}{}{after}",
        chars[start..end].iter().collect::<String>()
    )
}

/// `format_grep_matches` (no context lines).
fn format_grep(matches: &[backend::GrepMatch], mode: &str) -> String {
    if matches.is_empty() {
        return "No matches found".into();
    }
    let mut grouped: std::collections::BTreeMap<&str, Vec<(usize, &str)>> = Default::default();
    for m in matches {
        grouped.entry(&m.path).or_default().push((m.line, &m.text));
    }
    match mode {
        "files_with_matches" => grouped.keys().cloned().collect::<Vec<_>>().join("\n"),
        "count" => grouped
            .iter()
            .map(|(k, v)| format!("{k}: {}", v.len()))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => {
            let mut lines = Vec::new();
            for (k, v) in &grouped {
                lines.push(format!("{k}:"));
                for (n, t) in v {
                    lines.push(format!("  {n}: {t}"));
                }
            }
            lines.join("\n")
        }
    }
}

/// `regex_literal_hint`.
fn regex_literal_hint(pattern: &str) -> Option<String> {
    let b = pattern.as_bytes();
    let mut signal = pattern.contains('|') || pattern.contains(".*") || pattern.contains(".+");
    for i in 0..b.len().saturating_sub(1) {
        if b[i] == b'\\' && b".wWdDsSbB(){}[]|+*?^$".contains(&b[i + 1]) {
            signal = true;
        }
    }
    signal.then(|| "Note: grep matches literal text, not regex, so characters like `|`, `.*`, and `\\.` are searched verbatim. Search for the literal text you need instead; for `|` alternation, run a separate search per alternative.".to_string())
}

/// The filesystem tools over `backend`.
pub fn fs_tools(backend: BackendRef) -> Vec<ToolRef> {
    fs_tools_with(backend, Arc::new(Vec::new()))
}

/// The filesystem tools enforcing `permissions` (deny rules refuse the call; denied results are
/// dropped from `ls` / `glob` / `grep`).
pub fn fs_tools_with(backend: BackendRef, rules: perm::Rules) -> Vec<ToolRef> {
    fs_tools_with_note(backend, rules, READ_FILE_TRUNCATION_MSG)
}

fn fs_tools_with_note(
    backend: BackendRef,
    rules: perm::Rules,
    truncation_note: &'static str,
) -> Vec<ToolRef> {
    let token_limit = 20000usize;
    let (r0, r1, r2, r3, r4, r5, r6) = (
        rules.clone(),
        rules.clone(),
        rules.clone(),
        rules.clone(),
        rules.clone(),
        rules.clone(),
        rules,
    );
    let b0 = backend.clone();
    let b1 = backend.clone();
    let b2 = backend.clone();
    let b3 = backend.clone();
    let b4 = backend.clone();
    let b5 = backend.clone();
    let b6 = backend;
    vec![
        tool_fn(
            "ls",
            LIST_FILES_TOOL_DESCRIPTION,
            schema("LsSchema", json!({"path": {"description": "Absolute path to the directory to list. Must be absolute, not relative.", "type": "string"}}), &["path"]),
            move |a, rt| {
                let b = b0.clone();
                let rules = r0.clone();
                async move {
                    let id = rt.tool_call_id.clone();
                    let p = match backend::validate_path(&s(&a, "path")) {
                        Ok(p) => p,
                        Err(e) => return Ok::<_, Fail>(err(format!("Error: {e}"), &id, "ls")),
                    };
                    if let Some(e) = perm::permission_error(&rules, "read", &b, &p) {
                        return Ok(err(e, &id, "ls"));
                    }
                    let mut cx = cx_of(&rt);
                    let r = b.ls(&mut cx, &p).await?;
                    if let Some(e) = r.error {
                        return Ok(err(format!("Error: {e}"), &id, "ls"));
                    }
                    let scope = perm::bulk_scope(&rules, &b, &p, None);
                    let paths: Vec<String> = perm::filter_infos(&rules, r.entries.unwrap_or_default(), &b, scope.as_deref()).into_iter().map(|f| f.path).collect();
                    let content = if paths.is_empty() { "No files found".to_string() } else { py_repr(&json!(backend::truncate_list(paths))) };
                    Ok(finish(cx, ok(content, &id, "ls")))
                }
            },
        )
        .into_ref(),
        tool_fn(
            "read_file",
            READ_FILE_TOOL_DESCRIPTION,
            schema(
                "ReadFileSchema",
                json!({
                    "file_path": {"description": "Absolute path to the file to read. Must be absolute, not relative.", "type": "string"},
                    "offset": {"default": 0, "description": "Line number to start reading from (0-indexed). Use for pagination of large files.", "type": "integer"},
                    "limit": {"default": 100, "description": "Maximum number of lines to read. Use for pagination of large files.", "type": "integer"}
                }),
                &["file_path"],
            ),
            move |a, rt| {
                let b = b1.clone();
                let rules = r1.clone();
                async move {
                    let id = rt.tool_call_id.clone();
                    let p = match backend::validate_path(&s(&a, "file_path")) {
                        Ok(p) => p,
                        Err(e) => return Ok::<_, Fail>(err(format!("Error: {e}"), &id, "read_file")),
                    };
                    if let Some(e) = perm::permission_error(&rules, "read", &b, &p) {
                        return Ok(err(e, &id, "read_file"));
                    }
                    let offset = a.get("offset").and_then(Value::as_i64).unwrap_or(0);
                    let limit = a.get("limit").and_then(Value::as_i64).unwrap_or(100);
                    let mut cx = cx_of(&rt);
                    let r = b.read(&mut cx, &p, offset, limit).await?;
                    if let Some(e) = &r.error {
                        return Ok(err(format!("Error: {e}"), &id, "read_file"));
                    }
                    let Some(content) = r.content.clone() else {
                        return Ok(err(format!("Error: no data returned for '{p}'"), &id, "read_file"));
                    };
                    let whole = r.start_line.is_none() || (r.start_line == Some(1) && r.total_lines == r.end_line);
                    if content.trim().is_empty() && whole {
                        let msg = if content.is_empty() && r.no_lines_requested { NO_LINES_REQUESTED_WARNING.replace("{limit}", &limit.to_string()) } else { backend::EMPTY_CONTENT_WARNING.to_string() };
                        return Ok(ok(msg, &id, "read_file"));
                    }
                    if r.encoding.as_deref() == Some("base64") || r.base64 {
                        return Ok(finish(cx, ToolOutput::Message(media_read_message(&p, &content, &id))));
                    }
                    let body = source_body(&content, &r);
                // `_prepare_read_window`: a result without a range gets one from the offset
                let r = if r.start_line.is_none() {
                    let start = offset.max(0) as usize + 1;
                    ReadResult { start_line: Some(start), end_line: Some(start + body.matches('\n').count()), ..r.clone() }
                } else {
                    r
                };
                    let notices = if offset < 0 { vec![format!("[Requested offset {offset} is before the start of the file; read from line 1 instead.]")] } else { Vec::new() };
                    Ok(finish(cx, ok(truncate_paginated_read(&body, &p, &r, token_limit, &notices, truncation_note), &id, "read_file")))
                }
            },
        )
        .into_ref(),
        tool_fn(
            "write_file",
            WRITE_FILE_TOOL_DESCRIPTION,
            schema(
                "WriteFileSchema",
                json!({
                    "file_path": {"description": "Absolute path where the file should be written. Must be absolute, not relative.", "type": "string"},
                    "content": {"description": "The text content to write to the file. This parameter is required.", "type": "string"}
                }),
                &["file_path", "content"],
            ),
            move |a, rt| {
                let b = b2.clone();
                let rules = r2.clone();
                async move {
                    let id = rt.tool_call_id.clone();
                    let p = match backend::validate_path(&s(&a, "file_path")) {
                        Ok(p) => p,
                        Err(e) => return Ok::<_, Fail>(err(format!("Error: {e}"), &id, "write_file")),
                    };
                    if let Some(e) = perm::permission_error(&rules, "write", &b, &p) {
                        return Ok(err(e, &id, "write_file"));
                    }
                    let mut cx = cx_of(&rt);
                    let r = b.write(&mut cx, &p, &s(&a, "content")).await;
                    if let Some(e) = r.error {
                        return Ok(finish(cx, err(e, &id, "write_file")));
                    }
                    let path = r.path.unwrap_or_default();
                    Ok(finish(cx, ok(format!("Updated file {path}"), &id, "write_file")))
                }
            },
        )
        .into_ref(),
        tool_fn(
            "edit_file",
            EDIT_FILE_TOOL_DESCRIPTION,
            schema(
                "EditFileSchema",
                json!({
                    "file_path": {"description": "Absolute path to the file to edit. Must be absolute, not relative.", "type": "string"},
                    "old_string": {"description": "The exact text to find and replace. Must be unique in the file unless replace_all is True.", "type": "string"},
                    "new_string": {"description": "The text to replace old_string with. Must be different from old_string.", "type": "string"},
                    "replace_all": {"default": false, "description": "If True, replace all occurrences of old_string. If False (default), old_string must be unique.", "type": "boolean"}
                }),
                &["file_path", "old_string", "new_string"],
            ),
            move |a, rt| {
                let b = b3.clone();
                let rules = r3.clone();
                async move {
                    let id = rt.tool_call_id.clone();
                    let p = match backend::validate_path(&s(&a, "file_path")) {
                        Ok(p) => p,
                        Err(e) => return Ok::<_, Fail>(err(format!("Error: {e}"), &id, "edit_file")),
                    };
                    if let Some(e) = perm::permission_error(&rules, "write", &b, &p) {
                        return Ok(err(e, &id, "edit_file"));
                    }
                    let all = a.get("replace_all").and_then(Value::as_bool).unwrap_or(false);
                    let mut cx = cx_of(&rt);
                    let r = b.edit(&mut cx, &p, &s(&a, "old_string"), &s(&a, "new_string"), all).await;
                    if let Some(e) = r.error {
                        return Ok(finish(cx, err(e, &id, "edit_file")));
                    }
                    let msg = format!("Successfully replaced {} instance(s) of the string in '{}'", r.occurrences.unwrap_or(0), r.path.unwrap_or_default());
                    Ok(finish(cx, ok(msg, &id, "edit_file")))
                }
            },
        )
        .into_ref(),
        tool_fn(
            "delete",
            DELETE_TOOL_DESCRIPTION,
            schema("DeleteSchema", json!({"file_path": {"description": "Absolute path to the file to delete. Must be absolute, not relative.", "type": "string"}}), &["file_path"]),
            move |a, rt| {
                let b = b4.clone();
                let rules = r4.clone();
                async move {
                    let id = rt.tool_call_id.clone();
                    let p = match backend::validate_path(&s(&a, "file_path")) {
                        Ok(p) => p,
                        Err(e) => return Ok::<_, Fail>(err(format!("Error: {e}"), &id, "delete")),
                    };
                    let mut cx = cx_of(&rt);
                    let has_desc = perm::delete_target_may_have_descendants(&b, &mut cx, &p, !rules.is_empty()).await?;
                    if let Some(e) = perm::delete_permission_error(&rules, &b, &p, has_desc) {
                        return Ok(err(e, &id, "delete"));
                    }
                    let r = b.delete(&mut cx, &p).await;
                    if let Some(e) = r.error {
                        return Ok(finish(cx, err(e, &id, "delete")));
                    }
                    Ok(finish(cx, ok(format!("Deleted {}", r.path.unwrap_or_default()), &id, "delete")))
                }
            },
        )
        .into_ref(),
        tool_fn(
            "glob",
            GLOB_TOOL_DESCRIPTION,
            schema(
                "GlobSchema",
                json!({
                    "pattern": {"description": GLOB_PATTERN_DESCRIPTION, "type": "string"},
                    "path": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": null, "description": "Base directory to search from. Defaults to the backend's default root."}
                }),
                &["pattern"],
            ),
            move |a, rt| {
                let b = b5.clone();
                let rules = r5.clone();
                async move {
                    let id = rt.tool_call_id.clone();
                    let path = opt_s(&a, "path");
                    let pp = match backend::validate_path(path.as_deref().unwrap_or("/")) {
                        Ok(p) => p,
                        Err(e) => return Ok::<_, Fail>(err(format!("Error: {e}"), &id, "glob")),
                    };
                    if perm::check_fs_permission(&rules, "read", &pp) == "deny" {
                        let hint = if path.is_none() { GLOB_PATHLESS_DENIED_HINT } else { "" };
                        return Ok(err(format!("Error: permission denied for read on {pp}{hint}"), &id, "glob"));
                    }
                    if let Some(e) = perm::resolved_permission_error(&rules, "read", &b, &pp) {
                        return Ok(err(e, &id, "glob"));
                    }
                    let bp = path.as_ref().map(|_| pp.clone());
                    let mut cx = cx_of(&rt);
                    let r = match b.glob(&mut cx, &s(&a, "pattern"), bp.as_deref()).await {
                        Ok(r) => r,
                        Err(Fail::Py(_, m)) => return Ok(err(format!("Error: glob failed: {m}"), &id, "glob")),
                        Err(e) => return Err(e),
                    };
                    if let Some(e) = r.error {
                        return Ok(err(format!("Error: {e}"), &id, "glob"));
                    }
                    let pattern = s(&a, "pattern");
                    let scope = perm::bulk_scope(&rules, &b, &pp, Some(&pattern));
                    let paths: Vec<String> = perm::filter_infos(&rules, r.matches, &b, scope.as_deref()).into_iter().map(|f| f.path).collect();
                    let mut content = if paths.is_empty() { "No files found".to_string() } else { py_repr(&json!(backend::truncate_list(paths))) };
                    if r.truncated {
                        content = format!("{content}\n\n{GLOB_TRUNCATION_NOTE}");
                    }
                    Ok(finish(cx, ok(content, &id, "glob")))
                }
            },
        )
        .into_ref(),
        tool_fn(
            "grep",
            GREP_TOOL_DESCRIPTION,
            schema(
                "GrepSchema",
                json!({
                    "pattern": {"description": "Text pattern to search for (literal string, not regex).", "type": "string"},
                    "path": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": null, "description": "Directory to search in. Defaults to current working directory."},
                    "glob": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": null, "description": GREP_GLOB_DESCRIPTION},
                    "output_mode": {"default": "files_with_matches", "description": GREP_OUTPUT_MODE_DESCRIPTION, "enum": ["files_with_matches", "content", "count"], "type": "string"},
                    "max_count": {"anyOf": [{"exclusiveMinimum": 0, "type": "integer"}, {"type": "null"}], "default": null, "description": "Optional cap on the total number of matches returned across all files. Leave unset to use the configured default. When the cap is hit, results are truncated and a note says so; narrow the pattern or path to see the rest."}
                }),
                &["pattern"],
            ),
            move |a, rt| {
                let b = b6.clone();
                let rules = r6.clone();
                async move {
                    let id = rt.tool_call_id.clone();
                    let mut path = opt_s(&a, "path");
                    if let Some(p) = &path {
                        match backend::validate_path(p) {
                            Ok(v) => path = Some(v),
                            Err(e) => return Ok::<_, Fail>(err(format!("Error: {e}"), &id, "grep")),
                        }
                        if let Some(e) = perm::permission_error(&rules, "read", &b, path.as_deref().unwrap_or("/")) {
                            return Ok(err(e, &id, "grep"));
                        }
                    }
                    let pattern = s(&a, "pattern");
                    let mc = Some(a.get("max_count").and_then(Value::as_u64).map(|n| n as usize).unwrap_or(1000));
                    let mut cx = cx_of(&rt);
                    let r = crate::backends::apply_grep_max_count(b.grep(&mut cx, &pattern, path.as_deref(), opt_s(&a, "glob").as_deref(), mc).await, mc);
                    let mode = opt_s(&a, "output_mode").unwrap_or_else(|| "files_with_matches".into());
                    let had_matches = !r.matches.is_empty();
                    let scope = perm::bulk_scope(&rules, &b, path.as_deref().unwrap_or("/"), None);
                    let kept = perm::filter_grep(&rules, r.matches.clone(), &b, scope.as_deref());
                    let clipped: Vec<backend::GrepMatch> = kept.iter().map(|m| backend::GrepMatch { text: clip_grep_line(&m.text, &pattern), ..m.clone() }).collect();
                    if let Some(e) = &r.error
                        && clipped.is_empty()
                    {
                        return Ok(err(e.clone(), &id, "grep"));
                    }
                    let formatted = backend::truncate_str(format_grep(&clipped, &mode));
                    if let Some(e) = &r.error {
                        return Ok(err(format!("{}\n\nPartial matches:\n{formatted}", backend::truncate_str(e.clone())), &id, "grep"));
                    }
                    let mut notes = Vec::new();
                    if r.truncated {
                        notes.push(GREP_TRUNCATION_NOTE.to_string());
                    }
                    if !r.truncated
                        && clipped.is_empty()
                        && !had_matches
                        && let Some(h) = regex_literal_hint(&pattern)
                    {
                        notes.push(h);
                    }
                    let content = if notes.is_empty() { formatted } else { format!("{formatted}\n\n{}", notes.join("\n\n")) };
                    Ok(finish(cx, ok(content, &id, "grep")))
                }
            },
        )
        .into_ref(),
    ]
}

const EXECUTE_SEARCH_GUIDANCE: &str = "You MUST avoid using search commands like find and grep. Instead use the grep, glob tools to search. ";
const EXECUTE_GREP_SEARCH_GUIDANCE: &str =
    "You MUST avoid using shell grep for searches. Instead use the grep tool to search text. ";
const EXECUTE_GLOB_SEARCH_GUIDANCE: &str =
    "You MUST avoid using shell find for searches. Instead use the glob tool to find files. ";
const EXECUTE_GLOB_BAD_EXAMPLE: &str =
    "\n    - execute(command=\"find . -name '*.py'\")  # Use glob tool instead";
const EXECUTE_GREP_BAD_EXAMPLE: &str =
    "\n    - execute(command=\"grep -r 'pattern' .\")  # Use grep tool instead";

/// `_EXECUTE_TOOL_DESCRIPTION_TEMPLATE` for the visible search tools.
pub fn execute_description(grep: bool, glob: bool) -> String {
    let (g, gl_bad, gr_bad) = match (grep, glob) {
        (true, true) => (
            EXECUTE_SEARCH_GUIDANCE,
            EXECUTE_GLOB_BAD_EXAMPLE,
            EXECUTE_GREP_BAD_EXAMPLE,
        ),
        (true, false) => (EXECUTE_GREP_SEARCH_GUIDANCE, "", EXECUTE_GREP_BAD_EXAMPLE),
        (false, true) => (EXECUTE_GLOB_SEARCH_GUIDANCE, EXECUTE_GLOB_BAD_EXAMPLE, ""),
        (false, false) => ("", "", ""),
    };
    format!(
        "Executes a shell command in an isolated sandbox and returns combined stdout/stderr with the exit code (truncated if very large).\n\nUsage:\n- Quote paths containing spaces (e.g. cd \"/path/with spaces\").\n- Chain commands with ';' or '&&' (use '&&' when a command depends on the previous); do not use newlines except inside quoted strings.\n- Use absolute paths and avoid `cd` so the working directory stays stable; use the optional timeout to override the default.\n- {g}Use read_file rather than cat/head/tail.{gl_bad}{gr_bad}"
    )
}

/// The grep description with the `execute` regex fallback (an executing backend).
pub fn grep_description_with_execute() -> String {
    GREP_TOOL_DESCRIPTION.replacen("match those characters literally.", "match those characters literally.\n- If you genuinely need regex, use the execute tool with `rg '<regex>'` instead.", 1)
}

const MAX_EXECUTE_TIMEOUT: i64 = 3600;

/// `_format_execute_output`.
fn format_execute_output(output: &str, exit_code: Option<i64>, truncated: bool) -> String {
    let mut s = output.to_string();
    if let Some(c) = exit_code {
        s.push_str(&format!(
            "\n[Command {} with exit code {c}]",
            if c == 0 { "succeeded" } else { "failed" }
        ));
    }
    if truncated {
        s.push_str("\n[Output was truncated due to size limits]");
    }
    s
}

/// `execute`: runs the command on an executing backend (`SandboxBackendProtocol`); on any other
/// backend it is registered with the tool node but hidden from the model, and a call answers
/// with upstream's "not available" error.
pub fn execute_tool(backend: BackendRef) -> ToolRef {
    tool_fn(
        "execute",
        &execute_description(true, true),
        schema(
            "ExecuteSchema",
            json!({
                "command": {"description": "Shell command to execute in the sandbox environment.", "type": "string"},
                "timeout": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": null, "description": "Optional timeout in seconds for this command. Overrides the default timeout."}
            }),
            &["command"],
        ),
        move |a, rt| {
            let b = backend.clone();
            async move {
                let id = rt.tool_call_id.clone();
                let timeout = a.get("timeout").and_then(Value::as_i64);
                if let Some(t) = timeout {
                    if t < 0 {
                        return Ok::<_, Fail>(err(format!("Error: timeout must be non-negative, got {t}."), &id, "execute"));
                    }
                    if t > MAX_EXECUTE_TIMEOUT {
                        return Ok(err(format!("Error: timeout {t}s exceeds maximum allowed ({MAX_EXECUTE_TIMEOUT}s)."), &id, "execute"));
                    }
                }
                if !b.supports_execution() {
                    return Ok(err("Error: Execution not available. This agent's backend does not support command execution (SandboxBackendProtocol). To use the execute tool, provide a backend that implements SandboxBackendProtocol.".into(), &id, "execute"));
                }
                match b.execute(&s(&a, "command"), timeout).await {
                    Err(e) => {
                        let (kind, msg) = e.split_once(": ").unwrap_or(("", e.as_str()));
                        let content = if kind == "ValueError" { format!("Error: Invalid parameter. {msg}") } else { format!("Error: Execution not available. {msg}") };
                        Ok(err(content, &id, "execute"))
                    }
                    Ok(r) => {
                        let mut m = tool_message(format_execute_output(&r.output, r.exit_code, r.truncated), &id, Some("execute"), "success");
                        let mut art = Map::new();
                        art.insert("truncated".into(), json!(r.truncated));
                        if let Some(c) = r.exit_code {
                            art.insert("exit_code".into(), json!(c));
                        }
                        m["artifact"] = Value::Object(art);
                        Ok(ToolOutput::Message(m))
                    }
                }
            }
        },
    )
    .into_ref()
}

// ------------------------------------------------------------------------------ large results

/// Tools whose results are never evicted (`TOOLS_EXCLUDED_FROM_EVICTION`).
const TOOLS_EXCLUDED_FROM_EVICTION: [&str; 7] = [
    "ls",
    "glob",
    "grep",
    "read_file",
    "edit_file",
    "write_file",
    "delete",
];
const TOO_LARGE_TOOL_MSG: &str = "Tool result too large, the result of this tool call {tool_call_id} was saved in the filesystem at this path: {file_path}\n\nYou can read the result from the filesystem by using the read_file tool, but make sure to only read part of the result at a time.\n\nYou can do this by specifying an offset and limit in the read_file tool call. For example, to read the first 100 lines, you can use the read_file tool with offset=0 and limit=100.\n\n{preview_note}\n\n{content_sample}\n";
const PREVIEW_LINE_CHAR_LIMIT: usize = 1000;

/// `GLOB_PATHLESS_DENIED_HINT`.
const GLOB_PATHLESS_DENIED_HINT: &str = ". A glob without 'path' is authorized against the backend's default root, not the directories named in 'pattern'. Retry with an explicit 'path' inside an allowed directory and a 'pattern' relative to it.";

/// `str.splitlines()` for `\n`, `\r\n`, `\r`.
fn splitlines(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '\n' | '\u{0b}' | '\u{0c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}'
            | '\u{2029}' => out.push(std::mem::take(&mut cur)),
            '\r' => {
                if it.peek() == Some(&'\n') {
                    it.next();
                }
                out.push(std::mem::take(&mut cur));
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// `_create_content_preview` + `_preview_note`: (note, sample).
fn content_preview(content: &str) -> (String, String) {
    let lines = splitlines(content);
    let clip = |ls: &[String]| -> (Vec<String>, bool) {
        (
            ls.iter()
                .map(|l| l.chars().take(PREVIEW_LINE_CHAR_LIMIT).collect())
                .collect(),
            ls.iter().any(|l| plen(l) > PREVIEW_LINE_CHAR_LIMIT),
        )
    };
    let (sample, omitted, clipped) = if lines.len() <= 10 {
        let (c, k) = clip(&lines);
        (backend::format_content_with_line_numbers(&c, 1), false, k)
    } else {
        let (h, hk) = clip(&lines[..5]);
        let (t, tk) = clip(&lines[lines.len() - 5..]);
        let marker = backend::TRUNCATION_MARKER_TEMPLATE
            .replace("{omitted_lines}", &(lines.len() - 10).to_string());
        (
            format!(
                "{}\n{marker}\n{}",
                backend::format_content_with_line_numbers(&h, 1),
                backend::format_content_with_line_numbers(&t, lines.len() - 4)
            ),
            true,
            hk || tk,
        )
    };
    let mut note = if omitted {
        "Here is a preview showing the head and tail of the result".to_string()
    } else {
        "Here is a preview of the result".to_string()
    };
    let mut caveats = Vec::new();
    if omitted {
        caveats.push(format!(
            "lines of the form `{}` indicate omitted lines in the middle of the content",
            backend::TRUNCATION_MARKER_TEMPLATE.replace("{omitted_lines}", "N")
        ));
    }
    if clipped {
        caveats.push(format!("the output contains lines longer than {PREVIEW_LINE_CHAR_LIMIT} characters; this preview shows only their first {PREVIEW_LINE_CHAR_LIMIT} characters"));
    }
    if !caveats.is_empty() {
        note.push_str(&format!(" ({})", caveats.join("; ")));
    }
    (format!("{note}:"), sample)
}

/// `_extract_text_from_message`.
pub(crate) fn message_text(m: &Value) -> String {
    match m.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|b| {
                if b.get("type").and_then(Value::as_str) == Some("text") {
                    b.get("text").and_then(Value::as_str).map(String::from)
                } else {
                    b.as_str().map(String::from)
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// `_process_large_message`: the evicted replacement, if the message is over the limit and the
/// backend write succeeds.
async fn evict(
    m: &Value,
    backend: &BackendRef,
    cx: &mut BackendCx,
    limit_tokens: usize,
) -> Option<Value> {
    let text = message_text(m);
    if plen(&text) <= NUM_CHARS_PER_TOKEN * limit_tokens {
        return None;
    }
    let prefix = format!(
        "{}/large_tool_results",
        backend.artifacts_root().trim_end_matches('/')
    );
    offload_tool_message(m, &text, backend, cx, &prefix).await
}

/// `_offload_tool_message_content`: write `text` to `{prefix}/{tool_call_id}` and return the
/// message with a head+tail preview stub, or `None` if the write fails.
pub(crate) async fn offload_tool_message(
    m: &Value,
    text: &str,
    backend: &BackendRef,
    cx: &mut BackendCx,
    prefix: &str,
) -> Option<Value> {
    let tcid = m
        .get("tool_call_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let sid = if tcid.is_empty() {
        format!(
            "unknown-{}",
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        )
    } else {
        backend::sanitize_tool_call_id(&tcid)
    };
    let file_path = format!("{prefix}/{sid}");
    let r = backend.write(cx, &file_path, text).await;
    if r.error.is_some() {
        return None;
    }
    let visible = if plen(&tcid) > 32 {
        format!("{}...", tcid.chars().take(32).collect::<String>())
    } else {
        tcid
    };
    let (note, sample) = content_preview(text);
    let stub = TOO_LARGE_TOOL_MSG
        .replace("{tool_call_id}", &visible)
        .replace("{file_path}", &r.path.unwrap_or(file_path))
        .replace("{preview_note}", &note)
        .replace("{content_sample}", &sample);
    let mut out = m.clone();
    out["content"] = match m.get("content") {
        Some(Value::Array(a)) => {
            let media: Vec<Value> = a
                .iter()
                .filter(|b| {
                    b.get("type")
                        .and_then(Value::as_str)
                        .is_some_and(|t| t != "text")
                })
                .cloned()
                .collect();
            if media.is_empty() {
                json!(stub)
            } else {
                Value::Array(
                    std::iter::once(json!({"type": "text", "text": stub}))
                        .chain(media)
                        .collect(),
                )
            }
        }
        _ => json!(stub),
    };
    Some(out)
}

/// `_intercept_large_tool_result`.
async fn intercept_large(
    out: ToolOutput,
    backend: &BackendRef,
    rt: &ToolRuntime,
    limit: usize,
) -> ToolOutput {
    let mut cx = cx_of(rt);
    let out = match out {
        ToolOutput::Message(m) => match evict(&m, backend, &mut cx, limit).await {
            Some(n) => ToolOutput::Message(n),
            None => return ToolOutput::Message(m),
        },
        ToolOutput::Command(mut c) => {
            let mut changed = false;
            for (k, v) in c.update.iter_mut() {
                if k != "messages" {
                    continue;
                }
                let mut list = quantum_agent_llm::messages::as_list(&v.to_value());
                for m in list.iter_mut() {
                    if quantum_agent_llm::messages::is_tool(m)
                        && let Some(n) = evict(m, backend, &mut cx, limit).await
                    {
                        *m = n;
                        changed = true;
                    }
                }
                *v = CVal::Seq(Arc::new(list.into_iter().map(Arc::new).collect()));
            }
            if !changed {
                return ToolOutput::Command(c);
            }
            ToolOutput::Command(c)
        }
        other => return other,
    };
    if cx.pending.is_empty() {
        return out;
    }
    match out {
        ToolOutput::Message(m) => with_files(cx.pending, m),
        ToolOutput::Command(mut c) => {
            c.update
                .insert(0, ("files".into(), CVal::json(Value::Object(cx.pending))));
            ToolOutput::Command(c)
        }
        other => other,
    }
}

/// File tools exposed by [`FilesystemMiddleware`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FileToolSet {
    /// Read, edit, and write files. Add [`shell_tool`] separately when needed.
    Core,
    /// The complete tool set used by the preassembled agent.
    Full,
}

/// `FilesystemMiddleware(backend=…)`.
pub struct FilesystemMiddleware {
    pub backend: BackendRef,
    tool_set: FileToolSet,
    /// `tool_token_limit_before_evict` (default 20,000; `None` disables eviction).
    pub tool_token_limit_before_evict: Option<usize>,
    /// `custom_tool_descriptions` (e.g. a harness profile's `tool_description_overrides`).
    pub custom_tool_descriptions: Vec<(String, String)>,
    /// `permissions`: filesystem rules the tools enforce.
    pub permissions: perm::Rules,
}

impl FilesystemMiddleware {
    pub fn new(backend: BackendRef) -> Self {
        FilesystemMiddleware {
            backend,
            tool_set: FileToolSet::Full,
            tool_token_limit_before_evict: Some(20000),
            custom_tool_descriptions: Vec::new(),
            permissions: Arc::new(Vec::new()),
        }
    }

    /// Expose only `read_file`, `edit_file`, and `write_file`.
    pub fn core(backend: BackendRef) -> Self {
        let mut middleware = Self::new(backend);
        middleware.tool_set = FileToolSet::Core;
        middleware
    }
}

/// Opt into the `execute` shell tool with an executing backend.
pub fn shell_tool(backend: BackendRef) -> Result<ToolRef, Fail> {
    if !backend.supports_execution() {
        return Err(fail(
            "ValueError",
            "The shell tool requires a backend that supports command execution.",
        ));
    }
    Ok(crate::agents::with_description(
        execute_tool(backend),
        "Run a shell command through the application's backend. The application must enforce any required permissions and isolation. Output includes the exit code and may be truncated.".into(),
    ))
}

/// The `files` channel (`DeltaChannel(_file_data_delta_reducer, snapshot_frequency=50)`).
impl FilesystemMiddleware {
    /// Apply file permissions. With nonempty unscoped rules, the full tool set rejects an
    /// executing backend because file rules cannot restrict `execute`. The core set does not
    /// include `execute`; its file rules do not restrict a separately registered shell tool.
    pub fn with_permissions(
        mut self,
        rules: Vec<perm::FilesystemPermission>,
    ) -> Result<Self, Fail> {
        if self.tool_set == FileToolSet::Full
            && !rules.is_empty()
            && self.backend.supports_execution()
            && !perm::all_paths_scoped_to_routes(&rules, &self.backend.route_prefixes())
        {
            return Err(fail(
                "NotImplementedError",
                "FilesystemMiddleware does not yet support permissions with backends that provide command execution (SandboxBackendProtocol). Tool-level permissions for the execute tool are not implemented. Either remove permissions or use a backend without execution support.",
            ));
        }
        self.permissions = Arc::new(rules);
        Ok(self)
    }

    fn custom(&self, name: &str) -> Option<&str> {
        self.custom_tool_descriptions
            .iter()
            .rev()
            .find(|(n, d)| n == name && !d.is_empty())
            .map(|(_, d)| d.as_str())
    }
}

pub fn files_channel() -> StateKey {
    let reducer: quantum_agent::channels::BatchReducerFn =
        Arc::new(|base: &CVal, writes: &[CVal]| {
            let b = base.to_value().as_object().cloned().unwrap_or_default();
            let ws: Vec<Files> = writes
                .iter()
                .map(|w| w.to_value().as_object().cloned().unwrap_or_default())
                .collect();
            let refs: Vec<&Files> = ws.iter().collect();
            Ok(CVal::json(Value::Object(backend::merge_files(&b, &refs))))
        });
    Channel::delta(reducer, CVal::json(json!({})), 50)
        .expect("delta")
        .into()
}

impl Middleware for FilesystemMiddleware {
    fn name(&self) -> String {
        "FilesystemMiddleware".into()
    }
    fn tools(&self) -> Vec<ToolRef> {
        let note = match self.tool_set {
            FileToolSet::Core => CORE_READ_FILE_TRUNCATION_MSG,
            FileToolSet::Full => READ_FILE_TRUNCATION_MSG,
        };
        let mut t = fs_tools_with_note(self.backend.clone(), self.permissions.clone(), note);
        match self.tool_set {
            FileToolSet::Core => {
                t.retain(|tool| matches!(tool.name(), "read_file" | "edit_file" | "write_file"))
            }
            FileToolSet::Full => t.push(execute_tool(self.backend.clone())),
        }
        // `custom_tool_descriptions`: replace a tool's default description
        t.into_iter()
            .map(|tool| match self.custom(tool.name()) {
                Some(d) => crate::agents::with_description(tool, d.to_string()),
                None => tool,
            })
            .collect()
    }
    fn channels(&self) -> Vec<(String, StateKey)> {
        if self.backend.uses_state() {
            vec![("files".into(), files_channel())]
        } else {
            Vec::new()
        }
    }
    fn has_wrap_model_call(&self) -> bool {
        true
    }
    fn wrap_model_call<'a>(
        &'a self,
        mut req: ModelCall,
        next: Next<'a>,
    ) -> crate::agents::Fut<'a, Result<ModelResult, Fail>> {
        // `_filter_unsupported_tools_and_apply_prompt`: without execution `execute` is not offered;
        // with it, grep points at `rg` and execute's search guidance follows the visible tools
        if self.tool_set == FileToolSet::Full && !self.backend.supports_execution() {
            req.tools.retain(|t| t.name() != "execute");
        } else {
            let names: Vec<String> = req.tools.iter().map(|t| t.name().to_string()).collect();
            let (g, gl) = (
                names.iter().any(|n| n == "grep"),
                names.iter().any(|n| n == "glob"),
            );
            req.tools = req
                .tools
                .iter()
                .map(|t| match t.name() {
                    "grep"
                        if self.custom("grep").is_none()
                            && t.description() == GREP_TOOL_DESCRIPTION =>
                    {
                        crate::agents::with_description(t.clone(), grep_description_with_execute())
                    }
                    "execute"
                        if self.custom("execute").is_none()
                            && t.description() == execute_description(true, true) =>
                    {
                        crate::agents::with_description(t.clone(), execute_description(g, gl))
                    }
                    _ => t.clone(),
                })
                .collect();
        }
        next.run(req)
    }
    fn tool_wrapper(&self) -> Option<ToolCallWrapper> {
        let backend = self.backend.clone();
        let limit = self.tool_token_limit_before_evict;
        Some(Arc::new(move |req: ToolCallRequest, exec: ToolExecute| {
            let backend = backend.clone();
            Box::pin(async move {
                if let Some(e) = parallel_file_mutation_error(&req) {
                    return Ok(e);
                }
                let name = req.tool_call.name.clone();
                let rt = req.runtime.clone();
                let out = exec(req).await?;
                match limit {
                    Some(l) if !TOOLS_EXCLUDED_FROM_EVICTION.contains(&name.as_str()) => {
                        Ok(intercept_large(out, &backend, &rt, l).await)
                    }
                    _ => Ok(out),
                }
            })
        }))
    }
}

/// `_parallel_file_mutation_error`.
fn parallel_file_mutation_error(req: &ToolCallRequest) -> Option<ToolOutput> {
    let call = &req.tool_call;
    if !FILE_MUTATION_TOOLS.contains(&call.name.as_str()) {
        return None;
    }
    let path = backend::validate_path(call.args.get("file_path")?.as_str()?).ok()?;
    let msgs = crate::agents::messages::msg_list(req.state.get("messages"));
    let ai = quantum_agent_llm::messages::last_ai(&msgs)?;
    for c in quantum_agent_llm::messages::tool_calls(ai) {
        if c.id == call.id {
            return None;
        }
        let Some(p) = c.args.get("file_path").and_then(Value::as_str) else {
            continue;
        };
        if !FILE_MUTATION_TOOLS.contains(&c.name.as_str()) {
            continue;
        }
        if backend::validate_path(p).ok().as_deref() == Some(path.as_str()) {
            return Some(err(
                "Error: parallel file mutations to the same path are not allowed.".into(),
                call.id_str(),
                &call.name,
            ));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::media_read_message;

    #[test]
    fn binary_read_is_a_media_block_with_path_metadata() {
        let image = media_read_message("/workspace/picture.png", "YWJj", "call-1");
        assert_eq!(image["content"][0]["type"], "image");
        assert_eq!(image["content"][0]["base64"], "YWJj");
        assert_eq!(image["content"][0]["mime_type"], "image/png");
        assert_eq!(
            image["additional_kwargs"]["read_file_path"],
            "/workspace/picture.png"
        );

        let unknown = media_read_message("/workspace/blob.bin", "AAEC", "call-2");
        assert_eq!(unknown["content"][0]["type"], "file");
        assert_eq!(
            unknown["content"][0]["mime_type"],
            "application/octet-stream"
        );
    }
}
