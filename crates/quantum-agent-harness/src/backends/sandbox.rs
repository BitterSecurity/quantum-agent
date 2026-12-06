//! Remote sandbox backend derived from Deep Agents 0.7.41 `BaseSandbox`.
//!
//! The transport supplies command execution and byte transfers. File operations
//! run in that sandbox, so a paginated read does not download the whole file.

use std::sync::Arc;
use std::time::Duration;

use base64::{Engine, engine::general_purpose::STANDARD};
use quantum_agent::errors::Fail;

mod scripts;
use scripts::*;
use serde_json::Value;

use super::{
    Backend, BackendCx, DeleteResult, DownloadResponse, EditResult, ExecuteResponse, FileInfo, Fut,
    GlobResult, GrepMatch, GrepResult, LsResult, ReadResult, UploadResponse, WriteResult,
};

/// The platform-specific operations required by a remote sandbox.
pub trait SandboxTransport: Send + Sync {
    fn id(&self) -> String;
    fn execute<'a>(
        &'a self,
        command: &'a str,
        timeout: Option<i64>,
    ) -> Fut<'a, Result<ExecuteResponse, String>>;
    fn upload_files<'a>(
        &'a self,
        files: &'a [(String, Vec<u8>)],
    ) -> Fut<'a, Result<Vec<UploadResponse>, String>>;
    fn download_files<'a>(
        &'a self,
        paths: &'a [String],
    ) -> Fut<'a, Result<Vec<DownloadResponse>, String>>;
}

pub struct SandboxBackend {
    transport: Arc<dyn SandboxTransport>,
}

impl SandboxBackend {
    pub fn new(transport: Arc<dyn SandboxTransport>) -> Self {
        Self { transport }
    }

    async fn run(&self, command: &str) -> Result<ExecuteResponse, String> {
        self.transport.execute(command, None).await
    }
}

/// Quote a fixed script as one POSIX shell argument. Model supplied paths are
/// separately base64 encoded and never interpolated into script source.
fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

fn python(script: &str, args: &[&str]) -> String {
    let mut cmd = format!("python3 -c {}", shell_quote(script));
    for arg in args {
        cmd.push(' ');
        cmd.push_str(&shell_quote(arg));
    }
    cmd
}

fn encoded(path: &str) -> String {
    STANDARD.encode(path)
}

fn parse_ls(output: &str, path: &str) -> LsResult {
    let mut entries = Vec::new();
    for line in output.lines() {
        let Ok(row) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if let Some(error) = row.get("error").and_then(Value::as_str) {
            return LsResult {
                error: Some(format!("Path '{path}': {error}")),
                entries: None,
            };
        }
        let (Some(path), Some(is_dir)) = (
            row.get("path").and_then(Value::as_str),
            row.get("is_dir").and_then(Value::as_bool),
        ) else {
            continue;
        };
        entries.push(FileInfo {
            path: path.to_owned(),
            is_dir,
            size: row.get("size").and_then(Value::as_u64).unwrap_or(0),
            modified_at: row
                .get("modified_at")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        });
    }
    LsResult {
        entries: Some(entries),
        ..Default::default()
    }
}

fn parse_read(output: &str, path: &str) -> ReadResult {
    let row = match serde_json::from_str::<Value>(output.trim()) {
        Ok(Value::Object(row)) => row,
        _ => {
            return ReadResult {
                error: Some(format!(
                    "File '{path}': unexpected server response: {}",
                    output.trim().chars().take(200).collect::<String>()
                )),
                ..Default::default()
            };
        }
    };
    if let Some(error) = row.get("error").and_then(Value::as_str) {
        return ReadResult {
            error: Some(format!("File '{path}': {error}")),
            ..Default::default()
        };
    }
    let Some(content) = row.get("content").and_then(Value::as_str) else {
        return ReadResult {
            error: Some(format!(
                "File '{path}': unexpected server response: missing content"
            )),
            ..Default::default()
        };
    };
    ReadResult {
        content: Some(content.to_owned()),
        encoding: row
            .get("encoding")
            .and_then(Value::as_str)
            .map(str::to_owned),
        total_lines: row
            .get("total_lines")
            .and_then(Value::as_u64)
            .map(|n| n as usize),
        start_line: row
            .get("start_line")
            .and_then(Value::as_u64)
            .map(|n| n as usize),
        end_line: row
            .get("end_line")
            .and_then(Value::as_u64)
            .map(|n| n as usize),
        next_offset: row
            .get("next_offset")
            .and_then(Value::as_u64)
            .map(|n| n as usize),
        no_lines_requested: row
            .get("no_lines_requested")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        ..Default::default()
    }
}

fn parse_edit(output: &str, path: &str, old: &str) -> EditResult {
    let row = match serde_json::from_str::<Value>(output.trim()) {
        Ok(Value::Object(row)) => row,
        _ => {
            return EditResult {
                error: Some(format!(
                    "Error editing file '{path}': unexpected server response: {}",
                    output.trim().chars().take(200).collect::<String>()
                )),
                ..Default::default()
            };
        }
    };
    if let Some(error) = row.get("error").and_then(Value::as_str) {
        let message = match error {
            "file_not_found" => format!("Error: File '{path}' not found"),
            "permission_denied" => format!("Error: Permission denied editing file '{path}'"),
            "not_a_file" => format!("Error: '{path}' is not a regular file"),
            "not_a_text_file" => format!("Error: File '{path}' is not a text file"),
            "string_not_found" => format!("Error: String not found in file: '{old}'"),
            "multiple_occurrences" => format!(
                "Error: String '{old}' appears multiple times. Use replace_all=True to replace all occurrences."
            ),
            other => format!("Error editing file '{path}': {other}"),
        };
        return EditResult {
            error: Some(message),
            ..Default::default()
        };
    }
    EditResult {
        path: Some(path.to_owned()),
        occurrences: row
            .get("count")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .or(Some(1)),
        ..Default::default()
    }
}

fn parse_glob(response: &ExecuteResponse, root: &str) -> GlobResult {
    let output = response.output.trim();
    if response.exit_code.is_some_and(|code| code != 0) {
        let detail = if output.is_empty() {
            format!("exit code {}", response.exit_code.unwrap_or_default())
        } else {
            output.chars().take(200).collect()
        };
        return GlobResult {
            error: Some(format!("Path '{root}': glob helper failed: {detail}")),
            ..Default::default()
        };
    }
    let mut result = GlobResult {
        truncated: response.truncated,
        ..Default::default()
    };
    let lines = output.lines().collect::<Vec<_>>();
    for (index, line) in lines.iter().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let parsed = serde_json::from_str::<Value>(line);
        let Ok(Value::Object(row)) = parsed else {
            if response.truncated && index + 1 == lines.len() {
                break;
            }
            return GlobResult {
                error: Some(format!(
                    "Path '{root}': glob helper emitted unexpected output: {}",
                    line.chars().take(200).collect::<String>()
                )),
                ..Default::default()
            };
        };
        if let Some(error) = row.get("error").and_then(Value::as_str) {
            return GlobResult {
                error: Some(format!("Path '{root}': {error}")),
                ..Default::default()
            };
        }
        if row.contains_key("warning") {
            result.truncated = true;
            continue;
        }
        let Some(path) = row.get("path").and_then(Value::as_str) else {
            return GlobResult {
                error: Some(format!(
                    "Path '{root}': glob helper emitted unexpected output: {}",
                    line.chars().take(200).collect::<String>()
                )),
                ..Default::default()
            };
        };
        let absolute = if path.starts_with('/') {
            path.to_owned()
        } else {
            format!("{}/{}", root.trim_end_matches('/'), path)
        };
        result.matches.push(FileInfo {
            path: absolute,
            is_dir: row.get("is_dir").and_then(Value::as_bool).unwrap_or(false),
            size: 0,
            modified_at: String::new(),
        });
    }
    result
}

fn grep_command(
    pattern: &str,
    path: Option<&str>,
    glob: Option<&str>,
    max_count: Option<usize>,
) -> String {
    let root = path.filter(|value| !value.is_empty()).unwrap_or(".");
    let exclude_git = root.trim_end_matches('/').rsplit('/').next() != Some(".git");
    if let Some(glob) = glob.filter(|pattern| pattern.contains('/')) {
        let args = [
            encoded(root),
            encoded(glob),
            encoded(pattern),
            encoded(if exclude_git { ".git" } else { "" }),
            max_count.map_or_else(|| "none".to_owned(), |count| count.to_string()),
        ];
        return python(
            GREP_PATH_GLOB_SCRIPT,
            &args.iter().map(String::as_str).collect::<Vec<_>>(),
        );
    }

    let quoted_root = shell_quote(root);
    let quoted_pattern = shell_quote(pattern);
    let grep_exclude = if exclude_git {
        "--exclude-dir='.git'"
    } else {
        ""
    };
    let grep_include = glob.map_or_else(String::new, |pattern| {
        format!("--include={}", shell_quote(pattern))
    });
    let grep =
        format!("grep -rHnFZ {grep_exclude} {grep_include} -e {quoted_pattern} -- {quoted_root}");
    let mut rg_glob = glob
        .unwrap_or_default()
        .replace('{', "\\{")
        .replace('}', "\\}");
    if rg_glob.starts_with('!') || rg_glob.starts_with('#') {
        rg_glob.insert(0, '\\');
    }
    let rg_exclude = if exclude_git { "--glob '!.git/'" } else { "" };
    let rg_include = glob.map_or_else(String::new, |_| format!("--glob {}", shell_quote(&rg_glob)));
    let rg = format!(
        "rg --no-config --hidden --no-ignore --encoding none --color never -HnF0 {rg_exclude} {rg_include} -e {quoted_pattern} -- {quoted_root}"
    );
    let use_grep = pattern.contains('\n')
        || glob.is_some_and(|value| {
            value.trim_end() != value
                || value.contains('[')
                || value.contains('\\')
                || value.contains("**")
        });
    let base = if use_grep {
        format!("{{ {grep}; }} 2>/dev/null")
    } else {
        format!(
            "{{ if [ -d {quoted_root} ] && command -v rg >/dev/null 2>&1; then {rg}; else {grep}; fi; }} 2>/dev/null"
        )
    };
    match max_count {
        Some(count) => format!("{base} | head -n {} || true", count.saturating_add(1)),
        None => format!("{base} || true"),
    }
}

fn parse_grep(
    response: &ExecuteResponse,
    path: Option<&str>,
    max_count: Option<usize>,
) -> GrepResult {
    let root = path.filter(|value| !value.is_empty()).unwrap_or(".");
    let output = response.output.trim_end_matches('\n');
    if response.exit_code.is_some_and(|code| code != 0) {
        let detail = if output.is_empty() {
            format!("exit code {}", response.exit_code.unwrap_or_default())
        } else {
            output.to_owned()
        };
        return GrepResult {
            error: Some(format!("Path '{root}': {detail}")),
            ..Default::default()
        };
    }
    let mut result = GrepResult {
        truncated: response.truncated,
        ..Default::default()
    };
    if output.is_empty() {
        return result;
    }
    let mut parse_error = None;
    for line in output.lines() {
        let parsed = line.split_once('\0').and_then(|(path, rest)| {
            rest.split_once(':').and_then(|(number, text)| {
                number
                    .parse::<usize>()
                    .ok()
                    .map(|number| (path, number, text))
            })
        });
        if let Some((path, number, text)) = parsed {
            result.matches.push(GrepMatch {
                path: path.to_owned(),
                line: number,
                text: text.to_owned(),
            });
        } else {
            parse_error = Some(line);
        }
    }
    if result.matches.is_empty()
        && let Some(error) = parse_error
    {
        return GrepResult {
            error: Some(format!("Path '{root}': {error}")),
            ..Default::default()
        };
    }
    if let Some(count) = max_count
        && result.matches.len() > count
    {
        result.matches.truncate(count);
        result.truncated = true;
    }
    result
}

impl Backend for SandboxBackend {
    fn ls<'a>(&'a self, _cx: &'a mut BackendCx, path: &'a str) -> Fut<'a, Result<LsResult, Fail>> {
        Box::pin(async move {
            Ok(
                match self.run(&python(LS_SCRIPT, &[&encoded(path)])).await {
                    Ok(response) if response.exit_code == Some(0) => {
                        parse_ls(&response.output, path)
                    }
                    Ok(response) => LsResult {
                        error: Some(format!("Path '{path}': {}", response.output.trim())),
                        ..Default::default()
                    },
                    Err(error) => LsResult {
                        error: Some(error),
                        ..Default::default()
                    },
                },
            )
        })
    }

    fn read<'a>(
        &'a self,
        _cx: &'a mut BackendCx,
        path: &'a str,
        offset: i64,
        limit: i64,
    ) -> Fut<'a, Result<ReadResult, Fail>> {
        Box::pin(async move {
            let args = [
                encoded(path),
                offset.max(0).to_string(),
                limit.max(0).to_string(),
                if super::utils::read_media(path).2 {
                    "binary"
                } else {
                    "text"
                }
                .to_owned(),
            ];
            Ok(
                match self
                    .run(&python(
                        READ_SCRIPT,
                        &[&args[0], &args[1], &args[2], &args[3]],
                    ))
                    .await
                {
                    Ok(response) if response.exit_code == Some(0) => {
                        parse_read(&response.output, path)
                    }
                    Ok(response) => ReadResult {
                        error: Some(format!("File '{path}': {}", response.output.trim())),
                        ..Default::default()
                    },
                    Err(error) => ReadResult {
                        error: Some(error),
                        ..Default::default()
                    },
                },
            )
        })
    }

    fn write<'a>(
        &'a self,
        _cx: &'a mut BackendCx,
        path: &'a str,
        content: &'a str,
    ) -> Fut<'a, WriteResult> {
        Box::pin(async move {
            let preflight = self.run(&python(WRITE_PREFLIGHT, &[&encoded(path)])).await;
            match preflight {
                Ok(response)
                    if response.exit_code == Some(0) && !response.output.contains("Error:") => {}
                Ok(response) => {
                    return WriteResult {
                        error: Some(if response.output.trim().is_empty() {
                            format!("Failed to write file '{path}'")
                        } else {
                            response.output.trim().to_owned()
                        }),
                        ..Default::default()
                    };
                }
                Err(error) => {
                    return WriteResult {
                        error: Some(error),
                        ..Default::default()
                    };
                }
            }
            let files = [(path.to_owned(), content.as_bytes().to_vec())];
            match self.transport.upload_files(&files).await {
                Ok(responses) => match responses.first() {
                    Some(response) if response.error.is_none() => WriteResult {
                        path: Some(path.to_owned()),
                        ..Default::default()
                    },
                    Some(response) => WriteResult {
                        error: Some(format!(
                            "Failed to write file '{path}': {}",
                            response.error.as_deref().unwrap_or_default()
                        )),
                        ..Default::default()
                    },
                    None => WriteResult {
                        error: Some(format!(
                            "Failed to write file '{path}': upload returned no response"
                        )),
                        ..Default::default()
                    },
                },
                Err(error) => WriteResult {
                    error: Some(error),
                    ..Default::default()
                },
            }
        })
    }

    fn edit<'a>(
        &'a self,
        _cx: &'a mut BackendCx,
        path: &'a str,
        old: &'a str,
        new: &'a str,
        replace_all: bool,
    ) -> Fut<'a, EditResult> {
        Box::pin(async move {
            if old.is_empty() {
                return EditResult {
                    error: Some(super::utils::EMPTY_OLD_STRING_ERROR.into()),
                    ..Default::default()
                };
            }
            let mut args = vec![
                encoded(path),
                if replace_all { "1" } else { "0" }.to_owned(),
            ];
            let mut temp_paths = None;
            if old.len() + new.len() <= 50_000 {
                args.extend(["inline".to_owned(), encoded(old), encoded(new)]);
            } else {
                let uid = uuid::Uuid::new_v4();
                let old_path = format!("/tmp/.quantum_sandbox_edit_{uid}_old");
                let new_path = format!("/tmp/.quantum_sandbox_edit_{uid}_new");
                let files = [
                    (old_path.clone(), old.as_bytes().to_vec()),
                    (new_path.clone(), new.as_bytes().to_vec()),
                ];
                let uploaded = match self.transport.upload_files(&files).await {
                    Ok(uploaded) => uploaded,
                    Err(error) => {
                        let cleanup = [encoded(&old_path), encoded(&new_path)];
                        let _ = self
                            .run(&python(CLEANUP_SCRIPT, &[&cleanup[0], &cleanup[1]]))
                            .await;
                        return EditResult {
                            error: Some(format!("Error editing file '{path}': {error}")),
                            ..Default::default()
                        };
                    }
                };
                if uploaded.len() != 2 || uploaded.iter().any(|item| item.error.is_some()) {
                    let error = uploaded
                        .iter()
                        .find_map(|item| item.error.as_deref())
                        .unwrap_or("upload returned no response");
                    let cleanup = [encoded(&old_path), encoded(&new_path)];
                    let _ = self
                        .run(&python(CLEANUP_SCRIPT, &[&cleanup[0], &cleanup[1]]))
                        .await;
                    return EditResult {
                        error: Some(format!("Error editing file '{path}': {error}")),
                        ..Default::default()
                    };
                }
                args.extend(["files".to_owned(), encoded(&old_path), encoded(&new_path)]);
                temp_paths = Some([old_path, new_path]);
            }
            let refs = args.iter().map(String::as_str).collect::<Vec<_>>();
            let response = self.run(&python(EDIT_SCRIPT, &refs)).await;
            if let Some([old_path, new_path]) = temp_paths {
                let cleanup = [encoded(&old_path), encoded(&new_path)];
                let _ = self
                    .run(&python(CLEANUP_SCRIPT, &[&cleanup[0], &cleanup[1]]))
                    .await;
            }
            match response {
                Ok(response) => parse_edit(&response.output, path, old),
                Err(error) => EditResult {
                    error: Some(error),
                    ..Default::default()
                },
            }
        })
    }
    fn delete<'a>(&'a self, _cx: &'a mut BackendCx, path: &'a str) -> Fut<'a, DeleteResult> {
        Box::pin(async move {
            let response = match self.run(&python(DELETE_SCRIPT, &[&encoded(path)])).await {
                Ok(response) => response,
                Err(error) => {
                    return DeleteResult {
                        error: Some(error),
                        ..Default::default()
                    };
                }
            };
            let row = match serde_json::from_str::<Value>(response.output.trim()) {
                Ok(Value::Object(row)) => row,
                _ => {
                    return DeleteResult {
                        error: Some(format!(
                            "Error deleting file '{path}': unexpected server response"
                        )),
                        ..Default::default()
                    };
                }
            };
            if let Some(error) = row.get("error").and_then(Value::as_str) {
                let message = if error == "not_found" {
                    format!("Error: '{path}' not found")
                } else {
                    format!("Error deleting file '{path}': {error}")
                };
                return DeleteResult {
                    error: Some(message),
                    ..Default::default()
                };
            }
            DeleteResult {
                path: Some(path.to_owned()),
                ..Default::default()
            }
        })
    }
    fn grep<'a>(
        &'a self,
        _cx: &'a mut BackendCx,
        pattern: &'a str,
        path: Option<&'a str>,
        glob: Option<&'a str>,
        max_count: Option<usize>,
    ) -> Fut<'a, GrepResult> {
        Box::pin(async move {
            let command = grep_command(pattern, path, glob, max_count);
            match tokio::time::timeout(Duration::from_secs(30), self.transport.execute(&command, Some(30))).await {
                Ok(Ok(response)) => parse_grep(&response, path, max_count),
                Ok(Err(error)) => GrepResult { error: Some(error), ..Default::default() },
                Err(_) => GrepResult { error: Some("Error: grep timed out after 30s. Try a more specific pattern or a narrower path.".into()), ..Default::default() },
            }
        })
    }
    fn glob<'a>(
        &'a self,
        _cx: &'a mut BackendCx,
        pattern: &'a str,
        path: Option<&'a str>,
    ) -> Fut<'a, Result<GlobResult, Fail>> {
        Box::pin(async move {
            let root = match path.filter(|value| !value.is_empty()) {
                Some(value) if value.starts_with('/') => value.to_owned(),
                Some(value) => format!("/{value}"),
                None => "/".to_owned(),
            };
            let args = [encoded(&root), encoded(pattern)];
            let command = python(GLOB_SCRIPT, &[&args[0], &args[1]]);
            Ok(match tokio::time::timeout(Duration::from_secs(30), self.transport.execute(&command, Some(30))).await {
                Ok(Ok(response)) => parse_glob(&response, &root),
                Ok(Err(error)) => GlobResult { error: Some(error), ..Default::default() },
                Err(_) => GlobResult { error: Some("Error: glob timed out after 30s. Try a more specific pattern or a narrower path.".into()), ..Default::default() },
            })
        })
    }
    fn download_files<'a>(
        &'a self,
        _cx: &'a mut BackendCx,
        paths: &'a [String],
    ) -> Fut<'a, Vec<DownloadResponse>> {
        Box::pin(async move {
            self.transport
                .download_files(paths)
                .await
                .unwrap_or_else(|error| {
                    paths
                        .iter()
                        .map(|path| DownloadResponse {
                            path: path.clone(),
                            error: Some(error.clone()),
                            ..Default::default()
                        })
                        .collect()
                })
        })
    }
    fn upload_files<'a>(
        &'a self,
        _cx: &'a mut BackendCx,
        files: &'a [(String, Vec<u8>)],
    ) -> Option<Fut<'a, Vec<UploadResponse>>> {
        Some(Box::pin(async move {
            self.transport
                .upload_files(files)
                .await
                .unwrap_or_else(|error| {
                    files
                        .iter()
                        .map(|(path, _)| UploadResponse {
                            path: path.clone(),
                            error: Some(error.clone()),
                        })
                        .collect()
                })
        }))
    }
    fn supports_execution(&self) -> bool {
        true
    }
    fn execute<'a>(
        &'a self,
        command: &'a str,
        timeout: Option<i64>,
    ) -> Fut<'a, Result<ExecuteResponse, String>> {
        self.transport.execute(command, timeout)
    }
    fn sandbox_id(&self) -> Option<String> {
        Some(self.transport.id())
    }
}

#[cfg(test)]
mod tests;
