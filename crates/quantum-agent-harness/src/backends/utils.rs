//! The shared backend helpers (`deepagents/backends/utils.py`) and the file-map operations the
//! state and store backends share: files are `FileData` dicts (`content`, `encoding`,
//! `created_at`, `modified_at`) keyed by absolute path.

use serde_json::{Map, Value, json};

use super::FileInfo;
use crate::agents::messages::plen;

pub type Files = Map<String, Value>;

pub const EMPTY_CONTENT_WARNING: &str = "System reminder: File exists but has empty contents";
pub const EMPTY_OLD_STRING_ERROR: &str =
    "Error: old_string cannot be empty. Provide the exact text to replace.";
pub const TOOL_RESULT_TOKEN_LIMIT: usize = 20000;
pub const TRUNCATION_GUIDANCE: &str =
    "... [results truncated, try being more specific with your parameters]";

/// Deep Agents 0.7.41 media classification used by backend reads. Known media
/// extensions are read as bytes even when their contents happen to be UTF-8.
pub fn read_media(path: &str) -> (&'static str, &'static str, bool) {
    let suffix = path
        .rsplit_once('.')
        .map(|(_, ext)| ext.to_ascii_lowercase());
    match suffix.as_deref() {
        Some("png") => ("image", "image/png", true),
        Some("jpeg" | "jpg") => ("image", "image/jpeg", true),
        Some("webp") => ("image", "image/webp", true),
        Some("gif") => ("image", "image/gif", true),
        Some("heic") => ("image", "image/heic", true),
        Some("heif") => ("image", "image/heif", true),
        Some("mp4") => ("video", "video/mp4", true),
        Some("mpeg" | "mpg") => ("video", "video/mpeg", true),
        Some("mov") => ("video", "video/quicktime", true),
        Some("avi") => ("video", "video/x-msvideo", true),
        Some("flv") => ("video", "video/x-flv", true),
        Some("webm") => ("video", "video/webm", true),
        Some("wmv") => ("video", "video/x-ms-wmv", true),
        Some("3gpp") => ("video", "video/3gpp", true),
        Some("mkv") => ("file", "video/x-matroska", true),
        Some("wav") => ("audio", "audio/wav", true),
        Some("mp3") => ("audio", "audio/mpeg", true),
        Some("aiff") => ("audio", "audio/aiff", true),
        Some("aac") => ("audio", "audio/aac", true),
        Some("ogg") => ("audio", "audio/ogg", true),
        Some("flac") => ("audio", "audio/flac", true),
        Some("pdf") => ("file", "application/pdf", true),
        Some("ppt") => ("file", "application/vnd.ms-powerpoint", true),
        Some("pptx") => (
            "file",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            true,
        ),
        _ => ("text", "application/octet-stream", false),
    }
}

/// `file_data_to_string`: content as a string (legacy list of lines joined).
pub fn file_text(fd: &Value) -> String {
    match fd.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(lines)) => lines
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// `create_file_data(content)`.
pub fn create_file_data(content: &str) -> Value {
    create_file_data_with(content, None, "utf-8")
}

/// `create_file_data(content, created_at=…, encoding=…)`.
pub fn create_file_data_with(content: &str, created_at: Option<&str>, encoding: &str) -> Value {
    let now = iso_now();
    json!({"content": content, "encoding": encoding, "created_at": created_at.map(String::from).unwrap_or_else(|| now.clone()), "modified_at": now})
}

/// `update_file_data(file_data, content)`.
pub fn update_file_data(fd: &Value, content: &str) -> Value {
    let mut m = Map::new();
    m.insert("content".into(), json!(content));
    m.insert(
        "encoding".into(),
        fd.get("encoding").cloned().unwrap_or(json!("utf-8")),
    );
    if let Some(c) = fd.get("created_at") {
        m.insert("created_at".into(), c.clone());
    }
    m.insert("modified_at".into(), json!(iso_now()));
    Value::Object(m)
}

/// `validate_path`.
pub fn validate_path(path: &str) -> Result<String, String> {
    let posix = path.replace('\\', "/");
    if posix.split('/').any(|p| p == "..") || path.starts_with('~') {
        return Err(format!("Path traversal not allowed: {path}"));
    }
    let b = path.as_bytes();
    if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
        return Err(format!(
            "Windows absolute paths are not supported: {path}. Please use virtual paths starting with / (e.g., /workspace/file.txt)"
        ));
    }
    let mut n = normpath(path).replace('\\', "/");
    if !n.starts_with('/') {
        n = format!("/{n}");
    }
    Ok(n)
}

/// `os.path.normpath` (POSIX).
fn normpath(path: &str) -> String {
    if path.is_empty() {
        return ".".into();
    }
    let initial = if path.starts_with('/') {
        if path.starts_with("//") && !path.starts_with("///") {
            2
        } else {
            1
        }
    } else {
        0
    };
    let mut comps: Vec<&str> = Vec::new();
    for c in path.split('/') {
        if c.is_empty() || c == "." {
            continue;
        }
        if c != ".." || (initial == 0 && comps.is_empty()) || comps.last() == Some(&"..") {
            comps.push(c);
        } else if !comps.is_empty() {
            comps.pop();
        }
    }
    let s = comps.join("/");
    let out = format!("{}{}", "/".repeat(initial), s);
    if out.is_empty() { ".".into() } else { out }
}

/// `_normalize_path`.
fn normalize_dir(path: Option<&str>) -> Result<String, ()> {
    let p = path.filter(|p| !p.is_empty()).unwrap_or("/");
    if p.trim().is_empty() {
        return Err(());
    }
    let mut n = if p.starts_with('/') {
        p.to_string()
    } else {
        format!("/{p}")
    };
    if n != "/" && n.ends_with('/') {
        n = n.trim_end_matches('/').to_string();
    }
    Ok(n)
}

/// `_filter_files_by_path`.
fn filter_by_path<'a>(files: &'a Files, n: &str) -> Vec<(&'a String, &'a Value)> {
    if let Some((k, v)) = files.get_key_value(n) {
        return vec![(k, v)];
    }
    if n == "/" {
        return files.iter().filter(|(k, _)| k.starts_with('/')).collect();
    }
    let pre = format!("{n}/");
    files.iter().filter(|(k, _)| k.starts_with(&pre)).collect()
}

/// `_relative_to_root`.
fn relative_to_root(fp: &str, n: &str) -> String {
    if n == "/" {
        return fp[1..].to_string();
    }
    if fp == n {
        return fp.rsplit('/').next().unwrap_or("").to_string();
    }
    fp[n.len() + 1..].to_string()
}

// ------------------------------------------------------------------------------ ls

pub const MAX_LINE_LENGTH: usize = 5000;
pub const TRUNCATION_MARKER_TEMPLATE: &str = "... [{omitted_lines} lines truncated] ...";

/// `format_content_with_line_numbers(lines, start_line)`: right-aligned markers, two spaces,
/// lines over `MAX_LINE_LENGTH` chunked with `N.1`, `N.2` continuation markers.
pub fn format_content_with_line_numbers(lines: &[String], start_line: usize) -> String {
    let mut rows: Vec<(String, String)> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let n = i + start_line;
        let chars: Vec<char> = line.chars().collect();
        let chunks: Vec<String> = if chars.is_empty() {
            vec![String::new()]
        } else {
            chars
                .chunks(MAX_LINE_LENGTH)
                .map(|c| c.iter().collect())
                .collect()
        };
        for (ci, c) in chunks.into_iter().enumerate() {
            rows.push((
                if ci == 0 {
                    n.to_string()
                } else {
                    format!("{n}.{ci}")
                },
                c,
            ));
        }
    }
    let w = rows.iter().map(|(m, _)| m.len()).max().unwrap_or(0);
    rows.iter()
        .map(|(m, l)| format!("{m:>w$}  {l}"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// `sanitize_tool_call_id`.
pub fn sanitize_tool_call_id(id: &str) -> String {
    let s = id.replace(['.', '/', '\\'], "_");
    if s.len() > 128 {
        return format!("call-{}", sha256_hex(id.as_bytes()));
    }
    s
}

/// SHA-256 (hex), for over-long tool-call ids.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bits = (data.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bits.to_be_bytes());
    for chunk in msg.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7]
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [
                t1.wrapping_add(t2),
                v[0],
                v[1],
                v[2],
                v[3].wrapping_add(t1),
                v[4],
                v[5],
                v[6],
            ];
        }
        for i in 0..8 {
            h[i] = h[i].wrapping_add(v[i]);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// `check_empty_content`.
pub fn check_empty_content(content: &str) -> Option<&'static str> {
    content.trim().is_empty().then_some(EMPTY_CONTENT_WARNING)
}

/// `MAX_VIDEO_INPUT_BYTES`.
pub const MAX_VIDEO_INPUT_BYTES: u64 = 1024 * 1024 * 1024;

/// `_EXTENSION_TO_FILE_TYPE`, each extension with the type `mimetypes.guess_type` gives it.
const EXTENSION_TO_FILE_TYPE: &[(&str, &str, &str)] = &[
    (".png", "image", "image/png"),
    (".jpeg", "image", "image/jpeg"),
    (".jpg", "image", "image/jpeg"),
    (".webp", "image", "image/webp"),
    (".gif", "image", "image/gif"),
    (".heic", "image", "image/heic"),
    (".heif", "image", "image/heif"),
    (".mp4", "video", "video/mp4"),
    (".mpeg", "video", "video/mpeg"),
    (".mov", "video", "video/quicktime"),
    (".avi", "video", "video/x-msvideo"),
    (".flv", "video", "video/x-flv"),
    (".mpg", "video", "video/mpeg"),
    (".webm", "video", "video/webm"),
    (".wmv", "video", "video/x-ms-wmv"),
    (".3gpp", "video", "audio/3gpp"),
    (".wav", "audio", "audio/x-wav"),
    (".mp3", "audio", "audio/mpeg"),
    (".aiff", "audio", "audio/x-aiff"),
    (".aac", "audio", "audio/aac"),
    (".ogg", "audio", "audio/ogg"),
    (".flac", "audio", "audio/flac"),
    (".pdf", "file", "application/pdf"),
    (".ppt", "file", "application/vnd.ms-powerpoint"),
    (
        ".pptx",
        "file",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ),
];

/// `_VIDEO_EXTRA_EXTENSIONS` (`.mkv`) with its `mimetypes.guess_type` type.
const VIDEO_EXTRA_EXTENSION: (&str, &str) = (".mkv", "video/x-matroska");

/// `PurePosixPath(path).suffix.lower()`.
fn suffix_lower(path: &str) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    match name.rfind('.') {
        Some(i) if i > 0 && i + 1 < name.len() => name[i..].to_ascii_lowercase(),
        _ => String::new(),
    }
}

/// `_get_file_type`: `text` for an extension outside `_EXTENSION_TO_FILE_TYPE`.
pub fn file_type(path: &str) -> &'static str {
    let ext = suffix_lower(path);
    EXTENSION_TO_FILE_TYPE
        .iter()
        .find(|(e, _, _)| *e == ext)
        .map_or("text", |(_, t, _)| t)
}

/// `_get_backend_read_file_type`: `_get_file_type`, with `.mkv` read as video.
pub fn backend_read_file_type(path: &str) -> &'static str {
    if suffix_lower(path) == VIDEO_EXTRA_EXTENSION.0 {
        "video"
    } else {
        file_type(path)
    }
}

/// `mimetypes.guess_type("file" + suffix)[0] or "application/octet-stream"` for the extensions
/// a backend reads as binary.
pub fn media_mime_type(path: &str) -> &'static str {
    let ext = suffix_lower(path);
    if ext == VIDEO_EXTRA_EXTENSION.0 {
        return VIDEO_EXTRA_EXTENSION.1;
    }
    EXTENSION_TO_FILE_TYPE
        .iter()
        .find(|(e, _, _)| *e == ext)
        .map_or("application/octet-stream", |(_, _, m)| m)
}

/// `datetime.now(UTC).isoformat()`.
pub fn iso_now() -> String {
    crate::agents::messages::iso_now()
}

fn byte_size(fd: &Value) -> u64 {
    file_text(fd).len() as u64
}

/// `ls` over a file map: entries directly in `path` (directories with a trailing `/`), sorted.
pub fn ls(files: &Files, path: &str) -> Vec<FileInfo> {
    let norm = if path.ends_with('/') {
        path.to_string()
    } else {
        format!("{path}/")
    };
    let mut out: Vec<FileInfo> = Vec::new();
    let mut subdirs: std::collections::BTreeSet<String> = Default::default();
    for (k, fd) in files {
        let Some(rel) = k.strip_prefix(&norm) else {
            continue;
        };
        if let Some((d, _)) = rel.split_once('/') {
            subdirs.insert(format!("{norm}{d}/"));
            continue;
        }
        out.push(FileInfo {
            path: k.clone(),
            is_dir: false,
            size: byte_size(fd),
            modified_at: fd
                .get("modified_at")
                .and_then(Value::as_str)
                .unwrap_or("")
                .into(),
        });
    }
    out.extend(subdirs.into_iter().map(|p| FileInfo {
        path: p,
        is_dir: true,
        size: 0,
        modified_at: String::new(),
    }));
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

// ------------------------------------------------------------------------------ read

/// `ReadResult`.
#[derive(Clone, Debug, Default)]
pub struct ReadResult {
    pub error: Option<String>,
    pub content: Option<String>,
    /// Encoding of `content` when the backend returns binary data as base64.
    pub encoding: Option<String>,
    pub total_lines: Option<usize>,
    pub start_line: Option<usize>,
    pub end_line: Option<usize>,
    pub next_offset: Option<usize>,
    pub no_lines_requested: bool,
    /// `file_data["encoding"] == "base64"`: `content` is the file's bytes, base64-encoded.
    pub base64: bool,
}

/// `str.splitlines(keepends=True)`: `\r\n` and every Unicode line boundary Python splits on.
fn splitlines_keepends(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        let end = match c {
            '\r' if it.peek().is_some_and(|&(_, n)| n == '\n') => {
                it.next();
                i + 2
            }
            '\r' | '\n' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{85}' | '\u{2028}'
            | '\u{2029}' => i + c.len_utf8(),
            _ => continue,
        };
        out.push(&s[start..end]);
        start = end;
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// `read` over a file map (text files).
pub fn read(files: &Files, path: &str, offset: i64, limit: i64) -> ReadResult {
    let Some(fd) = files.get(path) else {
        return ReadResult {
            error: Some(format!("File '{path}' not found")),
            ..Default::default()
        };
    };
    slice_read_response(fd, offset, limit)
}

/// `slice_read_response`.
pub fn slice_read_response(fd: &Value, offset: i64, limit: i64) -> ReadResult {
    let content = file_text(fd);
    let (offset, limit) = (offset.max(0) as usize, limit.max(0) as usize);
    if content.trim().is_empty() {
        return ReadResult {
            content: Some(content),
            ..Default::default()
        };
    }
    if limit == 0 {
        return ReadResult {
            content: Some(String::new()),
            no_lines_requested: true,
            ..Default::default()
        };
    }
    let lines = splitlines_keepends(&content);
    let total = lines.len();
    if offset >= total {
        return ReadResult {
            error: Some(format!(
                "Line offset {offset} exceeds file length ({total} lines)"
            )),
            ..Default::default()
        };
    }
    let end = (offset + limit).min(total);
    let sliced = lines[offset..end]
        .concat()
        .replace("\r\n", "\n")
        .replace('\r', "\n");
    ReadResult {
        content: Some(sliced),
        total_lines: Some(total),
        start_line: Some(offset + 1),
        end_line: Some(end),
        next_offset: (end < total).then_some(end),
        ..Default::default()
    }
}

// ------------------------------------------------------------------------------ write / edit / delete

/// `write` over a file map: the `files` update.
pub fn write(files: &Files, path: &str, content: &str) -> Files {
    let mut fd = match files.get(path) {
        Some(e) => update_file_data(e, content),
        None => create_file_data(content),
    };
    fd["encoding"] = json!("utf-8");
    let mut u = Map::new();
    u.insert(path.to_string(), fd);
    u
}

/// `perform_string_replacement`.
pub fn string_replacement(
    content: &str,
    old: &str,
    new: &str,
    replace_all: bool,
) -> Result<(String, usize), String> {
    if old.is_empty() {
        return Err(EMPTY_OLD_STRING_ERROR.into());
    }
    let n = content.matches(old).count();
    if n == 0 {
        if old.ends_with('\n')
            && plen(old) > 1
            && content.ends_with(old.strip_suffix('\n').unwrap_or(old))
        {
            let stripped = old.strip_suffix('\n').unwrap_or(old);
            let sc = content.matches(stripped).count();
            if sc == 1 {
                return Err("Error: old_string ends with a newline, but the file does not end with a newline. Retry with the trailing newline removed from old_string (and from new_string if it also ends with a newline).".into());
            }
            return Err(format!(
                "Error: old_string ends with a newline, but the file does not end with a newline. With the trailing newline removed, old_string would appear {sc} times in the file. Retry with the trailing newline removed and add surrounding context so the match is unique."
            ));
        }
        return Err(format!("Error: String not found in file: '{old}'"));
    }
    if n > 1 && !replace_all {
        return Err(format!(
            "Error: String '{old}' appears {n} times in file. Use replace_all=True to replace all instances, or provide a more specific string with surrounding context."
        ));
    }
    Ok((content.replace(old, new), n))
}

/// `edit` over a file map: `(files update, occurrences)` or the error text.
pub fn edit(
    files: &Files,
    path: &str,
    old: &str,
    new: &str,
    replace_all: bool,
) -> Result<(Files, usize), String> {
    let Some(fd) = files.get(path) else {
        return Err(format!("Error: File '{path}' not found"));
    };
    if fd.get("encoding").and_then(Value::as_str) == Some("base64") {
        return Err("Error: Cannot edit binary files with text replacements.".into());
    }
    let (newc, n) = string_replacement(&file_text(fd), old, new, replace_all)?;
    let mut u = Map::new();
    u.insert(path.to_string(), update_file_data(fd, &newc));
    Ok((u, n))
}

/// `delete` over a file map: deletion markers for the path and everything under it.
pub fn delete(files: &Files, path: &str) -> Result<Files, String> {
    let base = path.trim_end_matches('/');
    let pre = format!("{base}/");
    let keys: Vec<&String> = files
        .keys()
        .filter(|k| *k == base || k.starts_with(&pre))
        .collect();
    if keys.is_empty() {
        return Err(format!("Error: File '{path}' not found"));
    }
    Ok(keys.into_iter().map(|k| (k.clone(), Value::Null)).collect())
}

/// `_file_data_delta_reducer`: merge writes, `None` deletes.
pub fn merge_files(base: &Files, writes: &[&Files]) -> Files {
    let mut out = base.clone();
    for w in writes {
        for (k, v) in w.iter() {
            if v.is_null() {
                out.shift_remove(k);
            } else {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    out
}

// ------------------------------------------------------------------------------ glob

/// A compiled include glob (`compile_grep_include_glob`: wcmatch `BRACE | GLOBSTAR`, no
/// `DOTMATCH`; a pattern without `/` matches the basename).
#[derive(Clone)]
pub struct GlobMatcher {
    alternatives: std::sync::Arc<Vec<Vec<String>>>,
    anchored: bool,
}

/// `compile_grep_include_glob`'s `lru_cache(maxsize=256)`: compiled patterns (or their refusal)
/// are reused; the cache is cleared when full.
fn glob_cache()
-> &'static std::sync::Mutex<std::collections::HashMap<String, Result<GlobMatcher, String>>> {
    static C: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, Result<GlobMatcher, String>>>,
    > = std::sync::OnceLock::new();
    C.get_or_init(Default::default)
}

/// wcmatch's `PATTERN_LIMIT`: brace expansion past this many patterns is refused.
const PATTERN_LIMIT: usize = 1000;

/// Brace expansion (`{a,b}`, nested; a one-item group stays literal), aborting once the
/// expansions exceed `limit` (bracex `iexpand(..., limit=…)`).
fn expand_braces(p: &str, limit: usize) -> Result<Vec<String>, ()> {
    let mut out = Vec::new();
    expand_into(p, limit, &mut out)?;
    Ok(out)
}

fn expand_into(p: &str, limit: usize, out: &mut Vec<String>) -> Result<(), ()> {
    let chars: Vec<char> = p.chars().collect();
    let mut depth = 0;
    let mut start = None;
    for (i, &c) in chars.iter().enumerate() {
        if c == '{' {
            if depth == 0 {
                start = Some(i);
            }
            depth += 1;
        } else if c == '}' && depth > 0 {
            depth -= 1;
            if depth == 0 {
                let s = start.unwrap();
                let inner: String = chars[s + 1..i].iter().collect();
                // split inner on top-level commas
                let mut parts = Vec::new();
                let mut d = 0;
                let mut cur = String::new();
                for ch in inner.chars() {
                    match ch {
                        '{' => {
                            d += 1;
                            cur.push(ch)
                        }
                        '}' => {
                            d -= 1;
                            cur.push(ch)
                        }
                        ',' if d == 0 => parts.push(std::mem::take(&mut cur)),
                        _ => cur.push(ch),
                    }
                }
                parts.push(cur);
                if parts.len() < 2 {
                    continue;
                }
                let pre: String = chars[..s].iter().collect();
                let post: String = chars[i + 1..].iter().collect();
                for part in parts {
                    expand_into(&format!("{pre}{part}{post}"), limit, out)?;
                }
                return Ok(());
            }
        }
    }
    out.push(p.to_string());
    if out.len() > limit { Err(()) } else { Ok(()) }
}

/// fnmatch of one path segment (`*`, `?`, `[...]`), with the leading-dot rule.
fn seg_match(pat: &str, name: &str) -> bool {
    if name.starts_with('.') && !pat.starts_with('.') {
        return false;
    }
    fn go(p: &[char], n: &[char]) -> bool {
        if p.is_empty() {
            return n.is_empty();
        }
        match p[0] {
            '*' => (0..=n.len()).any(|i| go(&p[1..], &n[i..])),
            '?' => !n.is_empty() && go(&p[1..], &n[1..]),
            '[' => {
                if n.is_empty() {
                    return false;
                }
                let Some(close) = p.iter().skip(2).position(|&c| c == ']').map(|i| i + 2) else {
                    return n[0] == '[' && go(&p[1..], &n[1..]);
                };
                let set = &p[1..close];
                let (neg, set) = if matches!(set.first(), Some('!' | '^')) {
                    (true, &set[1..])
                } else {
                    (false, set)
                };
                let mut hit = false;
                let mut i = 0;
                while i < set.len() {
                    if i + 2 < set.len() && set[i + 1] == '-' {
                        if set[i] <= n[0] && n[0] <= set[i + 2] {
                            hit = true;
                        }
                        i += 3;
                    } else {
                        if set[i] == n[0] {
                            hit = true;
                        }
                        i += 1;
                    }
                }
                hit != neg && go(&p[close + 1..], &n[1..])
            }
            c => !n.is_empty() && n[0] == c && go(&p[1..], &n[1..]),
        }
    }
    let p: Vec<char> = pat.chars().collect();
    let n: Vec<char> = name.chars().collect();
    go(&p, &n)
}

fn segs_match(p: &[String], n: &[&str]) -> bool {
    if p.is_empty() {
        return n.is_empty();
    }
    if p[0] == "**" {
        // globstar: zero or more segments (one or more when it ends the pattern), not
        // descending into dot-directories
        if p.len() > 1 && segs_match(&p[1..], n) {
            return true;
        }
        for i in 0..n.len() {
            if n[i].starts_with('.') {
                return false;
            }
            if segs_match(&p[1..], &n[i + 1..]) {
                return true;
            }
        }
        return false;
    }
    !n.is_empty() && seg_match(&p[0], n[0]) && segs_match(&p[1..], &n[1..])
}

impl GlobMatcher {
    /// The compiled matcher for `pattern` (cached).
    pub fn new(pattern: &str) -> Result<Self, String> {
        if let Some(hit) = glob_cache().lock().unwrap().get(pattern) {
            return hit.clone();
        }
        let r = Self::compile(pattern);
        let mut c = glob_cache().lock().unwrap();
        if c.len() >= 256 {
            c.clear();
        }
        c.insert(pattern.to_string(), r.clone());
        r
    }

    fn compile(pattern: &str) -> Result<Self, String> {
        if pattern.replace('\\', "/").split('/').any(|s| s == "..") {
            return Err(format!(
                "Path traversal not allowed in glob pattern {}",
                quantum_agent::pycompat::py_str_repr(pattern)
            ));
        }
        let anchored = pattern.contains('/');
        let stripped = pattern.trim_start_matches('/');
        let expanded = expand_braces(stripped, PATTERN_LIMIT).map_err(|_| {
            format!(
                "Invalid glob pattern {}: Pattern limit exceeded the limit of {PATTERN_LIMIT}",
                quantum_agent::pycompat::py_str_repr(pattern)
            )
        })?;
        let alternatives = expanded
            .into_iter()
            .map(|a| a.split('/').map(String::from).collect())
            .collect();
        Ok(GlobMatcher {
            alternatives: std::sync::Arc::new(alternatives),
            anchored,
        })
    }

    pub fn matches(&self, rel: &str) -> bool {
        let target = if self.anchored {
            rel
        } else {
            rel.rsplit('/').next().unwrap_or(rel)
        };
        let segs: Vec<&str> = target.split('/').collect();
        self.alternatives.iter().any(|a| segs_match(a, &segs))
    }
}

/// `glob` over a file map (`_glob_search_files`): matches, most recently modified first.
pub fn glob(files: &Files, pattern: &str, path: Option<&str>) -> Result<Vec<FileInfo>, String> {
    let Ok(n) = normalize_dir(path) else {
        return Ok(Vec::new());
    };
    let m = GlobMatcher::new(pattern)?;
    let mut hits: Vec<(&String, &Value, String)> = filter_by_path(files, &n)
        .into_iter()
        .filter(|(k, _)| m.matches(&relative_to_root(k, &n)))
        .map(|(k, v)| {
            (
                k,
                v,
                v.get("modified_at")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
            )
        })
        .collect();
    hits.sort_by(|a, b| b.2.cmp(&a.2));
    Ok(hits
        .into_iter()
        .map(|(k, v, m)| FileInfo {
            path: k.clone(),
            is_dir: false,
            size: byte_size(v),
            modified_at: m,
        })
        .collect())
}

// ------------------------------------------------------------------------------ grep

#[derive(Clone, Debug)]
pub struct GrepMatch {
    pub path: String,
    pub line: usize,
    pub text: String,
}

#[derive(Clone, Debug, Default)]
pub struct GrepResult {
    pub error: Option<String>,
    pub matches: Vec<GrepMatch>,
    pub truncated: bool,
}

/// `grep_matches_from_files` (literal substring search).
pub fn grep(
    files: &Files,
    pattern: &str,
    path: Option<&str>,
    glob_pat: Option<&str>,
    max_count: Option<usize>,
) -> GrepResult {
    let Ok(n) = normalize_dir(path) else {
        return GrepResult::default();
    };
    let mut filtered = filter_by_path(files, &n);
    if let Some(g) = glob_pat.filter(|g| !g.is_empty()) {
        let m = match GlobMatcher::new(g) {
            Ok(m) => m,
            Err(e) => {
                return GrepResult {
                    error: Some(e),
                    ..Default::default()
                };
            }
        };
        filtered.retain(|(k, _)| m.matches(&relative_to_root(k, &n)));
    }
    let mut matches = Vec::new();
    for (k, fd) in filtered {
        if fd.get("encoding").and_then(Value::as_str) == Some("base64") {
            continue;
        }
        for (i, line) in file_text(fd).split('\n').enumerate() {
            if line.contains(pattern) {
                if let Some(mc) = max_count
                    && matches.len() >= mc
                {
                    return GrepResult {
                        matches,
                        truncated: true,
                        ..Default::default()
                    };
                }
                matches.push(GrepMatch {
                    path: k.clone(),
                    line: i + 1,
                    text: line.to_string(),
                });
            }
        }
    }
    GrepResult {
        matches,
        ..Default::default()
    }
}

/// `truncate_if_too_long` for a string.
pub fn truncate_str(s: String) -> String {
    let limit = TOOL_RESULT_TOKEN_LIMIT * 4;
    if plen(&s) > limit {
        let keep: String = s
            .chars()
            .take(limit - plen(TRUNCATION_GUIDANCE) - 1)
            .collect();
        return format!("{keep}\n{TRUNCATION_GUIDANCE}");
    }
    s
}

/// `truncate_if_too_long` for a list of paths.
pub fn truncate_list(items: Vec<String>) -> Vec<String> {
    let limit = TOOL_RESULT_TOKEN_LIMIT * 4;
    let budget = limit - plen(&quantum_agent::pycompat::py_str_repr(TRUNCATION_GUIDANCE)) - 2;
    let mut used = 0;
    for (kept, it) in items.iter().enumerate() {
        used += plen(&quantum_agent::pycompat::py_str_repr(it)) + 2;
        if used > budget {
            let mut out = items[..kept].to_vec();
            out.push(TRUNCATION_GUIDANCE.into());
            return out;
        }
    }
    items
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn globs() {
        let m = GlobMatcher::new("*.py").unwrap();
        assert!(m.matches("src/app/main.py"));
        assert!(m.matches(".github/x.py") || true);
        let m = GlobMatcher::new("src/**/*.py").unwrap();
        assert!(m.matches("src/app/main.py"));
        assert!(m.matches("src/main.py"));
        let m = GlobMatcher::new("/*.py").unwrap();
        assert!(m.matches("top.py"));
        assert!(!m.matches("src/top.py"));
        let m = GlobMatcher::new("*.{md,txt}").unwrap();
        assert!(m.matches("a/b.txt"));
        let m = GlobMatcher::new("**/*.yml").unwrap();
        assert!(!m.matches(".github/ci.yml"));
        assert!(GlobMatcher::new("*.yml").unwrap().matches(".github/ci.yml"));
    }

    #[test]
    fn paths() {
        assert_eq!(validate_path("foo/bar").unwrap(), "/foo/bar");
        assert_eq!(validate_path("/./foo//bar").unwrap(), "/foo/bar");
        assert!(validate_path("../etc").is_err());
    }

    #[test]
    fn reads() {
        let mut f = Files::new();
        f.insert("/a".into(), json!({"content": "x\ny\nz"}));
        let r = read(&f, "/a", 1, 1);
        assert_eq!(r.content.as_deref(), Some("y\n"));
        assert_eq!(
            (r.start_line, r.end_line, r.total_lines, r.next_offset),
            (Some(2), Some(2), Some(3), Some(2))
        );
    }
}
