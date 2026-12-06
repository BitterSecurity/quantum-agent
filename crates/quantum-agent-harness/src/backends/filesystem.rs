//! `FilesystemBackend` (`deepagents/backends/filesystem.py`): files on disk under a root
//! directory, with virtual absolute paths (`virtual_mode=True`, the default) or real paths.
//! Media files (by extension) are read as base64. `grep` runs `rg` when it is on `PATH`, as
//! upstream does, and the Python fallback search otherwise. ripgrep runs with `--sort path`:
//! upstream's parallel ripgrep emits files in thread order, so when the total `max_count` cap
//! stops the search across several files, which matches it keeps varies from run to run; sorted,
//! the kept matches are always the same ones (one of upstream's possible results).

use std::io::{BufRead, BufReader};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use super::utils::{self, GlobMatcher};
use super::*;

pub struct FilesystemBackend {
    pub cwd: PathBuf,
    pub virtual_mode: bool,
    pub max_file_size_bytes: u64,
    /// The `rg` that `grep` runs (`_resolve_ripgrep_path`: found on `PATH` by `new`); `None`
    /// searches with the Python fallback.
    pub ripgrep: Option<PathBuf>,
}

/// `DEFAULT_GREP_TIMEOUT`: ripgrep is killed after this long.
const GREP_TIMEOUT: Duration = Duration::from_secs(15);

/// `shutil.which("rg")`.
fn find_ripgrep() -> Option<PathBuf> {
    std::env::var_os("PATH")
        .into_iter()
        .flat_map(|p| std::env::split_paths(&p).collect::<Vec<_>>())
        .map(|d| d.join("rg"))
        .find(|p| p.is_file())
}

/// `os.path` normalization of `..`/`.` without touching the disk (then symlinks are resolved
/// with `canonicalize` when the path exists).
fn resolve(p: &Path) -> PathBuf {
    if let Ok(c) = p.canonicalize() {
        return c;
    }
    // `Path.resolve()` on a missing path: resolve the existing prefix, append the rest
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    let mut existing = out.clone();
    let mut tail = Vec::new();
    while !existing.exists() {
        match existing.file_name() {
            Some(n) => tail.push(n.to_os_string()),
            None => break,
        }
        existing.pop();
    }
    let mut base = existing.canonicalize().unwrap_or(existing);
    for n in tail.into_iter().rev() {
        base.push(n);
    }
    base
}

/// `UnicodeDecodeError.reason` for a utf-8 decode.
fn decode_reason(bytes: &[u8], e: &std::str::Utf8Error) -> &'static str {
    match e.error_len() {
        None => "unexpected end of data",
        Some(_) if (0xC2..=0xF4).contains(&bytes[e.valid_up_to()]) => "invalid continuation byte",
        Some(_) => "invalid start byte",
    }
}

/// `str(UnicodeDecodeError)` for a whole-buffer utf-8 decode.
fn decode_error(bytes: &[u8], e: &std::str::Utf8Error) -> String {
    let p = e.valid_up_to();
    let n = e.error_len().unwrap_or(bytes.len() - p);
    let at = if n == 1 {
        format!("byte 0x{:02x} in position {p}", bytes[p])
    } else {
        format!("bytes in position {p}-{}", p + n - 1)
    };
    format!(
        "'utf-8' codec can't decode {at}: {}",
        decode_reason(bytes, e)
    )
}

/// `TextIOWrapper`'s read size: a text-mode read decodes the file this many bytes at a time.
const TEXT_CHUNK: usize = 8192;

/// What iterating the file in text mode (utf-8, universal newlines) yields before a decode error,
/// and that error's reason: the lines of the chunks before the one holding the bad byte.
fn decode_text_chunks(bytes: &[u8]) -> (String, Option<&'static str>) {
    let universal = |s: &str| s.replace("\r\n", "\n").replace('\r', "\n");
    let e = match std::str::from_utf8(bytes) {
        Ok(t) => return (universal(t), None),
        Err(e) => e,
    };
    // an incomplete sequence at EOF fails only in the final decode, after every chunk; otherwise
    // the chunk that fails holds the first byte that cannot extend the sequence
    let good_end = match e.error_len() {
        None => e.valid_up_to(),
        Some(n) => {
            let lead = (0xC2..=0xF4).contains(&bytes[e.valid_up_to()]);
            let fails_at = if lead {
                e.valid_up_to() + n
            } else {
                e.valid_up_to()
            };
            (fails_at / TEXT_CHUNK * TEXT_CHUNK).min(e.valid_up_to())
        }
    };
    let good = &bytes[..good_end];
    let good = std::str::from_utf8(good)
        .unwrap_or_else(|cut| std::str::from_utf8(&good[..cut.valid_up_to()]).unwrap_or_default());
    let mut text = universal(good);
    // a trailing `\r` waits for the next chunk to tell `\r\n` from `\r`
    if good.ends_with('\r') {
        text.pop();
    }
    (text, Some(decode_reason(bytes, &e)))
}

fn value_error(msg: String) -> Fail {
    quantum_agent::errors::fail("ValueError", msg)
}

/// `datetime.fromtimestamp(st_mtime).isoformat()` (local time; only its presence is compared).
fn mtime(p: &Path) -> String {
    p.metadata()
        .and_then(|m| m.modified())
        .map(|t| {
            let d = t.duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
            format!("{}.{:06}", d.as_secs(), d.subsec_micros())
        })
        .unwrap_or_default()
}

impl FilesystemBackend {
    pub fn new(root_dir: impl Into<PathBuf>, virtual_mode: bool) -> Self {
        let root: PathBuf = root_dir.into();
        FilesystemBackend {
            cwd: resolve(&root),
            virtual_mode,
            max_file_size_bytes: 10 * 1024 * 1024,
            ripgrep: find_ripgrep(),
        }
    }

    /// `_resolve_path`: `Err` is upstream's `ValueError`.
    pub fn resolve_path(&self, key: &str) -> Result<PathBuf, String> {
        if self.virtual_mode {
            let v = if key.starts_with('/') {
                key.to_string()
            } else {
                format!("/{key}")
            };
            if v.contains("..") || v.starts_with('~') {
                return Err("Path traversal not allowed".into());
            }
            let full = resolve(&self.cwd.join(v.trim_start_matches('/')));
            if !full.starts_with(&self.cwd) {
                return Err(format!(
                    "Path:{} outside root directory: {}",
                    full.display(),
                    self.cwd.display()
                ));
            }
            return Ok(full);
        }
        let p = Path::new(key);
        if p.is_absolute() {
            Ok(p.to_path_buf())
        } else {
            Ok(resolve(&self.cwd.join(p)))
        }
    }

    /// `_to_virtual_path`: `None` when `p`'s resolved target is outside the root.
    fn to_virtual(&self, p: &Path) -> Option<String> {
        if !resolve(p).starts_with(&self.cwd) {
            return None;
        }
        let rel = p.strip_prefix(&self.cwd).ok()?;
        Some(format!("/{}", rel.to_string_lossy().replace('\\', "/")))
    }

    fn shown(&self, p: &Path) -> Option<String> {
        if self.virtual_mode {
            self.to_virtual(p)
        } else {
            Some(p.to_string_lossy().into_owned())
        }
    }

    /// Every entry under `root` in Python 3.12 `Path.rglob("*")` order: the directories are
    /// `root` then each directory `Path.walk()` (top-down) reaches, in directory-entry order; each
    /// directory's entries are listed in directory-entry (`readdir`) order.
    fn walk(root: &Path, out: &mut Vec<PathBuf>) {
        fn entries(d: &Path) -> Vec<PathBuf> {
            std::fs::read_dir(d)
                .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
                .unwrap_or_default()
        }
        // `Path.walk()` top-down: a stack of directories, children pushed reversed
        fn walk_dirs(d: &Path, dirs: &mut Vec<PathBuf>) {
            let subs: Vec<PathBuf> = entries(d)
                .into_iter()
                .filter(|p| p.is_dir() && !p.is_symlink())
                .collect();
            dirs.extend(subs.iter().cloned());
            for s in subs {
                walk_dirs(&s, dirs);
            }
        }
        let mut dirs = vec![root.to_path_buf()];
        walk_dirs(root, &mut dirs);
        for d in dirs {
            out.extend(entries(&d));
        }
    }

    fn info(&self, p: &Path, dir: bool) -> Option<FileInfo> {
        let shown = self.shown(p)?;
        let size = if dir {
            0
        } else {
            p.metadata().map(|m| m.len()).unwrap_or(0)
        };
        Some(FileInfo {
            path: if dir { format!("{shown}/") } else { shown },
            is_dir: dir,
            size,
            modified_at: mtime(p),
        })
    }

    /// `Err`: the `ValueError` [`resolve_path`](Self::resolve_path) raises, which escapes.
    pub fn ls_sync(&self, path: &str) -> Result<LsResult, Fail> {
        let dir = self.resolve_path(path).map_err(value_error)?;
        if !dir.exists() {
            return Ok(LsResult {
                error: Some(format!("Path '{path}': path_not_found")),
                entries: None,
            });
        }
        if !dir.is_dir() {
            return Ok(LsResult {
                error: Some(format!("Path '{path}': not_a_directory")),
                entries: None,
            });
        }
        let mut out = Vec::new();
        for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_file() {
                out.extend(self.info(&p, false));
            } else if p.is_dir() {
                out.extend(self.info(&p, true));
            }
        }
        out.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(LsResult {
            error: None,
            entries: Some(out),
        })
    }

    /// `Err`: the `ValueError` [`resolve_path`](Self::resolve_path) raises, which escapes.
    pub fn read_sync(&self, path: &str, offset: i64, limit: i64) -> Result<ReadResult, Fail> {
        let p = self.resolve_path(path).map_err(value_error)?;
        if !p.is_file() {
            return Ok(ReadResult {
                error: Some(format!("File '{path}' not found")),
                ..Default::default()
            });
        }
        let file_type = utils::backend_read_file_type(path);
        if file_type != "text" {
            if file_type == "video"
                && p.metadata()
                    .is_ok_and(|m| m.len() > utils::MAX_VIDEO_INPUT_BYTES)
            {
                return Ok(ReadResult {
                    error: Some(format!(
                        "Video file exceeds maximum input size of {} bytes",
                        utils::MAX_VIDEO_INPUT_BYTES
                    )),
                    ..Default::default()
                });
            }
            return Ok(match std::fs::read(&p) {
                Ok(raw) => ReadResult {
                    content: Some(quantum_agent::checkpoint::serde::b64(&raw)),
                    base64: true,
                    ..Default::default()
                },
                Err(e) => ReadResult {
                    error: Some(format!("Error reading file '{path}': {e}")),
                    ..Default::default()
                },
            });
        }
        Ok(match std::fs::read(&p).map(String::from_utf8) {
            Ok(Ok(content)) => {
                if let Some(w) = utils::check_empty_content(&content) {
                    return Ok(ReadResult {
                        content: Some(w.into()),
                        ..Default::default()
                    });
                }
                utils::slice_read_response(
                    &json!({"content": content, "encoding": "utf-8"}),
                    offset,
                    limit,
                )
            }
            Ok(Err(e)) => ReadResult {
                error: Some(format!(
                    "Error reading file '{path}': {}",
                    decode_error(e.as_bytes(), &e.utf8_error())
                )),
                ..Default::default()
            },
            Err(e) => ReadResult {
                error: Some(format!("Error reading file '{path}': {e}")),
                ..Default::default()
            },
        })
    }

    pub fn write_sync(&self, path: &str, content: &str) -> WriteResult {
        let p = match self.resolve_path(path) {
            Ok(p) => p,
            Err(e) => {
                return WriteResult {
                    error: Some(format!("Error writing file '{path}': {e}")),
                    path: None,
                };
            }
        };
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match std::fs::write(&p, content) {
            Ok(()) => WriteResult {
                error: None,
                path: Some(path.into()),
            },
            Err(e) => WriteResult {
                error: Some(format!("Error writing file '{path}': {e}")),
                path: None,
            },
        }
    }

    pub fn edit_sync(&self, path: &str, old: &str, new: &str, replace_all: bool) -> EditResult {
        let p = match self.resolve_path(path) {
            Ok(p) => p,
            Err(e) => {
                return EditResult {
                    error: Some(format!("Error editing file '{path}': {e}")),
                    ..Default::default()
                };
            }
        };
        if !p.is_file() {
            return EditResult {
                error: Some(format!("Error: File '{path}' not found")),
                ..Default::default()
            };
        }
        let content = match std::fs::read_to_string(&p) {
            Ok(c) => c,
            Err(e) => {
                return EditResult {
                    error: Some(format!("Error editing file '{path}': {e}")),
                    ..Default::default()
                };
            }
        };
        let norm = |s: &str| s.replace("\r\n", "\n").replace('\r', "\n");
        match utils::string_replacement(&content, &norm(old), &norm(new), replace_all) {
            Err(e) => EditResult {
                error: Some(e),
                ..Default::default()
            },
            Ok((c, n)) => match std::fs::write(&p, c) {
                Ok(()) => EditResult {
                    error: None,
                    path: Some(path.into()),
                    occurrences: Some(n),
                },
                Err(e) => EditResult {
                    error: Some(format!("Error editing file '{path}': {e}")),
                    ..Default::default()
                },
            },
        }
    }

    pub fn delete_sync(&self, path: &str) -> DeleteResult {
        let p = match self.resolve_path(path) {
            Ok(p) => p,
            Err(e) => {
                return DeleteResult {
                    error: Some(format!("Error deleting '{path}': {e}")),
                    path: None,
                };
            }
        };
        if !p.exists() && !p.is_symlink() {
            return DeleteResult {
                error: Some(format!("Error: '{path}' not found")),
                path: None,
            };
        }
        let r = if p.is_symlink() || !p.is_dir() {
            std::fs::remove_file(&p)
        } else {
            std::fs::remove_dir_all(&p)
        };
        match r {
            Ok(()) => DeleteResult {
                error: None,
                path: Some(path.into()),
            },
            Err(e) => DeleteResult {
                error: Some(format!("Error deleting '{path}': {e}")),
                path: None,
            },
        }
    }

    pub fn grep_sync(
        &self,
        pattern: &str,
        path: Option<&str>,
        glob: Option<&str>,
        max_count: Option<usize>,
    ) -> GrepResult {
        let matcher = match glob.map(GlobMatcher::new).transpose() {
            Ok(m) => m,
            Err(e) => {
                return GrepResult {
                    error: Some(e),
                    ..Default::default()
                };
            }
        };
        let Ok(base) = self.resolve_path(path.unwrap_or(".")) else {
            return GrepResult::default();
        };
        if !base.exists() {
            return GrepResult::default();
        }
        if let Some(found) = self
            .ripgrep
            .as_deref()
            .and_then(|rg| self.ripgrep_search(rg, pattern, &base, glob, max_count))
        {
            return found;
        }
        let root = if base.is_dir() {
            base.clone()
        } else {
            base.parent().map(Path::to_path_buf).unwrap_or_default()
        };
        let files: Vec<PathBuf> = if base == root {
            let mut v = Vec::new();
            Self::walk(&root, &mut v);
            v
        } else {
            vec![base.clone()]
        };
        let mut matches = Vec::new();
        let mut errors: Vec<String> = Vec::new();
        for fp in files {
            if !fp.is_file() {
                continue;
            }
            if let Some(m) = &matcher {
                let rel = fp
                    .strip_prefix(&root)
                    .map(|r| r.to_string_lossy().replace('\\', "/"))
                    .unwrap_or_default();
                if !m.matches(&rel) {
                    continue;
                }
            }
            if fp.metadata().map(|m| m.len()).unwrap_or(0) > self.max_file_size_bytes {
                continue;
            }
            let Some(virt) = self.shown(&fp) else {
                continue;
            };
            let Ok(bytes) = std::fs::read(&fp) else {
                continue;
            };
            let (text, decode_failure) = decode_text_chunks(&bytes);
            let mut scanned = 0;
            for (i, raw) in text.split_inclusive('\n').enumerate() {
                if decode_failure.is_some() && !raw.ends_with('\n') {
                    break;
                }
                scanned = i + 1;
                if !raw.contains(pattern) {
                    continue;
                }
                if let Some(mc) = max_count
                    && matches.len() >= mc
                {
                    return GrepResult {
                        error: (!errors.is_empty()).then(|| {
                            format!(
                                "One or more files could not be fully searched:\n{}",
                                errors.join("\n")
                            )
                        }),
                        matches,
                        truncated: true,
                    };
                }
                matches.push(GrepMatch {
                    path: virt.clone(),
                    line: i + 1,
                    text: raw.strip_suffix('\n').unwrap_or(raw).to_string(),
                });
            }
            if let Some(reason) = decode_failure
                && scanned > 0
            {
                errors.push(format!("- {virt}: UnicodeDecodeError: {reason}"));
            }
        }
        GrepResult {
            error: (!errors.is_empty()).then(|| {
                format!(
                    "One or more files could not be fully searched:\n{}",
                    errors.join("\n")
                )
            }),
            matches,
            truncated: false,
        }
    }

    /// `_ripgrep_search`: `rg --json -F` streamed until the total `max_count` cap; `None` when
    /// ripgrep fails, exits with an error, or times out with nothing (the caller falls back).
    fn ripgrep_search(
        &self,
        rg: &Path,
        pattern: &str,
        base: &Path,
        glob: Option<&str>,
        max_count: Option<usize>,
    ) -> Option<GrepResult> {
        let mut cmd = Command::new(rg);
        cmd.args(["--json", "-F", "--sort", "path"]);
        if let Some(m) = max_count {
            cmd.args(["-m", &(m + 1).to_string()]);
        }
        if let Some(g) = glob.filter(|g| !g.is_empty()) {
            cmd.args(["--glob", g]);
        }
        cmd.arg("--").arg(pattern);
        if base.is_dir() {
            cmd.arg(".").current_dir(base);
        } else {
            cmd.arg(base);
        }
        let mut child = cmd
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let stdout = child.stdout.take()?;
        let child = Arc::new(Mutex::new(child));
        let (done, wait) = mpsc::channel::<()>();
        let watchdog = {
            let child = child.clone();
            std::thread::spawn(move || {
                let timed_out =
                    wait.recv_timeout(GREP_TIMEOUT) == Err(mpsc::RecvTimeoutError::Timeout);
                if timed_out {
                    let _ = child.lock().map(|mut c| c.kill());
                }
                timed_out
            })
        };
        let mut matches = Vec::new();
        let mut truncated = false;
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            let Some(m) = self.parse_rg_match(&line, base) else {
                continue;
            };
            if max_count.is_some_and(|cap| matches.len() >= cap) {
                truncated = true;
                let _ = child.lock().map(|mut c| c.kill());
                break;
            }
            matches.push(m);
        }
        let _ = done.send(());
        let timed_out = watchdog.join().unwrap_or(false);
        let status = child.lock().ok().and_then(|mut c| c.wait().ok());
        let complete = matches!(status.and_then(|s| s.code()), Some(0 | 1));
        let usable = if timed_out {
            !matches.is_empty()
        } else {
            truncated || complete
        };
        usable.then_some(GrepResult {
            error: None,
            matches,
            truncated: truncated || timed_out,
        })
    }

    /// `_parse_rg_match`: a `match` frame inside `base`, as `(shown path, line, text)`.
    fn parse_rg_match(&self, line: &str, base: &Path) -> Option<GrepMatch> {
        let data: Value = serde_json::from_str(line).ok()?;
        if data["type"] != "match" {
            return None;
        }
        let d = &data["data"];
        let raw = Path::new(d["path"]["text"].as_str().filter(|t| !t.is_empty())?);
        let p: PathBuf = if raw.is_absolute() {
            raw.into()
        } else {
            base.join(raw).components().collect()
        };
        if !p.canonicalize().ok()?.starts_with(resolve(base)) {
            return None;
        }
        Some(GrepMatch {
            path: self.shown(&p)?,
            line: d["line_number"].as_u64()? as usize,
            text: d["lines"]["text"]
                .as_str()
                .unwrap_or("")
                .trim_end_matches('\n')
                .to_string(),
        })
    }

    /// `Err`: the `ValueError` [`resolve_path`](Self::resolve_path) raises, which escapes.
    pub fn glob_sync(&self, pattern: &str, path: Option<&str>) -> Result<GlobResult, Fail> {
        let m = match GlobMatcher::new(pattern) {
            Ok(m) => m,
            Err(e) => {
                return Ok(GlobResult {
                    error: Some(e),
                    ..Default::default()
                });
            }
        };
        let search = match path {
            None | Some("/") => self.cwd.clone(),
            Some(p) => self.resolve_path(p).map_err(value_error)?,
        };
        if !search.is_dir() {
            return Ok(GlobResult::default());
        }
        let mut all = Vec::new();
        Self::walk(&search, &mut all);
        let mut out = Vec::new();
        for p in all {
            let Ok(rel) = p.strip_prefix(&search) else {
                continue;
            };
            if !m.matches(&rel.to_string_lossy().replace('\\', "/")) || !p.is_file() {
                continue;
            }
            out.extend(self.info(&p, false));
        }
        out.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(GlobResult {
            error: None,
            matches: out,
            truncated: false,
        })
    }

    pub fn download_sync(&self, paths: &[String]) -> Vec<DownloadResponse> {
        paths
            .iter()
            .map(|path| {
                let err = |e: &str| DownloadResponse {
                    path: path.clone(),
                    content: None,
                    error: Some(e.into()),
                };
                let Ok(p) = self.resolve_path(path) else {
                    return err("invalid_path");
                };
                if p.is_dir() {
                    return err("is_directory");
                }
                match std::fs::read(&p) {
                    Ok(c) => DownloadResponse {
                        path: path.clone(),
                        content: Some(c),
                        error: None,
                    },
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => err("file_not_found"),
                    Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                        err("permission_denied")
                    }
                    Err(_) => err("invalid_path"),
                }
            })
            .collect()
    }
}

impl Backend for FilesystemBackend {
    fn ls<'a>(&'a self, _cx: &'a mut BackendCx, path: &'a str) -> Fut<'a, Result<LsResult, Fail>> {
        Box::pin(async move { self.ls_sync(path) })
    }
    fn read<'a>(
        &'a self,
        _cx: &'a mut BackendCx,
        path: &'a str,
        offset: i64,
        limit: i64,
    ) -> Fut<'a, Result<ReadResult, Fail>> {
        Box::pin(async move { self.read_sync(path, offset, limit) })
    }
    fn write<'a>(
        &'a self,
        _cx: &'a mut BackendCx,
        path: &'a str,
        content: &'a str,
    ) -> Fut<'a, WriteResult> {
        Box::pin(async move { self.write_sync(path, content) })
    }
    fn edit<'a>(
        &'a self,
        _cx: &'a mut BackendCx,
        path: &'a str,
        old: &'a str,
        new: &'a str,
        replace_all: bool,
    ) -> Fut<'a, EditResult> {
        Box::pin(async move { self.edit_sync(path, old, new, replace_all) })
    }
    fn delete<'a>(&'a self, _cx: &'a mut BackendCx, path: &'a str) -> Fut<'a, DeleteResult> {
        Box::pin(async move { self.delete_sync(path) })
    }
    fn grep<'a>(
        &'a self,
        _cx: &'a mut BackendCx,
        pattern: &'a str,
        path: Option<&'a str>,
        glob: Option<&'a str>,
        max_count: Option<usize>,
    ) -> Fut<'a, GrepResult> {
        Box::pin(async move { self.grep_sync(pattern, path, glob, max_count) })
    }
    fn glob<'a>(
        &'a self,
        _cx: &'a mut BackendCx,
        pattern: &'a str,
        path: Option<&'a str>,
    ) -> Fut<'a, Result<GlobResult, Fail>> {
        Box::pin(async move { self.glob_sync(pattern, path) })
    }
    /// `_real_path`: a virtual path in virtual mode, else the real path without its drive.
    fn real_path(&self, path: &str) -> Result<String, String> {
        let resolved = self.resolve_path(path)?;
        let rel = if self.virtual_mode {
            resolved
                .strip_prefix(&self.cwd)
                .map_err(|_| {
                    format!(
                        "Path:{} outside root directory: {}",
                        resolved.display(),
                        self.cwd.display()
                    )
                })?
                .to_path_buf()
        } else {
            let real = std::fs::canonicalize(&resolved).unwrap_or(resolved);
            real.strip_prefix("/")
                .map(|p| p.to_path_buf())
                .unwrap_or(real)
        };
        let posix = rel.to_string_lossy().replace('\\', "/");
        Ok(if posix.is_empty() || posix == "." {
            "/".into()
        } else {
            format!("/{posix}")
        })
    }
    /// `upload_files`: written as bytes (parents created, symlinks refused).
    fn upload_files<'a>(
        &'a self,
        _cx: &'a mut BackendCx,
        files: &'a [(String, Vec<u8>)],
    ) -> Option<Fut<'a, Vec<UploadResponse>>> {
        Some(Box::pin(async move {
            files
                .iter()
                .map(|(path, content)| {
                    let error = match self.resolve_path(path) {
                        Err(_) => Some("invalid_path".to_string()),
                        Ok(p) => {
                            if let Some(d) = p.parent() {
                                let _ = std::fs::create_dir_all(d);
                            }
                            let mut o = std::fs::OpenOptions::new();
                            o.write(true).create(true).truncate(true);
                            #[cfg(unix)]
                            {
                                use std::os::unix::fs::OpenOptionsExt;
                                o.custom_flags(nix::libc::O_NOFOLLOW).mode(0o644);
                            }
                            match o
                                .open(&p)
                                .and_then(|mut f| std::io::Write::write_all(&mut f, content))
                            {
                                Ok(()) => None,
                                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                                    Some("file_not_found".into())
                                }
                                Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                                    Some("permission_denied".into())
                                }
                                Err(e) if e.kind() == std::io::ErrorKind::IsADirectory => {
                                    Some("is_directory".into())
                                }
                                Err(_) => Some("invalid_path".into()),
                            }
                        }
                    };
                    UploadResponse {
                        path: path.clone(),
                        error,
                    }
                })
                .collect()
        }))
    }
    fn download_files<'a>(
        &'a self,
        _cx: &'a mut BackendCx,
        paths: &'a [String],
    ) -> Fut<'a, Vec<DownloadResponse>> {
        Box::pin(async move { self.download_sync(paths) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grep_file(bytes: &[u8]) -> GrepResult {
        let dir =
            std::env::temp_dir().join(format!("qah-chunk-{}-{}", std::process::id(), bytes.len()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("f.txt"), bytes).unwrap();
        let mut backend = FilesystemBackend::new(&dir, true);
        backend.ripgrep = None;
        let r = backend.grep_sync("needle", None, None, None);
        let _ = std::fs::remove_dir_all(&dir);
        r
    }

    #[test]
    fn a_lead_byte_ending_a_chunk_fails_in_the_next_chunk() {
        let line = b"needle line\n";
        let mut bytes: Vec<u8> = line
            .iter()
            .copied()
            .cycle()
            .take(8191 / line.len() * line.len())
            .collect();
        bytes.resize(8191, b'x');
        bytes.extend_from_slice(b"\xE2x needle\n");
        let r = grep_file(&bytes);
        assert_eq!(r.matches.len(), 8191 / line.len());
        assert!(
            r.error
                .is_some_and(|e| e.contains("invalid continuation byte"))
        );
    }

    #[test]
    fn an_invalid_byte_ending_a_chunk_fails_in_that_chunk() {
        let mut bytes = b"needle\n".to_vec();
        bytes.resize(8191, b'x');
        bytes.extend_from_slice(b"\xFF needle\n");
        let r = grep_file(&bytes);
        assert!(r.matches.is_empty());
        assert!(r.error.is_none());
    }
}
