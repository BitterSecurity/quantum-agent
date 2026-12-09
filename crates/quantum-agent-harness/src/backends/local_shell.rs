//! `LocalShellBackend` (`deepagents/backends/local_shell.py`): a [`FilesystemBackend`] that also
//! runs shell commands (`SandboxBackendProtocol.execute`) in its root directory, with upstream's
//! output combination (`[stderr]` lines, byte cap), exit-code note and timeout messages. No
//! isolation, as upstream: the reference implementation of the sandbox protocol.

use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use super::filesystem::FilesystemBackend;
use super::*;

pub const DEFAULT_EXECUTE_TIMEOUT: i64 = 120;

pub struct LocalShellBackend {
    pub fs: FilesystemBackend,
    pub timeout: i64,
    pub max_output_bytes: usize,
    /// The command environment (`inherit_env=False`: only these variables).
    pub env: Vec<(String, String)>,
    pub inherit_env: bool,
    id: String,
}

impl LocalShellBackend {
    pub fn new(root_dir: impl Into<std::path::PathBuf>, virtual_mode: bool) -> Self {
        LocalShellBackend {
            fs: FilesystemBackend::new(root_dir, virtual_mode),
            timeout: DEFAULT_EXECUTE_TIMEOUT,
            max_output_bytes: 100_000,
            env: Vec::new(),
            inherit_env: false,
            id: format!("local-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]),
        }
    }

    /// `_combine_output`.
    fn combine(&self, stdout: &str, stderr: &str) -> (String, bool) {
        let mut parts: Vec<String> = Vec::new();
        if !stdout.is_empty() {
            parts.push(stdout.to_string());
        }
        if !stderr.is_empty() {
            parts.extend(stderr.trim().split('\n').map(|l| format!("[stderr] {l}")));
        }
        let out = if parts.is_empty() {
            "<no output>".to_string()
        } else {
            parts.join("\n")
        };
        if out.len() > self.max_output_bytes {
            let cut = String::from_utf8_lossy(&out.as_bytes()[..self.max_output_bytes])
                .trim_end_matches('\u{fffd}')
                .to_string();
            return (
                format!(
                    "{cut}\n\n... Output truncated at {} bytes.",
                    self.max_output_bytes
                ),
                true,
            );
        }
        (out, false)
    }

    /// `_execute`.
    pub fn execute_sync(
        &self,
        command: &str,
        timeout: Option<i64>,
    ) -> Result<ExecuteResponse, String> {
        if command.is_empty() {
            return Ok(ExecuteResponse {
                output: "Error: Command must be a non-empty string.".into(),
                exit_code: Some(1),
                truncated: false,
            });
        }
        let effective = timeout.unwrap_or(self.timeout);
        if effective <= 0 {
            return Err(format!(
                "ValueError: timeout must be positive, got {effective}"
            ));
        }
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c")
            .arg(command)
            .current_dir(&self.fs.cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if !self.inherit_env {
            cmd.env_clear();
        }
        cmd.envs(self.env.iter().map(|(k, v)| (k, v)));
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                return Ok(ExecuteResponse {
                    output: format!(
                        "Error executing command ({}): {e}",
                        std::any::type_name_of_val(&e)
                            .rsplit("::")
                            .next()
                            .unwrap_or("OSError")
                    ),
                    exit_code: Some(1),
                    truncated: false,
                });
            }
        };
        let mut so = child.stdout.take().expect("stdout");
        let mut se = child.stderr.take().expect("stderr");
        let t_out = std::thread::spawn(move || {
            let mut b = Vec::new();
            let _ = so.read_to_end(&mut b);
            b
        });
        let t_err = std::thread::spawn(move || {
            let mut b = Vec::new();
            let _ = se.read_to_end(&mut b);
            b
        });
        let deadline = Instant::now() + Duration::from_secs(effective as u64);
        let status = loop {
            if let Ok(Some(s)) = child.try_wait() {
                break Some(s);
            }
            if Instant::now() >= deadline {
                kill_command_group(child.id());
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let stdout = String::from_utf8_lossy(&t_out.join().unwrap_or_default()).into_owned();
        let stderr = String::from_utf8_lossy(&t_err.join().unwrap_or_default()).into_owned();
        let Some(status) = status else {
            let mut msg = if timeout.is_some() {
                format!(
                    "Error: Command timed out after {effective} seconds (custom timeout). The command may be stuck or require more time."
                )
            } else {
                format!(
                    "Error: Command timed out after {effective} seconds. For long-running commands, re-run using the timeout parameter."
                )
            };
            let mut truncated = false;
            if !stdout.is_empty() || !stderr.is_empty() {
                let (partial, t) = self.combine(&stdout, &stderr);
                truncated = t;
                msg = format!("{msg}\n\nOutput before the timeout:\n{partial}");
            }
            return Ok(ExecuteResponse {
                output: msg,
                exit_code: Some(124),
                truncated,
            });
        };
        let code = status.code().map(i64::from).unwrap_or_else(|| {
            #[cfg(unix)]
            {
                use std::os::unix::process::ExitStatusExt;
                -(status.signal().unwrap_or(0) as i64)
            }
            #[cfg(not(unix))]
            {
                -1
            }
        });
        let (mut output, truncated) = self.combine(&stdout, &stderr);
        if code != 0 {
            output = format!("{}\n\nExit code: {code}", output.trim_end());
        }
        Ok(ExecuteResponse {
            output,
            exit_code: Some(code),
            truncated,
        })
    }
}

/// Kill a timed-out command's process group (upstream's `start_new_session` cleanup). Signals
/// only a real, separate group led by the command: never pid 0/1, never our own group. Returns
/// whether a signal was sent.
pub fn kill_command_group(pid: u32) -> bool {
    #[cfg(unix)]
    {
        use nix::sys::signal::{Signal, killpg};
        use nix::unistd::{Pid, getpgid};
        if pid <= 1 || pid > i32::MAX as u32 {
            return false;
        }
        let p = Pid::from_raw(pid as i32);
        if getpgid(Some(p)).ok() != Some(p) || getpgid(None).ok() == Some(p) {
            return false;
        }
        killpg(p, Signal::SIGKILL).is_ok()
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        false
    }
}

impl Backend for LocalShellBackend {
    fn ls<'a>(&'a self, cx: &'a mut BackendCx, path: &'a str) -> Fut<'a, Result<LsResult, Fail>> {
        self.fs.ls(cx, path)
    }
    fn read<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        path: &'a str,
        offset: i64,
        limit: i64,
    ) -> Fut<'a, Result<ReadResult, Fail>> {
        self.fs.read(cx, path, offset, limit)
    }
    fn write<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        path: &'a str,
        content: &'a str,
    ) -> Fut<'a, WriteResult> {
        self.fs.write(cx, path, content)
    }
    fn edit<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        path: &'a str,
        old: &'a str,
        new: &'a str,
        replace_all: bool,
    ) -> Fut<'a, EditResult> {
        self.fs.edit(cx, path, old, new, replace_all)
    }
    fn delete<'a>(&'a self, cx: &'a mut BackendCx, path: &'a str) -> Fut<'a, DeleteResult> {
        self.fs.delete(cx, path)
    }
    fn grep<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        pattern: &'a str,
        path: Option<&'a str>,
        glob: Option<&'a str>,
        max_count: Option<usize>,
    ) -> Fut<'a, GrepResult> {
        self.fs.grep(cx, pattern, path, glob, max_count)
    }
    fn glob<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        pattern: &'a str,
        path: Option<&'a str>,
    ) -> Fut<'a, Result<GlobResult, Fail>> {
        self.fs.glob(cx, pattern, path)
    }
    fn download_files<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        paths: &'a [String],
    ) -> Fut<'a, Vec<DownloadResponse>> {
        self.fs.download_files(cx, paths)
    }
    fn upload_files<'a>(
        &'a self,
        cx: &'a mut BackendCx,
        files: &'a [(String, Vec<u8>)],
    ) -> Option<Fut<'a, Vec<UploadResponse>>> {
        self.fs.upload_files(cx, files)
    }
    fn real_path(&self, path: &str) -> Result<String, String> {
        self.fs.real_path(path)
    }
    fn supports_execution(&self) -> bool {
        true
    }
    fn execute<'a>(
        &'a self,
        command: &'a str,
        timeout: Option<i64>,
    ) -> Fut<'a, Result<ExecuteResponse, String>> {
        Box::pin(async move {
            let (c, t) = (command.to_string(), timeout);
            let me: &LocalShellBackend = self;
            // the command blocks: run it off the async workers
            tokio::task::block_in_place(|| me.execute_sync(&c, t))
        })
    }
    fn sandbox_id(&self) -> Option<String> {
        Some(self.id.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression (2026-11-23): the timeout path once ran `kill -KILL -<pid>`, which procps read as
    /// `kill -9 -1` and killed every process of the user. The kill must reach only the command.
    #[test]
    #[cfg(unix)]
    fn timeout_kill_spares_everything_but_the_command() {
        assert!(!kill_command_group(0));
        assert!(!kill_command_group(1));
        let own = nix::unistd::getpgid(None).unwrap().as_raw() as u32;
        assert!(!kill_command_group(own));
        assert!(!kill_command_group(std::process::id()));
        // a sibling in our own process group must survive a command timeout
        let mut sentinel = Command::new("/bin/sh")
            .arg("-c")
            .arg("sleep 30")
            .spawn()
            .unwrap();
        let dir = std::env::temp_dir().join(format!("ls-kill-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let b = LocalShellBackend::new(&dir, true);
        let r = b.execute_sync("echo start; sleep 5", Some(1)).unwrap();
        assert_eq!(r.exit_code, Some(124));
        assert!(r.output.contains("Output before the timeout:\nstart"));
        assert!(
            sentinel.try_wait().unwrap().is_none(),
            "sentinel was killed"
        );
        let _ = sentinel.kill();
        let _ = sentinel.wait();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
