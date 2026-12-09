use std::fs;
use std::process::Command;

use super::*;

struct LocalTransport;

impl SandboxTransport for LocalTransport {
    fn id(&self) -> String {
        "local-test".into()
    }

    fn execute<'a>(
        &'a self,
        command: &'a str,
        _timeout: Option<i64>,
    ) -> Fut<'a, Result<ExecuteResponse, String>> {
        Box::pin(async move {
            let output = Command::new("sh")
                .arg("-c")
                .arg(command)
                .output()
                .map_err(|error| error.to_string())?;
            let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
            text.push_str(&String::from_utf8_lossy(&output.stderr));
            Ok(ExecuteResponse {
                output: text,
                exit_code: output.status.code().map(i64::from),
                truncated: false,
            })
        })
    }

    fn upload_files<'a>(
        &'a self,
        files: &'a [(String, Vec<u8>)],
    ) -> Fut<'a, Result<Vec<UploadResponse>, String>> {
        Box::pin(async move {
            Ok(files
                .iter()
                .map(|(path, content)| UploadResponse {
                    path: path.clone(),
                    error: fs::write(path, content)
                        .err()
                        .map(|error| error.to_string()),
                })
                .collect())
        })
    }

    fn download_files<'a>(
        &'a self,
        paths: &'a [String],
    ) -> Fut<'a, Result<Vec<DownloadResponse>, String>> {
        Box::pin(async move {
            Ok(paths
                .iter()
                .map(|path| match fs::read(path) {
                    Ok(content) => DownloadResponse {
                        path: path.clone(),
                        content: Some(content),
                        ..Default::default()
                    },
                    Err(error) => DownloadResponse {
                        path: path.clone(),
                        error: Some(error.to_string()),
                        ..Default::default()
                    },
                })
                .collect())
        })
    }
}

#[tokio::test]
async fn remote_file_roundtrip_and_pagination() {
    let root = std::env::temp_dir().join(format!("quantum-sandbox-{}", uuid::Uuid::new_v4()));
    let path = root.join("nested/a'b$(printf injected).txt");
    let path_str = path.to_str().unwrap();
    let backend = SandboxBackend::new(Arc::new(LocalTransport));
    let mut cx = BackendCx::default();

    let write = backend.write(&mut cx, path_str, "α\r\nβ\r\nγ\r\n").await;
    assert_eq!(write.path.as_deref(), Some(path_str));
    assert!(write.error.is_none(), "{:?}", write.error);

    let listed = backend
        .ls(&mut cx, root.join("nested").to_str().unwrap())
        .await
        .unwrap();
    assert_eq!(listed.entries.as_ref().unwrap()[0].path, path_str);

    let page = backend.read(&mut cx, path_str, 1, 1).await.unwrap();
    assert_eq!(page.content.as_deref(), Some("β"));
    assert_eq!(
        (page.start_line, page.end_line, page.next_offset),
        (Some(2), Some(2), Some(2))
    );
    assert_eq!(page.total_lines, Some(3));

    let image_path = root.join("nested/ascii.png");
    fs::write(&image_path, b"abc").unwrap();
    let image = backend
        .read(&mut cx, image_path.to_str().unwrap(), 0, 1)
        .await
        .unwrap();
    assert_eq!(image.encoding.as_deref(), Some("base64"));
    assert_eq!(image.content.as_deref(), Some("YWJj"));

    let edited = backend.edit(&mut cx, path_str, "α\nβ", "A\nB", false).await;
    assert_eq!(edited.occurrences, Some(1));
    assert_eq!(fs::read_to_string(&path).unwrap(), "A\r\nB\r\nγ\r\n");

    fs::write(&path, "one one").unwrap();
    assert!(
        backend
            .edit(&mut cx, path_str, "one", "two", false)
            .await
            .error
            .unwrap()
            .contains("multiple times")
    );
    assert_eq!(
        backend
            .edit(&mut cx, path_str, "one", "two", true)
            .await
            .occurrences,
        Some(2)
    );
    assert_eq!(fs::read_to_string(&path).unwrap(), "two two");

    let large = "x".repeat(50_001);
    fs::write(&path, &large).unwrap();
    assert_eq!(
        backend
            .edit(&mut cx, path_str, &large, "short", false)
            .await
            .occurrences,
        Some(1)
    );
    assert_eq!(fs::read_to_string(&path).unwrap(), "short");

    let missing_path = format!("{path_str}.missing");
    let missing = backend.read(&mut cx, &missing_path, 0, 1).await.unwrap();
    assert_eq!(
        missing.error.as_deref(),
        Some(format!("File '{missing_path}': file_not_found").as_str())
    );

    let deleted = backend.delete(&mut cx, path_str).await;
    assert_eq!(deleted.path.as_deref(), Some(path_str));
    assert_eq!(
        backend.delete(&mut cx, path_str).await.error.as_deref(),
        Some(format!("Error: '{path_str}' not found").as_str())
    );

    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn remote_glob_matches_nested_files_and_rejects_traversal() {
    let root = std::env::temp_dir().join(format!("quantum-glob-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(root.join("src/.hidden")).unwrap();
    fs::write(root.join("src/main.py"), "print(1)").unwrap();
    fs::write(root.join("src/.hidden/inside.py"), "print(2)").unwrap();
    fs::write(root.join("src/other.rs"), "fn main() {}").unwrap();
    let backend = SandboxBackend::new(Arc::new(LocalTransport));
    let mut cx = BackendCx::default();
    let root_str = root.to_str().unwrap();

    let found = backend.glob(&mut cx, "*.py", Some(root_str)).await.unwrap();
    assert!(found.error.is_none(), "{:?}", found.error);
    let paths = found
        .matches
        .into_iter()
        .map(|item| item.path)
        .collect::<Vec<_>>();
    assert_eq!(
        paths,
        vec![
            root.join("src/.hidden/inside.py")
                .to_string_lossy()
                .into_owned(),
            root.join("src/main.py").to_string_lossy().into_owned()
        ]
    );

    let anchored = backend
        .glob(&mut cx, "/src/*.{py,rs}", Some(root_str))
        .await
        .unwrap();
    assert_eq!(anchored.matches.len(), 2);
    assert!(!anchored.truncated);

    let traversal = backend
        .glob(&mut cx, "../*.py", Some(root_str))
        .await
        .unwrap();
    assert_eq!(
        traversal.error.as_deref(),
        Some(format!("Path '{root_str}': invalid_pattern").as_str())
    );

    let missing_root = format!("{root_str}/missing");
    let missing = backend
        .glob(&mut cx, "*.py", Some(&missing_root))
        .await
        .unwrap();
    assert!(missing.error.unwrap().contains("path_not_found"));

    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn remote_grep_is_literal_scoped_and_reports_caps() {
    let root = std::env::temp_dir().join(format!("quantum-grep-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(root.join("src/nested")).unwrap();
    fs::create_dir_all(root.join(".git")).unwrap();
    fs::write(root.join("src/one.py"), "before\nneedle.*\n").unwrap();
    fs::write(root.join("src/nested/two.py"), "needle.*\n").unwrap();
    fs::write(root.join(".git/config"), "needle.*\n").unwrap();
    let backend = SandboxBackend::new(Arc::new(LocalTransport));
    let mut cx = BackendCx::default();
    let root_str = root.to_str().unwrap();

    let found = backend
        .grep(&mut cx, "needle.*", Some(root_str), None, None)
        .await;
    assert!(found.error.is_none(), "{:?}", found.error);
    assert_eq!(found.matches.len(), 2);
    assert!(found.matches.iter().all(|item| item.text == "needle.*"));
    assert!(found.matches.iter().any(|item| item.line == 2));

    let capped = backend
        .grep(&mut cx, "needle.*", Some(root_str), None, Some(1))
        .await;
    assert_eq!(capped.matches.len(), 1);
    assert!(capped.truncated);

    let filtered = backend
        .grep(
            &mut cx,
            "needle.*",
            Some(root_str),
            Some("src/**/*.py"),
            None,
        )
        .await;
    assert!(filtered.error.is_none(), "{:?}", filtered.error);
    assert_eq!(filtered.matches.len(), 2);
    assert!(
        filtered
            .matches
            .iter()
            .any(|item| item.path.ends_with("src/nested/two.py"))
    );

    let traversal = backend
        .grep(&mut cx, "needle.*", Some(root_str), Some("../*.py"), None)
        .await;
    assert!(
        traversal
            .error
            .unwrap()
            .contains("glob contains path traversal")
    );

    let git = root.join(".git");
    let explicit = backend
        .grep(&mut cx, "needle.*", Some(git.to_str().unwrap()), None, None)
        .await;
    assert_eq!(explicit.matches.len(), 1);

    fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
#[tokio::test]
async fn remote_search_does_not_follow_symlinks_outside_root() {
    use std::os::unix::fs::symlink;

    let root = std::env::temp_dir().join(format!("quantum-search-{}", uuid::Uuid::new_v4()));
    let outside = std::env::temp_dir().join(format!("quantum-outside-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(&outside, "secret needle").unwrap();
    symlink(&outside, root.join("src/escape.py")).unwrap();
    let backend = SandboxBackend::new(Arc::new(LocalTransport));
    let mut cx = BackendCx::default();
    let root_str = root.to_str().unwrap();

    let globbed = backend
        .glob(&mut cx, "src/*.py", Some(root_str))
        .await
        .unwrap();
    assert!(globbed.error.is_none(), "{:?}", globbed.error);
    assert!(globbed.matches.is_empty());

    let grepped = backend
        .grep(
            &mut cx,
            "secret needle",
            Some(root_str),
            Some("src/*.py"),
            None,
        )
        .await;
    assert!(grepped.error.is_none(), "{:?}", grepped.error);
    assert!(grepped.matches.is_empty());

    fs::remove_dir_all(root).unwrap();
    fs::remove_file(outside).unwrap();
}
