//! `fs-agent --root <dir> [--thread ID] [--db PATH] "<question>"`
//!
//! Answers a question about the files under `--root` (read-only). The answer streams to stdout;
//! the thread id and the tools called go to stderr. `--thread` continues a conversation kept in
//! `--db` (default `~/.fs-agent/threads.sqlite`). Model: `FS_AGENT_BASE_URL`, `FS_AGENT_MODEL`
//! and `FS_AGENT_KEY_FILE` (a file holding the API key).

use std::path::PathBuf;
use std::process::ExitCode;

use quantum_agent_harness::prelude::Fail;

const USAGE: &str = "usage: fs-agent [-h] --root ROOT [--thread THREAD] [--db DB] question";

fn parse(mut args: impl Iterator<Item = String>) -> Result<fs_agent::Ask, String> {
    let (mut root, mut thread, mut db, mut question) = (None, None, None, None);
    let mut options = true;
    while let Some(a) = args.next() {
        if options && a == "--" {
            options = false;
            continue;
        }
        if !options {
            if question.is_some() {
                return Err(format!("unrecognized arguments: {a}"));
            }
            question = Some(a);
            continue;
        }
        let (flag, inline) = match a.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f.to_string(), Some(v.to_string())),
            _ => (a.clone(), None),
        };
        let slot = match flag.as_str() {
            "--root" => &mut root,
            "--thread" => &mut thread,
            "--db" => &mut db,
            "-h" | "--help" => return Err(String::new()),
            _ if a.starts_with('-') && a.len() > 1 => {
                return Err(format!("unrecognized arguments: {a}"));
            }
            _ if question.is_none() => {
                question = Some(a);
                continue;
            }
            _ => return Err(format!("unrecognized arguments: {a}")),
        };
        *slot = Some(
            inline
                .or_else(|| args.next())
                .ok_or(format!("argument {flag}: expected one argument"))?,
        );
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default();
    Ok(fs_agent::Ask {
        root: root
            .ok_or("the following arguments are required: --root")?
            .into(),
        thread,
        db: db.map_or_else(
            || home.join(".fs-agent").join("threads.sqlite"),
            PathBuf::from,
        ),
        question: question.ok_or("the following arguments are required: question")?,
    })
}

#[tokio::main]
async fn main() -> ExitCode {
    let ask = match parse(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) if e.is_empty() => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("{USAGE}\nfs-agent: error: {e}");
            return ExitCode::from(2);
        }
    };
    match fs_agent::run(
        fs_agent::model_from_env,
        &ask,
        &mut std::io::stdout(),
        &mut std::io::stderr(),
    )
    .await
    {
        Ok(()) => ExitCode::SUCCESS,
        Err(Fail::Py("SystemExit", m)) => {
            eprintln!("{m}");
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    fn parse(args: &[&str]) -> Result<fs_agent::Ask, String> {
        super::parse(args.iter().map(|a| a.to_string()))
    }

    #[test]
    fn double_dash_ends_options_as_argparse_does() {
        let ask = parse(&["--root", "r", "--", "-x"]).unwrap();
        assert_eq!(ask.question, "-x");
        assert_eq!(
            parse(&["--root", "r", "q", "--", "more"]).err().unwrap(),
            "unrecognized arguments: more"
        );
        assert!(parse(&["--root", "r", "-x"]).is_err());
    }
}
