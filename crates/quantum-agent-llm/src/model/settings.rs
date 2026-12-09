//! Settings every wire client takes in the same form: where the key comes from and when to
//! stream.

use std::path::PathBuf;

/// Where the API key comes from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ApiKey {
    /// A file holding the key (surrounding whitespace is trimmed).
    File(PathBuf),
    /// An environment variable.
    Env(String),
    /// No key (local servers).
    #[default]
    None,
}

/// A key that could not be read. Neither case carries the key itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeyError {
    /// The key file could not be read.
    Unreadable {
        /// The file.
        path: PathBuf,
        /// The I/O error kind.
        kind: String,
    },
    /// The environment variable is unset or empty.
    EnvMissing(String),
}

impl ApiKey {
    /// The key, trimmed; `None` for [`ApiKey::None`].
    pub fn read(&self) -> Result<Option<String>, KeyError> {
        match self {
            ApiKey::None => Ok(None),
            ApiKey::File(p) => std::fs::read_to_string(p)
                .map(|s| Some(s.trim().to_string()))
                .map_err(|e| KeyError::Unreadable {
                    path: p.clone(),
                    kind: e.kind().to_string(),
                }),
            ApiKey::Env(v) => std::env::var(v)
                .ok()
                .filter(|k| !k.is_empty())
                .map(Some)
                .ok_or_else(|| KeyError::EnvMissing(v.clone())),
        }
    }
}

/// When to use the streaming endpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Streaming {
    /// Stream when the run streams `messages` (LangChain's `_should_stream` with a stream handler).
    #[default]
    Auto,
    /// Always stream.
    Always,
    /// Never stream.
    Never,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_file_is_trimmed_and_a_missing_one_names_the_path_only() {
        let dir = std::env::temp_dir().join(format!("qa-key-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("key");
        std::fs::write(&f, "  sk-test\n").unwrap();
        assert_eq!(ApiKey::File(f.clone()).read(), Ok(Some("sk-test".into())));
        std::fs::remove_dir_all(&dir).unwrap();
        let Err(KeyError::Unreadable { path, kind }) = ApiKey::File(f.clone()).read() else {
            panic!()
        };
        assert_eq!((path, kind.as_str()), (f, "entity not found"));
        assert_eq!(
            ApiKey::Env("QA_SURELY_UNSET_KEY_VAR".into()).read(),
            Err(KeyError::EnvMissing("QA_SURELY_UNSET_KEY_VAR".into()))
        );
        assert_eq!(ApiKey::None.read(), Ok(None));
    }
}
