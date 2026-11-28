use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("io error on {}: {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid safetensors header: {0}")]
    Header(String),
    #[error("missing tensor `{0}` in artifact")]
    MissingTensor(String),
    #[error("tensor `{0}` has unexpected dtype {1}")]
    UnexpectedDtype(String, String),
    #[error("tensor `{0}` has unexpected shape {1:?}")]
    UnexpectedShape(String, Vec<usize>),
    #[error("zstd error: {0}")]
    Zstd(#[from] std::io::Error),
    #[error("{0}")]
    InvalidFormat(String),
    #[error("decode error: {0}")]
    Decode(String),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;
