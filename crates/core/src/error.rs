use thiserror::Error;

/// Errors returned by kanok-core.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum KanokError {
    /// A vector's length does not match the index dimension.
    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },

    /// A parameter is outside its valid range.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
}
