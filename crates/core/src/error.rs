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

    /// Input data that a model cannot use (wrong shape, empty, NaN or infinite values).
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// A factorization failed (e.g. a matrix that should be positive definite is not).
    #[error("numerical error: {0}")]
    Numerical(String),
}
