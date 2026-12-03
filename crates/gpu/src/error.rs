/// What can go wrong on the way to the GPU and back.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GpuError {
    /// The input's shape or values can't be used.
    #[error("{0}")]
    InvalidInput(String),
    /// No usable GPU, out of GPU memory, or a kernel that failed to compile or run.
    #[error("GPU: {0}")]
    Device(String),
}

impl GpuError {
    pub(crate) fn device(error: impl std::fmt::Display) -> Self {
        Self::Device(error.to_string())
    }
}
