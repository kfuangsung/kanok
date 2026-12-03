/// Whether to run a GPU test. Without a GPU the test is skipped, unless
/// `KANOK_GPU_REQUIRED=1` says that there must be one.
pub fn gpu() -> bool {
    let available = kanok_gpu::is_available();
    if !available && std::env::var_os("KANOK_GPU_REQUIRED").is_some() {
        panic!("KANOK_GPU_REQUIRED is set, but no GPU is usable");
    }
    if !available {
        eprintln!("skipped: no usable GPU");
    }
    available
}
