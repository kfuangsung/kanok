//! kanok-core: retrieval and classic ML algorithms written from scratch in Rust.

pub mod error;
mod linalg;
pub mod linear_model;
pub mod optim;
pub mod retrieval;

pub use error::KanokError;
