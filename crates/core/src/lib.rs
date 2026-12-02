//! kanok-core: retrieval and classic ML algorithms written from scratch in Rust.

pub mod cluster;
pub mod decomposition;
pub mod ensemble;
pub mod error;
mod linalg;
pub mod linear_model;
pub mod optim;
pub mod random_projection;
pub mod retrieval;
mod rng;
pub mod svm;
pub mod tree;
mod validate;

pub use error::KanokError;
