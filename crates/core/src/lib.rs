//! kanok-core: retrieval and classic ML algorithms written from scratch in Rust.

pub mod bayes_opt;
pub mod cluster;
pub mod decomposition;
pub mod ensemble;
pub mod error;
pub mod gaussian_process;
pub mod lightgbm;
mod linalg;
pub mod linear_model;
pub mod manifold;
mod metric;
mod neighbors;
pub mod optim;
pub mod random_projection;
pub mod retrieval;
mod rng;
pub mod svm;
pub mod tree;
mod validate;
pub mod xgboost;

pub use error::KanokError;
pub use metric::Metric;
