//! Ensembles of decision trees.
//!
//! | Model | Idea |
//! |---|---|
//! | [`RandomForestRegressor`], [`RandomForestClassifier`] | average many decorrelated trees (bagging) |

mod forest;

pub use forest::{Forest, MaxSamples, RandomForestClassifier, RandomForestRegressor};
