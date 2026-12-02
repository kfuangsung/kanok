//! Ensembles of decision trees.
//!
//! | Model | Idea |
//! |---|---|
//! | [`RandomForestRegressor`], [`RandomForestClassifier`] | average many decorrelated trees (bagging) |
//! | [`GradientBoostingRegressor`], [`GradientBoostingClassifier`] | add small trees one by one, each correcting the last (boosting) |

mod forest;
mod gradient_boosting;

pub use forest::{Forest, MaxSamples, RandomForestClassifier, RandomForestRegressor};
pub use gradient_boosting::{
    GradientBoosting, GradientBoostingClassifier, GradientBoostingRegressor, Loss,
};
