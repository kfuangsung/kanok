//! Losses, their gradients and the starting scores, computed as LightGBM computes them: scores in
//! double precision, gradients rounded to single.

use rayon::prelude::*;

use super::split::EPSILON;
use crate::xgboost::objective::GradPair;

/// The loss being minimized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Objective {
    /// Squared error (`objective="regression"`).
    Regression,
    /// Log loss with two classes (`objective="binary"`, one tree per round).
    Binary,
    /// Log loss with `K > 2` classes (`objective="multiclass"`, `K` trees per round).
    Multiclass(usize),
}

/// Rows whose gradients one task computes.
const CHUNK: usize = 4096;

impl Objective {
    /// Trees per round.
    pub fn columns(self) -> usize {
        match self {
            Self::Multiclass(k) => k,
            _ => 1,
        }
    }

    /// The score each column starts from (LightGBM's `BoostFromScore`), and whether the column
    /// gets trees at all (a class with no rows, or all of them, doesn't).
    pub(super) fn init(self, y: &[f32], w: Option<&[f32]>) -> (Vec<f64>, Vec<bool>) {
        let total: f64 = match w {
            Some(w) => w.iter().map(|&w| f64::from(w)).sum(),
            None => y.len() as f64,
        };
        let weighted = |of: &dyn Fn(f32) -> f64| -> f64 {
            match w {
                Some(w) => y.iter().zip(w).map(|(&y, &w)| of(y) * f64::from(w)).sum(),
                None => y.iter().map(|&y| of(y)).sum(),
            }
        };
        match self {
            Self::Regression => (vec![weighted(&f64::from) / total], vec![true]),
            Self::Binary => {
                let positive = weighted(&|y| f64::from(u8::from(y > 0.)));
                let pavg = (positive / total).clamp(EPSILON, 1. - EPSILON);
                let both = y.iter().any(|&y| y > 0.) && y.iter().any(|&y| y <= 0.);
                (vec![(pavg / (1. - pavg)).ln()], vec![both])
            }
            Self::Multiclass(k) => {
                let mut share = vec![0f64; k];
                match w {
                    Some(w) => y
                        .iter()
                        .zip(w)
                        .for_each(|(&y, &w)| share[y as usize] += f64::from(w)),
                    None => y.iter().for_each(|&y| share[y as usize] += 1.),
                }
                share.iter_mut().for_each(|s| *s /= total);
                let train = share
                    .iter()
                    .map(|s| s.abs() > EPSILON && s.abs() < 1. - EPSILON)
                    .collect();
                (share.iter().map(|s| s.max(EPSILON).ln()).collect(), train)
            }
        }
    }

    /// Gradients of every row and column from the scores (`rows × columns`); `out[c][i]`.
    pub(super) fn gradients(
        self,
        scores: &[f64],
        y: &[f32],
        w: Option<&[f32]>,
        out: &mut [Vec<GradPair>],
    ) {
        let columns = self.columns();
        let weight = |i: usize| w.map(|w| w[i]);
        match self {
            Self::Regression => out[0]
                .par_iter_mut()
                .with_min_len(CHUNK)
                .enumerate()
                .for_each(|(i, g)| {
                    let diff = (scores[i] - f64::from(y[i])) as f32;
                    *g = match weight(i) {
                        Some(w) => [diff * w, w],
                        None => [diff, 1.],
                    };
                }),
            Self::Binary => out[0]
                .par_iter_mut()
                .with_min_len(CHUNK)
                .enumerate()
                .for_each(|(i, g)| {
                    let label = if y[i] > 0. { 1. } else { -1. };
                    let response = -label / (1. + (label * scores[i]).exp());
                    let abs = response.abs();
                    let w = weight(i).map_or(1., f64::from);
                    *g = [(response * w) as f32, (abs * (1. - abs) * w) as f32];
                }),
            Self::Multiclass(k) => {
                let factor = k as f64 / (k as f64 - 1.);
                // The rows of each block, in every class's column.
                let mut blocks: Vec<Vec<&mut [GradPair]>> = Vec::new();
                for column in out.iter_mut() {
                    for (b, part) in column.chunks_mut(CHUNK).enumerate() {
                        if b == blocks.len() {
                            blocks.push(Vec::with_capacity(k));
                        }
                        blocks[b].push(part);
                    }
                }
                blocks
                    .into_par_iter()
                    .enumerate()
                    .for_each(|(b, mut parts)| {
                        let mut p = vec![0.; k];
                        for j in 0..parts[0].len() {
                            let i = b * CHUNK + j;
                            p.copy_from_slice(&scores[i * columns..(i + 1) * columns]);
                            softmax(&mut p);
                            let w = weight(i).map(f64::from);
                            for (c, (&p, part)) in p.iter().zip(parts.iter_mut()).enumerate() {
                                let g = if y[i] as usize == c { p - 1. } else { p };
                                let h = factor * p * (1. - p);
                                part[j] = match w {
                                    Some(w) => [(g * w) as f32, (h * w) as f32],
                                    None => [g as f32, h as f32],
                                };
                            }
                        }
                    });
            }
        }
    }

    /// The evaluation metric LightGBM reports for the objective: mean squared error
    /// (`l2`), `binary_logloss` or `multi_logloss`.
    pub(super) fn loss(self, scores: &[f64], y: &[f32]) -> f64 {
        let columns = self.columns();
        let floor = -EPSILON.ln();
        let total: f64 = (0..y.len())
            .into_par_iter()
            .with_min_len(CHUNK)
            .map(|i| match self {
                Self::Regression => {
                    let d = scores[i] - f64::from(y[i]);
                    d * d
                }
                Self::Binary => {
                    let p = 1. / (1. + (-scores[i]).exp());
                    let q = if y[i] > 0. { p } else { 1. - p };
                    if q > EPSILON { -q.ln() } else { floor }
                }
                Self::Multiclass(_) => {
                    let mut p = scores[i * columns..(i + 1) * columns].to_vec();
                    softmax(&mut p);
                    let q = p[y[i] as usize];
                    if q > EPSILON { -q.ln() } else { floor }
                }
            })
            .sum();
        total / y.len() as f64
    }

    /// Scores to predictions, row by row: unchanged, a probability, or class probabilities.
    pub(super) fn transform(self, scores: &mut [f64]) {
        match self {
            Self::Regression => {}
            Self::Binary => scores
                .par_iter_mut()
                .with_min_len(CHUNK)
                .for_each(|s| *s = 1. / (1. + (-*s).exp())),
            Self::Multiclass(k) => scores
                .par_chunks_mut(k)
                .with_min_len(CHUNK)
                .for_each(softmax),
        }
    }
}

fn softmax(p: &mut [f64]) {
    let max = p.iter().fold(p[0], |m, &v| m.max(v));
    let mut sum = 0.;
    for v in p.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    p.iter_mut().for_each(|v| *v /= sum);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starting_scores() {
        let y = [0., 1., 1., 3.];
        let (init, train) = Objective::Regression.init(&y, None);
        assert_eq!((init, train), (vec![1.25], vec![true]));
        let (init, _) = Objective::Binary.init(&[0., 1., 1., 1.], None);
        assert!((init[0] - 3f64.ln()).abs() < 1e-12);
        let (init, train) = Objective::Multiclass(3).init(&[0., 0., 2., 2.], None);
        assert!((init[0] - 0.5f64.ln()).abs() < 1e-12);
        assert_eq!(train, vec![true, false, true]);
    }

    #[test]
    fn multiclass_gradients_sum_to_zero() {
        let scores = [0.1, -0.3, 0.7, 0.0, 0.0, 0.0];
        let mut out = vec![vec![[0.; 2]; 2]; 3];
        Objective::Multiclass(3).gradients(&scores, &[2., 0.], None, &mut out);
        for i in 0..2 {
            let s: f32 = out.iter().map(|c| c[i][0]).sum();
            assert!(s.abs() < 1e-6);
        }
        assert!(out[2][0][0] < 0. && out[0][1][0] < 0.);
    }
}
