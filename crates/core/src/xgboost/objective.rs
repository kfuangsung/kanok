//! Losses and their gradients, in single precision as XGBoost computes them.

use rayon::prelude::*;

/// First and second derivative of the loss for one row.
pub(super) type GradPair = [f32; 2];

/// The loss being minimized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Objective {
    /// Squared error (regression).
    SquaredError,
    /// Log loss with two classes (one tree per round).
    Logistic,
    /// Log loss with `K > 2` classes (`K` trees per round).
    Softmax(usize),
}

/// Below this many rows, gradients are computed on one thread.
const CHUNK: usize = 4096;
/// XGBoost's smallest second derivative and probability.
const MIN_HESSIAN: f32 = 1e-16;
const MIN_PROBABILITY: f32 = 1e-6;

impl Objective {
    /// Trees per round.
    pub(super) fn columns(self) -> usize {
        match self {
            Self::Softmax(k) => k,
            _ => 1,
        }
    }

    /// The constant the model starts from, one per column.
    pub(super) fn base_margin(self, y: &[f32], w: Option<&[f32]>) -> Vec<f32> {
        let total: f64 = match w {
            Some(w) => w.iter().map(|w| f64::from(*w)).sum(),
            None => y.len() as f64,
        };
        // The weighted share of rows, or sum of targets, that `value` gives.
        let mean = |value: &dyn Fn(f32) -> f64| -> f64 {
            let sum: f64 = match w {
                Some(w) => y
                    .iter()
                    .zip(w)
                    .map(|(y, w)| value(*y) * f64::from(*w))
                    .sum(),
                None => y.iter().map(|y| value(*y)).sum(),
            };
            sum / total
        };
        match self {
            Self::SquaredError => vec![mean(&f64::from) as f32],
            Self::Logistic => {
                let p = (mean(&f64::from) as f32).clamp(MIN_PROBABILITY, 1. - MIN_PROBABILITY);
                vec![-(1. / p - 1.).ln()]
            }
            Self::Softmax(k) => {
                let logs: Vec<f32> = (0..k)
                    .map(|c| mean(&|y| f64::from(u8::from(y as usize == c))) as f32)
                    .map(|p| p.max(MIN_PROBABILITY).ln())
                    .collect();
                let center = logs.iter().sum::<f32>() / k as f32;
                logs.iter().map(|l| l - center).collect()
            }
        }
    }

    /// The margin that gives the prediction `base` (a probability for two classes).
    pub(super) fn to_margin(self, base: f32) -> f32 {
        match self {
            Self::Logistic => -(1. / base - 1.).ln(),
            _ => base,
        }
    }

    /// Root mean squared error, or mean log loss.
    pub(super) fn loss(self, margin: &[f32], y: &[f32]) -> f64 {
        const TINY: f64 = 1e-16;
        let n = y.len() as f64;
        let mut p = margin.to_vec();
        self.transform(&mut p);
        match self {
            Self::SquaredError => {
                let sum: f64 = p.iter().zip(y).map(|(p, y)| f64::from(p - y).powi(2)).sum();
                (sum / n).sqrt()
            }
            Self::Logistic => {
                let one = |(p, y): (&f32, &f32)| {
                    let p = f64::from(if *y > 0.5 { *p } else { 1. - p });
                    -p.max(TINY).ln()
                };
                p.iter().zip(y).map(one).sum::<f64>() / n
            }
            Self::Softmax(k) => {
                let one = |(p, y): (&[f32], &f32)| -f64::from(p[*y as usize]).max(TINY).ln();
                p.chunks(k).zip(y).map(one).sum::<f64>() / n
            }
        }
    }

    /// Gradients at `margin` (`rows × columns`), one vector per column.
    pub(super) fn gradients(
        self,
        margin: &[f32],
        y: &[f32],
        w: Option<&[f32]>,
        out: &mut [Vec<GradPair>],
    ) {
        let weight = |i: usize| w.map_or(1., |w| w[i]);
        let single = |out: &mut Vec<GradPair>, f: &(dyn Fn(f32, f32) -> GradPair + Sync)| {
            out.par_chunks_mut(CHUNK).enumerate().for_each(|(c, out)| {
                for (i, o) in (c * CHUNK..).zip(out) {
                    let ([g, h], w) = (f(margin[i], y[i]), weight(i));
                    *o = [g * w, h * w];
                }
            });
        };
        match self {
            Self::SquaredError => single(&mut out[0], &|m, y| [m - y, 1.]),
            Self::Logistic => single(&mut out[0], &|m, y| {
                let p = sigmoid(m);
                [p - y, (p * (1. - p)).max(MIN_HESSIAN)]
            }),
            Self::Softmax(k) => {
                // A block of rows of every class: each row's exponentials are computed once.
                let mut classes: Vec<_> = out.iter_mut().map(|o| o.chunks_mut(CHUNK)).collect();
                let blocks: Vec<Vec<&mut [GradPair]>> = (0..y.len().div_ceil(CHUNK))
                    .map(|_| classes.iter_mut().filter_map(Iterator::next).collect())
                    .collect();
                let each = |(b, mut out): (usize, Vec<&mut [GradPair]>)| {
                    let mut p = vec![0f32; k];
                    for j in 0..out[0].len() {
                        let i = b * CHUNK + j;
                        let row = &margin[i * k..(i + 1) * k];
                        let top = row.iter().copied().fold(0f32, f32::max);
                        let mut sum = 0f64;
                        for (p, m) in p.iter_mut().zip(row) {
                            *p = (m - top).exp();
                            sum += f64::from(*p);
                        }
                        let (w, label) = (weight(i), y[i] as usize);
                        for (c, (out, p)) in out.iter_mut().zip(&p).enumerate() {
                            let p = p / sum as f32;
                            let h = (2. * p * (1. - p) * w).max(MIN_HESSIAN);
                            let target = f32::from(u8::from(label == c));
                            out[j] = [(p - target) * w, h];
                        }
                    }
                };
                blocks.into_par_iter().enumerate().for_each(each);
            }
        }
    }

    /// Margins to probabilities, in place (`rows × columns`).
    pub(super) fn transform(self, margin: &mut [f32]) {
        match self {
            Self::SquaredError => {}
            Self::Logistic => margin
                .par_iter_mut()
                .with_min_len(CHUNK)
                .for_each(|m| *m = sigmoid(*m)),
            Self::Softmax(k) => margin
                .par_chunks_mut(k)
                .with_min_len(CHUNK)
                .for_each(|row| {
                    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0f64;
                    for m in row.iter_mut() {
                        *m = (*m - top).exp();
                        sum += f64::from(*m);
                    }
                    for m in row.iter_mut() {
                        *m /= sum as f32;
                    }
                }),
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1. / ((-x).min(88.7).exp() + 1.)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn grad(o: Objective, margin: &[f32], y: &[f32], w: Option<&[f32]>) -> Vec<Vec<GradPair>> {
        let mut out = vec![vec![[0.; 2]; y.len()]; o.columns()];
        o.gradients(margin, y, w, &mut out);
        out
    }

    #[test]
    fn squared_error() {
        let o = Objective::SquaredError;
        assert_eq!(o.base_margin(&[1., 2., 6.], None), vec![3.]);
        assert_eq!(
            o.base_margin(&[1., 2., 6.], Some(&[1., 2., 1.])),
            vec![2.75]
        );
        let g = grad(o, &[3., 3.], &[1., 6.], Some(&[1., 2.]));
        assert_eq!(g, vec![vec![[2., 1.], [-6., 2.]]]);
    }

    #[test]
    fn logistic() {
        let o = Objective::Logistic;
        let b = o.base_margin(&[1., 0., 0., 0.], None);
        assert_abs_diff_eq!(b[0], (0.25f32 / 0.75).ln(), epsilon = 1e-6);
        let g = grad(o, &[b[0]; 2], &[1., 0.], None);
        assert_abs_diff_eq!(g[0][0][0], -0.75, epsilon = 1e-6);
        assert_abs_diff_eq!(g[0][1][0], 0.25, epsilon = 1e-6);
        assert_abs_diff_eq!(g[0][1][1], 0.1875, epsilon = 1e-6);
        // One class only: finite, as in XGBoost.
        assert!(o.base_margin(&[1., 1.], None)[0].is_finite());
    }

    #[test]
    fn softmax_matches_xgboost() {
        let o = Objective::Softmax(3);
        let b = o.base_margin(&[0., 0., 0., 1., 1., 1., 2., 2.], None);
        // `base_score` of XGBoost 3.4.1 on these labels.
        for (b, r) in b.iter().zip([0.13515455, 0.13515455, -0.2703092]) {
            assert_abs_diff_eq!(*b, r, epsilon = 1e-6);
        }
        let g = grad(o, &b, &[2.], None);
        let p = [0.375, 0.375, 0.25];
        for k in 0..3 {
            let target = f32::from(u8::from(k == 2));
            assert_abs_diff_eq!(g[k][0][0], p[k] - target, epsilon = 1e-6);
            assert_abs_diff_eq!(g[k][0][1], 2. * p[k] * (1. - p[k]), epsilon = 1e-6);
        }
        let mut m = b.clone();
        o.transform(&mut m);
        assert_abs_diff_eq!(m.iter().sum::<f32>(), 1., epsilon = 1e-6);
    }

    #[test]
    fn extreme_margins_stay_finite() {
        for o in [Objective::Logistic, Objective::Softmax(2)] {
            let k = o.columns();
            let g = grad(o, &[500., -500.][..k], &[0.], None);
            assert!(g.iter().all(|g| g[0][0].is_finite() && g[0][1] > 0.));
        }
    }
}
