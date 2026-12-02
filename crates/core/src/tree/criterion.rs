//! Split criteria: how impure a node is, and how much a split helps.
//!
//! A criterion keeps running weighted statistics of a node's samples split at
//! a position `pos` of the current order: `order[..pos]` is the left child,
//! `order[pos..]` the right. The splitter moves `pos` forward through the
//! sorted samples and asks for [`Criterion::proxy_improvement`] at each
//! candidate, so updates must be cheap: O(moved samples), not O(node).
//!
//! The formulas, including the order of floating-point operations, follow
//! scikit-learn's `_criterion.pyx`, so that near-tied splits round the same way.

/// What a split criterion must provide to the splitter.
///
/// `Clone` so each thread evaluating features in parallel gets its own copy;
/// `Send + Sync` so the copies can move between rayon threads.
pub(crate) trait Criterion: Clone + Send + Sync {
    /// Number of values stored per node: 1 for regression, one per class.
    fn n_outputs(&self) -> usize;
    /// Computes the totals of the node holding `samples`, with everything on the right.
    fn init(&mut self, samples: &[u32]);
    /// Moves every sample back to the right child (`pos = 0`).
    fn reset(&mut self);
    /// Moves `order[pos..new_pos]` to the left child.
    fn update(&mut self, order: &[u32], new_pos: usize);
    /// A quantity that orders splits like the impurity decrease, cheaper to compute.
    fn proxy_improvement(&self) -> f64;
    /// Impurity of the whole node.
    fn node_impurity(&self) -> f64;
    /// Impurities of the left and right children at the current `pos`.
    fn children_impurity(&self, order: &[u32]) -> (f64, f64);
    /// The node's prediction: the mean target, or the class proportions.
    fn node_value(&self, out: &mut [f64]);
    fn weighted_n_node(&self) -> f64;
    fn weighted_n_left(&self) -> f64;
    fn weighted_n_right(&self) -> f64;
}

/// Impurity measure for classification trees.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClassCriterion {
    /// Gini impurity `1 − Σ pₖ²` (scikit-learn's default).
    #[default]
    Gini,
    /// Shannon entropy `−Σ pₖ log₂ pₖ` (scikit-learn's `"entropy"` / `"log_loss"`).
    Entropy,
}

/// Weighted class counts of a node, for Gini or entropy.
#[derive(Debug, Clone)]
pub(crate) struct Classification<'a> {
    kind: ClassCriterion,
    y: &'a [u32],
    w: &'a [f64],
    sum_total: Vec<f64>,
    sum_left: Vec<f64>,
    sum_right: Vec<f64>,
    wn: f64,
    wn_left: f64,
    wn_right: f64,
    pos: usize,
    end: usize,
}

impl<'a> Classification<'a> {
    pub fn new(kind: ClassCriterion, y: &'a [u32], w: &'a [f64], n_classes: usize) -> Self {
        Self {
            kind,
            y,
            w,
            sum_total: vec![0.; n_classes],
            sum_left: vec![0.; n_classes],
            sum_right: vec![0.; n_classes],
            wn: 0.,
            wn_left: 0.,
            wn_right: 0.,
            pos: 0,
            end: 0,
        }
    }

    fn impurity(&self, counts: &[f64], wn: f64) -> f64 {
        match self.kind {
            ClassCriterion::Gini => {
                let sq: f64 = counts.iter().fold(0., |acc, c| acc + c * c);
                1. - sq / (wn * wn)
            }
            ClassCriterion::Entropy => counts.iter().fold(0., |acc, &c| {
                if c > 0. {
                    let p = c / wn;
                    acc - p * (p.ln() / std::f64::consts::LN_2)
                } else {
                    acc
                }
            }),
        }
    }
}

impl Criterion for Classification<'_> {
    fn n_outputs(&self) -> usize {
        self.sum_total.len()
    }

    fn init(&mut self, samples: &[u32]) {
        self.sum_total.fill(0.);
        self.wn = 0.;
        for &i in samples {
            let w = self.w[i as usize];
            self.sum_total[self.y[i as usize] as usize] += w;
            self.wn += w;
        }
        self.end = samples.len();
        self.reset();
    }

    fn reset(&mut self) {
        self.pos = 0;
        self.sum_left.fill(0.);
        self.sum_right.copy_from_slice(&self.sum_total);
        self.wn_left = 0.;
        self.wn_right = self.wn;
    }

    fn update(&mut self, order: &[u32], new_pos: usize) {
        // Walk from whichever end is closer, like scikit-learn.
        if new_pos - self.pos <= self.end - new_pos {
            for &i in &order[self.pos..new_pos] {
                let w = self.w[i as usize];
                self.sum_left[self.y[i as usize] as usize] += w;
                self.wn_left += w;
            }
        } else {
            // Everything on the left, then remove `order[new_pos..]` from it.
            self.sum_left.copy_from_slice(&self.sum_total);
            self.wn_left = self.wn;
            for &i in order[new_pos..self.end].iter().rev() {
                let w = self.w[i as usize];
                self.sum_left[self.y[i as usize] as usize] -= w;
                self.wn_left -= w;
            }
        }
        self.wn_right = self.wn - self.wn_left;
        for ((r, t), l) in self
            .sum_right
            .iter_mut()
            .zip(&self.sum_total)
            .zip(&self.sum_left)
        {
            *r = t - l;
        }
        self.pos = new_pos;
    }

    fn proxy_improvement(&self) -> f64 {
        let (il, ir) = self.children_impurity(&[]);
        -self.wn_right * ir - self.wn_left * il
    }

    fn node_impurity(&self) -> f64 {
        self.impurity(&self.sum_total, self.wn)
    }

    fn children_impurity(&self, _order: &[u32]) -> (f64, f64) {
        (
            self.impurity(&self.sum_left, self.wn_left),
            self.impurity(&self.sum_right, self.wn_right),
        )
    }

    fn node_value(&self, out: &mut [f64]) {
        for (o, c) in out.iter_mut().zip(&self.sum_total) {
            *o = c / self.wn;
        }
    }

    fn weighted_n_node(&self) -> f64 {
        self.wn
    }
    fn weighted_n_left(&self) -> f64 {
        self.wn_left
    }
    fn weighted_n_right(&self) -> f64 {
        self.wn_right
    }
}

/// Weighted sums of the target, for the squared error (variance) criterion.
#[derive(Debug, Clone)]
pub(crate) struct SquaredError<'a> {
    y: &'a [f64],
    w: &'a [f64],
    sum_total: f64,
    sq_sum_total: f64,
    sum_left: f64,
    sum_right: f64,
    wn: f64,
    wn_left: f64,
    wn_right: f64,
    pos: usize,
    end: usize,
}

impl<'a> SquaredError<'a> {
    pub fn new(y: &'a [f64], w: &'a [f64]) -> Self {
        Self {
            y,
            w,
            sum_total: 0.,
            sq_sum_total: 0.,
            sum_left: 0.,
            sum_right: 0.,
            wn: 0.,
            wn_left: 0.,
            wn_right: 0.,
            pos: 0,
            end: 0,
        }
    }
}

impl Criterion for SquaredError<'_> {
    fn n_outputs(&self) -> usize {
        1
    }

    fn init(&mut self, samples: &[u32]) {
        (self.sum_total, self.sq_sum_total, self.wn) = (0., 0., 0.);
        for &i in samples {
            let (w, y) = (self.w[i as usize], self.y[i as usize]);
            let wy = w * y;
            self.sum_total += wy;
            self.sq_sum_total += wy * y;
            self.wn += w;
        }
        self.end = samples.len();
        self.reset();
    }

    fn reset(&mut self) {
        self.pos = 0;
        (self.sum_left, self.sum_right) = (0., self.sum_total);
        (self.wn_left, self.wn_right) = (0., self.wn);
    }

    fn update(&mut self, order: &[u32], new_pos: usize) {
        if new_pos - self.pos <= self.end - new_pos {
            for &i in &order[self.pos..new_pos] {
                let w = self.w[i as usize];
                self.sum_left += w * self.y[i as usize];
                self.wn_left += w;
            }
        } else {
            (self.sum_left, self.wn_left) = (self.sum_total, self.wn);
            for &i in order[new_pos..self.end].iter().rev() {
                let w = self.w[i as usize];
                self.sum_left -= w * self.y[i as usize];
                self.wn_left -= w;
            }
        }
        self.wn_right = self.wn - self.wn_left;
        self.sum_right = self.sum_total - self.sum_left;
        self.pos = new_pos;
    }

    /// `sum_l²/w_l + sum_r²/w_r`: the impurity decrease up to terms that
    /// don't depend on the split position.
    fn proxy_improvement(&self) -> f64 {
        self.sum_left * self.sum_left / self.wn_left
            + self.sum_right * self.sum_right / self.wn_right
    }

    fn node_impurity(&self) -> f64 {
        let mean = self.sum_total / self.wn;
        self.sq_sum_total / self.wn - mean * mean
    }

    fn children_impurity(&self, order: &[u32]) -> (f64, f64) {
        // The sum of squares isn't tracked incrementally (only the proxy is
        // needed while scanning), so recompute it for the chosen split.
        let mut sq_left = 0.;
        for &i in &order[..self.pos] {
            let y = self.y[i as usize];
            sq_left += self.w[i as usize] * y * y;
        }
        let sq_right = self.sq_sum_total - sq_left;
        let (ml, mr) = (self.sum_left / self.wn_left, self.sum_right / self.wn_right);
        (
            sq_left / self.wn_left - ml * ml,
            sq_right / self.wn_right - mr * mr,
        )
    }

    fn node_value(&self, out: &mut [f64]) {
        out[0] = self.sum_total / self.wn;
    }

    fn weighted_n_node(&self) -> f64 {
        self.wn
    }
    fn weighted_n_left(&self) -> f64 {
        self.wn_left
    }
    fn weighted_n_right(&self) -> f64 {
        self.wn_right
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn gini_and_entropy_by_hand() {
        let y = [0, 0, 1, 1, 1, 2];
        let w = [1.; 6];
        let order: Vec<u32> = (0..6).collect();
        let mut gini = Classification::new(ClassCriterion::Gini, &y, &w, 3);
        gini.init(&order);
        // p = (2, 3, 1) / 6.
        assert_abs_diff_eq!(
            gini.node_impurity(),
            1. - (4. + 9. + 1.) / 36.,
            epsilon = 1e-15
        );
        gini.update(&order, 2); // left {0, 0}: pure; right {1, 1, 1, 2}
        let (l, r) = gini.children_impurity(&order);
        assert_eq!(l, 0.);
        assert_abs_diff_eq!(r, 1. - (9. + 1.) / 16., epsilon = 1e-15);
        assert_eq!(gini.proxy_improvement(), -4. * r);

        let mut ent = Classification::new(ClassCriterion::Entropy, &y, &w, 3);
        ent.init(&order);
        let h = -[2., 3., 1.]
            .iter()
            .map(|c: &f64| c / 6. * (c / 6.).log2())
            .sum::<f64>();
        assert_abs_diff_eq!(ent.node_impurity(), h, epsilon = 1e-15);
    }

    #[test]
    fn squared_error_by_hand_and_update_directions() {
        let y = [1., 2., 3., 10.];
        let w = [1., 1., 2., 1.];
        let order: Vec<u32> = (0..4).collect();
        let mut c = SquaredError::new(&y, &w);
        c.init(&order);
        let mean = (1. + 2. + 6. + 10.) / 5.;
        let var = (1. + 4. + 18. + 100.) / 5. - mean * mean;
        assert_abs_diff_eq!(c.node_impurity(), var, epsilon = 1e-12);
        // Forward to 1, then a jump past the middle uses the reverse walk.
        c.update(&order, 1);
        c.update(&order, 3);
        assert_eq!((c.weighted_n_left(), c.weighted_n_right()), (4., 1.));
        let (l, r) = c.children_impurity(&order);
        let ml = 9. / 4.;
        assert_abs_diff_eq!(l, (1. + 4. + 18.) / 4. - ml * ml, epsilon = 1e-12);
        assert_eq!(r, 0.);
        let mut out = [0.];
        c.node_value(&mut out);
        assert_abs_diff_eq!(out[0], mean, epsilon = 1e-15);
    }
}
