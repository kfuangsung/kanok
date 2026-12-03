//! Distances computed elsewhere, such as on a GPU in single precision.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rayon::prelude::*;

use super::{Data, Steps, Sums};
use crate::KanokError;

/// Computes distances for [`KMeans::fit_on`](super::KMeans::fit_on).
pub trait Device {
    type Error: From<KanokError>;

    /// Takes the (centered) rows the other methods work on, and their weights.
    fn load(&mut self, x: ArrayView2<f64>, w: ArrayView1<f64>) -> Result<(), Self::Error>;

    /// Starts over with no points added.
    fn clear(&mut self) -> Result<(), Self::Error>;

    /// For each of a few points: the weighted sum over the rows of the squared distance
    /// to the nearest of this point and those added.
    fn potentials(&mut self, points: ArrayView2<f64>) -> Result<Vec<f64>, Self::Error>;

    /// Adds a point; `closest` gets the squared distance of every row to the nearest added.
    fn add(&mut self, point: ArrayView1<f64>, closest: &mut [f64]) -> Result<(), Self::Error>;

    /// The nearest center of every row, or -1 where rounding may have hidden it; those
    /// rows are done again in double precision.
    fn nearest(&mut self, centers: ArrayView2<f64>, labels: &mut [i32]) -> Result<(), Self::Error>;
}

/// K-means steps on a [`Device`]. Sums are kept between iterations and changed only for
/// the rows that moved to another cluster, in double precision.
pub(super) struct Offload<'a, D> {
    device: &'a mut D,
    labels: Vec<i32>,
    /// Squared distance of every row to the nearest seed, and the seeds.
    closest: Vec<f64>,
    seeds: Vec<usize>,
    /// The cluster each row counts towards in `sums`.
    counted: Vec<usize>,
    sums: Array2<f64>,
    weights: Array1<f64>,
    /// Rows with a positive weight per cluster: tells an empty cluster from rounding.
    members: Vec<usize>,
}

const NONE: usize = usize::MAX;

impl<'a, D: Device> Offload<'a, D> {
    pub(super) fn new(device: &'a mut D) -> Self {
        Self {
            device,
            labels: Vec::new(),
            closest: Vec::new(),
            seeds: Vec::new(),
            counted: Vec::new(),
            sums: Array2::zeros((0, 0)),
            weights: Array1::zeros(0),
            members: Vec::new(),
        }
    }

    fn add_seed(&mut self, data: Data, row: usize) -> Result<(), D::Error> {
        self.device.add(data.x.row(row), &mut self.closest)?;
        // Rounded distances of the seeds to themselves.
        self.seeds.push(row);
        for &s in &self.seeds {
            self.closest[s] = 0.;
        }
        Ok(())
    }

    fn update(&mut self, data: Data, labels: &[usize], k: usize) -> Sums {
        let d = data.x.ncols();
        if self.members.len() != k {
            self.sums = Array2::zeros((k, d));
            self.weights = Array1::zeros(k);
            self.members = vec![0; k];
        }
        // What each cluster gains and loses, in row order.
        let mut moves: Vec<Vec<(usize, bool)>> = vec![Vec::new(); k];
        for (i, (&new, old)) in labels.iter().zip(&mut self.counted).enumerate() {
            if new != *old {
                if *old != NONE {
                    moves[*old].push((i, false));
                }
                moves[new].push((i, true));
                *old = new;
            }
        }
        self.sums
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(self.weights.as_slice_mut().expect("owned"))
            .zip(&mut self.members)
            .zip(moves)
            .for_each(|(((mut sum, weight), members), moves)| {
                for (i, gained) in moves {
                    let w = if gained { data.w[i] } else { -data.w[i] };
                    if w != 0. {
                        sum.scaled_add(w, &data.x.row(i));
                        *weight += w;
                        *members = if gained { *members + 1 } else { *members - 1 };
                    }
                }
                if *members == 0 {
                    sum.fill(0.);
                    *weight = 0.;
                }
            });
        (self.sums.clone(), self.weights.clone())
    }
}

impl<D: Device> Steps for Offload<'_, D> {
    type Error = D::Error;

    fn load(&mut self, data: Data) -> Result<(), D::Error> {
        let n = data.x.nrows();
        self.labels = vec![0; n];
        self.counted = vec![NONE; n];
        self.closest = vec![0.; n];
        self.device.load(data.x, data.w)
    }

    fn seed(&mut self, data: Data, row: usize) -> Result<(), D::Error> {
        self.device.clear()?;
        self.seeds.clear();
        self.add_seed(data, row)
    }

    fn candidates(&mut self, data: Data, rows: &[usize]) -> Result<Vec<f64>, D::Error> {
        self.device.potentials(data.x.select(Axis(0), rows).view())
    }

    fn choose(&mut self, data: Data, rows: &[usize], which: usize) -> Result<(), D::Error> {
        self.add_seed(data, rows[which])
    }

    fn closest(&self) -> &[f64] {
        &self.closest
    }

    fn assign(
        &mut self,
        data: Data,
        centers: ArrayView2<f64>,
        labels: &mut [usize],
        update: bool,
    ) -> Result<Option<Sums>, D::Error> {
        self.device.nearest(centers, &mut self.labels)?;
        let c_sq: Vec<f64> = centers.rows().into_iter().map(|r| r.dot(&r)).collect();
        labels
            .par_iter_mut()
            .zip(&self.labels)
            .enumerate()
            .with_min_len(super::CHUNK)
            .for_each(|(i, (label, &found))| {
                *label = match usize::try_from(found) {
                    Ok(j) => j,
                    Err(_) => {
                        let mut best = (f64::INFINITY, 0);
                        for (j, (c, cs)) in centers.rows().into_iter().zip(&c_sq).enumerate() {
                            let dist = cs - 2. * data.x.row(i).dot(&c);
                            if dist < best.0 {
                                best = (dist, j);
                            }
                        }
                        best.1
                    }
                };
            });
        Ok(update.then(|| self.update(data, labels, centers.nrows())))
    }
}
