//! Top-k selection shared by the retrieval algorithms.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// A score type with a total order (NaN included), so selection never panics.
pub trait Score: Copy {
    fn total_cmp(&self, other: &Self) -> Ordering;
}

impl Score for f32 {
    fn total_cmp(&self, other: &Self) -> Ordering {
        f32::total_cmp(self, other)
    }
}

impl Score for f64 {
    fn total_cmp(&self, other: &Self) -> Ordering {
        f64::total_cmp(self, other)
    }
}

/// A (index, score) pair where "greater" means "ranks higher":
/// higher score first, then lower index on ties.
#[derive(Clone, Copy)]
struct Ranked<T: Score>(usize, T);

impl<T: Score> PartialEq for Ranked<T> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl<T: Score> Eq for Ranked<T> {}
impl<T: Score> PartialOrd for Ranked<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<T: Score> Ord for Ranked<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.1
            .total_cmp(&other.1)
            .then_with(|| other.0.cmp(&self.0))
    }
}

/// Keeps the best `k` of a stream of `(index, score)` pairs.
///
/// A min-heap of size `k` holds the current winners; its top is the worst
/// of them, so each new item is compared against that one only.
pub struct TopK<T: Score> {
    k: usize,
    heap: BinaryHeap<Reverse<Ranked<T>>>,
}

impl<T: Score> TopK<T> {
    pub fn new(k: usize) -> Self {
        Self {
            k,
            heap: BinaryHeap::with_capacity(k + 1),
        }
    }

    #[inline]
    pub fn push(&mut self, index: usize, score: T) {
        if self.k == 0 {
            return;
        }
        let item = Ranked(index, score);
        if self.heap.len() < self.k {
            self.heap.push(Reverse(item));
        } else if let Some(Reverse(worst)) = self.heap.peek()
            && item > *worst
        {
            self.heap.pop();
            self.heap.push(Reverse(item));
        }
    }

    /// Merges another selector into this one.
    pub fn merge(&mut self, other: TopK<T>) {
        for Reverse(Ranked(i, s)) in other.heap {
            self.push(i, s);
        }
    }

    /// The winners, best first.
    pub fn into_sorted_vec(self) -> Vec<(usize, T)> {
        // Ascending order of `Reverse` is descending order of rank.
        self.heap
            .into_sorted_vec()
            .into_iter()
            .map(|Reverse(Ranked(i, s))| (i, s))
            .collect()
    }
}

/// The `k` highest scores with their indices, best first; ties go to the lower index.
/// Returns fewer than `k` items when `scores` is shorter than `k`.
pub fn top_k<T: Score>(scores: &[T], k: usize) -> Vec<(usize, T)> {
    let mut sel = TopK::new(k.min(scores.len()));
    for (i, &s) in scores.iter().enumerate() {
        sel.push(i, s);
    }
    sel.into_sorted_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_highest_first() {
        let scores = [0.1_f64, 0.9, 0.5, 0.7, 0.3];
        assert_eq!(top_k(&scores, 3), vec![(1, 0.9), (3, 0.7), (2, 0.5)]);
    }

    #[test]
    fn ties_go_to_lower_index() {
        let scores = [1.0_f32, 2.0, 2.0, 1.0, 2.0];
        assert_eq!(top_k(&scores, 2), vec![(1, 2.0), (2, 2.0)]);
        assert_eq!(
            top_k(&scores, 4),
            vec![(1, 2.0), (2, 2.0), (4, 2.0), (0, 1.0)]
        );
    }

    #[test]
    fn k_larger_than_len_and_zero() {
        let scores = [3.0_f64, 1.0, 2.0];
        assert_eq!(top_k(&scores, 10), vec![(0, 3.0), (2, 2.0), (1, 1.0)]);
        assert!(top_k(&scores, 0).is_empty());
        assert!(top_k::<f64>(&[], 5).is_empty());
    }

    #[test]
    fn merge_matches_single_pass() {
        let scores: Vec<f64> = (0..100).map(|i| ((i * 37) % 101) as f64).collect();
        let mut a = TopK::new(5);
        let mut b = TopK::new(5);
        for (i, &s) in scores.iter().enumerate() {
            if i % 2 == 0 {
                a.push(i, s)
            } else {
                b.push(i, s)
            }
        }
        a.merge(b);
        assert_eq!(a.into_sorted_vec(), top_k(&scores, 5));
    }
}
