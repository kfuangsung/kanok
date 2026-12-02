use rayon::prelude::*;
use rustc_hash::FxHashMap;

use super::topk::top_k;

/// BM25
///
/// Lucene-style IDF ln(1 + (N − n + 0.5)/(n + 0.5))
///
/// Maps use FxHash: much faster than the default SipHash for short string
/// keys, and HashDoS resistance doesn't matter for an in-process index.
pub struct Bm25 {
    idf_map: FxHashMap<String, f64>,
    freq_map: FxHashMap<String, Vec<(usize, usize)>>,
    doc_lens: Vec<usize>,
    /// Per-document `k1 · (1 − b + b · |D| / avgdl)`, the length part of the
    /// denominator, computed once at build time instead of per posting.
    doc_norms: Vec<f64>,
    k1: f64,
}
pub struct Bm25Builder {
    k1: f64,
    b: f64,
}

impl Default for Bm25Builder {
    fn default() -> Self {
        Self { k1: 1.5, b: 0.75 }
    }
}

impl Bm25Builder {
    pub fn k1(mut self, k1: f64) -> Self {
        self.k1 = k1;
        self
    }
    pub fn b(mut self, b: f64) -> Self {
        self.b = b;
        self
    }
    pub fn build(self, corpus: Vec<Vec<String>>) -> Bm25 {
        let n_docs = corpus.len(); // N
        let doc_lens = corpus.iter().map(|x| x.len()).collect::<Vec<_>>(); // |D|
        let avgdl = if n_docs == 0 {
            0.
        } else {
            doc_lens.iter().sum::<usize>() as f64 / n_docs as f64
        };

        let doc_norms = doc_lens
            .iter()
            .map(|&dl| self.k1 * (1. - self.b + self.b * dl as f64 / avgdl))
            .collect();

        // f(q_i, D)
        let mut freq_map = FxHashMap::<String, Vec<(usize, usize)>>::default();
        // Reused for every document; borrows the terms, so nothing is copied.
        let mut term_count = FxHashMap::<&str, usize>::default();
        for (id, doc) in corpus.iter().enumerate() {
            term_count.clear();
            for term in doc {
                *term_count.entry(term).or_insert(0) += 1;
            }
            for (&term, &count) in &term_count {
                // Allocate the owned key only the first time a term is seen.
                match freq_map.get_mut(term) {
                    Some(postings) => postings.push((id, count)),
                    None => {
                        freq_map.insert(term.to_owned(), vec![(id, count)]);
                    }
                }
            }
        }

        // IDF(q_i)
        let idf_map = freq_map
            .iter()
            .map(|(term, counts)| {
                let n_q = counts.len() as f64;
                let idf_q = ((n_docs as f64 - n_q + 0.5) / (n_q + 0.5) + 1.).ln();
                (term.clone(), idf_q)
            })
            .collect();

        Bm25 {
            idf_map,
            freq_map,
            doc_lens,
            doc_norms,
            k1: self.k1,
        }
    }
}

impl Bm25 {
    pub fn builder() -> Bm25Builder {
        Bm25Builder::default()
    }

    pub fn len(&self) -> usize {
        self.doc_lens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get_scores(&self, query: &[String]) -> Vec<f64> {
        let n_docs = self.doc_lens.len();
        let mut scores = vec![0_f64; n_docs];

        for q in query {
            let Some(freq) = self.freq_map.get(q) else {
                continue;
            };
            // Every term in `freq_map` has an IDF: both come from the same corpus pass.
            let idf_q = self.idf_map[q];
            for &(doc_id, count) in freq {
                let f_q = count as f64;
                let s = idf_q * (f_q * (self.k1 + 1.) / (f_q + self.doc_norms[doc_id]));
                scores[doc_id] += s;
            }
        }
        scores
    }

    /// Scores for many queries, computed in parallel.
    pub fn get_batch_scores(&self, queries: &[Vec<String>]) -> Vec<Vec<f64>> {
        queries.par_iter().map(|q| self.get_scores(q)).collect()
    }

    /// The `k` best documents as `(doc_id, score)`, best first.
    pub fn top_k(&self, query: &[String], k: usize) -> Vec<(usize, f64)> {
        top_k(&self.get_scores(query), k)
    }

    /// [`Bm25::top_k`] for many queries, computed in parallel.
    pub fn top_k_batch(&self, queries: &[Vec<String>], k: usize) -> Vec<Vec<(usize, f64)>> {
        queries.par_iter().map(|q| self.top_k(q, k)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_string_from_str(strs: &[&str]) -> Vec<String> {
        strs.iter().map(|&s| String::from(s)).collect()
    }

    fn make_corpus() -> Vec<Vec<String>> {
        let corpus = vec_string_from_str(&[
            "Hello World",
            "I like pizza",
            "How's the weather in Thiland ?",
        ]);
        corpus
            .iter()
            .map(|s| s.split(" ").map(|t| t.to_string()).collect::<Vec<_>>())
            .collect()
    }

    #[test]
    fn test_zero_score() {
        let bm25 = Bm25::builder().build(make_corpus());
        let query = vec_string_from_str(&["hi", "there"]);
        let scores = bm25.get_scores(&query);
        assert_eq!(scores.len(), 3);
        for score in scores {
            assert_eq!(score, 0.);
        }
    }

    #[test]
    fn test_empty_corpus() {
        let bm25 = Bm25::builder().build(vec![]);
        assert!(bm25.is_empty());
        assert!(bm25.get_scores(&vec_string_from_str(&["a"])).is_empty());
        assert!(bm25.top_k(&vec_string_from_str(&["a"]), 3).is_empty());
    }

    #[test]
    fn test_top_k_and_batch() {
        let bm25 = Bm25::builder().build(make_corpus());
        let query = vec_string_from_str(&["pizza", "weather"]);
        let top = bm25.top_k(&query, 2);
        assert_eq!(top.iter().map(|&(i, _)| i).collect::<Vec<_>>(), vec![1, 2]);

        let queries = vec![query.clone(), vec_string_from_str(&["Hello"])];
        let batch = bm25.get_batch_scores(&queries);
        assert_eq!(batch[0], bm25.get_scores(&query));
        assert_eq!(bm25.top_k_batch(&queries, 1)[1][0].0, 0);
    }

    #[test]
    fn test_params_change_scores() {
        let query = vec_string_from_str(&["weather"]);
        let default = Bm25::builder().build(make_corpus()).get_scores(&query);
        let no_len_norm = Bm25::builder()
            .b(0.)
            .build(make_corpus())
            .get_scores(&query);
        // b = 0 turns off length normalization; doc 2 is longer than average,
        // so its score goes up.
        assert!(no_len_norm[2] > default[2]);
        let k1_zero = Bm25::builder()
            .k1(0.)
            .build(make_corpus())
            .get_scores(&query);
        // k1 = 0 makes term frequency irrelevant: the score is just the IDF.
        let idf = ((3. - 1. + 0.5) / (1. + 0.5) + 1_f64).ln();
        assert!((k1_zero[2] - idf).abs() < 1e-12);
    }

    #[test]
    fn test_non_zero_score() {
        let bm25 = Bm25::builder().build(make_corpus());
        let query = vec_string_from_str(&["pizza", "weather"]);
        let scores = bm25.get_scores(&query);
        assert_eq!(scores.len(), 3);

        let expected_scores = vec![0_f64, 1.0682298795177219, 0.7624821048147695];
        for (score, expected) in scores.into_iter().zip(expected_scores) {
            assert!(
                (score - expected).abs() < 1e-9,
                "Expected: {}, got {}",
                expected,
                score
            );
        }
    }
}
