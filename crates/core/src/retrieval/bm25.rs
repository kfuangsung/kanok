use std::collections::HashMap;

/// BM25
///
/// Lucene-style IDF ln(1 + (N − n + 0.5)/(n + 0.5))
pub struct Bm25 {
    idf_map: HashMap<String, f64>,
    freq_map: HashMap<String, Vec<(usize, usize)>>,
    doc_lens: Vec<usize>,
    avgdl: f64,
    k1: f64,
    b: f64,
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
        let avgdl = doc_lens.iter().sum::<usize>() as f64 / n_docs as f64;

        // f(q_i, D)
        let mut freq_map = HashMap::<String, Vec<(usize, usize)>>::new();
        for (id, doc) in corpus.iter().enumerate() {
            let mut term_count = HashMap::<&String, usize>::new();
            for term in doc {
                *term_count.entry(term).or_insert(0) += 1;
            }
            for (term, count) in term_count {
                freq_map.entry(term.clone()).or_default().push((id, count));
            }
        }

        // IDF(q_i)
        let mut idf_map = HashMap::<String, f64>::new();
        for (term, counts) in &freq_map {
            let n_q = counts.len() as f64;
            let idf_q = ((n_docs as f64 - n_q + 0.5) / (n_q + 0.5) + 1.).ln();
            idf_map.insert(term.clone(), idf_q);
        }

        Bm25 {
            idf_map,
            freq_map,
            doc_lens,
            avgdl,
            k1: self.k1,
            b: self.b,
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
            let idf_q = self
                .idf_map
                .get(q)
                .unwrap_or_else(|| panic!("{} is not found.", q));
            for &(doc_id, count) in freq {
                let f_q = count as f64;
                let s = idf_q
                    * (f_q * (self.k1 + 1.)
                        / (f_q
                            + self.k1
                                * (1. - self.b
                                    + self.b * self.doc_lens[doc_id] as f64 / self.avgdl)));
                scores[doc_id] += s;
            }
        }
        scores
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
