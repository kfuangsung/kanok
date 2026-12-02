use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use kanok_core::retrieval::{Bm25, CosineIndex, Hnsw};
use ndarray::Array2;

/// xorshift64*, enough for synthetic data.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Zipf-ish term id: rank ~ vocab^u, so low ids are far more common.
    fn zipf(&mut self, vocab: usize) -> usize {
        ((vocab as f64).powf(self.unit()) as usize).saturating_sub(1)
    }
}

fn corpus(n_docs: usize, vocab: usize, rng: &mut Rng) -> Vec<Vec<String>> {
    (0..n_docs)
        .map(|_| {
            let len = 20 + (rng.next() % 180) as usize;
            (0..len).map(|_| format!("t{}", rng.zipf(vocab))).collect()
        })
        .collect()
}

fn matrix(rows: usize, cols: usize, rng: &mut Rng) -> Array2<f32> {
    Array2::from_shape_simple_fn((rows, cols), || rng.unit() as f32 * 2. - 1.)
}

fn bm25(c: &mut Criterion) {
    let mut rng = Rng(1);
    let docs = corpus(10_000, 20_000, &mut rng);
    let queries: Vec<Vec<String>> = (0..100)
        .map(|_| (0..4).map(|_| format!("t{}", rng.zipf(20_000))).collect())
        .collect();

    let mut g = c.benchmark_group("bm25");
    g.sample_size(10);
    g.bench_function("build/10k_docs", |b| {
        b.iter(|| Bm25::builder().build(black_box(docs.clone())))
    });
    let index = Bm25::builder().build(docs);
    g.bench_function("get_scores/10k_docs", |b| {
        b.iter(|| index.get_scores(black_box(&queries[0])))
    });
    g.bench_function("top_k_batch/100q/10k_docs", |b| {
        b.iter(|| index.top_k_batch(black_box(&queries), 10))
    });
    g.finish();
}

fn cosine(c: &mut Criterion) {
    let mut rng = Rng(2);
    let (n, dim) = (100_000, 384);
    let index = CosineIndex::from_array(matrix(n, dim, &mut rng).view()).unwrap();
    let queries = matrix(100, dim, &mut rng);

    let mut g = c.benchmark_group("cosine");
    g.sample_size(10);
    g.bench_function(BenchmarkId::new("search", "100k x 384"), |b| {
        b.iter(|| index.search(black_box(queries.row(0)), 10).unwrap())
    });
    g.bench_function(BenchmarkId::new("search_batch_100q", "100k x 384"), |b| {
        b.iter(|| index.search_batch(black_box(queries.view()), 10).unwrap())
    });
    g.finish();
}

fn hnsw(c: &mut Criterion) {
    let mut rng = Rng(3);
    let (n, dim) = (20_000, 128);
    let data = matrix(n, dim, &mut rng);
    let queries = matrix(100, dim, &mut rng);

    let mut g = c.benchmark_group("hnsw");
    g.sample_size(10);
    g.bench_function(BenchmarkId::new("build", "20k x 128"), |b| {
        b.iter(|| {
            let mut h = Hnsw::builder().build(dim).unwrap();
            h.add(black_box(data.view())).unwrap();
            h
        })
    });
    let mut index = Hnsw::builder().build(dim).unwrap();
    index.add(data.view()).unwrap();
    for ef in [16, 64, 256] {
        g.bench_function(
            BenchmarkId::new("search_batch_100q", format!("ef={ef}")),
            |b| {
                b.iter(|| {
                    index
                        .search_batch(black_box(queries.view()), 10, ef)
                        .unwrap()
                })
            },
        );
    }
    g.finish();
}

criterion_group!(benches, bm25, cosine, hnsw);
criterion_main!(benches);
