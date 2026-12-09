"""Speed of kanok vs the usual Python tools. Prints a Markdown table.

    python crates/python/bench/bench_vs_python.py [--quick] [--only SECTION ...]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
from conftest import zipf_corpus  # noqa: E402

import kanok  # noqa: E402


def timeit(fn, repeat: int = 7) -> float:
    """Best wall time of `repeat` runs after one warm-up, in seconds."""
    fn()
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def fmt(seconds: float) -> str:
    return f"{seconds * 1e3:,.1f} ms" if seconds < 10 else f"{seconds:,.1f} s"


rows: list[tuple[str, str, str, str]] = []


def row(task: str, baseline: str, t_base: float, t_kanok: float) -> None:
    rows.append((task, f"{baseline}: {fmt(t_base)}", f"kanok: {fmt(t_kanok)}", f"{t_base / t_kanok:,.1f}x"))


def bench_bm25(n_docs: int, n_queries: int) -> None:
    import bm25s
    from bm25s.tokenization import Tokenized
    from rank_bm25 import BM25Okapi

    corpus = zipf_corpus(n_docs, vocab=20_000, seed=0, min_len=20, max_len=200)
    queries = zipf_corpus(n_queries, vocab=20_000, seed=1, min_len=2, max_len=6)
    label = f"BM25, {n_docs:,} docs"

    t_kanok = timeit(lambda: kanok.BM25(corpus), 3)
    t_rank = timeit(lambda: BM25Okapi(corpus), 3)
    row(f"{label}: build", "rank_bm25", t_rank, t_kanok)

    ours, rank = kanok.BM25(corpus), BM25Okapi(corpus)
    t_kanok = timeit(lambda: ours.top_k(queries, 10))
    t_rank = timeit(lambda: [np.argsort(-rank.get_scores(q))[:10] for q in queries], 2)
    row(f"{label}: top-10 for {n_queries} queries", "rank_bm25", t_rank, t_kanok)

    vocab = {t: i for i, t in enumerate(sorted({t for d in corpus for t in d}))}
    tok = Tokenized(ids=[[vocab[t] for t in d] for d in corpus], vocab=vocab)
    ref = bm25s.BM25(method="lucene")
    ref.index(tok, show_progress=False)
    known = [[t for t in q if t in vocab] or [next(iter(vocab))] for q in queries]
    t_bm25s = timeit(lambda: ref.retrieve(known, k=10, show_progress=False, n_threads=0))
    row(f"{label}: top-10 for {n_queries} queries", "bm25s", t_bm25s, t_kanok)


def bench_cosine(n: int, dim: int, n_queries: int) -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n, dim), dtype=np.float32)
    q = rng.standard_normal((n_queries, dim), dtype=np.float32)
    label = f"Cosine top-10, {n:,} x {dim}"

    xn = x / np.linalg.norm(x, axis=1, keepdims=True)

    def numpy_search(queries):
        qn = queries / np.linalg.norm(queries, axis=-1, keepdims=True)
        sims = qn @ xn.T
        part = np.argpartition(-sims, 10, axis=-1)[..., :10]
        order = np.argsort(-np.take_along_axis(sims, part, axis=-1), axis=-1)
        return np.take_along_axis(part, order, axis=-1)

    index = kanok.CosineIndex(x)
    row(f"{label}: 1 query", "NumPy", timeit(lambda: numpy_search(q[0])), timeit(lambda: index.search(q[0], 10)))
    row(
        f"{label}: {n_queries} queries",
        "NumPy",
        timeit(lambda: numpy_search(q)),
        timeit(lambda: index.search(q, 10)),
    )


def clustered(n: int, dim: int, centers: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Points around random centers: closer to real embeddings than pure noise.

    Pure Gaussian noise in 128-d is a worst case for every graph index (hnswlib
    included): neighbors are barely closer than everything else.
    """
    return (centers[rng.integers(0, len(centers), n)] + rng.standard_normal((n, dim))).astype(np.float32)


def bench_hnsw(n: int, dim: int, n_queries: int) -> None:
    rng = np.random.default_rng(1)
    centers = 3 * rng.standard_normal((n // 100, dim))
    x = clustered(n, dim, centers, rng)
    q = clustered(n_queries, dim, centers, rng)
    exact = kanok.CosineIndex(x)
    truth, _ = exact.search(q, 10)
    t_exact = timeit(lambda: exact.search(q, 10))

    hnsw = kanok.HNSW(dim)
    t = time.perf_counter()
    hnsw.add(x)
    build = time.perf_counter() - t
    for ef in (16, 64):
        found, _ = hnsw.search(q, 10, ef=ef)
        rec = np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth)])
        t_hnsw = timeit(lambda: hnsw.search(q, 10, ef=ef))
        row(f"HNSW ef={ef} (recall@10 {rec:.3f}), {n:,} x {dim} clustered, {n_queries} queries", "kanok exact", t_exact, t_hnsw)

    try:  # optional reference implementation
        import hnswlib
    except ImportError:
        print("hnswlib not installed: skipping that comparison", file=sys.stderr)
        return
    ref = hnswlib.Index(space="cosine", dim=dim)
    ref.init_index(max_elements=n, M=16, ef_construction=200, random_seed=42)
    ref.set_num_threads(1)  # kanok builds on one thread too
    t = time.perf_counter()
    ref.add_items(x)
    row(f"HNSW build, {n:,} x {dim} (1 thread)", "hnswlib", time.perf_counter() - t, build)
    ref.set_num_threads(os.cpu_count() or 1)
    for ef in (16, 64):
        ref.set_ef(ef)
        found, _ = ref.knn_query(q, k=10)
        rec = np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth)])
        t_ref = timeit(lambda: ref.knn_query(q, k=10))
        t_hnsw = timeit(lambda: hnsw.search(q, 10, ef=ef))
        row(f"HNSW ef={ef}, {n_queries} queries (hnswlib recall@10 {rec:.3f})", "hnswlib", t_ref, t_hnsw)


def bench_linear_models(n: int, d: int) -> None:
    """kanok vs scikit-learn fit times, with the largest coefficient difference."""
    try:
        from sklearn import linear_model as sk
        from sklearn.datasets import make_classification, make_regression
    except ImportError:
        print("scikit-learn not installed: skipping linear models", file=sys.stderr)
        return
    X, y = make_regression(n_samples=n, n_features=d, n_informative=d // 4, noise=5.0, random_state=0)
    Xc, yc = make_classification(n_samples=n, n_features=d, n_informative=d // 4, random_state=0)
    cases = [
        ("LinearRegression", kanok.LinearRegression(), sk.LinearRegression(), X, y),
        ("Ridge", kanok.Ridge(1.0), sk.Ridge(1.0), X, y),
        ("Lasso alpha=1", kanok.Lasso(1.0), sk.Lasso(1.0), X, y),
        ("LogisticRegression", kanok.LogisticRegression(), sk.LogisticRegression(), Xc, yc),
    ]
    for name, ours, ref, Xi, yi in cases:
        t_ref = timeit(lambda: ref.fit(Xi, yi), 3)
        t_ours = timeit(lambda: ours.fit(Xi, yi), 3)
        diff = float(np.max(np.abs(np.ravel(ours.coef_) - np.ravel(ref.coef_))))
        row(f"{name} fit, {n:,} x {d} (max coef diff {diff:.1e})", "scikit-learn", t_ref, t_ours)


def bench_trees(n_tree: int, n_ensemble: int, d: int) -> None:
    """Trees and tree ensembles vs scikit-learn: fit time and held-out score."""
    try:
        import warnings

        from sklearn import ensemble as ske
        from sklearn import tree as skt
        from sklearn.datasets import make_classification, make_regression
        from sklearn.model_selection import train_test_split
    except ImportError:
        print("scikit-learn not installed: skipping trees", file=sys.stderr)
        return
    warnings.simplefilter("ignore", FutureWarning)

    def data(n, classify):
        make = make_classification if classify else make_regression
        kw = {"n_informative": d // 2} if classify else {"n_informative": d // 2, "noise": 5.0}
        X, y = make(n_samples=n, n_features=d, random_state=0, **kw)
        return train_test_split(X.astype(np.float32), y, random_state=0)

    def case(name, ours, ref, n, classify, repeat=3, baseline="scikit-learn"):
        X, Xt, y, yt = data(n, classify)
        t_ref = timeit(lambda: ref.fit(X, y), repeat)
        t_ours = timeit(lambda: ours.fit(X, y), repeat)
        metric = "accuracy" if classify else "R²"
        detail = f"{metric} {ours.score(Xt, yt):.3f} vs {ref.score(Xt, yt):.3f}"
        row(f"{name} fit, {n:,} x {d} ({detail})", baseline, t_ref, t_ours)

    case("DecisionTreeRegressor", kanok.DecisionTreeRegressor(), skt.DecisionTreeRegressor(random_state=0), n_tree, False)
    case("DecisionTreeClassifier", kanok.DecisionTreeClassifier(), skt.DecisionTreeClassifier(random_state=0), n_tree, True)
    for name, ours, ref, classify in [
        ("RandomForestRegressor(100)", kanok.RandomForestRegressor(random_state=0), ske.RandomForestRegressor, False),
        ("RandomForestClassifier(100)", kanok.RandomForestClassifier(random_state=0), ske.RandomForestClassifier, True),
    ]:
        case(name, ours, ref(random_state=0, n_jobs=-1), n_ensemble, classify, 1, "scikit-learn n_jobs=-1")
        case(name, ours, ref(random_state=0), n_ensemble, classify, 1, "scikit-learn n_jobs=1")
    case("GradientBoostingRegressor(100)", kanok.GradientBoostingRegressor(), ske.GradientBoostingRegressor(random_state=0), n_ensemble, False, 1)
    case("GradientBoostingClassifier(100)", kanok.GradientBoostingClassifier(), ske.GradientBoostingClassifier(random_state=0), n_ensemble, True, 1)
    # A different, histogram-based algorithm: shown for reference, not a like-for-like comparison.
    case(
        "GradientBoostingClassifier(100)",
        kanok.GradientBoostingClassifier(),
        ske.HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=0),
        n_ensemble,
        True,
        1,
        "HistGradientBoosting (different algorithm)",
    )


def bench_unsupervised(s: int) -> None:
    """k-means, PCA and random projections vs scikit-learn."""
    try:
        from sklearn import random_projection as skrp
        from sklearn.cluster import KMeans as SKKMeans
        from sklearn.datasets import make_blobs
        from sklearn.decomposition import PCA as SKPCA
    except ImportError:
        print("scikit-learn not installed: skipping unsupervised", file=sys.stderr)
        return
    n = 100_000 // s
    X, _ = make_blobs(n_samples=n, centers=20, n_features=50, cluster_std=5.0, random_state=0)
    for k in (8, 100):
        ours, ref = kanok.KMeans(k, random_state=0), SKKMeans(k, random_state=0)
        t_ref, t_ours = timeit(lambda: ref.fit(X), 3), timeit(lambda: ours.fit(X), 3)
        ratio = ours.inertia_ / ref.inertia_
        row(f"KMeans k={k} fit, {n:,} x 50 (inertia ratio {ratio:.3f})", "scikit-learn", t_ref, t_ours)

    rng = np.random.RandomState(0)
    Xp = (rng.randn(n, 200) * 0.97 ** np.arange(200)) @ rng.randn(200, 200)
    exact = SKPCA(20, svd_solver="full").fit(Xp).components_
    for solver in ("covariance_eigh", "full", "randomized"):
        ours = kanok.PCA(20, svd_solver=solver, random_state=0)
        ref = SKPCA(20, svd_solver=solver, random_state=0)
        t_ref, t_ours = timeit(lambda: ref.fit(Xp), 3), timeit(lambda: ours.fit(Xp), 3)
        # Exact solvers: against scikit-learn's same solver; randomized: both against the exact answer.
        if solver == "randomized":
            diff = f"max component error {np.abs(ours.components_ - exact).max():.0e} vs {np.abs(ref.components_ - exact).max():.0e}"
        else:
            diff = f"max component diff {np.abs(ours.components_ - ref.components_).max():.0e}"
        row(f"PCA {solver} fit, {n:,} x 200, 20 components ({diff})", "scikit-learn", t_ref, t_ours)

    Xr = rng.randn(10_000 // s, 1024)
    for name in ("GaussianRandomProjection", "SparseRandomProjection"):
        ours, ref = getattr(kanok, name)(256, random_state=0), getattr(skrp, name)(256, random_state=0)
        t_ref = timeit(lambda: ref.fit_transform(Xr), 3)
        t_ours = timeit(lambda: ours.fit_transform(Xr), 3)
        row(f"{name} fit + transform, {len(Xr):,} x 1024 -> 256", "scikit-learn", t_ref, t_ours)


compression_rows: list[tuple[str, ...]] = []


def bench_compression(n: int, dim: int, k: int, n_queries: int) -> None:
    """Embedding compression: 1024-d -> 256-d with PCA and random projections.

    Synthetic "embeddings": 200 clusters in a 96-d subspace of 1024-d space plus
    a little isotropic noise, normalized (real sentence embeddings also have
    low intrinsic dimension). Recall@10 is against exact cosine search on the
    uncompressed vectors.
    """
    rng = np.random.default_rng(0)
    basis = np.linalg.qr(rng.standard_normal((dim, 96)))[0]
    centers = rng.standard_normal((200, 96)) * 3
    def sample(m):
        z = clustered(m, 96, centers, rng).astype(np.float64)
        e = z @ basis.T + 0.05 * rng.standard_normal((m, dim))
        return (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32)
    corpus, queries = sample(n), sample(n_queries)
    exact_index = kanok.CosineIndex(corpus)
    truth, _ = exact_index.search(queries, 10)
    t_full = timeit(lambda: exact_index.search(queries, 10))
    compression_rows.append(
        (f"none ({dim}-d)", "-", "1.000", fmt(t_full), f"{corpus.nbytes / 2**20:,.0f} MiB")
    )
    try:
        from sklearn.decomposition import PCA as SKPCA

        t_sk = timeit(lambda: SKPCA(k, random_state=0).fit(corpus), 1)
        compression_rows.append((f"scikit-learn PCA ({k}-d), for reference", fmt(t_sk), "", "", ""))
    except ImportError:
        pass
    for name, model in [
        ("PCA", kanok.PCA(k, random_state=0)),
        ("GaussianRandomProjection", kanok.GaussianRandomProjection(k, random_state=0)),
        ("SparseRandomProjection", kanok.SparseRandomProjection(k, random_state=0)),
    ]:
        t_fit = timeit(lambda: model.fit(corpus), 1)
        small = model.transform(corpus).astype(np.float32)
        q = model.transform(queries).astype(np.float32)
        index = kanok.CosineIndex(small)
        found, _ = index.search(q, 10)
        recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, truth)])
        t_q = timeit(lambda: index.search(q, 10))
        compression_rows.append((f"{name} ({k}-d)", fmt(t_fit), f"{recall:.3f}", fmt(t_q), f"{small.nbytes / 2**20:,.0f} MiB"))


def alternate(ref, ours, repeat: int, pause: float = 0.0) -> tuple[list[float], list[float]]:
    """Wall times of both, alternating run by run so that drift hits both alike.

    ``pause`` (seconds before each run) keeps OpenBLAS threads that are still
    spinning after a NumPy/SciPy call from slowing down the next run.
    """
    ref(), ours()
    t_ref, t_ours = [], []
    for _ in range(repeat):
        for fn, times in ((ref, t_ref), (ours, t_ours)):
            time.sleep(pause)
            t = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t)
    return t_ref, t_ours


def bench_svm(s: int) -> None:
    """SVC and SVR vs scikit-learn (libsvm, single-threaded).

    Run with RAYON_NUM_THREADS=1 for kanok's single-threaded times.
    """
    try:
        from sklearn import svm as sk
        from sklearn.datasets import make_classification, make_friedman1
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        print("scikit-learn not installed: skipping SVM", file=sys.stderr)
        return

    def case(name, ours, ref, X, y, repeat):
        ours.fit(X, y), ref.fit(X, y)
        for what, f, g in [
            ("fit", lambda: ref.fit(X, y), lambda: ours.fit(X, y)),
            ("predict", lambda: ref.predict(X), lambda: ours.predict(X)),
        ]:
            a, b = alternate(f, g, repeat)
            medians = f"medians {fmt(float(np.median(a)))}, {fmt(float(np.median(b)))}"
            row(f"{name} {what}, {X.shape[0]:,} x {X.shape[1]} ({medians})", "scikit-learn", min(a), min(b))

    for n in (2_000, 10_000, 20_000):
        X, y = make_classification(n // s, 20, n_informative=10, random_state=0)
        case("SVC rbf", kanok.SVC(), sk.SVC(), X, y, 5)
        if n <= 10_000:
            case("SVC linear", kanok.SVC(kernel="linear"), sk.SVC(kernel="linear"), X, y, 3)
    for n in (2_000, 10_000):
        X, y = make_friedman1(n // s, 20, noise=0.5, random_state=0)
        X = StandardScaler().fit_transform(X)
        case("SVR rbf", kanok.SVR(), sk.SVR(), X, y, 5)


def bench_gaussian_process(s: int) -> None:
    """Run with OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 for one thread each."""
    import warnings

    try:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    except ImportError:
        return

    def case(name, f, g, repeat):
        a, b = alternate(f, g, repeat, pause=0.3)
        medians = f"medians {fmt(float(np.median(a)))}, {fmt(float(np.median(b)))}"
        row(f"{name} ({medians})", "scikit-learn", min(a), min(b))

    warnings.simplefilter("ignore")
    rng = np.random.default_rng(0)
    for n in (200, 1_000, 2_000):
        n //= s
        X, X_test = rng.random((n, 5)), rng.random((5_000, 5))
        y = np.sin(4 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.1 * rng.standard_normal(n)
        ours = kanok.GaussianProcessRegressor("matern52", ard=True, noise=0.1)
        ref = GaussianProcessRegressor(ConstantKernel() * Matern(np.ones(5), nu=2.5) + WhiteKernel(0.1))
        ours.fit(X, y), ref.fit(X, y)
        diff = ours.log_marginal_likelihood_value_ - ref.log_marginal_likelihood_value_
        repeat = 3 if n >= 1_000 else 7
        theta = ref.kernel_.theta
        case(
            f"GP likelihood + gradient, {n:,} x 5",
            lambda: ref.log_marginal_likelihood(theta, eval_gradient=True),
            lambda: ours.log_marginal_likelihood(theta, eval_gradient=True),
            repeat,
        )
        name = f"GP fit, {n:,} x 5 (log likelihood {diff:+.1e})"
        case(name, lambda: ref.fit(X, y), lambda: ours.fit(X, y), repeat)
        case(
            f"GP predict with std, 5,000 rows, {n:,} training",
            lambda: ref.predict(X_test, return_std=True),
            lambda: ours.predict(X_test, return_std=True),
            repeat,
        )


bayes_opt_rows: list[tuple[str, ...]] = []


def bench_bayes_opt(n_seeds: int) -> None:
    """Lowest value found minus the true minimum, over seeds."""
    import warnings

    try:
        import skopt
        from bayes_opt import BayesianOptimization
    except ImportError:
        return
    from test_bayes_opt import BRANIN_BOUNDS, BRANIN_MIN, HARTMANN6_MIN, branin, hartmann6, random_search

    from kanok.bayes_opt import minimize

    def bayesian_optimization(f, bounds, n, seed):
        names = [f"x{i}" for i in range(len(bounds))]
        opt = BayesianOptimization(
            lambda **kw: -f(np.array([kw[k] for k in names])), dict(zip(names, bounds)), random_state=seed, verbose=0
        )
        opt.maximize(init_points=10, n_iter=n - 10)
        return -opt.max["target"]

    methods = {
        "kanok EI": lambda f, b, n, s: minimize(f, b, n_calls=n, random_state=s).fun,
        "kanok EI, noise=0": lambda f, b, n, s: minimize(f, b, n_calls=n, random_state=s, noise=0.0).fun,
        "kanok LCB": lambda f, b, n, s: minimize(f, b, n_calls=n, random_state=s, acq_func="lcb").fun,
        "scikit-optimize (default, hedge)": lambda f, b, n, s: skopt.gp_minimize(f, b, n_calls=n, random_state=s).fun,
        "scikit-optimize EI": lambda f, b, n, s: skopt.gp_minimize(
            f, b, n_calls=n, random_state=s, acq_func="EI"
        ).fun,
        "bayesian-optimization": bayesian_optimization,
        "random search": random_search,
    }
    warnings.simplefilter("ignore")
    for name, f, bounds, lowest, n in [
        ("Branin (2-d, 35 calls)", branin, BRANIN_BOUNDS, BRANIN_MIN, 35),
        ("Hartmann-6 (6-d, 60 calls)", hartmann6, [(0.0, 1.0)] * 6, HARTMANN6_MIN, 60),
    ]:
        for method, run in methods.items():
            t = time.perf_counter()
            regret = np.array([run(f, bounds, n, seed) - lowest for seed in range(n_seeds)])
            t = (time.perf_counter() - t) / n_seeds
            q = [f"{v:.1e}" for v in np.quantile(regret, [0.5, 0.75, 1.0])]
            bayes_opt_rows.append((name, method, *q, f"{t:.2f} s"))


manifold_rows: list[tuple[str, ...]] = []


def neighbors_kept(X: np.ndarray, Y: np.ndarray, k: int = 15, sample: int = 5_000) -> float:
    """Fraction of each row's k nearest neighbors that are among its k nearest in the map."""
    from sklearn.neighbors import NearestNeighbors

    ids = np.random.default_rng(0).choice(len(X), min(sample, len(X)), replace=False)
    near = [
        NearestNeighbors(n_neighbors=k + 1, algorithm="brute").fit(Z).kneighbors(Z[ids], return_distance=False)
        for Z in (X, Y)
    ]
    kept = [len((set(a) & set(b)) - {i}) for i, a, b in zip(ids, *near)]
    return float(np.mean(kept)) / k


def label_accuracy(Y: np.ndarray, labels: np.ndarray, sample: int = 5_000) -> float:
    """Fraction of 5 nearest neighbors in the map that share the row's label."""
    from sklearn.neighbors import NearestNeighbors

    ids = np.random.default_rng(0).choice(len(Y), min(sample, len(Y)), replace=False)
    near = NearestNeighbors(n_neighbors=6).fit(Y).kneighbors(Y[ids], return_distance=False)[:, 1:]
    return float(np.mean(labels[near] == labels[ids][:, None]))


def bench_manifold(s: int) -> None:
    """t-SNE and UMAP. MNIST comes from OpenML, or from $KANOK_MNIST (an .npz with X, y).

    Run with OMP_WAIT_POLICY=passive: otherwise openTSNE and umap-learn wait in busy
    loops, and a single busy core makes 16 threads up to 5x slower.
    For one thread: RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    NUMBA_NUM_THREADS=1 KANOK_JOBS=1.
    """
    import warnings

    try:
        import openTSNE
        import umap
        from sklearn.datasets import fetch_openml, load_digits
        from sklearn.manifold import TSNE as SKTSNE
    except ImportError:
        return
    warnings.simplefilter("ignore")
    jobs = int(os.environ.get("KANOK_JOBS", -1))
    if path := os.environ.get("KANOK_MNIST"):
        mnist = np.load(path)
        mnist, mnist_y = mnist["X"], mnist["y"]
    else:
        mnist, mnist_y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True)
        mnist, mnist_y = mnist.astype(np.float32), mnist_y.astype(int)
    order = np.random.default_rng(0).permutation(len(mnist))
    mnist, mnist_y = mnist[order], mnist_y[order]
    digits, digits_y = load_digits(return_X_y=True)

    def case(task, X, y, runs, repeat):
        """Times every library in turn, `repeat` rounds; quality is of the last round."""
        times, maps = {k: [] for k in runs}, {}
        for _ in range(repeat):
            for name, run in runs.items():
                time.sleep(0.5)
                t = time.perf_counter()
                maps[name] = np.asarray(run())
                times[name].append(time.perf_counter() - t)
        for name, t in times.items():
            Y = maps[name]
            kept, acc = neighbors_kept(X, Y), label_accuracy(Y, y)
            manifold_rows.append((task, name, fmt(min(t)), fmt(float(np.median(t))), f"{kept:.3f}", f"{acc:.3f}"))
            print(*manifold_rows[-1], file=sys.stderr, flush=True)

    # numba compiles on first use: warm every path on small data first.
    small, large = digits[:500], np.random.default_rng(0).normal(size=(5_000, 20))
    for X in (small, large):
        for seed in (None, 0):
            umap.UMAP(random_state=seed, n_jobs=1 if seed is not None else jobs, n_epochs=20).fit(X).transform(X[:100] + 1.0)
    openTSNE.TSNE(n_jobs=jobs, n_iter=50).fit(small)

    tsne = {
        "kanok": lambda X, s: kanok.TSNE(random_state=s).fit_transform(X),
        "scikit-learn": lambda X, s: SKTSNE(random_state=s, n_jobs=jobs).fit_transform(X),
        "openTSNE": lambda X, s: openTSNE.TSNE(random_state=s, n_jobs=jobs).fit(X),
    }
    umaps = {
        "kanok": lambda X, seed: kanok.UMAP(random_state=seed),
        "umap-learn": lambda X, seed: umap.UMAP(random_state=seed, n_jobs=1 if seed is not None else jobs),
    }
    for name, X, y, repeat in [
        ("digits, 1,797 x 64", digits, digits_y, 3),
        (f"MNIST, {10_000 // s:,} x 784", mnist[: 10_000 // s], mnist_y[: 10_000 // s], 3),
        (f"MNIST, {70_000 // s:,} x 784", mnist[: 70_000 // s], mnist_y[: 70_000 // s], 1),
    ]:
        # scikit-learn takes several minutes on all of MNIST.
        runs = {k: (lambda f=f: f(X, 0)) for k, f in tsne.items() if len(X) <= 10_000 or k != "scikit-learn"}
        case(f"t-SNE, {name}", X, y, runs, repeat)
        for seed, label in [(None, "all threads"), (0, "seeded")]:
            runs = {k: (lambda f=f: f(X, seed).fit_transform(X)) for k, f in umaps.items()}
            case(f"UMAP ({label}), {name}", X, y, runs, 3 if len(X) <= 10_000 else 2)

    # Placing new rows, and the neighbor search on its own.
    train, new, new_y = mnist[: 10_000 // s], mnist[-1_000:], mnist_y[-1_000:]
    fitted = {k: f(train, 0).fit(train) for k, f in umaps.items()}
    for f in fitted.values():
        f.transform(new[:10])
    case(f"UMAP transform, 1,000 new rows on {len(train):,}", new, new_y, {k: (lambda f=f: f.transform(new)) for k, f in fitted.items()}, 3)
    bench_neighbors(mnist[: 70_000 // s], jobs)


neighbor_rows: list[tuple[str, ...]] = []


def bench_neighbors(x: np.ndarray, jobs: int) -> None:
    """UMAP's 15 nearest neighbors of every row: time and recall."""
    import pynndescent

    truth = None
    sample = np.arange(0, len(x), max(len(x) // 1_000, 1))

    def hnsw():
        index = kanok.HNSW(dim=x.shape[1], metric="euclidean", ef_construction=100)
        index.add(x, parallel=True)
        return index.search(x, 15, ef=60)[0]

    def descent():
        return pynndescent.NNDescent(x, n_neighbors=15, n_jobs=jobs).neighbor_graph[0]

    from sklearn.neighbors import NearestNeighbors

    truth = NearestNeighbors(n_neighbors=15, algorithm="brute").fit(x).kneighbors(x[sample], return_distance=False)
    pynndescent.NNDescent(x[:2_000], n_neighbors=15, n_jobs=jobs)
    for name, run in [("kanok HNSW (parallel build)", hnsw), ("pynndescent", descent)]:
        times = []
        for _ in range(2):
            time.sleep(0.5)
            t = time.perf_counter()
            found = run()
            times.append(time.perf_counter() - t)
        recall = np.mean([len(set(a) & set(b)) / 15 for a, b in zip(found[sample], truth)])
        neighbor_rows.append((f"{len(x):,} x {x.shape[1]}", name, fmt(min(times)), f"{recall:.3f}"))
        print(*neighbor_rows[-1], file=sys.stderr, flush=True)


boosting_rows: list[tuple[str, ...]] = []


def bench_boosting(name: str, module: str, s: int, ref_args: dict, jobs_arg: str) -> None:
    """kanok's {Name}Regressor and {Name}Classifier against the library they follow: fit (binning
    included) and predict, with time and held-out score.

    The library runs with its default threads, with one per physical core and with one per
    performance core (it is often fastest there on hybrid CPUs). The pause before each run lets
    OpenMP threads of the last one stop spinning. For one thread: RAYON_NUM_THREADS=1 KANOK_JOBS=1.
    """
    try:
        lib = __import__(module)
        from sklearn.datasets import make_classification, make_friedman1
        from sklearn.model_selection import train_test_split
    except ImportError:
        print(f"{module} or scikit-learn not installed: skipping {name}", file=sys.stderr)
        return
    print(f"{module} {lib.__version__}", file=sys.stderr)
    jobs = [1] if os.environ.get("KANOK_JOBS") == "1" else [os.cpu_count(), physical_cores(), performance_cores()]
    prefix = {"xgboost": "XGB", "lightgbm": "LGBM"}[module]

    def case(kind, n, d, classes=0):
        if kind == "regression":
            X, y = make_friedman1(n, d, noise=1.0, random_state=0)
            suffix = "Regressor"
        else:
            X, y = make_classification(
                n, d, n_informative=min(d // 2, 20), n_classes=classes, flip_y=0.05, random_state=0
            )
            suffix = "Classifier"
        ref, ours = getattr(lib, prefix + suffix), getattr(kanok, prefix + suffix, None)
        X, Xt, y, yt = train_test_split(X.astype(np.float32), y, random_state=0)
        models = {f"{module}, {j} threads": ref(**ref_args, **{jobs_arg: j}) for j in dict.fromkeys(jobs)}
        if ours is not None:
            models["kanok"] = ours()
        fits, predicts = {}, {}
        for times, run in [(fits, lambda m: m.fit(X, y)), (predicts, lambda m: m.predict(X))]:
            for m in models.values():
                run(m)
            for _ in range(3):
                for label, m in models.items():
                    time.sleep(0.5)
                    t = time.perf_counter()
                    run(m)
                    times.setdefault(label, []).append(time.perf_counter() - t)
        for label, m in models.items():
            fit, predict = fits[label], predicts[label]
            boosting_rows.append(
                (
                    f"{name} {kind}, {len(X):,} x {d}",
                    label,
                    fmt(min(fit)),
                    fmt(float(np.median(fit))),
                    fmt(min(predict)),
                    fmt(float(np.median(predict))),
                    f"{m.score(Xt, yt):.4f}",
                )
            )
            print(*boosting_rows[-1], sep=" | ", file=sys.stderr, flush=True)
        if ours is not None:
            for what, times in [("fit", fits), ("predict", predicts)]:
                best = min(min(t) for label, t in times.items() if label != "kanok")
                row(f"{name} {kind} {what}, {len(X):,} x {d}", module, best, min(times["kanok"]))

    for n, d in [(20_000, 20), (100_000, 50), (1_000_000, 20), (100_000, 500)]:
        case("regression", n // s, d)
        case("binary", n // s, d, 2)
    case("5 classes", 100_000 // s, 20, 5)


def bench_xgboost(s: int) -> None:
    """XGBRegressor and XGBClassifier vs XGBoost's CPU ``hist``."""
    bench_boosting("XGBoost", "xgboost", s, {"tree_method": "hist"}, "n_jobs")


def bench_lightgbm(s: int) -> None:
    """LGBMRegressor and LGBMClassifier vs LightGBM's CPU ``gbdt``, both at their defaults."""
    bench_boosting("LightGBM", "lightgbm", s, {"verbose": -1}, "n_jobs")


def performance_cores() -> int:
    """Physical performance cores of a hybrid Intel CPU on Linux, or all physical cores."""
    try:
        with open("/sys/devices/cpu_core/cpus", encoding="utf-8") as f:
            parts = [p.split("-") for p in f.read().strip().split(",")]
        cores = set()
        for cpu in (c for p in parts for c in range(int(p[0]), int(p[-1]) + 1)):
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/core_id", encoding="utf-8") as f:
                cores.add(f.read().strip())
        return len(cores)
    except (OSError, ValueError):
        return physical_cores()


def physical_cores() -> int:
    """Physical cores (hyperthreads counted once), or all the threads where Linux's list is missing."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            blocks = f.read().strip().split("\n\n")
        ids = [dict(line.split("\t:", 1) if "\t:" in line else (line, "") for line in b.splitlines()) for b in blocks]
        ids = [{k.strip(): v.strip() for k, v in b.items()} for b in ids]
        return len({(b["physical id"], b["core id"]) for b in ids})
    except (OSError, KeyError):
        return os.cpu_count() or 1


SECTIONS = {
    "bm25": lambda s: bench_bm25(50_000 // s, 100),
    "cosine": lambda s: bench_cosine(100_000 // s, 384, 100),
    "hnsw": lambda s: bench_hnsw(50_000 // s, 128, 1000),
    "linear": lambda s: bench_linear_models(100_000 // s, 100),
    "trees": lambda s: bench_trees(100_000 // s, 20_000 // s, 20),
    "unsupervised": bench_unsupervised,
    "compression": lambda s: bench_compression(50_000 // s, 1024, 256, 1000),
    "svm": bench_svm,
    "gp": bench_gaussian_process,
    "bayes_opt": lambda s: bench_bayes_opt(20 // s),
    "manifold": bench_manifold,
    "xgboost": bench_xgboost,
    "lightgbm": bench_lightgbm,
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="smaller sizes")
    p.add_argument("--only", nargs="+", choices=SECTIONS, help="sections to run")
    args = p.parse_args()
    s = 10 if args.quick else 1
    print(f"threads: {os.cpu_count()}, numpy {np.__version__}, kanok {kanok.__version__}", file=sys.stderr)
    for name in args.only or SECTIONS:
        SECTIONS[name](s)

    if rows:
        print("| Task | Baseline | kanok | Speed-up |")
        print("|---|---|---|---|")
    for task, base, ours, speed in rows:
        print(f"| {task} | {base} | {ours.removeprefix('kanok: ')} | {speed} |")
    if manifold_rows:
        print("\n| Task | Library | Time | Median | Neighbors kept | Label accuracy |")
        print("|---|---|---|---|---|---|")
    for r in manifold_rows:
        print("| " + " | ".join(r) + " |")
    if neighbor_rows:
        print("\n| Neighbor search, 15 per row | Method | Time | Recall |")
        print("|---|---|---|---|")
    for r in neighbor_rows:
        print("| " + " | ".join(r) + " |")
    if boosting_rows:
        print("\n| Data | Library | Fit | Median | Predict | Median | Held-out score |")
        print("|---|---|---|---|---|---|---|")
    for r in boosting_rows:
        print("| " + " | ".join(r) + " |")
    if compression_rows:
        print("\n| Compression | Fit time | Recall@10 | 1000 cosine queries | Index size |")
        print("|---|---|---|---|---|")
        for r in compression_rows:
            print("| " + " | ".join(r) + " |")
    if bayes_opt_rows:
        print("\n| Function | Method | Median regret | 75% | Worst | Time per run |")
        print("|---|---|---|---|---|---|")
        for r in bayes_opt_rows:
            print("| " + " | ".join(r) + " |")


if __name__ == "__main__":
    main()
