"""kanok on the GPU against kanok on the CPU, NumPy, CuPy and cuML.

    python bench_gpu.py [--only gemm search kmeans pca umap first] [--mnist mnist.npz]

Every time includes moving the inputs to the GPU and the results back, as NumPy arrays go
in and come out. Kernels are compiled before timing; ``first`` times that on its own. Each
library gets its native precision. Times are the minimum, with the median in parentheses. CuPy and cuML are optional (put them in their own environment:
``pip install cuml-cu13 cupy-cuda13x``).
"""

import argparse
import os
import statistics
import subprocess
import sys
import time

os.environ.setdefault("OMP_WAIT_POLICY", "passive")

import kanok  # noqa: E402
import kanok_gpu  # noqa: E402
import numpy as np  # noqa: E402

try:
    import cupy
except ImportError:
    cupy = None
try:
    import cuml
except ImportError:
    cuml = None

rng = np.random.default_rng(0)


def blobs(n, d, k, dtype=np.float64):
    """Clusters that overlap, as real ones do."""
    centers = rng.standard_normal((k, d)) * 8 / np.sqrt(d)
    labels = rng.integers(0, k, n)
    return (centers[labels] + rng.standard_normal((n, d))).astype(dtype), labels


def compare(functions, repeat):
    """Seconds for each function, after one unmeasured call.

    The GPU libraries take turns. The CPU runs on its own, half before and half after them:
    threads another library leaves spinning made it up to 4x slower.
    """
    functions = {name: f for name, f in functions.items() if f}
    times = {name: [] for name in functions}
    results = {}

    def run(names, repeat):
        for name in names:
            results[name] = functions[name]()
        for _ in range(repeat):
            for name in names:
                start = time.perf_counter()
                results[name] = functions[name]()
                times[name].append(time.perf_counter() - start)

    half = (repeat + 1) // 2
    time.sleep(0.5)
    run(["CPU"], half)
    run([name for name in functions if name != "CPU"], repeat)
    time.sleep(0.5)
    run(["CPU"], half)
    return times, results


def ms(t):
    low, middle = min(t) * 1e3, statistics.median(t) * 1e3
    digits = 2 if low < 10 else 0
    return f"{low:,.{digits}f} ({middle:,.{digits}f})"


def table(title, columns):
    print(f"\n### {title}\n\n| | {' | '.join(columns)} | GPU vs CPU |")
    print("|---" * (len(columns) + 2) + "|", flush=True)


def row(label, columns, times, cpu="CPU", gpu="kanok-gpu", notes=None):
    notes = notes or {}
    cells = [ms(times[c]) + notes.get(c, "") if c in times else "" for c in columns]
    print(f"| {label} | {' | '.join(cells)} | {min(times[cpu]) / min(times[gpu]):.1f}x |", flush=True)


def bench_gemm():
    columns = ["CPU", "kanok-gpu", "CuPy"]
    table("Matrix product, float32, ms (CPU is NumPy)", columns)
    for m, k, n in [(256, 256, 256), (1024, 1024, 1024), (4096, 4096, 4096), (1024, 384, 98_304)]:
        a = rng.standard_normal((m, k), dtype=np.float32)
        b = rng.standard_normal((k, n), dtype=np.float32)
        times, _ = compare(
            {
                "CPU": lambda: a @ b,
                "kanok-gpu": lambda: kanok_gpu.gemm(a, b),
                "CuPy": cupy and (lambda: (cupy.asarray(a) @ cupy.asarray(b)).get()),
            },
            7,
        )
        row(f"({m:,} x {k:,}) · ({k:,} x {n:,})", columns, times)


def bench_search():
    columns = ["CPU", "kanok-gpu", "cuML"]
    table("Cosine top-10, 384 dimensions, ms", columns)
    for n in (10_000, 98_304, 1_000_000):
        x, _ = blobs(n, 384, 100, np.float32)
        indexes = {}
        build, _ = compare(
            {
                "CPU": lambda: indexes.update(cpu=kanok.CosineIndex(x)),
                "kanok-gpu": lambda: indexes.update(gpu=kanok.CosineIndex(x, device="cuda")),
                "cuML": cuml
                and (
                    lambda: indexes.update(
                        cuml=cuml.neighbors.NearestNeighbors(algorithm="brute", metric="cosine").fit(x)
                    )
                ),
            },
            3,
        )
        row(f"{n:,} rows: build", columns, build)
        for m in (1, 100, 1024):
            q = x[rng.integers(0, n, m)] + 0.1 * rng.standard_normal((m, 384), dtype=np.float32)
            times, results = compare(
                {
                    "CPU": lambda: indexes["cpu"].search(q, 10),
                    "kanok-gpu": lambda: indexes["gpu"].search(q, 10),
                    "cuML": cuml and (lambda: indexes["cuml"].kneighbors(q, 10)),
                },
                9 if n < 1_000_000 else 5,
            )
            np.testing.assert_allclose(results["CPU"][1], results["kanok-gpu"][1], atol=1e-5)
            row(f"{n:,} rows, {m:,} {'query' if m == 1 else 'queries'}", columns, times)


def bench_kmeans():
    columns = ["CPU", "kanok-gpu", "cuML"]
    table("k-means, 10 iterations, ms (inertia relative to the CPU's)", columns)
    for n, d, k in [(10_000, 32, 20), (100_000, 64, 100), (1_000_000, 64, 100), (200_000, 128, 1000)]:
        x, _ = blobs(n, d, k)
        x32 = x.astype(np.float32)
        start = x[rng.choice(n, k, replace=False)]
        for label, init in (("given centers", start), ("k-means++", "k-means++")):
            args = dict(n_clusters=k, max_iter=10, tol=0, random_state=0, init=init)
            given = isinstance(init, np.ndarray)
            theirs = args | dict(tol=1e-30, n_init=1, init=start.astype(np.float32) if given else init)
            if not given:
                theirs["init"] = "scalable-k-means++"
            times, fits = compare(
                {
                    "CPU": lambda: kanok.KMeans(**args).fit(x),
                    "kanok-gpu": lambda: kanok.KMeans(**args, device="cuda").fit(x),
                    "cuML": cuml and (lambda: cuml.cluster.KMeans(**theirs).fit(x32)),
                },
                5 if n < 1_000_000 else 3,
            )
            notes = {
                c: f", inertia {float(f.inertia_) / fits['CPU'].inertia_:.4f}" for c, f in fits.items() if c != "CPU"
            }
            row(f"{n:,} x {d}, k={k:,}, {label}", columns, times, notes=notes)


def bench_pca():
    columns = ["CPU", "kanok-gpu", "cuML"]
    table("PCA, ms (explained variance relative to the CPU's)", columns)
    for n, d, k in [
        (5_000, 1_000, 10),
        (20_000, 4_096, 10),
        (20_000, 4_096, 50),
        (100_000, 1_024, 50),
        (1_000_000, 128, 50),
    ]:
        x = rng.standard_normal((n, d)) / np.sqrt(1 + np.arange(d))
        x32 = x.astype(np.float32)
        times, fits = compare(
            {
                "CPU": lambda: kanok.PCA(k, random_state=0).fit(x),
                "kanok-gpu": lambda: kanok.PCA(k, random_state=0, device="cuda").fit(x),
                "cuML": cuml and (lambda: cuml.PCA(n_components=k).fit(x32)),
            },
            3,
        )
        total = fits["CPU"].explained_variance_ratio_.sum()
        notes = {
            c: f", variance {float(np.asarray(f.explained_variance_ratio_).sum()) / total:.4f}"
            for c, f in fits.items()
            if c != "CPU"
        }
        row(f"{n:,} x {d:,}, {k} components (CPU: {fits['CPU']._fit_svd_solver})", columns, times, notes=notes)


def bench_umap(mnist):
    columns = ["CPU", "kanok-gpu", "cuML"]
    table("UMAP, ms (in brackets: label accuracy of 10 neighbors on the map)", columns)
    sets = [(f"{n:,} x 50, 50 clusters", *blobs(n, 50, 50)) for n in (5_000, 20_000, 200_000)]
    if mnist:
        with np.load(mnist, allow_pickle=False) as f:
            sets.insert(2, ("MNIST, 70,000 x 784", f["X"].reshape(-1, 784).astype(float), f["y"].astype(int)))
    for label, x, y in sets:
        x32 = x.astype(np.float32)
        times, maps = compare(
            {
                "CPU": lambda: kanok.UMAP().fit_transform(x),
                "kanok-gpu": lambda: kanok.UMAP(device="cuda").fit_transform(x),
                "cuML": cuml and (lambda: cuml.manifold.UMAP(n_neighbors=15).fit_transform(x32)),
            },
            3,
        )
        row(label, columns, times, notes={c: f" [{accuracy(np.asarray(m), y):.3f}]" for c, m in maps.items()})


def accuracy(y, labels):
    """How often the label most common among a row's 10 nearest others is its own."""
    y = y - y.mean(axis=0)
    ids = kanok_gpu.knn(y.astype(float), 11)
    sample = rng.choice(len(y), min(len(y), 20_000), replace=False)
    hits = 0
    for i in sample:
        near = ids[i][ids[i] != i][:10]
        hits += np.bincount(labels[near]).argmax() == labels[i]
    return hits / len(sample)


FIRST = """
import time, numpy as np, kanok, kanok_gpu
r = np.random.default_rng(0)
x = r.standard_normal((20_000, 64)); x32 = x.astype(np.float32)
index = kanok.CosineIndex(x32, device="cuda")
f = {
    "gemm": lambda: kanok_gpu.gemm(x32[:512], x32[:512].T),
    "search": lambda: index.search(x32[:100], 10),
    "kmeans": lambda: kanok.KMeans(50, max_iter=5, random_state=0, device="cuda").fit(x),
    "pca": lambda: kanok.PCA(10, random_state=0, device="cuda").fit(x),
    "umap": lambda: kanok_gpu.knn(x, 15),
}[NAME]
t = []
for _ in range(5):
    s = time.perf_counter(); f(); t.append(time.perf_counter() - s)
print(f"| {NAME} | {t[0] * 1e3:,.0f} | {min(t[1:]) * 1e3:,.1f} |")
"""


def bench_first():
    print("\n### First call in a new process, ms\n\n| | First call | Later calls |\n|---|---|---|", flush=True)
    for name in ("gemm", "search", "kmeans", "pca", "umap"):
        code = f"NAME = {name!r}\n{FIRST}"
        print(subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True).stdout, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", default=["gemm", "search", "kmeans", "pca", "umap", "first"])
    parser.add_argument("--mnist", help="an .npz file with X and y")
    args = parser.parse_args()
    print(f"kanok {kanok.__version__}, kanok-gpu {kanok_gpu.__version__}, NumPy {np.__version__}", end="")
    print(f", CuPy {cupy.__version__}" if cupy else "", f", cuML {cuml.__version__}" if cuml else "", sep="")
    for name in args.only:
        globals()[f"bench_{name}"](*([args.mnist] if name == "umap" else []))
