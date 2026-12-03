"""A map of 20 newsgroups: TF-IDF -> kanok PCA -> kanok UMAP -> picture.

    pip install kanok scikit-learn matplotlib
    python examples/document_map.py [--out document_map.png] [--data DIR]

The first run downloads the dataset (about 14 MB) through scikit-learn. TF-IDF
stands in for a neural embedding model, so nothing else needs downloading; any
array of embeddings works the same way.
"""

import argparse
import time

import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import trustworthiness
from sklearn.neighbors import KNeighborsClassifier

import kanok

# Broad topics, each with a color. The colors alone are hard to tell apart for some
# readers, so every newsgroup is also labeled on the map.
TOPICS = {
    "Computers": ("comp.", "#2a78d6"),
    "Autos and sports": ("rec.", "#1baf7a"),
    "Science": ("sci.", "#eda100"),
    "Politics": ("talk.politics.", "#008300"),
    "Religion": ("talk.religion.", "#4a3aa7"),
    "For sale": ("misc.", "#e34948"),
}
PREFIXES = {prefix: topic for topic, (prefix, _) in TOPICS.items()} | {"alt.atheism": "Religion", "soc.religion.": "Religion"}


def topic_of(newsgroup: str) -> str:
    return next(topic for prefix, topic in PREFIXES.items() if newsgroup.startswith(prefix))


def leave_one_out_accuracy(Z, labels, metric="euclidean", k=10):
    """How often the majority label of the k nearest other rows is right."""
    knn = KNeighborsClassifier(k, metric=metric, algorithm="brute").fit(Z, labels)
    votes = labels[knn.kneighbors(return_distance=False)]
    counts = np.stack([(votes == c).sum(axis=1) for c in range(labels.max() + 1)], axis=1)
    return float(np.mean(counts.argmax(axis=1) == labels))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="document_map.png")
    parser.add_argument("--data", default=None, help="where scikit-learn keeps datasets")
    args = parser.parse_args()

    # Headers, signatures and quotes give the newsgroup away: use the text only.
    news = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"), data_home=args.data)
    tfidf = TfidfVectorizer(max_features=5_000, stop_words="english", sublinear_tf=True, min_df=5)
    X = tfidf.fit_transform(news.data)
    keep = X.getnnz(axis=1) >= 5  # drop posts with almost no text left
    X, labels = X[keep].toarray(), news.target[keep]

    t = time.perf_counter()
    Z = kanok.PCA(100, svd_solver="randomized", random_state=0).fit_transform(X)
    t_pca = time.perf_counter() - t
    t = time.perf_counter()
    Y = kanok.UMAP(metric="cosine", random_state=0).fit_transform(Z)
    t_umap = time.perf_counter() - t

    print(f"{len(X):,} documents: PCA {t_pca:.1f} s, UMAP {t_umap:.1f} s")
    ids = np.random.default_rng(0).choice(len(X), 5_000, replace=False)
    print(f"trustworthiness (5,000 documents): {trustworthiness(Z[ids], Y[ids], metric='cosine'):.3f}")
    print("newsgroup guessed from the 10 nearest documents:")
    print(f"  100 PCA components {leave_one_out_accuracy(Z, labels, 'cosine'):.3f}")
    print(f"  2-d map            {leave_one_out_accuracy(Y, labels):.3f}")
    print(f"  2-d PCA, for scale {leave_one_out_accuracy(Z[:, :2], labels):.3f}")
    print(f"  always the biggest {np.bincount(labels).max() / len(labels):.3f}")
    draw(Y, labels, news.target_names, args.out)


def draw(Y, labels, names, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as effects
    import matplotlib.pyplot as plt

    topics = np.array([topic_of(names[i]) for i in labels])
    fig, ax = plt.subplots(figsize=(11, 8.5), dpi=120, facecolor="#ffffff")
    # Drawn in random order, so that no topic covers the others.
    order = np.random.default_rng(0).permutation(len(Y))
    colors = np.array([TOPICS[t][1] for t in topics])
    ax.scatter(*Y[order].T, s=4, c=colors[order], alpha=0.45, linewidths=0, rasterized=True)
    place_labels(ax, Y, labels, names, effects)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=color, label=topic)
        for topic, (_, color) in TOPICS.items()
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=6, frameon=False, fontsize=10, labelcolor="#191919", handletextpad=0.2)
    # A few outlying documents would shrink everything else.
    for limits, v in ((ax.set_xlim, Y[:, 0]), (ax.set_ylim, Y[:, 1])):
        lo, hi = np.quantile(v, [0.005, 0.995])
        limits(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
    ax.set_title(f"{len(Y):,} newsgroup posts, mapped by kanok's UMAP", loc="left", fontsize=14, color="#191919")
    ax.set_axis_off()
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"wrote {path}")


def place_labels(ax, Y, labels, names, effects):
    """Each newsgroup's name at its densest spot, moved apart vertically where they collide."""
    from sklearn.neighbors import KernelDensity

    width, height = np.ptp(np.quantile(Y, [0.005, 0.995], axis=0), axis=0)
    spots = []
    for c, name in enumerate(names):
        points = Y[labels == c]
        density = KernelDensity(bandwidth=0.02 * width).fit(points)
        sample = points[:: max(len(points) // 400, 1)]
        spots.append([*sample[density.score_samples(sample).argmax()], name])
    spots.sort(key=lambda s: s[1])
    placed = []
    for x, y, name in spots:
        for _ in range(60):
            hit = [p for p in placed if abs(p[0] - x) < 0.17 * width and abs(p[1] - y) < 0.028 * height]
            if not hit:
                break
            y = max(p[1] for p in hit) + 0.029 * height
        placed.append((x, y))
        text = ax.text(x, y, name, fontsize=9, color="#191919", ha="center", va="center", weight="bold")
        text.set_path_effects([effects.withStroke(linewidth=3, foreground="#ffffff")])


if __name__ == "__main__":
    main()
