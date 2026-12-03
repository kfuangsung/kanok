# 🧩 Clustering and dimensionality reduction

```python
import numpy as np
from kanok import KMeans, PCA, SparseRandomProjection

X = np.random.default_rng(0).normal(size=(500, 200))

km = KMeans(n_clusters=8, random_state=0).fit(X)     # k-means++ start, Lloyd iterations
km.labels_, km.cluster_centers_, km.inertia_
km.predict(X)                                        # nearest center
km.transform(X)                                      # distances to the centers

pca = PCA(n_components=0.95).fit(X)                  # enough components for 95% of the variance
Z = pca.transform(X)
pca.explained_variance_ratio_
PCA(50, svd_solver="randomized").fit(X)              # or "full", "covariance_eigh", "auto"

rp = SparseRandomProjection(n_components=100, random_state=0).fit(X)
Z = rp.transform(X)                                  # keeps distances roughly
```

With `n_components="auto"`, a random projection keeps enough dimensions to distort squared distances
by at most `eps` (the Johnson–Lindenstrauss bound, which needs wide data).

Inputs are cast to `float64`.

API: {class}`kanok.KMeans`, {class}`kanok.PCA`, {class}`kanok.GaussianRandomProjection`,
{class}`kanok.SparseRandomProjection`.
