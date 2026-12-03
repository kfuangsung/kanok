# 🗺️ Maps: t-SNE and UMAP

```python
import numpy as np
from kanok import TSNE, UMAP

rng = np.random.default_rng(0)
X = rng.normal(size=(400, 20)) + 5 * rng.integers(0, 4, size=(400, 1))

Y = TSNE(perplexity=30, random_state=0).fit_transform(X)

umap = UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=0).fit(X)
umap.embedding_                    # (n, 2)
umap.transform(X[:10])             # place rows on the map
```

![Map of 17,452 newsgroup posts, with related newsgroups next to each other](../images/document_map.png)

This map of 20 newsgroups comes from
[`examples/document_map.py`](https://github.com/kfuangsung/kanok/blob/main/examples/document_map.py):
TF-IDF, then kanok's PCA and UMAP.

**Differences from the references**

- `TSNE` in 3-D follows the true gradient of the KL divergence; scikit-learn's Barnes–Hut code uses
  another kernel exponent there, so 3-D maps differ. 2-D is the same.
- `UMAP` has umap-learn's main parameters and its classic layout. Without `random_state` all threads
  move points at once: faster, but not reproducible.
- Maps aren't point-for-point equal to umap-learn's, as the random numbers differ. Above 10,000 rows
  the neighbors come from {class}`kanok.HNSW`.
- Not supported: t-SNE `transform`, supervised or parametric UMAP, other metrics, sparse input.

API: {class}`kanok.TSNE`, {class}`kanok.UMAP`.
