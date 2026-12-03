# 🧭 Support vector machines

scikit-learn's `SVC` and `SVR`: linear, RBF, polynomial and sigmoid kernels, any number of classes
(one-vs-one), `sample_weight` and `class_weight`. Scale the features first.

```python
import numpy as np
from kanok import SVC, SVR

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 5))
y = np.sin(X[:, 0]) + 0.1 * rng.normal(size=300)
labels = (X**2).sum(axis=1) > 4

clf = SVC(C=1.0, kernel="rbf", gamma="scale").fit(X, labels)
clf.predict(X)
clf.decision_function(X)
clf.support_vectors_, clf.dual_coef_, clf.intercept_

SVR(kernel="rbf", C=10.0, epsilon=0.1).fit(X, y).predict(X)
```

**Differences from scikit-learn:** kernel values are `float64` (libsvm uses `float32`); `support_`
always indexes the `X` you passed (with zero sample weights, scikit-learn's counts only the other
rows); a kernel value that overflows is an error. Not supported: `probability`, precomputed or
callable kernels, sparse input.

API: {class}`kanok.SVC`, {class}`kanok.SVR`.
