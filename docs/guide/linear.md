# 📈 Linear models

Same objectives, parameters and fitted attributes as scikit-learn.

```python
import numpy as np
from kanok import Lasso, LinearRegression, LogisticRegression, Ridge

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 10))
y = X @ np.arange(10) + rng.normal(size=500)
labels = y > 0

model = Lasso(alpha=0.1).fit(X, y)         # coordinate descent
model.coef_, model.intercept_, model.n_iter_
model.predict(X)
model.score(X, y)                          # R²

Ridge(alpha=1.0).fit(X, y)                 # Cholesky (SVD fallback)
LinearRegression().fit(X, y)               # least squares via QR + SVD
LinearRegression(solver="gd").fit(X, y)    # or gradient descent

clf = LogisticRegression(C=1.0).fit(X, labels)  # Newton's method; two classes
clf.predict_proba(X)                       # (n, 2), columns in clf.classes_ order
```

Inputs are cast to `float64`. Iterative solvers that reach `max_iter` emit a
{class}`kanok.linear_model.ConvergenceWarning`.

API: {class}`kanok.LinearRegression`, {class}`kanok.Ridge`, {class}`kanok.Lasso`,
{class}`kanok.LogisticRegression`.
