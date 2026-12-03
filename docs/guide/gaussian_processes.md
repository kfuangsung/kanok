# 🎯 Gaussian processes and Bayesian optimization

## Regression

```python
import numpy as np
from kanok import GaussianProcessRegressor

rng = np.random.default_rng(0)
X = rng.uniform(-3, 3, size=(80, 2))
y = np.sin(X[:, 0]) + 0.1 * rng.normal(size=80)

gp = GaussianProcessRegressor("matern52", ard=True, noise=0.1, normalize_y=True).fit(X, y)
mean, std = gp.predict(X, return_std=True)
gp.variance_, gp.length_scale_, gp.noise_, gp.log_marginal_likelihood_value_
```

The kernel has a fixed form, scikit-learn's `ConstantKernel * (RBF | Matern) + WhiteKernel`: `"rbf"`,
`"matern12"`, `"matern32"` or `"matern52"`, with one length scale or one per feature (`ard=True`).
Any hyperparameter can be held with `..._bounds="fixed"`. Choosing hyperparameters is a nonconvex
problem, so use `n_restarts_optimizer` when it matters.

Not supported: composed or custom kernels, several targets, `sample_y`, classification.

## Bayesian optimization

Minimizes a function that is expensive to evaluate; a Gaussian process chooses each call:

```python
from kanok import BayesianOptimizer
from kanok.bayes_opt import minimize

def loss(x):                     # stands for: train a model, return its validation loss
    learning_rate, momentum = x
    return (np.log10(learning_rate) + 3) ** 2 + (momentum - 0.5) ** 2

bounds = [(1e-5, 1e-1, "log-uniform"), (0.0, 0.9)]
res = minimize(loss, bounds, n_calls=20, random_state=0)
res.x, res.fun
```

Or run the loop yourself:

```python
opt = BayesianOptimizer(bounds, random_state=0)
for _ in range(15):
    x = opt.ask()
    opt.tell(x, loss(x))
opt.best_x_, opt.best_y_
```

Pass `noise=0` for a deterministic function. Suggestions depend only on the seed and the
observations. Integer and categorical dimensions aren't supported.

API: {class}`kanok.GaussianProcessRegressor`, {class}`kanok.BayesianOptimizer`,
{func}`kanok.bayes_opt.minimize`.
