"""Bayesian optimization: minimize a function that is expensive to evaluate.

A Gaussian process (Matern 5/2, one length scale per dimension) models the
values seen so far; the next point maximizes an acquisition function under it.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass

import numpy as np

from kanok import _kanok
from kanok._base import _seed

__all__ = ["BayesianOptimizer", "OptimizeResult", "minimize"]


def _space(bounds) -> list[tuple[float, float, bool]]:
    space = []
    for b in bounds:
        b = tuple(b)
        if len(b) not in (2, 3) or (len(b) == 3 and b[2] not in ("uniform", "log-uniform")):
            raise ValueError(f'each bound must be (low, high) or (low, high, "log-uniform"), got {b!r}')
        space.append((float(b[0]), float(b[1]), len(b) == 3 and b[2] == "log-uniform"))
    return space


def _count(value, name: str) -> int:
    if not (isinstance(value, numbers.Integral) and value >= 1):
        raise ValueError(f"{name} must be an int >= 1, got {value!r}")
    return int(value)


class BayesianOptimizer:
    """Suggests points to evaluate (``ask``) and learns from the results (``tell``).

    Args:
        bounds: one ``(low, high)`` per dimension, or ``(low, high, "log-uniform")``
            to search it on a log scale.
        n_initial_points: observations to collect before using the model (default
            10), suggested from a Latin hypercube. Points told unasked count too.
        acq_func: ``"ei"`` (expected improvement, default) or ``"lcb"`` (lower
            confidence bound).
        xi: for ``"ei"``: improvement to require, in units of ``y`` (default 0).
        kappa: for ``"lcb"``: how many standard deviations below the mean (default 1.96).
        noise: variance of the noise in ``y``, or ``"estimate"`` (default); use 0
            for a deterministic function.
        random_state: with the same seed and observations, suggestions are the same.
    """

    def __init__(
        self,
        bounds,
        *,
        n_initial_points: int = 10,
        acq_func: str = "ei",
        xi: float = 0.0,
        kappa: float = 1.96,
        noise="estimate",
        random_state=None,
    ):
        if isinstance(noise, str) and noise != "estimate":
            raise ValueError(f'noise must be "estimate" or a number >= 0, got {noise!r}')
        space = _space(bounds)
        self._inner = _kanok.BayesOpt(
            space,
            n_initial_points=_count(n_initial_points, "n_initial_points"),
            acq_func=acq_func,
            xi=float(xi),
            kappa=float(kappa),
            noise=None if isinstance(noise, str) else float(noise),
            random_state=_seed(random_state),
        )
        self._n_dims = len(space)
        self._x: list[np.ndarray] = []
        self._y: list[float] = []

    def ask(self) -> np.ndarray:
        """The next point to evaluate; the same one until the next ``tell``."""
        return np.array(self._inner.ask())

    def tell(self, x, y) -> None:
        """Reports the value ``y`` at ``x``, which need not have been asked for."""
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        if x.ndim != 1:
            raise ValueError(f"x must be one point (1-D), got shape {x.shape}")
        y = np.asarray(y, dtype=np.float64)
        if y.size != 1:
            raise ValueError(f"y must be a single number, got shape {y.shape}")
        y = float(y.reshape(()))
        self._inner.tell(x.tolist(), y)
        self._x.append(x.copy())
        self._y.append(y)

    @property
    def x_iters_(self) -> np.ndarray:
        """Observed points, ``(n, n_dims)``, in the order told."""
        return np.array(self._x).reshape(len(self._x), self._n_dims)

    @property
    def func_vals_(self) -> np.ndarray:
        """Observed values."""
        return np.array(self._y)

    def _best(self) -> int:
        if not self._y:
            raise ValueError("no observations yet; call tell first")
        return int(np.argmin(self._y))

    @property
    def best_x_(self) -> np.ndarray:
        """The observed point with the lowest value."""
        return self._x[self._best()].copy()

    @property
    def best_y_(self) -> float:
        """The lowest observed value."""
        return self._y[self._best()]


@dataclass
class OptimizeResult:
    """Outcome of :func:`kanok.bayes_opt.minimize`."""

    x: np.ndarray
    """The evaluated point with the lowest value."""
    fun: float
    """Its value."""
    x_iters: np.ndarray
    """Every evaluated point, in order."""
    func_vals: np.ndarray
    """Their values."""


def minimize(
    func,
    bounds,
    *,
    n_calls: int = 30,
    x0=None,
    n_initial_points: int = 10,
    acq_func: str = "ei",
    xi: float = 0.0,
    kappa: float = 1.96,
    noise="estimate",
    random_state=None,
) -> OptimizeResult:
    """Minimizes ``func(x)`` over a box with ``n_calls`` evaluations.

    ``x0`` is a point, or a list of points, to evaluate first; they count toward
    ``n_calls`` and ``n_initial_points``. The other arguments are those of
    :class:`kanok.BayesianOptimizer`.
    """
    n_calls = _count(n_calls, "n_calls")
    opt = BayesianOptimizer(
        bounds,
        n_initial_points=n_initial_points,
        acq_func=acq_func,
        xi=xi,
        kappa=kappa,
        noise=noise,
        random_state=random_state,
    )
    start = [] if x0 is None else list(np.atleast_2d(np.asarray(x0, dtype=np.float64)))
    if len(start) > n_calls:
        raise ValueError(f"x0 has {len(start)} points but n_calls is {n_calls}")
    for i in range(n_calls):
        x = start[i] if i < len(start) else opt.ask()
        opt.tell(x, func(x.copy()))
    return OptimizeResult(opt.best_x_, opt.best_y_, opt.x_iters_, opt.func_vals_)
