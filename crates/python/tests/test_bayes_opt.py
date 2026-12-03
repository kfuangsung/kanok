"""kanok.BayesianOptimizer and kanok.bayes_opt.minimize on standard test functions.

Thresholds are loose on purpose: they separate a working optimizer from a broken
one, with fixed seeds and medians. The README compares with other libraries.
"""

import numpy as np
import pytest

import kanok
from kanok.bayes_opt import BayesianOptimizer, minimize

BRANIN_BOUNDS = [(-5.0, 10.0), (0.0, 15.0)]
BRANIN_MIN = 0.39788735772973816
HARTMANN6_MIN = -3.3223680114155147


def branin(x):
    b, c, t = 5.1 / (4 * np.pi**2), 5 / np.pi, 1 / (8 * np.pi)
    return (x[1] - b * x[0] ** 2 + c * x[0] - 6) ** 2 + 10 * (1 - t) * np.cos(x[0]) + 10


def hartmann6(x):
    a = np.array([1.0, 1.2, 3.0, 3.2])
    A = np.array(
        [
            [10, 3, 17, 3.5, 1.7, 8],
            [0.05, 10, 17, 0.1, 8, 14],
            [3, 3.5, 1.7, 10, 17, 8],
            [17, 8, 0.05, 10, 0.1, 14],
        ]
    )
    P = 1e-4 * np.array(
        [
            [1312, 1696, 5569, 124, 8283, 5886],
            [2329, 4135, 8307, 3736, 1004, 9991],
            [2348, 1451, 3522, 2883, 3047, 6650],
            [4047, 8828, 8732, 5743, 1091, 381],
        ]
    )
    return -np.sum(a * np.exp(-np.sum(A * (np.asarray(x) - P) ** 2, axis=1)))


def random_search(func, bounds, n, seed):
    lo, hi = np.array(bounds).T
    return min(func(x) for x in np.random.default_rng(seed).uniform(lo, hi, (n, len(lo))))


def test_reference_functions_have_the_published_minima():
    assert branin([np.pi, 2.275]) == pytest.approx(BRANIN_MIN, abs=1e-9)
    x = [0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573]
    assert hartmann6(x) == pytest.approx(HARTMANN6_MIN, abs=1e-6)


@pytest.mark.parametrize("acq_func", ["ei", "lcb"])
def test_branin(acq_func):
    runs = [minimize(branin, BRANIN_BOUNDS, n_calls=35, acq_func=acq_func, random_state=s) for s in range(5)]
    regret = np.median([r.fun for r in runs]) - BRANIN_MIN
    baseline = np.median([random_search(branin, BRANIN_BOUNDS, 35, s) for s in range(5)]) - BRANIN_MIN
    assert regret < 0.01
    assert regret < 0.1 * baseline


def test_hartmann6():
    bounds = [(0.0, 1.0)] * 6
    runs = [minimize(hartmann6, bounds, n_calls=60, random_state=s) for s in range(5)]
    regret = np.median([r.fun for r in runs]) - HARTMANN6_MIN
    baseline = np.median([random_search(hartmann6, bounds, 60, s) for s in range(5)]) - HARTMANN6_MIN
    assert regret < 0.3
    assert regret < 0.5 * baseline


def test_noisy_objective():
    errors = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        res = minimize(
            lambda x: branin(x) + rng.normal(scale=1.0), BRANIN_BOUNDS, n_calls=50, random_state=seed
        )
        errors.append(branin(res.x) - BRANIN_MIN)
    assert np.median(errors) < 1.0


def test_log_uniform_dimension():
    res = minimize(
        lambda x: (np.log10(x[0]) + 3) ** 2, [(1e-6, 10.0, "log-uniform")], n_calls=20, n_initial_points=5, random_state=0
    )
    assert res.x[0] == pytest.approx(1e-3, rel=0.05)


@pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
def test_one_dimension_and_scale_of_y(scale):
    res = minimize(
        lambda x: scale * (np.sin(3 * x[0]) + 0.1 * x[0] ** 2), [(-3, 3)], n_calls=25, n_initial_points=5, random_state=0
    )
    grid = np.linspace(-3, 3, 100_001)
    assert res.fun / scale == pytest.approx((np.sin(3 * grid) + 0.1 * grid**2).min(), abs=1e-3)


def test_optimum_on_the_boundary():
    res = minimize(lambda x: x[0] - 2 * x[1], [(0, 1), (-1, 3)], n_calls=20, n_initial_points=5, random_state=0)
    np.testing.assert_allclose(res.x, [0, 3], atol=1e-3)


def test_constant_objective_and_bounds():
    bounds = [(-1.0, 2.0), (1e-3, 1.0, "log-uniform")]
    res = minimize(lambda x: 1.0, bounds, n_calls=15, n_initial_points=5, random_state=0)
    assert res.fun == 1.0
    res = minimize(lambda x: x[0] * np.log(x[1]), bounds, n_calls=25, random_state=0)
    for j, (lo, hi) in enumerate([(-1, 2), (1e-3, 1)]):
        assert (res.x_iters[:, j] >= lo).all() and (res.x_iters[:, j] <= hi).all()


def test_deterministic_function_is_not_evaluated_twice_at_a_point():
    res = minimize(branin, BRANIN_BOUNDS, n_calls=45, noise=0.0, random_state=3)
    assert len(np.unique(res.x_iters, axis=0)) == 45


def test_ask_tell_matches_minimize_and_replays():
    ref = minimize(branin, BRANIN_BOUNDS, n_calls=16, random_state=4)
    opt = BayesianOptimizer(BRANIN_BOUNDS, random_state=4)
    for _ in range(16):
        x = opt.ask()
        np.testing.assert_array_equal(x, opt.ask())
        opt.tell(x, branin(x))
    np.testing.assert_array_equal(opt.x_iters_, ref.x_iters)
    np.testing.assert_array_equal(opt.func_vals_, ref.func_vals)
    np.testing.assert_array_equal(opt.best_x_, ref.x)
    assert opt.best_y_ == ref.fun == ref.func_vals.min()
    replay = BayesianOptimizer(BRANIN_BOUNDS, random_state=4)
    for x, y in zip(ref.x_iters, ref.func_vals):
        replay.tell(x, y)
    np.testing.assert_array_equal(replay.ask(), opt.ask())


def test_x0_counts_toward_calls():
    one = minimize(branin, BRANIN_BOUNDS, n_calls=12, x0=[3.0, 2.0], random_state=0)
    np.testing.assert_array_equal(one.x_iters[0], [3.0, 2.0])
    assert len(one.func_vals) == 12
    two = minimize(branin, BRANIN_BOUNDS, n_calls=2, x0=[[3.0, 2.0], [0.0, 1.0]])
    np.testing.assert_array_equal(two.x_iters, [[3.0, 2.0], [0.0, 1.0]])


def test_objective_may_modify_its_argument():
    def f(x):
        value = branin(x)
        x[:] = 0
        return value

    a = minimize(f, BRANIN_BOUNDS, n_calls=13, random_state=0)
    b = minimize(branin, BRANIN_BOUNDS, n_calls=13, random_state=0)
    np.testing.assert_array_equal(a.x_iters, b.x_iters)


def test_errors():
    for bounds in ([], [(1, 0)], [(0, 1, "log-uniform")], [(0, 1, "cubic")], [(0,)], [(0, np.inf)], [(np.nan, 1)]):
        with pytest.raises(ValueError):
            BayesianOptimizer(bounds)
    for kw in (
        {"n_initial_points": 0},
        {"n_initial_points": 2.5},
        {"acq_func": "pi"},
        {"noise": "none"},
        {"noise": -1.0},
        {"xi": -0.1},
        {"acq_func": "lcb", "kappa": np.nan},
        {"random_state": -1},
    ):
        with pytest.raises(ValueError):
            BayesianOptimizer([(0, 1)], **kw)
    opt = kanok.BayesianOptimizer([(0, 1), (0, 1)])
    assert opt.x_iters_.shape == (0, 2) and opt.func_vals_.shape == (0,)
    with pytest.raises(ValueError):
        opt.best_x_
    for x, y in (([0.5], 1.0), ([0.5, 2.0], 1.0), ([0.5, np.nan], 1.0), ([0.5, 0.5], np.nan), ([0.5, 0.5], [1.0, 2.0])):
        with pytest.raises(ValueError):
            opt.tell(x, y)
    assert len(opt.func_vals_) == 0
    with pytest.raises(ValueError):
        minimize(branin, BRANIN_BOUNDS, n_calls=0)
    with pytest.raises(ValueError):
        minimize(branin, BRANIN_BOUNDS, n_calls=1, x0=[[1.0, 1.0], [2.0, 2.0]])
