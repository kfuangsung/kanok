# 🌳 Trees and ensembles

scikit-learn's algorithms, parameter names and defaults. Classifiers take any labels and any number
of classes, and all accept `sample_weight`.

```python
import numpy as np
from kanok import DecisionTreeClassifier, GradientBoostingClassifier, RandomForestRegressor

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 10))
y = X[:, 0] * X[:, 1] + 0.1 * rng.normal(size=500)
labels = np.where(y > 0, "up", "down")

tree = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10).fit(X, labels)
tree.predict_proba(X)
tree.feature_importances_
tree.tree_.feature, tree.tree_.threshold     # node arrays named like scikit-learn's tree_

forest = RandomForestRegressor(n_estimators=50, random_state=0).fit(X, y)  # trees in parallel
forest.score(X, y)

gb = GradientBoostingClassifier(learning_rate=0.1, max_depth=3).fit(X, labels)
gb.decision_function(X)
gb.train_score_
```

Features are cast to `float32`, as scikit-learn does for trees, and NaN is rejected.
`random_state=None` draws a seed from NumPy's global random numbers.

## XGBoost

`XGBRegressor` and `XGBClassifier` are XGBoost's CPU `hist` algorithm, with its parameter names and
defaults. They grow the same trees as the xgboost library wherever both cut the features into the
same bins: always when a feature has at most `max_bin` distinct values. With more, XGBoost places
its cuts with an approximate sketch and kanok at exact quantiles. NaN marks a missing value, and
each split learns which side those go to.

```python
import numpy as np
from kanok import XGBClassifier, XGBRegressor

rng = np.random.default_rng(0)
X = rng.normal(size=(2_000, 10)).astype(np.float32)
X[rng.random(X.shape) < 0.1] = np.nan                       # missing values are allowed
y = np.nan_to_num(X[:, 0]) * 2 + np.nan_to_num(X[:, 1]) + 0.1 * rng.normal(size=2_000)
labels = np.where(y > 0, "up", "down")

reg = XGBRegressor(max_depth=4, learning_rate=0.1, reg_lambda=1.0).fit(X, y)
reg.predict(X)
reg.feature_importances_                                    # mean gain per feature

clf = XGBClassifier(n_estimators=500, learning_rate=0.1, early_stopping_rounds=10)
clf.fit(X[:1_500], labels[:1_500], eval_set=[(X[1_500:], labels[1_500:])])
clf.best_iteration_, clf.evals_result_[:3]
clf.predict_proba(X[1_500:])
```

Training uses all cores (limit with `RAYON_NUM_THREADS`), and the model is the same on any number
of them. Row and feature sampling (`subsample`, `colsample_bytree`) draw differently from
XGBoost's. Not included: ranking, `dart` and `gblinear`, categorical features, sparse input,
custom objectives, `grow_policy="lossguide"`, and XGBoost's model files.

## LightGBM

`LGBMRegressor` and `LGBMClassifier` are LightGBM's CPU `gbdt`, with its parameter names and
defaults. They find the bins on the same sample of rows, grow each tree leaf by leaf (the leaf whose
best split gains the most is split next, up to `num_leaves`), and draw bags, features and GOSS
samples with LightGBM's own random numbers, so they grow the same trees as the lightgbm library on
one thread, node by node. NaN marks a missing value. Columns named in `categorical_feature` hold
categories, split as LightGBM splits them.

```python
import numpy as np
from kanok import LGBMClassifier, LGBMRegressor

rng = np.random.default_rng(0)
X = rng.normal(size=(2_000, 10)).astype(np.float32)
X[:, 9] = rng.integers(0, 12, 2_000)                         # a column of 12 categories
X[rng.random(X.shape) < 0.1] = np.nan                       # missing values are allowed
y = np.nan_to_num(X[:, 0]) * 2 + np.nan_to_num(X[:, 9]) % 3 + 0.1 * rng.normal(size=2_000)
labels = np.where(y > 1, "up", "down")

reg = LGBMRegressor(num_leaves=15, learning_rate=0.1).fit(X, y, categorical_feature=[9])
reg.predict(X)
reg.feature_importances_                                    # splits per feature

clf = LGBMClassifier(n_estimators=500, early_stopping_round=10, data_sample_strategy="goss")
clf.fit(X[:1_500], labels[:1_500], eval_set=[(X[1_500:], labels[1_500:])])
clf.best_iteration_, clf.evals_result_["valid_0"]["binary_logloss"][:3]
clf.predict_proba(X[1_500:])
```

Training uses all cores (limit with `RAYON_NUM_THREADS`), and the model is the same on any number
of them. GOSS draws its rows as lightgbm does on one thread. Not included: `dart` and `rf`, EFB
(feature bundling, which changes speed but not the trees), ranking, custom objectives, linear trees,
monotone constraints, sparse input, and LightGBM's model files.

API: {class}`kanok.DecisionTreeClassifier`, {class}`kanok.DecisionTreeRegressor`,
{class}`kanok.RandomForestClassifier`, {class}`kanok.RandomForestRegressor`,
{class}`kanok.GradientBoostingClassifier`, {class}`kanok.GradientBoostingRegressor`,
{class}`kanok.XGBClassifier`, {class}`kanok.XGBRegressor`, {class}`kanok.LGBMClassifier`,
{class}`kanok.LGBMRegressor`.
