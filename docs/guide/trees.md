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

API: {class}`kanok.DecisionTreeClassifier`, {class}`kanok.DecisionTreeRegressor`,
{class}`kanok.RandomForestClassifier`, {class}`kanok.RandomForestRegressor`,
{class}`kanok.GradientBoostingClassifier`, {class}`kanok.GradientBoostingRegressor`.
