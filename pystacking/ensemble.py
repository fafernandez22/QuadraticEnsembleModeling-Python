"""Independent bootstrap training, then holdout aggregation (both papers)."""
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from .weights import METHODS, MV, estimate_weights


def base_learners(method, seed):
    if method in MV:
        return [LinearRegression() for _ in range(10)]
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    # Neurocomputing Table 4; (100, 1) follows the table rather than the prose.
    return [LinearRegression(),
            DecisionTreeRegressor(max_depth=10, random_state=seed),
            MLPRegressor(hidden_layer_sizes=(10,), max_iter=10000, random_state=seed),
            MLPRegressor(hidden_layer_sizes=(100, 1), max_iter=10000, random_state=seed+1),
            KNeighborsRegressor(n_neighbors=5)]


class BootstrapPool:
    """Train base learners only on bootstraps of the base-training subset."""

    def __init__(self, method, seed=42, validation_size=0.25, estimators=None):
        if method not in METHODS:
            raise ValueError(f'Unknown method: {method}')
        self.method = method
        self.seed = seed
        self.validation_size = validation_size
        self.estimators = estimators

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        if X.ndim != 2 or y.shape != (len(X),) or not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Expected finite 2D X and 1D y")
        t, v = train_test_split(
            np.arange(len(X)), test_size=self.validation_size, random_state=self.seed)
        scaler = StandardScaler().fit(X[t])
        X_train = scaler.transform(X[t])
        rng = np.random.default_rng(self.seed)
        templates = base_learners(self.method, self.seed) if self.estimators is None else list(self.estimators)
        if len(templates) < 2:
            raise ValueError("At least two base learners are required")
        models, bootstrap_indices = [], []
        for template in templates:
            draws = rng.integers(len(t), size=len(t))
            bootstrap_indices.append(t[draws])
            models.append(clone(template).fit(X_train[draws], y[t[draws]]))
        validation_predictions = np.column_stack([model.predict(scaler.transform(X[v])) for model in models])
        self.train_indices_, self.validation_indices_ = t, v
        self.scaler_, self.models_, self.bootstrap_indices_ = scaler, models, bootstrap_indices
        self.validation_predictions_, self.validation_targets_ = validation_predictions, y[v].copy()
        return self

    def predict_members(self, X):
        if not hasattr(self, "models_"):
            raise ValueError("Fit the pool before predicting")
        X = self.scaler_.transform(np.asarray(X, float))
        return np.column_stack([model.predict(X) for model in self.models_])


class StackingRegressor:
    """Fit one of the proposed methods; custom sklearn-style learners optional."""

    def __init__(self, method="GDEM-NC", lam=0.1, delta=0., seed=42,
                 validation_size=0.25, estimators=None):
        if method not in METHODS:
            raise ValueError(f"Unknown method: {method}")
        self.method, self.lam, self.delta = method, lam, delta
        self.seed, self.validation_size, self.estimators = seed, validation_size, estimators

    def fit(self, X, y):
        pool = BootstrapPool(self.method, self.seed, self.validation_size, self.estimators).fit(X, y)
        weights, diagnostics = estimate_weights(
            pool.validation_predictions_, pool.validation_targets_,
            self.method, self.lam, self.delta)
        self.pool_, self.weights_, self.diagnostics_ = pool, weights, diagnostics
        return self

    def predict(self, X):
        if not hasattr(self, "weights_"):
            raise ValueError("Fit the regressor before predicting")
        return self.pool_.predict_members(X) @ self.weights_
