"""Models: a failure-risk ranker and a flaky-failure triage classifier."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, IDX, RANKER_COLS


class Ranker:
    """Gradient-boosted trees giving P(a real failure | commit, test)."""

    def __init__(self, seed: int = 0):
        self.model = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, max_leaf_nodes=31,
            l2_regularization=1.0, early_stopping=False, random_state=seed,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Ranker":
        self.model.fit(X[..., RANKER_COLS].reshape(-1, len(RANKER_COLS)), y)
        return self

    def risk(self, X: np.ndarray) -> np.ndarray:
        """X: (..., n_features) -> risk array of shape (...)."""
        flat = X[..., RANKER_COLS].reshape(-1, len(RANKER_COLS))
        return self.model.predict_proba(flat)[:, 1].reshape(X.shape[:-1])


_TRIAGE_BASE = [
    "cofail_max", "cofail_sum", "cofail_evidence", "static_dep", "same_module",
    "flake_share", "test_rate", "rt_z", "log_runs",
]


def triage_matrix(X: np.ndarray, retry_failed: np.ndarray | None) -> np.ndarray:
    """Build the triage design matrix from rows of failing results.

    ``retry_failed`` is None for the variant that never looks at the rerun.
    """
    cols = [X[:, IDX[n]] for n in _TRIAGE_BASE]
    cols[2] = np.log1p(cols[2])
    if retry_failed is not None:
        cols.append(retry_failed.astype(np.float32))
    return np.column_stack(cols)


class Triage:
    """Logistic regression giving P(failure is flaky). Easy to explain."""

    def __init__(self, use_retry: bool = True):
        self.use_retry = use_retry
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))

    def fit(self, X: np.ndarray, retry_failed: np.ndarray, y_flaky: np.ndarray) -> "Triage":
        self.model.fit(triage_matrix(X, retry_failed if self.use_retry else None), y_flaky)
        return self

    def p_flaky(self, X: np.ndarray, retry_failed: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(
            triage_matrix(X, retry_failed if self.use_retry else None))[:, 1]

    def coefficients(self) -> dict[str, float]:
        names = list(_TRIAGE_BASE) + (["retry_failed"] if self.use_retry else [])
        coef = self.model[-1].coef_[0]
        return {n: float(c) for n, c in zip(names, coef)}


assert all(n in FEATURES for n in _TRIAGE_BASE)
