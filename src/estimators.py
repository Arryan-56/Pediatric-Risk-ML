"""Small scikit-learn compatible wrappers used by the training pipeline."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from .config import HIGH_CLASS


def decide(proba, threshold=0.5, high_class=HIGH_CLASS):
    """Safety-first decision rule: predict High risk whenever P(High) >= threshold,
    otherwise pick the most probable of the remaining classes.
    `threshold` may be a scalar or one value per row (group-specific thresholds)."""
    proba = np.asarray(proba)
    thr = np.broadcast_to(np.asarray(threshold, dtype=float), (len(proba),))
    rest = proba.copy()
    rest[:, high_class] = -1.0
    pred = rest.argmax(axis=1)
    pred[proba[:, high_class] >= thr] = high_class
    return pred


class OversampleClassifier(ClassifierMixin, BaseEstimator):
    """Random oversampling of minority classes inside fit() (so cross-validation
    never leaks duplicated rows into the validation fold)."""

    def __init__(self, estimator=None, ratio=0.7, random_state=42):
        self.estimator = estimator
        self.ratio = ratio
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        counts = np.bincount(y)
        target = int(counts.max() * self.ratio)
        rng = np.random.default_rng(self.random_state)
        idx = []
        for c, n in enumerate(counts):
            members = np.where(y == c)[0]
            idx.append(members)
            if n < target:
                idx.append(rng.choice(members, target - n, replace=True))
        idx = np.concatenate(idx)
        rng.shuffle(idx)
        self.estimator_ = clone(self.estimator).fit(X.iloc[idx], y[idx])
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)


class ThresholdedClassifier(ClassifierMixin, BaseEstimator):
    """Wraps a probabilistic classifier and applies the High-risk threshold rule."""

    def __init__(self, estimator=None, threshold=0.5, high_class=HIGH_CLASS, group_thresholds=None):
        self.estimator = estimator
        self.threshold = threshold
        self.high_class = high_class
        self.group_thresholds = group_thresholds  # optional {age_group: threshold}

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        thr = self.threshold
        if self.group_thresholds:
            from .preprocessing import age_group
            thr = np.array([self.group_thresholds[g] for g in age_group(X["age_years"])])
        return decide(self.predict_proba(X), thr, self.high_class)
