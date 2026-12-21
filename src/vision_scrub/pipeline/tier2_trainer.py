from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

logger = logging.getLogger(__name__)


def _make_logistic_regression(c_value: float) -> LogisticRegression:
    """Create LogisticRegression compatible with both sklearn <1.10 (C) and >=1.10 (alpha)."""
    try:
        return LogisticRegression(
            alpha=1.0 / c_value, class_weight="balanced", max_iter=1000, random_state=42
        )
    except TypeError:
        return LogisticRegression(
            C=c_value, class_weight="balanced", max_iter=1000, random_state=42
        )


@dataclass
class Tier2Classifier:
    """Lightweight regularized linear probe trained on frozen vision embeddings."""

    embedder_name: str = "color_hog"
    use_hand_landmarks: bool = True
    temporal_mode: str = "static"
    model: LogisticRegression | None = None
    best_c: float = 1.0
    cv_f1: float = 0.0
    cv_precision: float = 0.0
    cv_recall: float = 0.0
    n_positive: int = 0
    n_negative: int = 0
    feature_dim: int = 0
    metadata: dict = field(default_factory=dict)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Tier2Classifier":
        """Fit regularized LogisticRegression selecting C via stratified CV."""
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int32)
        if X.ndim != 2 or X.shape[0] != y.shape[0]:
            raise ValueError(f"Mismatched shapes X={X.shape}, y={y.shape}")

        self.n_positive = int(np.sum(y == 1))
        self.n_negative = int(np.sum(y == 0))
        self.feature_dim = int(X.shape[1])

        if self.n_positive < 1 or self.n_negative < 1:
            raise ValueError(
                f"Tier 2 training needs both positive and negative examples "
                f"(got pos={self.n_positive}, neg={self.n_negative})."
            )

        min_class = min(self.n_positive, self.n_negative)
        c_candidates = [0.1, 1.0, 10.0]

        if min_class >= 2:
            n_splits = min(5, min_class)
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            best_score = -1.0
            best_c = 1.0
            best_metrics = (0.0, 0.0, 0.0)

            for c in c_candidates:
                preds = np.zeros_like(y)
                for train_idx, val_idx in skf.split(X, y):
                    clf = _make_logistic_regression(c)
                    clf.fit(X[train_idx], y[train_idx])
                    preds[val_idx] = clf.predict(X[val_idx])

                f1 = float(f1_score(y, preds, zero_division=0))
                prec = float(precision_score(y, preds, zero_division=0))
                rec = float(recall_score(y, preds, zero_division=0))
                if f1 > best_score:
                    best_score = f1
                    best_c = c
                    best_metrics = (f1, prec, rec)

            self.best_c = best_c
            self.cv_f1, self.cv_precision, self.cv_recall = best_metrics
        else:
            self.best_c = 1.0
            self.cv_f1 = self.cv_precision = self.cv_recall = 0.0

        final_clf = _make_logistic_regression(self.best_c)
        final_clf.fit(X, y)
        self.model = final_clf
        logger.info(
            "Fitted Tier2Classifier (pos=%d, neg=%d, C=%.1f, CV F1=%.3f, P=%.3f, R=%.3f)",
            self.n_positive,
            self.n_negative,
            self.best_c,
            self.cv_f1,
            self.cv_precision,
            self.cv_recall,
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return positive-class probability for each row in X."""
        if self.model is None:
            raise RuntimeError("Tier2Classifier is not fitted yet.")
        X = np.asarray(X, dtype=np.float32)
        if X.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        return self.model.predict_proba(X)[:, 1].astype(np.float32)

    def select_uncertain(
        self, X: np.ndarray, unlabeled_ids: list[str], k: int = 15
    ) -> list[str]:
        """Return up to k unlabeled IDs whose predicted probability is closest to 0.5."""
        if not unlabeled_ids or X.shape[0] == 0:
            return []
        probs = self.predict_proba(X)
        uncertainty = np.abs(probs - 0.5)
        order = np.argsort(uncertainty)[:k]
        return [unlabeled_ids[int(i)] for i in order]

    def save(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, dest)
        logger.info("Saved Tier2Classifier to %s", dest)
        return dest

    @classmethod
    def load(cls, path: str | Path) -> "Tier2Classifier":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected Tier2Classifier in {path}, got {type(obj)}")
        return obj
