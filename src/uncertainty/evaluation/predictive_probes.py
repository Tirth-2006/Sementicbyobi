"""Nested cross-validated logistic-regression probes."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import get_evaluation_setting


def _configured_seed() -> int:
    seed = get_evaluation_setting("random_seed")
    if type(seed) is not int:
        raise ValueError("Configured evaluation random seed must be an integer")
    return seed


DEFAULT_OUTER_FOLDS = 5
DEFAULT_INNER_FOLDS = 5
DEFAULT_OUTER_REPEATS = 5
DEFAULT_REGULARIZATION_GRID = (0.1, 1.0)
DEFAULT_THRESHOLD = 0.5


def make_model(
    features: np.ndarray | None = None, seed: int | None = None
) -> Pipeline:
    """StandardScaler + lbfgs logistic regression (scaler fit per training fold)."""
    seed = _configured_seed() if seed is None else seed
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(solver="lbfgs", max_iter=1000, random_state=seed),
            ),
        ]
    )


def nested_oof(
    features: np.ndarray,
    y: np.ndarray,
    *,
    seed: int | None = None,
    outer_folds: int = DEFAULT_OUTER_FOLDS,
    inner_folds: int = DEFAULT_INNER_FOLDS,
    outer_repeats: int = DEFAULT_OUTER_REPEATS,
    min_examples_per_class_per_fold: int = 1,
    regularization_grid: Sequence[float] = DEFAULT_REGULARIZATION_GRID,
    threshold: float = DEFAULT_THRESHOLD,
    n_jobs: int | None = -1,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Out-of-fold P(correct), thresholded predictions, and best C per fold.

    The inner loop selects ``C`` by AUROC on the training fold only.
    """
    if features.ndim != 2 or features.shape[0] != len(y):
        raise ValueError("Features must be a 2D array aligned with labels")
    seed = _configured_seed() if seed is None else seed
    if not np.isfinite(features).all():
        raise ValueError("Features contain non-finite values")
    if outer_folds < 2 or inner_folds < 2 or outer_repeats < 1:
        raise ValueError("CV folds must be at least 2 and repeats must be positive")
    if min_examples_per_class_per_fold < 1:
        raise ValueError("Minimum examples per class per fold must be positive")
    if set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError("Nested evaluation requires binary labels {0, 1}")
    class_counts = np.bincount(y.astype(int), minlength=2)
    if class_counts.min() < outer_folds * min_examples_per_class_per_fold:
        raise ValueError(
            "Each class needs at least "
            f"{outer_folds * min_examples_per_class_per_fold} examples to fill "
            "the outer test folds"
        )

    if outer_repeats == 1:
        outer = StratifiedKFold(
            n_splits=outer_folds, shuffle=True, random_state=seed
        )
    else:
        outer = RepeatedStratifiedKFold(
            n_splits=outer_folds,
            n_repeats=outer_repeats,
            random_state=seed,
        )
    score_sums = np.zeros(len(y), dtype=float)
    score_counts = np.zeros(len(y), dtype=np.int64)
    best_c_by_fold: list[float] = []
    for fold, (train, test) in enumerate(outer.split(features, y)):
        train_counts = np.bincount(y[train].astype(int), minlength=2)
        test_counts = np.bincount(y[test].astype(int), minlength=2)
        if test_counts.min() < min_examples_per_class_per_fold:
            raise ValueError(
                f"Outer fold {fold} has fewer than "
                f"{min_examples_per_class_per_fold} examples of one class"
            )
        required_inner_examples = inner_folds * min_examples_per_class_per_fold
        if train_counts.min() < required_inner_examples:
            raise ValueError(
                f"Outer fold {fold} training split has fewer than "
                f"{required_inner_examples} examples of one class required by "
                f"{inner_folds}-fold inner CV"
            )
        inner = StratifiedKFold(
            n_splits=inner_folds, shuffle=True, random_state=seed + fold + 1
        )
        search = GridSearchCV(
            make_model(features, seed),
            {"classifier__C": list(regularization_grid)},
            scoring="roc_auc",
            cv=inner,
            refit=True,
            n_jobs=n_jobs,
        )
        search.fit(features[train], y[train])
        score_sums[test] += search.predict_proba(features[test])[:, 1]
        score_counts[test] += 1
        best_c_by_fold.append(float(search.best_params_["classifier__C"]))
    if np.any(score_counts == 0):
        raise ValueError("Nested evaluation did not produce all OOF scores")
    scores = score_sums / score_counts
    if not np.isfinite(scores).all():
        raise ValueError("Nested evaluation produced non-finite OOF scores")
    predictions = (scores >= threshold).astype(int)
    return scores, predictions, best_c_by_fold
