"""Recursive elimination of logical descriptors on the current fitting rows."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


def resolve_feature_groups(n_columns, feature_groups):
    """Return one logical feature name per numeric input column."""
    if n_columns < 1:
        raise ValueError("RFE requires at least one feature column.")
    if feature_groups is None:
        return tuple(f"x{i}" for i in range(n_columns))
    if isinstance(feature_groups, str):
        raise ValueError("Pass a sequence of group names, one per encoded column.")
    groups = tuple(feature_groups)
    if len(groups) != n_columns or any(not isinstance(g, str) or not g for g in groups):
        raise ValueError("feature_groups must contain one nonempty group name per encoded column.")
    return groups


class GroupedRFE(SelectorMixin, BaseEstimator):
    """Select logical features while keeping all encoded columns of each group.

    `feature_groups` names one group per input column in matrix order. For
    example, all four one-hot columns for secondary structure share "S02".
    The input must already be imputed. Groups that are constant on the fitting
    rows are ineligible. When fewer groups vary than requested, all varying
    groups are retained.

    At each elimination step, fit an L2 logistic regression on standardized
    columns. Sum squared coefficients across classes and average across the
    encoded columns of a group. Remove the group with the lowest score, using
    input group order to break ties. The returned columns keep their original
    values and order. `selected_groups_` lists the retained group names.
    `ranking_` gives each encoded column its group's rank (1 for retained
    groups, the largest rank for constant groups).
    """

    def __init__(self, n_groups_to_select: int, feature_groups: tuple[str, ...]):
        self.n_groups_to_select = n_groups_to_select
        self.feature_groups = feature_groups

    def fit(self, X, y):
        """Learn a group mask from this fitting subset's features and labels."""
        if (isinstance(self.n_groups_to_select, bool)
                or not isinstance(self.n_groups_to_select, Integral)
                or self.n_groups_to_select < 1):
            raise ValueError("n_groups_to_select must be a positive integer.")
        if y is None:
            raise ValueError("GroupedRFE requires class labels.")
        X, y = validate_data(self, X, y, dtype=np.float64)
        check_classification_targets(y)
        if np.unique(y).size < 2:
            raise ValueError("GroupedRFE requires at least two classes.")

        groups = np.asarray(resolve_feature_groups(X.shape[1], self.feature_groups))
        varying = np.any(X != X[0], axis=0)
        active = [name for name in dict.fromkeys(groups) if varying[groups == name].any()]
        if not active:
            raise ValueError("GroupedRFE found no varying feature group on the fitting rows.")

        target = min(self.n_groups_to_select, len(active))
        ranking = np.full(X.shape[1], len(active) - target + 2, dtype=int)
        standardized = StandardScaler().fit_transform(X)
        while len(active) > target:
            mask = np.isin(groups, active)
            current_groups = groups[mask]
            ranker = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)
            ranker.fit(standardized[:, mask], y)
            column_scores = np.square(ranker.coef_).sum(axis=0)
            scores = [column_scores[current_groups == name].mean() for name in active]
            weakest = active.pop(int(np.argmin(scores)))
            ranking[groups == weakest] = len(active) - target + 2

        self.selected_groups_ = tuple(active)
        self.support_ = np.isin(groups, active)
        ranking[self.support_] = 1
        self.ranking_ = ranking
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "support_")
        return self.support_
