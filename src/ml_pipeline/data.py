"""Encode the study's descriptors and split input rows by disease class."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn import model_selection

from src.utils.feature_schema import FEATURE_IDS


HOLDOUT_SEEDS = (42, 43, 44, 45, 46)
_DSSP_STATES = ("helix", "strand", "coil", "missing")


def encode_features(
    frame: pd.DataFrame, feature_ids: Sequence[str] = FEATURE_IDS,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Encode all generated CSV features, or a subset in the requested order.

    Returns the numeric matrix and one logical group ID per encoded column.
    S02 contributes four indicator columns (helix, strand, coil, missing)
    with the same group ID. Numeric missing values are left for fold-local
    imputation. Encoding uses a fixed dictionary and learns no statistics.
    """
    ids = (feature_ids,) if isinstance(feature_ids, str) else tuple(feature_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Provide a nonempty sequence of distinct model feature IDs.")
    invalid = set(ids).difference(FEATURE_IDS)
    if invalid:
        raise ValueError(f"Unknown model feature IDs: {sorted(invalid)}")
    columns = []
    groups = []
    for feature in ids:
        values = frame[feature]
        if feature == "S02":
            states = values.astype("string").fillna("missing")
            unknown = set(states.unique()) - set(_DSSP_STATES)
            if unknown:
                raise ValueError(f"Unknown S02 states: {sorted(unknown)}")
            for state in _DSSP_STATES:
                columns.append(states.eq(state).to_numpy(dtype=float))
                groups.append(feature)
        else:
            numeric = values.to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(numeric).any():
                raise ValueError(f"Feature {feature} contains an infinite value.")
            columns.append(numeric)
            groups.append(feature)
    return np.column_stack(columns), tuple(groups)


@dataclass(frozen=True)
class VariantSplit:
    """Store one stratified holdout and its training-only CV folds.

    Attributes:
        split_id: One-based repeat number.
        seed: Seed for the stratified holdout.
        train_idx: Training row positions in the original input frame.
        test_idx: Held-out row positions in the original input frame.
        cv_splits: Fit and validation positions relative to train_idx.
    """

    split_id: int
    seed: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    cv_splits: list[tuple[np.ndarray, np.ndarray]]


def cv_seed(split_seed: int) -> int:
    """Derive the inner CV seed from the holdout or deployment seed.

    Args:
        split_seed: Seed identifying the outer training run.

    Returns:
        Deterministic seed for the shared training CV.
    """
    return split_seed * 100 + 1


def calibration_seed(split_seed: int, fold: int = 0) -> int:
    """Derive the SVM calibration seed for a specific fitting scope.

    Args:
        split_seed: Seed identifying the outer training run.
        fold: One-based inner fold number, or zero for the full training set.

    Returns:
        Deterministic seed shared by models refitted on the same scope.
    """
    return split_seed * 100 + 10 + fold


def _stratified_folds(labels, random_state: int, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    labels = np.asarray(labels)
    counts = np.unique(labels, return_counts=True)[1]
    if len(counts) < 2 or counts.min() < n_splits:
        raise ValueError(f"Stratified splitting needs at least two classes and {n_splits} rows per class.")
    splitter = model_selection.StratifiedKFold(n_splits, shuffle=True, random_state=random_state)
    return list(splitter.split(labels, labels))


def calibration_split(labels, random_state: int, n_splits: int = 2) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create stratified calibration folds with all classes on both sides."""
    return _stratified_folds(labels, random_state, n_splits)


def stratified_cv_split(labels, random_state: int, n_splits: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build stratified folds for tuning and out-of-fold predictions."""
    return _stratified_folds(labels, random_state, n_splits)


def make_variant_split(
    frame: pd.DataFrame, split_id: int, seed: int, *,
    test_size: float = 0.2, inner_cv_folds: int = 3,
) -> VariantSplit:
    """Hold out a stratified test fraction and split the remaining rows for inner CV."""
    labels = frame["label"]
    if labels.isna().any():
        raise ValueError("Every input row requires a label.")
    splitter = model_selection.StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train, test = next(splitter.split(labels, labels))
    train_labels = labels.iloc[train]
    classes = labels.unique()
    test_counts = labels.iloc[test].value_counts().reindex(classes, fill_value=0)
    if train_labels.nunique() != len(classes) or (test_counts < 2).any():
        raise ValueError(f"Split {split_id} needs every class in training and two test rows per class.")
    return VariantSplit(
        split_id=split_id, seed=seed, train_idx=train, test_idx=test,
        cv_splits=stratified_cv_split(train_labels, random_state=cv_seed(seed), n_splits=inner_cv_folds),
    )


def make_splits(frame: pd.DataFrame) -> list[VariantSplit]:
    """Build the five class-stratified holdouts in the study's fixed seed order."""
    return [make_variant_split(frame, i, seed) for i, seed in enumerate(HOLDOUT_SEEDS, 1)]
