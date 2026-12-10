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

    Encoding uses a fixed dictionary and leaves numeric missing values for
    fold-local imputation.

    Args:
        frame: Feature table with one row per sample.
        feature_ids: Distinct feature IDs in the desired output order.

    Returns:
        A numeric matrix and one logical group ID per encoded column. S02
        contributes four columns (helix, strand, coil, missing) with ID S02.

    Raises:
        KeyError: If a requested feature column is missing from the table.
        ValueError: If the selection is empty, contains duplicate or unknown
            IDs, or a feature contains an invalid state or numeric value.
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
    """Split row indices into shuffled folds stratified by class.

    Args:
        labels: Class label for each input row.
        random_state: Seed for shuffling rows within each class.
        n_splits: Number of folds to generate.

    Returns:
        One pair of training and validation index arrays per fold, relative
        to the supplied rows.

    Raises:
        ValueError: If there are fewer than two classes, a class has fewer
            rows than folds, or the fold count is invalid.
    """
    labels = np.asarray(labels)
    counts = np.unique(labels, return_counts=True)[1]
    if len(counts) < 2 or counts.min() < n_splits:
        raise ValueError(f"Stratified splitting needs at least two classes and {n_splits} rows per class.")
    splitter = model_selection.StratifiedKFold(n_splits, shuffle=True, random_state=random_state)
    return list(splitter.split(labels, labels))


def calibration_split(labels, random_state: int, n_splits: int = 2) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create stratified calibration folds with all classes on both sides.

    Args:
        labels: Class label for each row in the current training subset.
        random_state: Seed for shuffling the calibration folds.
        n_splits: Number of folds used for calibration.

    Returns:
        Training and calibration index arrays for each fold, relative to labels.

    Raises:
        ValueError: If the class counts or fold count cannot support the split.
    """
    return _stratified_folds(labels, random_state, n_splits)


def stratified_cv_split(labels, random_state: int, n_splits: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build stratified folds for tuning and out-of-fold predictions.

    Args:
        labels: Class labels for the training rows.
        random_state: Seed for shuffling the folds.
        n_splits: Number of cross-validation folds.

    Returns:
        Training and validation index arrays for each fold, relative to labels.

    Raises:
        ValueError: If the class counts or fold count cannot support the split.
    """
    return _stratified_folds(labels, random_state, n_splits)


def make_variant_split(
    frame: pd.DataFrame, split_id: int, seed: int, *,
    test_size: float = 0.2, inner_cv_folds: int = 3,
) -> VariantSplit:
    """Hold out a stratified test fraction and split the remaining rows for inner CV.

    Args:
        frame: Sample table with a nonmissing class label in each row.
        split_id: One-based repeat number assigned to the result.
        seed: Seed for the holdout and the derived inner-fold seed.
        test_size: Fraction of input rows to hold out.
        inner_cv_folds: Number of stratified folds within the training partition.

    Returns:
        A split with holdout indices relative to frame and fold indices
        relative to its training partition.

    Raises:
        ValueError: If labels are missing, an inner fold cannot represent all
            classes, or a class has fewer than two held-out rows.
    """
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
    """Build the five class-stratified holdouts in the study's fixed seed order.

    Args:
        frame: Sample table with a label column for stratification.

    Returns:
        Five holdouts, each with cross-validation folds for its training rows.

    Raises:
        ValueError: If labels are missing or class counts cannot support a split.
    """
    return [make_variant_split(frame, i, seed) for i, seed in enumerate(HOLDOUT_SEEDS, 1)]
