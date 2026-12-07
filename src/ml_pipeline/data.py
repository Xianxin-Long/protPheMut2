"""Encode the study's descriptors and split unique variants by disease class."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn import model_selection


HOLDOUT_SEEDS = (42, 43, 44, 45, 46)
_MODEL_FEATURES = frozenset(
    "E01 E02 E03 E04 P01 P02 P03 P04 P05 P06 S01 S02 S03 S04 S05 S06 "
    "G01 G02 D01 D02 D03 D04 N01 N02 N03 N04 BLOSUM62".split()
)
_DSSP_STATES = ("helix", "strand", "coil", "missing")


def encode_features(
    frame: pd.DataFrame, feature_ids: Sequence[str],
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Encode requested model descriptors in row and caller-specified column order.

    Returns the numeric matrix and one logical group ID per encoded column.
    S02 contributes four indicator columns (helix, strand, coil, missing)
    with the same group ID. Numeric missing values are left for fold-local
    imputation. Encoding uses a fixed dictionary and learns no statistics.
    """
    ids = (feature_ids,) if isinstance(feature_ids, str) else tuple(feature_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Provide a nonempty sequence of distinct model feature IDs.")
    invalid = set(ids) - _MODEL_FEATURES
    if invalid:
        raise ValueError(f"Unknown model feature IDs: {sorted(invalid)}")
    selected = frame.loc[:, list(ids)]
    if not selected.columns.is_unique:
        raise ValueError("A requested model feature appears more than once in the table.")

    columns = []
    groups = []
    for feature in ids:
        values = selected[feature]
        if not pd.api.types.is_numeric_dtype(values.dtype) or feature == "S02":
            # Also accept CSVs read with keep_default_na=False.
            values = values.astype("string").str.strip()
            values = values.mask(values.str.lower().isin(("", "na", "n/a", "nan", "<na>")))
        if feature == "S02":
            states = values.str.lower().fillna("missing")
            unknown = set(states.unique()) - set(_DSSP_STATES)
            if unknown:
                raise ValueError(f"Unknown S02 states: {sorted(unknown)}")
            for state in _DSSP_STATES:
                columns.append(states.eq(state).to_numpy(dtype=float))
                groups.append(feature)
        else:
            numeric = pd.to_numeric(values, errors="raise").to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(numeric).any():
                raise ValueError(f"Feature {feature} contains an infinite value.")
            columns.append(numeric)
            groups.append(feature)
    return np.column_stack(columns), tuple(groups)


@dataclass(frozen=True)
class VariantSplit:
    """Store one variant-stratified holdout and its training-only CV manifest.

    Attributes:
        split_id: One-based repeat number.
        seed: Seed for the stratified holdout.
        train_idx: Representative row positions in the original input frame.
        test_idx: Held-out row positions in the original input frame.
        cv_splits: Fit and validation positions relative to train_idx.
        cv_seed: Seed for the inner stratified CV.
        calibration_seeds: Seeds for all training rows (index zero), followed
            by the seed for each inner fold's fitting subset in order.
        train_class_counts: Number of distinct training variants per label.
        test_class_counts: Number of distinct test variants per label.
        train_site_count: Number of distinct sites among training variants.
        test_site_count: Number of distinct sites among test variants.
        test_seen_site_fraction: Fraction of test variants at a training site.
    """

    split_id: int
    seed: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    cv_splits: list[tuple[np.ndarray, np.ndarray]]
    cv_seed: int
    calibration_seeds: tuple[int, ...]
    train_class_counts: dict
    test_class_counts: dict
    train_site_count: int
    test_site_count: int
    test_seen_site_fraction: float


def deduplicated_positions(frame: pd.DataFrame) -> np.ndarray:
    """Select one row per curated variant in stable variant-ID order.

    Args:
        frame: Rows for a single reference protein with normalized variant_id,
            site and label columns. Repeated rows must agree on site and label.

    Returns:
        Row positions in frame for use with iloc or an aligned feature matrix.

    Raises:
        ValueError: If identifiers, sites or labels are missing or conflicting.
    """
    identity = frame[["variant_id", "site", "label"]].reset_index(drop=True)
    if identity.isna().any().any():
        raise ValueError("Every training variant requires a variant_id, site and label.")
    identity = identity.drop_duplicates()
    conflicts = identity.loc[identity["variant_id"].duplicated(), "variant_id"]
    if not conflicts.empty:
        raise ValueError(f"Conflicting site or label for variant_id: {conflicts.tolist()}")
    return identity.sort_values("variant_id").index.to_numpy()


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


def calibration_split(labels, random_state: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create two calibration folds with all classes on both sides.

    Args:
        labels: Labels of the current SVM fitting subset, in feature-row order.
        random_state: Preset calibration seed for this fitting scope.

    Returns:
        Fit and calibration row positions within the supplied subset.

    Raises:
        ValueError: If any class has fewer than two rows or only one is present.
    """
    labels = np.asarray(labels)
    counts = np.unique(labels, return_counts=True)[1]
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError("Two-fold SVM calibration needs two variants per class.")
    splitter = model_selection.StratifiedKFold(2, shuffle=True, random_state=random_state)
    return list(splitter.split(labels, labels))


def stratified_cv_split(labels, random_state: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Freeze the first feasible inner CV size, allowing two-fold SVM calibration.

    Args:
        labels: Training labels in feature-matrix order.
        random_state: Preset CV seed, shared across algorithms and feature sets.

    Returns:
        Three stratified fit/validation folds, or two if three are infeasible.
        All positions are local to the supplied training rows.

    Raises:
        ValueError: If no split supports all classes in fit, validation and
            each fitting subset's two stratified calibration folds.
    """
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    for n_splits in (3, 2):
        if len(classes) < 2 or counts.min() < n_splits:
            continue
        splitter = model_selection.StratifiedKFold(
            n_splits, shuffle=True, random_state=random_state,
        )
        folds = list(splitter.split(labels, labels))
        # Each validation fold contains all classes by stratification. Two rows
        # per class on each fit side suffice for both halves of calibration.
        if all(np.unique(labels[fit], return_counts=True)[1].min() >= 2 for fit, _ in folds):
            return folds
    raise ValueError("Training classes cannot support stratified CV and two-fold calibration.")


def make_variant_split(frame: pd.DataFrame, split_id: int, seed: int) -> VariantSplit:
    """Create a single prespecified 80/20 split on sorted, deduplicated variants.

    Args:
        frame: Curated metadata for one protein with variant_id, site and label.
        split_id: One-based repeat number in reporting.
        seed: Preset seed for this holdout.

    Returns:
        Original row positions, local CV folds and variant/site support.

    Raises:
        ValueError: If the preset split or its internal folds lack class support.
    """
    positions = deduplicated_positions(frame)
    variants = frame.iloc[positions]
    labels = variants["label"].to_numpy()
    splitter = model_selection.StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train, test = next(splitter.split(labels, labels))
    train_counts = variants["label"].iloc[train].value_counts().to_dict()
    test_counts = variants["label"].iloc[test].value_counts().to_dict()
    classes = set(labels)
    if (set(train_counts) != classes or set(test_counts) != classes
            or min(train_counts.values()) < 1 or min(test_counts.values()) < 2):
        raise ValueError(f"Split {split_id} needs every class in training and two test variants per class.")
    inner_seed = cv_seed(seed)
    folds = stratified_cv_split(labels[train], random_state=inner_seed)
    train_sites = variants["site"].iloc[train]
    test_sites = variants["site"].iloc[test]
    return VariantSplit(
        split_id=split_id, seed=seed, train_idx=positions[train], test_idx=positions[test],
        cv_splits=folds, cv_seed=inner_seed,
        calibration_seeds=tuple(calibration_seed(seed, fold) for fold in range(len(folds) + 1)),
        train_class_counts=train_counts, test_class_counts=test_counts,
        train_site_count=train_sites.nunique(), test_site_count=test_sites.nunique(),
        test_seen_site_fraction=float(test_sites.isin(train_sites).mean()),
    )


def make_splits(frame: pd.DataFrame) -> list[VariantSplit]:
    """Build the five variant-stratified holdouts prescribed for one case.

    Args:
        frame: Curated metadata for one protein with variant_id, site and label.

    Returns:
        The five split manifests in the study's fixed order.
    """
    return [make_variant_split(frame, i, seed) for i, seed in enumerate(HOLDOUT_SEEDS, 1)]
