"""Tune four classifiers with fold-local grouped RFE and stack their OOF probabilities."""

from collections.abc import Callable, Iterable, Sequence
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike
import optuna
import sklearn
from sklearn import base
from sklearn import calibration
from sklearn import ensemble
from sklearn import impute
from sklearn import linear_model
from sklearn import metrics
from sklearn import pipeline
from sklearn import preprocessing
from sklearn import svm
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data
import xgboost

from src.utils.project_config import load_config

from .data import calibration_seed, calibration_split


def _source_defaults(settings: dict | None) -> dict:
    """Resolve the default settings used by the training routines.

    Args:
        settings: Settings supplied by the caller, or None to load the project
            configuration.

    Returns:
        The supplied dictionary or the source_defaults section of the ML config.
    """
    return load_config("ml")["source_defaults"] if settings is None else settings


def resolve_feature_groups(n_columns, feature_groups):
    """Resolve one logical feature name per numeric input column.

    Args:
        n_columns: Number of columns in the feature matrix.
        feature_groups: Group names in column order. None assigns each column
            its own group.

    Returns:
        A tuple of group names aligned with the input columns.

    Raises:
        ValueError: If there are no columns or the supplied groups do not
            provide one nonempty name per column.
    """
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


class GroupedRFE(SelectorMixin, base.BaseEstimator):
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
    values and order.

    Attributes:
        selected_groups_: Names of the groups retained after fitting.
        support_: Boolean mask selecting the retained input columns.
        ranking_: Group rank for each encoded column. Retained groups rank
            first and constant groups receive the largest rank.
    """

    def __init__(
        self, n_groups_to_select: int, feature_groups: tuple[str, ...], *,
        C: float = 1.0, max_iter: int = 2000,
    ):
        """Configure group selection and the logistic regression used for ranking.

        Args:
            n_groups_to_select: Target number of varying feature groups to retain.
            feature_groups: Group name for each encoded column in input order.
            C: Inverse regularization strength of the ranking model.
            max_iter: Maximum solver iterations per ranking fit.
        """
        self.C = C
        self.max_iter = max_iter
        self.n_groups_to_select = n_groups_to_select
        self.feature_groups = feature_groups

    def fit(self, X, y):
        """Learn a group mask from this fitting subset's features and labels.

        Args:
            X: Imputed training matrix with one column per feature-group entry.
            y: Class label for each training row.

        Returns:
            This selector with its selected groups, column mask, and ranks.

        Raises:
            ValueError: If the target group count or group names are invalid,
                no group varies, or the labels do not represent at least two
                classes.
        """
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
        standardized = preprocessing.StandardScaler().fit_transform(X)
        while len(active) > target:
            mask = np.isin(groups, active)
            current_groups = groups[mask]
            ranker = linear_model.LogisticRegression(C=self.C, solver="lbfgs", max_iter=self.max_iter)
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
        """Return the mask learned during feature elimination.

        Returns:
            A boolean array with one entry per input column. True marks a
            column whose group was retained.

        Raises:
            NotFittedError: If the selector has not been fitted.
        """
        check_is_fitted(self, "support_")
        return self.support_


def _make_pipeline(estimator, selector: GroupedRFE, *, standardize: bool = False):
    """Build a pipeline for fold-local imputation and grouped feature selection.

    Args:
        estimator: Classifier to fit on the retained columns.
        selector: Grouped feature selector to fit after median imputation.
        standardize: Whether to scale the retained columns before classification.

    Returns:
        An unfitted scikit-learn pipeline containing the preprocessing steps
        and classifier in fitting order.
    """
    steps = [
        ("simpleimputer", impute.SimpleImputer(strategy="median", keep_empty_features=True)),
        ("rfe", selector),
    ]
    if standardize:
        steps.append(("standardscaler", preprocessing.StandardScaler()))
    steps.append((type(estimator).__name__.lower(), estimator))
    return pipeline.Pipeline(steps)


class StratifiedCalibratedSVM(base.ClassifierMixin, base.BaseEstimator):
    """Fit an RBF-SVM with fit-local stratified sigmoid calibration.

    Attributes:
        calibrator_: Fitted classifier that converts SVM scores to probabilities.
        classes_: Class labels in the order of the probability columns.
        selected_groups_: Feature groups retained by the full-data SVM fit.
    """

    __metadata_request__fit = {"fold_membership": True}

    def __init__(
        self, C: float = 1.0, gamma: str | float = "scale", random_state: int = 42,
        *, feature_groups: Sequence[str] | None = None, n_groups_to_select: int | None = None,
        calibration_folds: int = 2, calibration_n_jobs: int = 1, rfe_settings: dict | None = None,
    ):
        """Set the RBF-SVM hyperparameters used for each fit.

        Args:
            C: Inverse regularization strength of the SVM.
            gamma: RBF kernel coefficient or a gamma selection mode supported by SVC.
            random_state: Seed for this fitting subset's calibration folds.
            feature_groups: Logical group ID for each encoded input column.
            n_groups_to_select: RFE target. A standalone untuned SVM uses half the groups.
            calibration_folds: Number of stratified folds for sigmoid calibration.
            calibration_n_jobs: Number of parallel calibration jobs.
            rfe_settings: Parameters for the fold-local RFE ranking model.
        """
        self.C = C
        self.gamma = gamma
        self.random_state = random_state
        self.feature_groups = feature_groups
        self.n_groups_to_select = n_groups_to_select
        self.calibration_folds = calibration_folds
        self.calibration_n_jobs = calibration_n_jobs
        self.rfe_settings = rfe_settings

    def fit(self, X, y, *, fold_membership=None):
        """Calibrate from stratified out-of-fold scores on the supplied rows.

        Args:
            X: Two-dimensional feature matrix for the current training subset.
            y: Class labels aligned with the feature rows.
            fold_membership: Optional row-by-fold indicator matrix sliced by stacking.

        Returns:
            This estimator with a fitted SVM and sigmoid probability calibrator.

        Raises:
            ValueError: If a calibration fold cannot represent all classes.
        """
        seed = self.random_state
        if fold_membership is not None:
            held_out = np.flatnonzero(~np.asarray(fold_membership).any(axis=0))
            if held_out.size:
                seed += int(held_out[0]) + 1
        folds = calibration_split(y, seed, n_splits=self.calibration_folds)
        groups = resolve_feature_groups(np.shape(X)[1], self.feature_groups)
        keep = self.n_groups_to_select
        if keep is None:
            keep = max(1, len(set(groups)) // 2)
        selector = GroupedRFE(keep, groups, **(self.rfe_settings or {}))
        # In sklearn 1.9 the default disables SVC's deprecated internal calibrator.
        raw_svm = _make_pipeline(svm.SVC(
            C=self.C, gamma=self.gamma, kernel="rbf",
            decision_function_shape="ovr",
        ), selector, standardize=True)
        self.calibrator_ = calibration.CalibratedClassifierCV(
            estimator=raw_svm, method="sigmoid", cv=folds,
            ensemble=False, n_jobs=self.calibration_n_jobs,
        ).fit(X, y)
        self.classes_ = self.calibrator_.classes_
        full_fit = self.calibrator_.calibrated_classifiers_[0].estimator
        self.selected_groups_ = full_fit.named_steps["rfe"].selected_groups_
        return self

    def predict_proba(self, X):
        """Predict sigmoid-calibrated class probabilities for each sample.

        Args:
            X: Two-dimensional feature matrix in training-column order.

        Returns:
            Probability array of shape (n_samples, n_classes), in classes_ order.

        Raises:
            NotFittedError: If the calibrator has not been fitted.
        """
        check_is_fitted(self, "calibrator_")
        return self.calibrator_.predict_proba(X)

    def predict(self, X):
        """Predict the class with the highest calibrated probability for each sample.

        Args:
            X: Two-dimensional feature matrix in training-column order.

        Returns:
            An array containing one class label per input row.

        Raises:
            NotFittedError: If the calibrator has not been fitted.
        """
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]

    def __sklearn_tags__(self):
        """Report estimator capabilities to scikit-learn.

        Returns:
            The estimator tags with NaN inputs allowed.
        """
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags


def _select_best_trial(
    study: optuna.Study, tolerance: float = 1e-6,
) -> optuna.trial.FrozenTrial:
    """Select the lowest-numbered completed trial within the tolerance of the minimum loss.

    Args:
        study: Single-objective Optuna study that minimizes loss.
        tolerance: Absolute loss difference to treat as a tie.

    Returns:
        The selected trial, including the hyperparameters for the final fit.

    Raises:
        ValueError: If the tolerance is negative or nonfinite, or the study
            contains no completed trials.
    """
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("loss_tie_tolerance must be finite and nonnegative.")
    minimum = study.best_value
    return next(
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
        and trial.value <= minimum + tolerance
    )


def brier_loss(y_true: ArrayLike, proba: ArrayLike) -> float:
    """Compute half the mean summed squared probability error.

    Args:
        y_true: Integer class indices corresponding to probability columns.
        proba: Matrix of shape (n_samples, n_classes), in fixed class order.

    Returns:
        Brier loss, equal to positive-class MSE for binary classification.
    """
    # sklearn checks probability row sums at the precision of the predictions.
    probabilities = np.asarray(proba)
    return metrics.brier_score_loss(
        y_true,
        probabilities,
        labels=np.arange(probabilities.shape[1]),
        scale_by_half=True,
    )


def _prepare_cv_splits(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    n_samples: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Freeze a partition of training rows for tuning and out-of-fold prediction.

    Args:
        cv_splits: Pairs of fit and validation row positions in the training set.
        n_samples: Number of rows in the current training scope.

    Returns:
        The fit and validation index pairs in their original order.

    Raises:
        ValueError: If rows are omitted, repeated or shared within a fold,
            or validation does not cover each row once.
    """
    splits = [(np.asarray(fit), np.asarray(valid)) for fit, valid in cv_splits]
    rows = np.arange(n_samples)
    for fold, (fit, valid) in enumerate(splits, start=1):
        if any(part.ndim != 1 or not part.size or part.dtype.kind not in "iu"
               for part in (fit, valid)):
            raise ValueError(f"CV fold {fold} requires nonempty arrays of row positions.")
        if not np.array_equal(np.sort(np.concatenate([fit, valid])), rows):
            raise ValueError(f"CV fold {fold} must partition the training rows without overlap.")
    if not splits or not np.array_equal(
        np.sort(np.concatenate([valid for _, valid in splits])), rows
    ):
        raise ValueError("CV validation folds must cover every training row exactly once.")
    return splits


def _tune_and_refit(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    suggest_params: Callable,
    make_model: Callable,
    n_trials: int,
    *,
    feature_groups: Sequence[str] | None,
    rfe_counts: Sequence[int] | None,
    random_state: int,
    source_defaults: dict,
):
    """Minimize validation-size-weighted Brier loss and refit on all training rows.

    Args:
        cv_splits: Pairs of fit and validation row positions relative to X_train.
        X_train: Numeric feature matrix for the complete training set.
        y_train: Integer class labels in row order, indexed by probability column.
        suggest_params: Function mapping an Optuna trial to candidate parameters.
        make_model: Function taking classifier parameters, a fold number (zero for
            the full refit), and a fresh group selector.
        n_trials: Number of Optuna trials to run.
        feature_groups: One logical ID per column. Unlabelled columns are separate groups.
        rfe_counts: Optional search grid of retained group counts.
        random_state: Reproducible sampling seed for this study.
        source_defaults: ML settings for Optuna and the RFE ranking model.

    Returns:
        A model fitted on the full training set with the selected parameters.

    Raises:
        ValueError: If the training matrix and labels do not align, feature
            groups or candidate counts are invalid, the supplied folds do not
            partition the rows, or no trial completes.
    """
    X_train, y_train = np.asarray(X_train), np.asarray(y_train)
    if X_train.ndim != 2 or y_train.shape != (len(X_train),):
        raise ValueError("Provide a 2D training matrix and one class label per row.")
    groups = resolve_feature_groups(X_train.shape[1], feature_groups)
    upper = max(1, len(set(groups)) - 1)
    counts = None if rfe_counts is None else tuple(rfe_counts)
    if counts is not None:
        if not counts or any(isinstance(k, bool) or not isinstance(k, Integral)
                             or not 1 <= k <= upper for k in counts):
            raise ValueError(f"rfe_counts must contain integers from 1 to {upper}.")
        counts = tuple(dict.fromkeys(int(k) for k in counts))
    splits = _prepare_cv_splits(cv_splits, len(y_train))
    tuning = source_defaults["tuning"]
    rfe_settings = source_defaults["rfe"]
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(
            seed=random_state, n_startup_trials=tuning["n_startup_trials"],
        ),
        pruner=optuna.pruners.NopPruner(),
    )

    def objective(trial: optuna.Trial) -> float:
        """Evaluate the candidate hyperparameters for one trial.

        Args:
            trial: Optuna trial used to sample a set of hyperparameters.

        Returns:
            Mean fold Brier loss weighted by the number of validation samples.
        """
        params = suggest_params(trial)
        if counts is None:
            keep = trial.suggest_int("rfe_n_groups", 1, upper)
        else:
            keep = trial.suggest_categorical("rfe_n_groups", counts)
        fold_losses = []
        fold_sizes = []
        for fold, (fit_idx, val_idx) in enumerate(splits, start=1):
            model = make_model(params, fold, GroupedRFE(keep, groups, **rfe_settings))
            model.fit(X_train[fit_idx], y_train[fit_idx])
            probabilities = model.predict_proba(X_train[val_idx])
            fold_losses.append(brier_loss(y_train[val_idx], probabilities))
            fold_sizes.append(len(val_idx))
        return float(np.average(fold_losses, weights=fold_sizes))

    study.optimize(
        objective, n_trials=n_trials, n_jobs=tuning["n_jobs"],
        catch=(ValueError, FloatingPointError),
    )
    best_trial = _select_best_trial(study, tuning["loss_tie_tolerance"])
    params = dict(best_trial.params)
    keep = params.pop("rfe_n_groups")
    model = make_model(params, 0, GroupedRFE(keep, groups, **rfe_settings))
    model.fit(X_train, y_train)
    return model


def train_elastic_net(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = 50,
    *,
    random_state: int = 42,
    feature_groups: Sequence[str] | None = None,
    rfe_counts: Sequence[int] | None = None,
    source_defaults: dict | None = None,
) -> pipeline.Pipeline:
    """Tune Elastic Net logistic regression and refit on all training rows.

    Args:
        cv_splits: Fixed stratified fit/validation positions relative to X_train.
        X_train: Numeric training features; NaN is imputed within each fit.
        y_train: Integer labels 0..K-1 in the predefined class order.
        n_trials: Number of Optuna attempts, defaulting to 50.
        random_state: Seed for the joint search and classifier.
        feature_groups: Logical ID per numeric column, as returned by encode_features.
        rfe_counts: Candidate numbers of logical features to retain.
        source_defaults: Optional source_defaults section from the ML configuration.

    Returns:
        Fitted imputation/scaling/classifier pipeline with selected parameters.
    """
    source_defaults = _source_defaults(source_defaults)
    options = source_defaults["elastic_net"]

    def suggest_params(trial: optuna.Trial) -> dict:
        """Sample the regularization settings for Elastic Net logistic regression.

        Args:
            trial: Current Optuna trial.

        Returns:
            The inverse regularization strength C and the L1 fraction l1_ratio.
        """
        return {
            "C": trial.suggest_float("C", *options["C_range"], log=True),
            "l1_ratio": trial.suggest_float("l1_ratio", *options["l1_ratio_range"]),
        }

    def make_model(params: dict, fold: int, selector: GroupedRFE) -> pipeline.Pipeline:
        """Build an Elastic Net logistic regression pipeline.

        Args:
            params: Regularization parameters for logistic regression.
            fold: Fold number supplied by the tuning routine and unused here.
            selector: Grouped feature selector to fit before standardization.

        Returns:
            An unfitted pipeline with median imputation, group selection,
            standardization, and logistic regression.
        """
        del fold
        # sklearn < 1.8 also requires an explicit Elastic Net penalty.
        legacy = {}
        if tuple(map(int, sklearn.__version__.split(".")[:2])) < (1, 8):
            legacy["penalty"] = "elasticnet"
        return _make_pipeline(linear_model.LogisticRegression(
            **params, **legacy, solver="saga", max_iter=options["max_iter"], random_state=random_state,
        ), selector, standardize=True)

    return _tune_and_refit(
        cv_splits, X_train, y_train, suggest_params, make_model, n_trials,
        feature_groups=feature_groups, rfe_counts=rfe_counts, random_state=random_state,
        source_defaults=source_defaults,
    )


def train_rbf_svm(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = 50,
    *,
    random_state: int = 42,
    feature_groups: Sequence[str] | None = None,
    rfe_counts: Sequence[int] | None = None,
    source_defaults: dict | None = None,
) -> StratifiedCalibratedSVM:
    """Tune RBF-SVM with training-only stratified sigmoid calibration.

    Args:
        cv_splits: Frozen CV row positions within X_train.
        X_train: Numeric training features, allowing NaN.
        y_train: Integer labels 0..K-1 in the predefined class order.
        n_trials: Number of Optuna attempts, defaulting to 50.
        random_state: Split seed used to derive each fitting scope's calibration seed.
        feature_groups: Logical ID per numeric column, as returned by encode_features.
        rfe_counts: Candidate numbers of logical features to retain.
        source_defaults: Optional source_defaults section from the ML configuration.

    Returns:
        A fitted sigmoid-calibrated SVM with the selected parameters.
        Each fit reconstructs its calibration folds from its own subset.
    """
    source_defaults = _source_defaults(source_defaults)
    options = source_defaults["rbf_svm"]

    def suggest_params(trial: optuna.Trial) -> dict:
        """Sample the regularization and kernel settings for the RBF-SVM.

        Args:
            trial: Current Optuna trial.

        Returns:
            The inverse regularization strength C and the RBF kernel coefficient gamma.
        """
        return {
            "C": trial.suggest_float("C", *options["C_range"], log=True),
            "gamma": trial.suggest_categorical("gamma", options["gamma_choices"]),
        }

    def make_model(params: dict, fold: int, selector: GroupedRFE) -> StratifiedCalibratedSVM:
        """Build an SVM with a deterministic calibration seed for the given fold.

        Args:
            params: Regularization and RBF kernel settings for the SVM.
            fold: One-based CV fold number or zero for the full training set.
            selector: Selector supplying the group IDs and target group count
                used in each calibration fit.

        Returns:
            A fresh calibrated classifier with the candidate hyperparameters.
        """
        return StratifiedCalibratedSVM(
            **params, random_state=calibration_seed(random_state, fold),
            feature_groups=selector.feature_groups, n_groups_to_select=selector.n_groups_to_select,
            calibration_folds=source_defaults["data_split"]["calibration_folds"],
            calibration_n_jobs=options["calibration_n_jobs"], rfe_settings=source_defaults["rfe"],
        )

    return _tune_and_refit(
        cv_splits, X_train, y_train, suggest_params, make_model, n_trials,
        feature_groups=feature_groups, rfe_counts=rfe_counts, random_state=random_state,
        source_defaults=source_defaults,
    )


def train_extra_trees(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = 50,
    *,
    random_state: int = 42,
    feature_groups: Sequence[str] | None = None,
    rfe_counts: Sequence[int] | None = None,
    source_defaults: dict | None = None,
) -> pipeline.Pipeline:
    """Tune ExtraTrees with fold-local median imputation, then refit.

    Args:
        cv_splits: Fixed stratified CV row positions within X_train.
        X_train: Numeric training features, allowing NaN.
        y_train: Integer labels 0..K-1 in the predefined class order.
        n_trials: Number of Optuna attempts, defaulting to 50.
        random_state: Seed for the joint search and classifier.
        feature_groups: Logical ID per numeric column, as returned by encode_features.
        rfe_counts: Candidate numbers of logical features to retain.
        source_defaults: Optional source_defaults section from the ML configuration.

    Returns:
        Fitted imputation/classifier pipeline with selected parameters.
    """
    source_defaults = _source_defaults(source_defaults)
    options = source_defaults["extra_trees"]

    def suggest_params(trial: optuna.Trial) -> dict:
        """Sample leaf size, feature fraction, and depth for Extra Trees.

        Args:
            trial: Current Optuna trial.

        Returns:
            A dictionary with min_samples_leaf, max_features, and max_depth.
        """
        return {
            "min_samples_leaf": trial.suggest_categorical(
                "min_samples_leaf", options["min_samples_leaf_choices"]
            ),
            "max_features": trial.suggest_categorical("max_features", options["max_features_choices"]),
            "max_depth": trial.suggest_categorical("max_depth", options["max_depth_choices"]),
        }

    def make_model(params: dict, fold: int, selector: GroupedRFE) -> pipeline.Pipeline:
        """Build a pipeline with extremely randomized trees.

        Args:
            params: Tree structure settings for ExtraTreesClassifier.
            fold: Fold number supplied by the tuning routine and unused here.
            selector: Grouped feature selector applied after median imputation.

        Returns:
            An unfitted imputation, group selection, and Extra Trees pipeline.
        """
        del fold
        return _make_pipeline(ensemble.ExtraTreesClassifier(
            **params, n_estimators=options["n_estimators"],
            class_weight=None, n_jobs=options["n_jobs"], random_state=random_state,
        ), selector)

    return _tune_and_refit(
        cv_splits, X_train, y_train, suggest_params, make_model, n_trials,
        feature_groups=feature_groups, rfe_counts=rfe_counts, random_state=random_state,
        source_defaults=source_defaults,
    )


def train_xgboost(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = 50,
    *,
    random_state: int = 42,
    feature_groups: Sequence[str] | None = None,
    rfe_counts: Sequence[int] | None = None,
    source_defaults: dict | None = None,
) -> pipeline.Pipeline:
    """Tune binary/multiclass XGBoost without early stopping, then refit.

    Args:
        cv_splits: Fixed stratified CV row positions within X_train.
        X_train: Numeric training features, allowing NaN.
        y_train: Integer labels 0..K-1 in the predefined class order.
        n_trials: Number of Optuna attempts, defaulting to 50.
        random_state: Seed for the joint search and classifier.
        feature_groups: Logical ID per numeric column, as returned by encode_features.
        rfe_counts: Candidate numbers of logical features to retain.
        source_defaults: Optional source_defaults section from the ML configuration.

    Returns:
        Fitted imputation/classifier pipeline with selected parameters.
    """
    n_classes = len(np.unique(y_train))

    source_defaults = _source_defaults(source_defaults)
    options = source_defaults["xgboost"]

    def suggest_params(trial: optuna.Trial) -> dict:
        """Sample tree, learning rate, and regularization settings for XGBoost.

        Args:
            trial: Current Optuna trial.

        Returns:
            Candidate tree depth, tree count, learning rate, minimum child weight,
            and L2 regularization strength.
        """
        return {
            "max_depth": trial.suggest_int("max_depth", *options["max_depth_range"]),
            "n_estimators": trial.suggest_categorical(
                "n_estimators", options["n_estimators_choices"]
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", *options["learning_rate_range"], log=True
            ),
            "min_child_weight": trial.suggest_categorical(
                "min_child_weight", options["min_child_weight_choices"]
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", *options["reg_lambda_range"], log=True
            ),
        }

    def make_model(params: dict, fold: int, selector: GroupedRFE) -> pipeline.Pipeline:
        """Build an XGBoost pipeline for the training set's number of classes.

        Args:
            params: Candidate hyperparameters for XGBClassifier.
            fold: Fold number supplied by the tuning routine and unused here.
            selector: Grouped feature selector applied after median imputation.

        Returns:
            An unfitted imputation, group selection, and XGBoost pipeline.
        """
        del fold
        objective_params = {"objective": "binary:logistic"}
        if n_classes > 2:
            objective_params = {
                "objective": "multi:softprob", "num_class": n_classes,
            }
        return _make_pipeline(xgboost.XGBClassifier(
            **params, **objective_params, subsample=options["subsample"],
            colsample_bytree=options["colsample_bytree"], reg_alpha=options["reg_alpha"],
            n_jobs=options["n_jobs"], random_state=random_state,
        ), selector)

    return _tune_and_refit(
        cv_splits, X_train, y_train, suggest_params, make_model, n_trials,
        feature_groups=feature_groups, rfe_counts=rfe_counts, random_state=random_state,
        source_defaults=source_defaults,
    )


class _StackingLogisticRegression(linear_model.LogisticRegression):
    """Fit the meta-model on probability columns while sklearn forwards fit metadata."""

    def fit(self, X, y, sample_weight=None, *, fold_membership=None):
        """Fit a logistic regression on out-of-fold base probabilities.

        Args:
            X: Out-of-fold probability columns.
            y: Class labels aligned with the rows.
            sample_weight: Optional per-row fitting weights.
            fold_membership: Fold identifiers routed to the SVM by sklearn.

        Returns:
            Fitted meta-classifier.
        """
        return super().fit(X, y, sample_weight=sample_weight)


def train_stacking(
    estimators: list,
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    n_jobs: int = -1,
    source_defaults: dict | None = None,
) -> ensemble.StackingClassifier:
    """Fit the meta LR on probabilities from the frozen variant-stratified folds.

    Args:
        estimators: Named classifiers with selected hyperparameters.
        X_train: Numeric training feature matrix in frozen variant order.
        y_train: Integer labels in the predefined class order.
        cv_splits: Fit/validation positions relative to this training set.
        n_jobs: Number of parallel stacking jobs.
        source_defaults: Optional source_defaults section with meta-model parameters.

    Returns:
        Stacking classifier whose base models were refitted on all training rows.
    """
    splits = _prepare_cv_splits(cv_splits, len(y_train))
    options = _source_defaults(source_defaults)["stacking"]
    stack = ensemble.StackingClassifier(
        estimators=estimators,
        final_estimator=_StackingLogisticRegression(solver="lbfgs", **options),
        cv=splits, stack_method="predict_proba", passthrough=False, n_jobs=n_jobs,
    )
    with sklearn.config_context(enable_metadata_routing=True):
        if stack.get_metadata_routing().consumes("fit", ["fold_membership"]):
            # sklearn slices these rows for each OOF fit. Its absent column
            # identifies the held-out fold without adding an input feature.
            membership = np.zeros((len(y_train), len(splits)), dtype=bool)
            for column, (_, valid) in enumerate(splits):
                membership[valid, column] = True
            stack.fit(X_train, y_train, fold_membership=membership)
        else:
            stack.fit(X_train, y_train)
    return stack
