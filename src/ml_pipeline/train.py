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
from sklearn.utils.validation import check_is_fitted
import xgboost

from .data import calibration_seed, calibration_split
from .rfe import GroupedRFE, resolve_feature_groups


def _make_pipeline(estimator, selector: GroupedRFE, *, standardize: bool = False):
    """Fit imputation and grouped RFE locally, then scale retained columns if needed."""
    steps = [
        ("simpleimputer", impute.SimpleImputer(strategy="median", keep_empty_features=True)),
        ("rfe", selector),
    ]
    if standardize:
        steps.append(("standardscaler", preprocessing.StandardScaler()))
    steps.append((type(estimator).__name__.lower(), estimator))
    return pipeline.Pipeline(steps)


class StratifiedCalibratedSVM(base.ClassifierMixin, base.BaseEstimator):
    """Fit an RBF-SVM with two-fold, fit-local stratified sigmoid calibration."""

    __metadata_request__fit = {"fold_membership": True}

    def __init__(
        self, C: float = 1.0, gamma: str | float = "scale", random_state: int = 42,
        *, feature_groups: Sequence[str] | None = None, n_groups_to_select: int | None = None,
    ):
        """Set the RBF-SVM hyperparameters used for each fit.

        Args:
            C: Inverse regularization strength of the SVM.
            gamma: RBF kernel coefficient or a gamma selection mode supported by SVC.
            random_state: Seed for this fitting subset's calibration folds.
            feature_groups: Logical group ID for each encoded input column.
            n_groups_to_select: RFE target. A standalone untuned SVM uses half the groups.
        """
        self.C = C
        self.gamma = gamma
        self.random_state = random_state
        self.feature_groups = feature_groups
        self.n_groups_to_select = n_groups_to_select

    def fit(self, X, y, *, fold_membership=None):
        """Calibrate from stratified out-of-fold scores on the supplied rows.

        Args:
            X: Two-dimensional feature matrix for the current training subset.
            y: Class labels aligned with the feature rows.
            fold_membership: Optional row-by-fold indicator matrix sliced by stacking.

        Returns:
            This estimator with a fitted SVM and sigmoid probability calibrator.

        Raises:
            ValueError: If a two-fold calibration cannot represent all classes.
        """
        seed = self.random_state
        if fold_membership is not None:
            held_out = np.flatnonzero(~np.asarray(fold_membership).any(axis=0))
            if held_out.size:
                seed += int(held_out[0]) + 1
        folds = calibration_split(y, seed)
        groups = resolve_feature_groups(np.shape(X)[1], self.feature_groups)
        keep = self.n_groups_to_select
        if keep is None:
            keep = max(1, len(set(groups)) // 2)
        # In sklearn 1.9 the default disables SVC's deprecated internal calibrator.
        raw_svm = _make_pipeline(svm.SVC(
            C=self.C, gamma=self.gamma, kernel="rbf",
            decision_function_shape="ovr",
        ), GroupedRFE(keep, groups), standardize=True)
        self.calibrator_ = calibration.CalibratedClassifierCV(
            estimator=raw_svm, method="sigmoid", cv=folds,
            ensemble=False, n_jobs=1,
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


def _select_best_trial(study: optuna.Study) -> optuna.trial.FrozenTrial:
    """Select the lowest-numbered completed trial within 1e-6 of the minimum loss.

    Args:
        study: Single-objective Optuna study that minimizes loss.

    Returns:
        The selected trial, including the hyperparameters for the final fit.

    Raises:
        ValueError: If the study contains no completed trials.
    """
    minimum = study.best_value
    return next(
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
        and trial.value <= minimum + 1e-6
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
):
    """Minimize validation-size-weighted Brier loss and refit on all training rows.

    Args:
        cv_splits: Pairs of fit and validation row positions relative to X_train.
        X_train: Numeric feature matrix for the complete training set.
        y_train: Integer class labels in row order, indexed by probability column.
        suggest_params: Function mapping an Optuna trial to candidate parameters.
        make_model: Function taking classifier parameters, a fold number (zero for
            the full refit), and a fresh group selector.
        n_trials: Number of Optuna trials to run sequentially.
        feature_groups: One logical ID per column. Unlabelled columns are separate groups.
        rfe_counts: Optional search grid of retained group counts.
        random_state: Reproducible sampling seed for this study.

    Returns:
        A model fitted on the full training set with the selected parameters.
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
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=random_state, n_startup_trials=10),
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
            model = make_model(params, fold, GroupedRFE(keep, groups))
            model.fit(X_train[fit_idx], y_train[fit_idx])
            probabilities = model.predict_proba(X_train[val_idx])
            fold_losses.append(brier_loss(y_train[val_idx], probabilities))
            fold_sizes.append(len(val_idx))
        return float(np.average(fold_losses, weights=fold_sizes))

    study.optimize(
        objective, n_trials=n_trials, n_jobs=1,
        catch=(ValueError, FloatingPointError),
    )
    best_trial = _select_best_trial(study)
    params = dict(best_trial.params)
    keep = params.pop("rfe_n_groups")
    model = make_model(params, 0, GroupedRFE(keep, groups))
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

    Returns:
        Fitted imputation/scaling/classifier pipeline with selected parameters.
    """
    def suggest_params(trial: optuna.Trial) -> dict:
        """Sample the regularization settings for Elastic Net logistic regression.

        Args:
            trial: Current Optuna trial.

        Returns:
            The inverse regularization strength C and the L1 fraction l1_ratio.
        """
        return {
            "C": trial.suggest_float("C", 0.01, 10.0, log=True),
            "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
        }

    def make_model(params: dict, fold: int, selector: GroupedRFE) -> pipeline.Pipeline:
        """Build an Elastic Net logistic regression pipeline.

        Args:
            params: Regularization parameters for logistic regression.
            fold: Fold number supplied by the tuning routine and unused here.

        Returns:
            An unfitted pipeline with median imputation, scaling, and logistic
            regression.
        """
        del fold
        # sklearn < 1.8 also requires an explicit Elastic Net penalty.
        legacy = {}
        if tuple(map(int, sklearn.__version__.split(".")[:2])) < (1, 8):
            legacy["penalty"] = "elasticnet"
        return _make_pipeline(linear_model.LogisticRegression(
            **params, **legacy, solver="saga", max_iter=10000, random_state=random_state,
        ), selector, standardize=True)

    return _tune_and_refit(
        cv_splits, X_train, y_train, suggest_params, make_model, n_trials,
        feature_groups=feature_groups, rfe_counts=rfe_counts, random_state=random_state,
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

    Returns:
        A fitted two-fold sigmoid-calibrated SVM with the selected parameters.
        Each fit reconstructs its calibration folds from its own subset.
    """
    def suggest_params(trial: optuna.Trial) -> dict:
        """Sample the regularization and kernel settings for the RBF-SVM.

        Args:
            trial: Current Optuna trial.

        Returns:
            The inverse regularization strength C and the RBF kernel coefficient gamma.
        """
        return {
            "C": trial.suggest_float("C", 0.1, 10.0, log=True),
            "gamma": trial.suggest_categorical(
                "gamma", ["scale", 0.001, 0.01, 0.1]
            ),
        }

    def make_model(params: dict, fold: int, selector: GroupedRFE) -> StratifiedCalibratedSVM:
        """Build an SVM with a deterministic calibration seed for the given fold.

        Args:
            params: Regularization and RBF kernel settings for the SVM.
            fold: One-based CV fold number or zero for the full training set.

        Returns:
            A fresh calibrated classifier with the candidate hyperparameters.
        """
        return StratifiedCalibratedSVM(
            **params, random_state=calibration_seed(random_state, fold),
            feature_groups=selector.feature_groups, n_groups_to_select=selector.n_groups_to_select,
        )

    return _tune_and_refit(
        cv_splits, X_train, y_train, suggest_params, make_model, n_trials,
        feature_groups=feature_groups, rfe_counts=rfe_counts, random_state=random_state,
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
) -> pipeline.Pipeline:
    """Tune 500-tree ExtraTrees with fold-local median imputation, then refit.

    Args:
        cv_splits: Fixed stratified CV row positions within X_train.
        X_train: Numeric training features, allowing NaN.
        y_train: Integer labels 0..K-1 in the predefined class order.
        n_trials: Number of Optuna attempts, defaulting to 50.
        random_state: Seed for the joint search and classifier.
        feature_groups: Logical ID per numeric column, as returned by encode_features.
        rfe_counts: Candidate numbers of logical features to retain.

    Returns:
        Fitted imputation/classifier pipeline with selected parameters.
    """
    def suggest_params(trial: optuna.Trial) -> dict:
        """Sample leaf size, feature fraction, and depth for Extra Trees.

        Args:
            trial: Current Optuna trial.

        Returns:
            A dictionary with min_samples_leaf, max_features, and max_depth.
        """
        return {
            "min_samples_leaf": trial.suggest_categorical(
                "min_samples_leaf", [2, 5, 10, 20]
            ),
            "max_features": trial.suggest_categorical(
                "max_features", [0.5, 0.7, 1.0]
            ),
            "max_depth": trial.suggest_categorical("max_depth", [5, 10, None]),
        }

    def make_model(params: dict, fold: int, selector: GroupedRFE) -> pipeline.Pipeline:
        """Build a pipeline with 500 extremely randomized trees.

        Args:
            params: Tree structure settings for ExtraTreesClassifier.
            fold: Fold number supplied by the tuning routine and unused here.

        Returns:
            An unfitted pipeline with median imputation and an Extra Trees classifier.
        """
        del fold
        return _make_pipeline(ensemble.ExtraTreesClassifier(
            **params, n_estimators=500,
            class_weight=None, n_jobs=1, random_state=random_state,
        ), selector)

    return _tune_and_refit(
        cv_splits, X_train, y_train, suggest_params, make_model, n_trials,
        feature_groups=feature_groups, rfe_counts=rfe_counts, random_state=random_state,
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

    Returns:
        Fitted imputation/classifier pipeline with selected parameters.
    """
    n_classes = len(np.unique(y_train))

    def suggest_params(trial: optuna.Trial) -> dict:
        """Sample tree, learning rate, and regularization settings for XGBoost.

        Args:
            trial: Current Optuna trial.

        Returns:
            Candidate tree depth, tree count, learning rate, minimum child weight,
            and L2 regularization strength.
        """
        return {
            "max_depth": trial.suggest_int("max_depth", 2, 4),
            "n_estimators": trial.suggest_categorical(
                "n_estimators", [100, 200, 300]
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.1, log=True
            ),
            "min_child_weight": trial.suggest_categorical(
                "min_child_weight", [1, 5, 10]
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1.0, 30.0, log=True
            ),
        }

    def make_model(params: dict, fold: int, selector: GroupedRFE) -> pipeline.Pipeline:
        """Build an XGBoost pipeline for the training set's number of classes.

        Args:
            params: Candidate hyperparameters for XGBClassifier.
            fold: Fold number supplied by the tuning routine and unused here.

        Returns:
            An unfitted pipeline with median imputation and an XGBoost classifier.
        """
        del fold
        objective_params = {"objective": "binary:logistic"}
        if n_classes > 2:
            objective_params = {
                "objective": "multi:softprob", "num_class": n_classes,
            }
        return _make_pipeline(xgboost.XGBClassifier(
            **params, **objective_params, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.0, n_jobs=1, random_state=random_state,
        ), selector)

    return _tune_and_refit(
        cv_splits, X_train, y_train, suggest_params, make_model, n_trials,
        feature_groups=feature_groups, rfe_counts=rfe_counts, random_state=random_state,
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
) -> ensemble.StackingClassifier:
    """Fit the meta LR on probabilities from the frozen variant-stratified folds.

    Args:
        estimators: Named classifiers with selected hyperparameters.
        X_train: Numeric training feature matrix in frozen variant order.
        y_train: Integer labels in the predefined class order.
        cv_splits: Fit/validation positions relative to this training set.
        n_jobs: Number of parallel stacking jobs.

    Returns:
        Stacking classifier whose base models were refitted on all training rows.
    """
    splits = _prepare_cv_splits(cv_splits, len(y_train))
    stack = ensemble.StackingClassifier(
        estimators=estimators,
        final_estimator=_StackingLogisticRegression(C=1.0, solver="lbfgs", max_iter=2000),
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
