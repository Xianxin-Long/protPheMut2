"""Train the stacked classifier and logistic regressions on VEP scores."""

from collections.abc import Callable, Iterable
from threading import Lock
import warnings

from catboost import CatBoostClassifier, Pool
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
from sklearn import model_selection
from sklearn import pipeline
from sklearn import preprocessing
from sklearn import svm
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from src.utils.project_config import load_config

from .data import ENCODED_FEATURE_IDS, calibration_seed, calibration_split


def _source_defaults(settings: dict | None) -> dict:
    """Resolve the default settings used by the training routines.

    Args:
        settings: Settings supplied by the caller, or None to load the project
            configuration.

    Returns:
        The supplied dictionary or the source_defaults section of the ML config.
    """
    options = load_config("ml")["source_defaults"] if settings is None else settings
    if options.get("class_weight") not in (None, "balanced"):
        raise ValueError("source_defaults.class_weight must be null or 'balanced'.")
    return options


def _make_pipeline(estimator, *, standardize: bool = False):
    """Build a pipeline for fold-local imputation and optional standardization.

    Args:
        estimator: Classifier to fit on the preprocessed columns.
        standardize: Whether to scale the imputed columns before classification.

    Returns:
        An unfitted scikit-learn pipeline containing the preprocessing steps
        and classifier in fitting order.
    """
    steps = [
        ("simpleimputer", impute.SimpleImputer(strategy="median", keep_empty_features=True)),
    ]
    if standardize:
        steps.append(("standardscaler", preprocessing.StandardScaler()))
    steps.append((type(estimator).__name__.lower(), estimator))
    return pipeline.Pipeline(steps)


class _BalancedElasticNet(linear_model.LogisticRegression):
    """Retry a stalled SAGA fit with a smaller gradient step.

    Multiplying all sample weights by s and dividing C by s scales both
    the data loss and the Elastic Net penalty by s. This keeps the optimum
    and the relative class weights fixed while reducing SAGA's update size.
    """

    def fit(self, X, y, sample_weight=None):
        original_c = self.C
        try:
            for scale in (1.0, 0.5, 0.25):
                self.C = original_c / scale
                weights = sample_weight
                if scale != 1.0:
                    weights = (np.full(len(y), scale) if sample_weight is None
                               else np.asarray(sample_weight) * scale)
                with warnings.catch_warnings():
                    warnings.filterwarnings("error", category=ConvergenceWarning)
                    try:
                        super().fit(X, y, sample_weight=weights)
                    except ConvergenceWarning:
                        if scale == 0.25:
                            raise
                        continue
                self.fit_scale_ = scale
                return self
        finally:
            self.C = original_c


class _CatBoostClassifier(CatBoostClassifier):
    """Apply the training thread budget to data loading and inference as well."""

    def fit(self, X, y, sample_weight=None):
        pool = Pool(X, label=y, weight=sample_weight, thread_count=self.get_param("thread_count"))
        return super().fit(pool)

    def predict_proba(self, X, **kwargs):
        kwargs.setdefault("thread_count", self.get_param("thread_count"))
        return super().predict_proba(X, **kwargs)

    def predict(self, X, **kwargs):
        kwargs.setdefault("thread_count", self.get_param("thread_count"))
        return super().predict(X, **kwargs)

    def get_feature_importance(self, data=None, **kwargs):
        # CatBoost calls this at the end of fit with a separate thread default.
        kwargs.setdefault("thread_count", self.get_param("thread_count"))
        return super().get_feature_importance(data=data, **kwargs)


class _BalancedCatBoostClassifier(_CatBoostClassifier):
    """Recompute inverse-frequency weights on every fit, including stacking clones."""

    def fit(self, X, y, **kwargs):
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y), **kwargs)


# Nested joblib jobs may fit several clones in threads of the same process.
# CPU dropout uses the process-wide PyTorch generator even inside fork_rng.
_TABM_FIT_LOCK = Lock()


class TabMClassifier(base.ClassifierMixin, base.BaseEstimator):
    """Fit TabM on preprocessed numeric features, with one output per class."""

    def __init__(
        self, *, k=16, n_blocks=2, d_block=96, dropout=0.1, lr=0.002,
        weight_decay=0.0003, batch_size=128, epochs=20, random_state=42,
        class_weight=None,
    ):
        self.k = k
        self.n_blocks = n_blocks
        self.d_block = d_block
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state
        self.class_weight = class_weight

    def fit(self, X, y):
        """Train all members independently on the same shuffled batches."""
        # Keep the VEP-only pipeline independent of the PyTorch installation.
        import torch
        from tabm import TabM

        X, y = validate_data(self, X, y, dtype=np.float32, order="C")
        check_classification_targets(y)
        self.classes_, indices = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("TabM requires at least two classes.")
        if self.batch_size < 1 or self.epochs < 1:
            raise ValueError("batch_size and epochs must be positive.")
        features = torch.from_numpy(X)
        labels = torch.as_tensor(indices, dtype=torch.long)
        weights = None
        if self.class_weight is not None:
            weights = torch.as_tensor(
                compute_class_weight(self.class_weight, classes=self.classes_, y=y),
                dtype=torch.float32,
            )

        # Isolate CPU initialization, shuffling and dropout across stacking refits.
        with _TABM_FIT_LOCK, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.random_state)
            model = TabM.make(
                n_num_features=X.shape[1], d_out=len(self.classes_), arch_type="tabm",
                k=self.k, n_blocks=self.n_blocks, d_block=self.d_block, dropout=self.dropout,
            )
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=self.lr, weight_decay=self.weight_decay,
            )
            model.train()
            for _ in range(self.epochs):
                for batch in torch.randperm(len(y)).split(self.batch_size):
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(features[batch])
                    # Rows are ordered by sample first, then by ensemble member.
                    loss = torch.nn.functional.cross_entropy(
                        logits.flatten(0, 1), labels[batch].repeat_interleave(self.k),
                        weight=weights,
                    )
                    loss.backward()
                    optimizer.step()
        self.model_ = model.eval()
        return self

    def predict_proba(self, X):
        """Average member probabilities in classes_ order for Brier and stacking."""
        check_is_fitted(self, "model_")
        import torch

        X = validate_data(self, X, reset=False, dtype=np.float32, order="C")
        with torch.inference_mode():
            logits = self.model_(torch.from_numpy(X))
            return logits.softmax(dim=-1, dtype=torch.float64).mean(dim=1).numpy()

    def predict(self, X):
        """Choose the class with the largest mean probability."""
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]


class StratifiedCalibratedSVM(base.ClassifierMixin, base.BaseEstimator):
    """Fit an RBF-SVM with fit-local stratified sigmoid calibration.

    Attributes:
        calibrator_: Fitted classifier that converts SVM scores to probabilities.
        classes_: Class labels in the order of the probability columns.
    """

    __metadata_request__fit = {"fold_membership": True}

    def __init__(
        self, C: float = 1.0, gamma: str | float = "scale", random_state: int = 42,
        *, calibration_folds: int = 2, calibration_n_jobs: int = 1,
        class_weight: str | None = None,
    ):
        """Set the RBF-SVM hyperparameters used for each fit.

        Args:
            C: Inverse regularization strength of the SVM.
            gamma: RBF kernel coefficient or a gamma selection mode supported by SVC.
            random_state: Seed for this fitting subset's calibration folds.
            calibration_folds: Number of stratified folds for sigmoid calibration.
            calibration_n_jobs: Number of parallel calibration jobs.
            class_weight: Optional weighting of the SVC training examples only.
        """
        self.C = C
        self.gamma = gamma
        self.random_state = random_state
        self.calibration_folds = calibration_folds
        self.calibration_n_jobs = calibration_n_jobs
        self.class_weight = class_weight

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
        # In sklearn 1.9 the default disables SVC's deprecated internal calibrator.
        raw_svm = _make_pipeline(svm.SVC(
            C=self.C, gamma=self.gamma, kernel="rbf",
            decision_function_shape="ovr", class_weight=self.class_weight,
        ), standardize=True)
        # The sigmoid is always fit on unweighted out-of-fold scores.
        self.calibrator_ = calibration.CalibratedClassifierCV(
            estimator=raw_svm, method="sigmoid", cv=folds,
            ensemble=False, n_jobs=self.calibration_n_jobs,
        ).fit(X, y)
        self.classes_ = self.calibrator_.classes_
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


def brier_loss(y_true: ArrayLike, proba: ArrayLike, *, sample_weight=None) -> float:
    """Compute half the mean summed squared probability error.

    Args:
        y_true: Integer class indices corresponding to probability columns.
        proba: Matrix of shape (n_samples, n_classes), in fixed class order.
        sample_weight: Optional weights for the mean over samples.

    Returns:
        Brier loss, equal to positive-class MSE for binary classification.
    """
    # sklearn checks probability row sums at the precision of the predictions.
    probabilities = np.asarray(proba)
    return metrics.brier_score_loss(
        y_true,
        probabilities,
        labels=np.arange(probabilities.shape[1]),
        sample_weight=sample_weight,
        scale_by_half=True,
    )


def balanced_brier_loss(y_true: ArrayLike, proba: ArrayLike) -> float:
    """Average half-scaled Brier loss equally across observed true classes."""
    return brier_loss(y_true, proba, sample_weight=compute_sample_weight("balanced", y_true))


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
    random_state: int,
    source_defaults: dict,
):
    """Minimize ordinary Brier loss across validation samples and refit on all training rows.

    Args:
        cv_splits: Pairs of fit and validation row positions relative to X_train.
        X_train: Numeric feature matrix for the complete training set.
        y_train: Integer class labels in row order, indexed by probability column.
        suggest_params: Function mapping an Optuna trial to candidate parameters.
        make_model: Function taking classifier parameters and a fold number (zero for the full refit).
        n_trials: Number of Optuna trials to run.
        random_state: Reproducible sampling seed for this study.
        source_defaults: ML settings for Optuna.

    Returns:
        A model fitted on the full training set with the selected parameters.

    Raises:
        ValueError: If the training matrix has no columns, the labels do not align,
            the supplied folds do not partition the rows, or no trial completes.
    """
    X_train, y_train = np.asarray(X_train), np.asarray(y_train)
    if X_train.ndim != 2 or y_train.shape != (len(X_train),):
        raise ValueError("Provide a 2D training matrix and one class label per row.")
    if X_train.shape[1] == 0:
        raise ValueError("Provide at least one training feature column.")
    splits = _prepare_cv_splits(cv_splits, len(y_train))
    tuning = source_defaults["tuning"]
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(
            seed=random_state, n_startup_trials=tuning["n_startup_trials"],
        ),
        pruner=optuna.pruners.NopPruner(),
    )
    # Fixed seeds and splits make repeated candidates identical within a study.
    # ExtraTrees, for example, has only 36 possible parameter combinations.
    evaluated = {}

    def objective(trial: optuna.Trial) -> float:
        """Evaluate the candidate hyperparameters for one trial.

        Args:
            trial: Optuna trial used to sample a set of hyperparameters.

        Returns:
            Mean fold Brier loss weighted by the number of validation samples.
        """
        params = suggest_params(trial)
        key = tuple(sorted(params.items()))
        if key in evaluated:
            return evaluated[key]
        fold_losses = []
        fold_sizes = []
        for fold, (fit_idx, val_idx) in enumerate(splits, start=1):
            model = make_model(params, fold)
            model.fit(X_train[fit_idx], y_train[fit_idx])
            probabilities = model.predict_proba(X_train[val_idx])
            fold_losses.append(brier_loss(y_train[val_idx], probabilities))
            fold_sizes.append(len(val_idx))
        evaluated[key] = float(np.average(fold_losses, weights=fold_sizes))
        return evaluated[key]

    study.optimize(
        objective, n_trials=n_trials, n_jobs=tuning["n_jobs"],
        catch=(ValueError, FloatingPointError),
    )
    best_trial = _select_best_trial(study, tuning["loss_tie_tolerance"])
    model = make_model(best_trial.params, 0)
    model.fit(X_train, y_train)
    return model


def train_vep_lr(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    source_defaults: dict | None = None,
    return_oof: bool = False,
) -> pipeline.Pipeline | tuple[pipeline.Pipeline, np.ndarray]:
    """Fit an unpenalized single-score LR or tune L2 LR on the joint scores.

    The inner splits index only the outer training rows. Each candidate gets
    its own fold-local imputer and scaler. Score pooled out-of-fold
    probabilities with equal weight per sample, independent of training weights.
    With return_oof, also return the selected candidate's inner predictions
    for tuning a decision rule without another set of fits.
    """
    defaults = _source_defaults(source_defaults)
    options = defaults["vep_lr"]
    splits = _prepare_cv_splits(cv_splits, len(y_train))
    tolerance = defaults["tuning"]["loss_tie_tolerance"]
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("loss_tie_tolerance must be finite and nonnegative.")

    if X_train.shape[1] == 1:
        alphas = [0.0]
    else:
        alphas = options["alpha_choices"]
        if not alphas or any(not np.isfinite(a) or a <= 0 for a in alphas):
            raise ValueError("vep_lr.alpha_choices must contain finite positive values.")

    def make_model(alpha: float) -> pipeline.Pipeline:
        # lbfgs uses L2 with C = 1 / alpha. An infinite C removes the penalty.
        params = {"C": 1.0 / alpha if alpha else np.inf}
        if not alpha and tuple(map(int, sklearn.__version__.split(".")[:2])) < (1, 8):
            params = {"penalty": None}
        return _make_pipeline(linear_model.LogisticRegression(
            solver="lbfgs", class_weight=defaults.get("class_weight"), max_iter=options["max_iter"], **params,
        ), standardize=True)

    losses = []
    oof = []
    for alpha in alphas:
        probabilities = model_selection.cross_val_predict(
            make_model(alpha), X_train, y_train, cv=splits, method="predict_proba",
        )
        losses.append(brier_loss(y_train, probabilities))
        if return_oof:
            oof.append(probabilities)
    # As in the main search, select the first candidate within the tie tolerance.
    cutoff = min(losses) + tolerance
    best = next(i for i, loss in enumerate(losses) if loss <= cutoff)
    print(f"  alpha={alphas[best]:g}, inner Brier={losses[best]:.8f}", flush=True)
    fitted = make_model(alphas[best]).fit(X_train, y_train)
    return (fitted, oof[best]) if return_oof else fitted


def train_elastic_net(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = 50,
    *,
    random_state: int = 42,
    source_defaults: dict | None = None,
) -> pipeline.Pipeline:
    """Tune Elastic Net logistic regression and refit on all training rows.

    Args:
        cv_splits: Fixed stratified fit/validation positions relative to X_train.
        X_train: Numeric training features; NaN is imputed within each fit.
        y_train: Integer labels 0..K-1 in the predefined class order.
        n_trials: Number of Optuna attempts, defaulting to 50.
        random_state: Seed for the hyperparameter search and classifier.
        source_defaults: Optional source_defaults section from the ML configuration.

    Returns:
        Fitted imputation/scaling/classifier pipeline with selected parameters.
    """
    source_defaults = _source_defaults(source_defaults)
    options = source_defaults["elastic_net"]
    classifier = (_BalancedElasticNet if source_defaults.get("class_weight") == "balanced"
                  else linear_model.LogisticRegression)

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

    def make_model(params: dict, fold: int) -> pipeline.Pipeline:
        """Build an Elastic Net logistic regression pipeline.

        Args:
            params: Regularization parameters for logistic regression.
            fold: Fold number supplied by the tuning routine and unused here.

        Returns:
            An unfitted pipeline with median imputation, standardization, and logistic regression.
        """
        del fold
        # sklearn < 1.8 also requires an explicit Elastic Net penalty.
        legacy = {}
        if tuple(map(int, sklearn.__version__.split(".")[:2])) < (1, 8):
            legacy["penalty"] = "elasticnet"
        return _make_pipeline(classifier(
            **params, **legacy, solver="saga", class_weight=source_defaults.get("class_weight"),
            max_iter=options["max_iter"], random_state=random_state,
        ), standardize=True)

    return _tune_and_refit(
        cv_splits, X_train, y_train, suggest_params, make_model, n_trials,
        random_state=random_state, source_defaults=source_defaults,
    )


def train_rbf_svm(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = 50,
    *,
    random_state: int = 42,
    source_defaults: dict | None = None,
) -> StratifiedCalibratedSVM:
    """Tune RBF-SVM with training-only stratified sigmoid calibration.

    Args:
        cv_splits: Frozen CV row positions within X_train.
        X_train: Numeric training features, allowing NaN.
        y_train: Integer labels 0..K-1 in the predefined class order.
        n_trials: Number of Optuna attempts, defaulting to 50.
        random_state: Split seed used to derive each fitting scope's calibration seed.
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

    def make_model(params: dict, fold: int) -> StratifiedCalibratedSVM:
        """Build an SVM with a deterministic calibration seed for the given fold.

        Args:
            params: Regularization and RBF kernel settings for the SVM.
            fold: One-based CV fold number or zero for the full training set.

        Returns:
            A fresh calibrated classifier with the candidate hyperparameters.
        """
        return StratifiedCalibratedSVM(
            **params, random_state=calibration_seed(random_state, fold),
            calibration_folds=source_defaults["data_split"]["calibration_folds"],
            calibration_n_jobs=options["calibration_n_jobs"],
            class_weight=source_defaults.get("class_weight"),
        )

    return _tune_and_refit(
        cv_splits, X_train, y_train, suggest_params, make_model, n_trials,
        random_state=random_state, source_defaults=source_defaults,
    )


def train_extra_trees(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = 50,
    *,
    random_state: int = 42,
    source_defaults: dict | None = None,
) -> pipeline.Pipeline:
    """Tune ExtraTrees with fold-local median imputation, then refit.

    Args:
        cv_splits: Fixed stratified CV row positions within X_train.
        X_train: Numeric training features, allowing NaN.
        y_train: Integer labels 0..K-1 in the predefined class order.
        n_trials: Number of Optuna attempts, defaulting to 50.
        random_state: Seed for the hyperparameter search and classifier.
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

    def make_model(params: dict, fold: int) -> pipeline.Pipeline:
        """Build a pipeline with extremely randomized trees.

        Args:
            params: Tree structure settings for ExtraTreesClassifier.
            fold: Fold number supplied by the tuning routine and unused here.

        Returns:
            An unfitted pipeline with median imputation and Extra Trees.
        """
        del fold
        return _make_pipeline(ensemble.ExtraTreesClassifier(
            **params, n_estimators=options["n_estimators"],
            class_weight=source_defaults.get("class_weight"), n_jobs=options["n_jobs"], random_state=random_state,
        ))

    return _tune_and_refit(
        cv_splits, X_train, y_train, suggest_params, make_model, n_trials,
        random_state=random_state, source_defaults=source_defaults,
    )


def train_catboost(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = 50,
    *,
    random_state: int = 42,
    source_defaults: dict | None = None,
) -> pipeline.Pipeline:
    """Tune binary or multiclass CatBoost with ordered boosting, then refit.

    Args:
        cv_splits: Fixed stratified CV row positions within X_train.
        X_train: Numeric training features, allowing NaN.
        y_train: Integer labels 0..K-1 in the predefined class order.
        n_trials: Number of Optuna attempts, defaulting to 50.
        random_state: Seed for the hyperparameter search and classifier.
        source_defaults: Optional source_defaults section from the ML configuration.

    Returns:
        Fitted imputation/classifier pipeline with selected parameters.
    """
    n_classes = len(np.unique(y_train))

    source_defaults = _source_defaults(source_defaults)
    options = source_defaults["catboost"]
    classifier = (_BalancedCatBoostClassifier if source_defaults.get("class_weight") == "balanced"
                  else _CatBoostClassifier)

    def suggest_params(trial: optuna.Trial) -> dict:
        """Sample tree, learning rate, and regularization settings for CatBoost."""
        return {
            "depth": trial.suggest_int("depth", *options["depth_range"]),
            "iterations": trial.suggest_categorical(
                "iterations", options["iterations_choices"]
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", *options["learning_rate_range"], log=True
            ),
            "l2_leaf_reg": trial.suggest_float(
                "l2_leaf_reg", *options["l2_leaf_reg_range"], log=True
            ),
            "random_strength": trial.suggest_float(
                "random_strength", *options["random_strength_range"]
            ),
        }

    def make_model(params: dict, fold: int) -> pipeline.Pipeline:
        """Choose the loss from the training set's number of classes."""
        del fold
        return _make_pipeline(classifier(
            **params,
            loss_function="Logloss" if n_classes == 2 else "MultiClass",
            grow_policy=options["grow_policy"],
            boosting_type=options["boosting_type"],
            bootstrap_type=options["bootstrap_type"],
            bagging_temperature=options["bagging_temperature"],
            rsm=options["rsm"],
            random_seed=random_state,
            thread_count=options["thread_count"],
            task_type=options["task_type"],
            allow_writing_files=False,
            verbose=False,
        ))

    return _tune_and_refit(
        cv_splits, X_train, y_train, suggest_params, make_model, n_trials,
        random_state=random_state, source_defaults=source_defaults,
    )


def train_tabm(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = 50,
    *,
    random_state: int = 42,
    source_defaults: dict | None = None,
) -> pipeline.Pipeline:
    """Select TabM parameters and training duration by inner-fold Brier loss.

    Accept the full encoded matrix or its 24-column projection without
    S02_missing. Keep the projection in the pipeline so stacking clones use
    the same inputs during tuning, cross-fitting and prediction.
    """
    source_defaults = _source_defaults(source_defaults)
    options = source_defaults["tabm"]
    n_columns = len(ENCODED_FEATURE_IDS)
    X_train = np.asarray(X_train)
    if X_train.ndim != 2 or X_train.shape[1] not in (n_columns, n_columns - 1):
        raise ValueError("Expected all encoded features or all except S02_missing.")

    def suggest_params(trial: optuna.Trial) -> dict:
        return {
            "n_blocks": trial.suggest_int("n_blocks", *options["n_blocks_range"]),
            "d_block": trial.suggest_categorical("d_block", options["d_block_choices"]),
            "dropout": trial.suggest_float("dropout", *options["dropout_range"]),
            "lr": trial.suggest_float("lr", *options["lr_range"], log=True),
            "weight_decay": trial.suggest_float(
                "weight_decay", *options["weight_decay_range"], log=True,
            ),
            "epochs": trial.suggest_categorical("epochs", options["epochs_choices"]),
        }

    def make_model(params: dict, fold: int) -> pipeline.Pipeline:
        model = _make_pipeline(TabMClassifier(
            **params, k=options["k"], batch_size=options["batch_size"],
            random_state=random_state, class_weight=source_defaults.get("class_weight"),
        ), standardize=True)
        if X_train.shape[1] == n_columns:
            projection = preprocessing.FunctionTransformer(
                np.delete, kw_args={"obj": ENCODED_FEATURE_IDS.index("S02_missing"), "axis": 1},
            )
            model.steps.insert(0, ("drop_s02_missing", projection))
        return model

    return _tune_and_refit(
        cv_splits, X_train, y_train, suggest_params, make_model, n_trials,
        random_state=random_state, source_defaults=source_defaults,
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
