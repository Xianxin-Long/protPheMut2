"""Compute multiclass evaluation metrics and macro-averaged ROC/PR curves."""

import numpy as np
import optuna
from sklearn import metrics
from sklearn.ensemble import StackingClassifier


def logit_adjusted_labels(
    probabilities: np.ndarray, priors: np.ndarray, tau: float,
) -> np.ndarray:
    """Apply a common post-hoc prior adjustment to decisions only.

    Priors can be a single training frequency vector or one vector per
    out-of-fold prediction. Zero probabilities retain a score of -infinity.
    """
    if not np.isfinite(tau) or tau < 0:
        raise ValueError("Logit adjustment tau must be finite and nonnegative.")
    if not np.isfinite(priors).all() or np.any(priors <= 0):
        raise ValueError("Each class needs a positive training frequency.")
    with np.errstate(divide="ignore"):
        scores = np.log(probabilities) - tau * np.log(priors)
    return scores.argmax(axis=1)


def select_logit_tau(
    y_train: np.ndarray, oof: np.ndarray, cv_splits: list[tuple[np.ndarray, np.ndarray]],
    *, n_trials: int | None = None, random_state: int = 42, n_startup_trials: int = 10,
) -> float:
    """Select one shared tau using only inner out-of-fold probabilities.

    The stack uses its Optuna TPE trial budget. Without a trial budget, retain
    the VEP comparison's 21-point grid. Both modes prefer smaller tau on ties.
    """
    priors = np.zeros(oof.shape, dtype=float)
    for fit, valid in cv_splits:
        priors[valid] = np.bincount(y_train[fit], minlength=oof.shape[1]) / len(fit)

    def score(tau: float) -> float:
        labels = logit_adjusted_labels(oof, priors, tau)
        return float(metrics.f1_score(y_train, labels, average="macro"))

    def objective(trial: optuna.Trial) -> float:
        return score(trial.suggest_float("tau", 0.0, 1.0))

    if n_trials is None:
        sampler = optuna.samplers.GridSampler({"tau": [i / 20 for i in range(21)]}, seed=random_state)
    else:
        if n_trials < 1:
            raise ValueError("Logit adjustment needs at least one Optuna trial.")
        sampler = optuna.samplers.TPESampler(seed=random_state, n_startup_trials=n_startup_trials)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    # Include the original and fully adjusted rules in the same trial budget.
    if n_trials is not None and n_trials >= 2:
        study.enqueue_trial({"tau": 0.0})
        study.enqueue_trial({"tau": 1.0})
    study.optimize(objective, n_trials=n_trials, n_jobs=1)
    best = study.best_value
    return min(trial.params["tau"] for trial in study.trials if trial.value == best)


def macro_curve_xy(
    Y: np.ndarray,
    y_score: np.ndarray,
    n_points: int = 1001
) -> tuple[tuple, tuple]:
    """Compute macro-averaged one-vs-rest ROC and precision-recall curves.

    Each class contributes equally to the averaged curves. ROC curves are
    linearly interpolated onto a uniform false-positive-rate grid. PR curves
    use the union of observed recall values and the precision at the first
    class-specific recall value greater than or equal to each grid value.

    Args:
        Y: One-hot class indicators of shape (n_samples, n_classes). Column i
            is 1 for samples in class i and 0 otherwise, matching column i of
            y_score. Binary classification requires both class columns, giving
            shape (n_samples, 2). Each column needs positive and negative
            examples for its ROC curve to be defined.
        y_score: Class scores of shape (n_samples, n_classes). Column i must
            contain the scores for class i, with larger scores indicating
            greater confidence in that class.
        n_points: Number of points in the uniform ROC grid from zero to one.
            Defaults to 1001. The PR grid is determined by observed recall
            values and does not use this value.

    Returns:
        A pair of curve tuples, ((roc_x, roc_y), (pr_x, pr_y)), containing
        one-dimensional NumPy arrays. roc_x and roc_y are false positive rates
        and mean true positive rates, each of length n_points. pr_x and pr_y
        are the sorted unique recall values and corresponding mean precisions.
    """
    classes = np.arange(y_score.shape[1])
    roc_x = np.linspace(0, 1, n_points)
    tpr_list = []
    pr_list = []

    for i in range(len(classes)):
        fpr, tpr, _ = metrics.roc_curve(Y[:, i], y_score[:, i])
        tpr_list.append(np.interp(roc_x, fpr, tpr))

        precision, recall, _ = metrics.precision_recall_curve(Y[:, i], y_score[:, i])
        # Store recall in ascending order for the later searchsorted lookup.
        pr_list.append((recall[::-1], precision[::-1]))

    roc_y = np.mean(tpr_list, axis=0)

    pr_x = np.unique(np.concatenate([r for r, p in pr_list]))
    # Align each class's precision to the shared recall grid before averaging.
    pr_y = np.mean([p[np.searchsorted(r, pr_x, side="left")] for r, p in pr_list], axis=0)

    return (roc_x, roc_y), (pr_x, pr_y)


def evaluate_predictions(
    y_test: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray, *, n_points: int = 1001,
) -> dict:
    """Evaluate predicted labels and probabilities for a binary or multiclass test set.

    Args:
        y_test: True integer labels of shape (n_samples,), including every class.
        y_pred: Predicted integer labels in the same row order.
        y_proba: Predicted probabilities of shape (n_samples, n_classes). Column
            i is the probability of class i.
        n_points: Number of points in the uniform ROC grid.

    Returns:
        A dictionary containing the following scalar metrics and curve tuples:
            MCC: Matthews correlation coefficient.
            balanced_accuracy: Mean recall across classes.
            AUROC: Macro-averaged one-vs-rest area under the ROC curve.
            AP: Macro-averaged average precision.
            F1: Macro-averaged F1 score.
            ROC: (false_positive_rates, mean_true_positive_rates) arrays from
                macro_curve_xy.
            PR: (recall_values, mean_precisions) arrays from macro_curve_xy.
    """
    Y = (np.asarray(y_test)[:, None] == np.arange(y_proba.shape[1])).astype(int)

    roc, pr = macro_curve_xy(Y, y_proba, n_points=n_points)

    return {
        "MCC": metrics.matthews_corrcoef(y_test, y_pred),
        "balanced_accuracy": metrics.balanced_accuracy_score(y_test, y_pred),
        "AUROC": metrics.roc_auc_score(Y, y_proba, average="macro", multi_class="ovr"),
        "AP": metrics.average_precision_score(Y, y_proba, average="macro"),
        "F1": metrics.f1_score(y_test, y_pred, average="macro"),
        "ROC": roc,
        "PR": pr
    }


def evaluation(
    model: StackingClassifier, X_test: np.ndarray, y_test: np.ndarray, *, n_points: int = 1001,
) -> dict:
    """Score a fitted classifier on held-out rows using the requested ROC grid size.

    Args:
        model: Fitted classifier that supplies predictions and class probabilities.
        X_test: Held-out feature rows in the model's training-column order.
        y_test: Integer labels indexing the model's probability columns, with
            one label per row and all classes represented.
        n_points: Number of points in the uniform false-positive-rate grid.

    Returns:
        The scalar metrics and macro ROC and precision-recall curve tuples
        defined by evaluate_predictions.
    """
    return evaluate_predictions(
        y_test, model.predict(X_test), model.predict_proba(X_test), n_points=n_points,
    )

