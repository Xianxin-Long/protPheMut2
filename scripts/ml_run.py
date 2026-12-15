"""Evaluate stacking or VEP logistic regressions with repeated nested stratified CV."""

import argparse
from collections.abc import Callable
import fcntl
from functools import partial
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

# On macOS, pip PyTorch and conda scikit-learn can load two different copies
# of OpenMP and abort. Select the environment's runtime before native imports.
if __name__ == "__main__" and sys.platform == "darwin" and "DYLD_LIBRARY_PATH" not in os.environ:
    import sysconfig

    lib = Path(sys.prefix) / "lib"
    torch_omp = Path(sysconfig.get_path("platlib")) / "torch/lib/libomp.dylib"
    if (lib / "libomp.dylib").is_file() and torch_omp.is_file():
        os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]],
                  {**os.environ, "DYLD_LIBRARY_PATH": str(lib)})

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.base import clone
from sklearn.preprocessing import LabelEncoder

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ml_pipeline import train
from src.ml_pipeline.data import VariantSplit, encode_features, make_splits, stratified_cv_split
from src.ml_pipeline.evaluation import evaluate_predictions, logit_adjusted_labels, select_logit_tau
from src.utils.feature_schema import FEATURE_IDS
from src.utils.project_config import load_config


TRAINERS = (
    ("elastic_net", train.train_elastic_net),
    ("rbf_svm", train.train_rbf_svm),
    ("extra_trees", train.train_extra_trees),
    ("catboost", train.train_catboost),
    ("tabm", train.train_tabm),
)
METRICS = ("MCC", "balanced_accuracy", "AUROC", "AP", "F1")
VEP_METHODS = (
    "GEMME", "VESM-3B", "PoET-200M", "VenusREM2",
    "AlphaMissense", "CPT-1", "ProteoCast", "ESM-IF1",
)


def _read_dataset(path: Path, *, labels_only: bool = False) -> pd.DataFrame:
    """Read a feature CSV and validate the fields needed for training.

    Args:
        path: CSV file produced by dataset generation.
        labels_only: Load only mutation IDs and labels for the VEP comparison.

    Returns:
        A data frame with string mutation IDs and labels, and missing values
        for empty feature cells.

    Raises:
        ValueError: If a required column is absent, the feature layout is
            obsolete, or a mutation or label is blank.
    """
    features = () if labels_only else FEATURE_IDS
    frame = pd.read_csv(
        path, dtype={"mutation": str, "label": str}, keep_default_na=False,
        usecols=["mutation", "label"] if labels_only else None,
        na_values={name: [""] for name in features},
    )
    # The 26-feature layout used E01 for the IQ-TREE site rate now stored in E05.
    if {"P04", "P05", "P06", "S05", "S06"}.issubset(frame.columns):
        raise ValueError(
            "Legacy 26-feature CSV detected. Regenerate the dataset before training "
            "because E01, S03 and S04 have changed meanings and IQ-TREE rates moved to E05."
        )
    missing = [name for name in ("mutation", *features, "label") if name not in frame]
    if missing:
        raise ValueError(f"Missing dataset columns: {', '.join(missing)}")
    for name in ("mutation", "label"):
        if frame[name].str.strip().eq("").any():
            raise ValueError(f"Every sample requires a nonempty {name}.")
    return frame


def _read_vep_scores(path: Path, mutations: pd.Series) -> np.ndarray:
    """Align exactly one row per mutation to the main dataset's sample order."""
    scores = pd.read_csv(path, dtype={"mutation": str})
    if set(scores.columns) != {"mutation", *VEP_METHODS}:
        raise ValueError(f"Expected mutation and the eight VEP columns: {', '.join(VEP_METHODS)}")
    scores = scores.set_index("mutation")
    if not mutations.is_unique or not scores.index.is_unique:
        raise ValueError("Mutation IDs must be unique in both the dataset and the VEP scores.")
    if len(scores) != len(mutations) or not mutations.isin(scores.index).all():
        raise ValueError("VEP mutation IDs must match the dataset exactly.")
    X = scores.loc[mutations, list(VEP_METHODS)].to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(X).any() or np.isnan(X).all(axis=0).any():
        raise ValueError("VEP columns cannot contain infinity or be entirely missing.")
    return X


def _write_summary(results: list[dict], directory: Path) -> None:
    """Export outer-fold metrics, repeat-level statistics and mean macro curves.

    Args:
        results: Outer test scores and curves with repeat and fold identifiers.
        directory: Existing directory for performance, summary, ROC and PR CSVs.
    """
    performance = pd.DataFrame(results, columns=["split_id", "repeat", "outer_fold", "seed", *METRICS])
    performance.to_csv(directory / "performance.csv", index=False)
    repeat_means = performance.groupby("repeat")[list(METRICS)].mean()
    summary = {
        metric: f"{values.mean():.4f} ± {values.std(ddof=1):.4f}"
        for metric, values in repeat_means.items()
    }
    pd.DataFrame([summary]).to_csv(directory / "summary.csv", index=False, encoding="utf-8-sig")

    fpr = results[0]["ROC"][0]
    tpr = np.mean([r["ROC"][1] for r in results], axis=0)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(directory / "roc.csv", index=False)

    # Apply the same recall-step convention used for the within-fold macro PR.
    curves = [r["PR"] for r in results]
    recall = np.unique(np.concatenate([x for x, _ in curves]))
    precision = np.mean([y[np.searchsorted(x, recall)] for x, y in curves], axis=0)
    pd.DataFrame({"recall": recall, "precision": precision}).to_csv(directory / "pr.csv", index=False)


def _publish(staged: Path, output_dir: Path) -> None:
    """Publish staged files while holding an exclusive lock on the output directory.

    Args:
        staged: Directory containing the completed CSV files.
        output_dir: Existing destination directory shared by concurrent runs.

    Raises:
        IsADirectoryError: If a destination filename already names a directory.
    """
    fd = os.open(output_dir, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        files = list(staged.iterdir())
        for file in files:
            if (output_dir / file.name).is_dir():
                raise IsADirectoryError(output_dir / file.name)
        for file in files:
            file.replace(output_dir / file.name)
    finally:
        os.close(fd)


def _fit_stack(
    cv_splits, X_train: np.ndarray, y_train: np.ndarray, *, config: dict, return_oof: bool = False,
):
    """Tune base estimators and optionally cross-fit the entire stack for tau."""
    defaults = config["source_defaults"]
    estimators = []
    for name, fit in TRAINERS:
        tuned = fit(cv_splits, X_train, y_train, source_defaults=defaults, **config["tuning"])
        # Stacking refits each estimator. Keep only its chosen parameters here.
        estimators.append((name, clone(tuned)))

    def fit_stack(X, y, splits):
        return train.train_stacking(
            estimators, X, y, cv_splits=splits, source_defaults=defaults, **config["stacking"],
        )

    fitted = fit_stack(X_train, y_train, cv_splits)
    if not return_oof:
        return fitted
    # Each validation row must be held out from both the base fits and the
    # meta LR. Rebuild stacking folds relative to each inner training set.
    oof = np.empty((len(y_train), len(fitted.classes_)))
    for fold, (fit_idx, val_idx) in enumerate(cv_splits, 1):
        y_fit = y_train[fit_idx]
        local_cv = stratified_cv_split(
            y_fit, config["tuning"]["random_state"] + fold, n_splits=len(cv_splits),
        )
        stack = fit_stack(X_train[fit_idx], y_fit, local_cv)
        oof[val_idx] = stack.predict_proba(X_train[val_idx])
    return fitted, oof


def _evaluate_model(
    frame: pd.DataFrame, X: np.ndarray, splits: list[VariantSplit], output_dir: Path,
    *, fit: Callable, n_points: int, logit_adjustment: float | str | None = None,
    tau_options: dict | None = None, num_thread: int = 1,
) -> None:
    """Use the same outer test scoring and five CSV exports for every model."""
    label_encoder = LabelEncoder().fit(frame["label"])
    y = label_encoder.transform(frame["label"])
    n_repeats, n_folds = splits[-1].repeat, splits[-1].outer_fold

    def predict_fold(split: VariantSplit) -> tuple[np.ndarray, np.ndarray]:
        print(f"Repeat {split.repeat}/{n_repeats}, outer fold {split.outer_fold}/"
              f"{n_folds} (seed {split.seed})", flush=True)
        X_train, y_train = X[split.train_idx], y[split.train_idx]
        if logit_adjustment == "tune":
            model, oof = fit(split.cv_splits, X_train, y_train, return_oof=True)
            tau = select_logit_tau(y_train, oof, split.cv_splits, **(tau_options or {}))
        else:
            model = fit(split.cv_splits, X_train, y_train)
            tau = logit_adjustment
        probabilities = model.predict_proba(X)
        if tau is None:
            predicted = model.predict(X)
        else:
            priors = np.bincount(y_train, minlength=probabilities.shape[1]) / len(y_train)
            predicted = logit_adjusted_labels(probabilities, priors, tau)
            print(f"  split_id={split.split_id}, tau={tau}", flush=True)
        for name in ("catboost", "tabm"):
            if name in getattr(model, "named_estimators_", {}):
                params = model.named_estimators_[name][-1].get_params()
                print(f"  split_id={split.split_id}, {name}={params}", flush=True)
        return predicted, probabilities

    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with TemporaryDirectory(prefix=".ml-run-", dir=output_dir) as scratch:
        staged = Path(scratch)
        if num_thread == 1:
            outputs = map(predict_fold, splits)
        else:
            with parallel_config(backend="loky", inner_max_num_threads=1):
                outputs = Parallel(n_jobs=min(num_thread, len(splits)), return_as="generator")(
                    delayed(predict_fold)(split) for split in splits
                )
        # Consume in split order so only the parent writes the shared CSV.
        for split, (predicted, probabilities) in zip(splits, outputs, strict=True):
            test = split.test_idx
            split_info = {
                "split_id": split.split_id, "repeat": split.repeat,
                "outer_fold": split.outer_fold, "seed": split.seed,
            }
            scores = evaluate_predictions(
                y[test], predicted[test], probabilities[test], n_points=n_points,
            )
            results.append({**split_info, **scores})

            is_test = np.zeros(len(frame), dtype=bool)
            is_test[test] = True
            predictions = pd.DataFrame({
                **split_info,
                "sample_id": np.arange(1, len(frame) + 1), "mutation": frame["mutation"],
                "subset": np.where(is_test, "test", "train"), "true_label": frame["label"],
                "predicted_label": label_encoder.inverse_transform(predicted),
                **{f"proba_{name}": probabilities[:, i] for i, name in enumerate(label_encoder.classes_)},
            })
            predictions.to_csv(staged / "prediction.csv", mode="a", header=split.split_id == 1, index=False)

        _write_summary(results, staged)
        _publish(staged, output_dir)


def run_ml(
    dataset: Path, output_dir: Path, *, config: dict, other_methods: Path | None = None,
    logit_adjustment: float | str | None = None, num_thread: int = 1,
) -> None:
    """Evaluate the main stack or the eight individual VEPs and their joint L2 LR.

    Args:
        dataset: Main feature CSV providing the sample order and class labels.
        output_dir: Destination for five CSVs per model.
        config: ML settings for splitting, training, tuning and evaluation.
        other_methods: Optional VEP score CSV keyed by mutation. Each VEP and
            the combined model get a separate subdirectory in this mode.
        logit_adjustment: A fixed nonnegative tau, "optuna" for the stack's
            TPE search, or "tune" for the model's usual search (TPE for the
            stack, grid for VEPs). By default only the stack uses adjustment.
            Pass zero for an unadjusted stack.
        num_thread: Maximum number of outer CV folds to run concurrently per model.
    """
    if type(num_thread) is not int or num_thread < 1:
        raise ValueError("num_thread must be a positive integer")
    if other_methods is None and logit_adjustment in (None, "tune"):
        logit_adjustment = "optuna"
    tau_options = None
    if logit_adjustment == "optuna":
        logit_adjustment = "tune"
        tau_options = {
            **config["tuning"],
            **config.get("logit_adjustment", {}),
            "n_startup_trials": config["source_defaults"]["tuning"]["n_startup_trials"],
        }
    elif logit_adjustment is not None and logit_adjustment != "tune":
        logit_adjustment = float(logit_adjustment)
        if not np.isfinite(logit_adjustment) or logit_adjustment < 0:
            raise ValueError("Logit adjustment tau must be finite and nonnegative.")
    seeds = config["data_split"]["repeat_seeds"]
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("Configure five distinct repeat_seeds, one per outer CV repeat.")
    n_points = config["evaluation"]["n_points"]
    if n_points < 2:
        raise ValueError("evaluation.n_points must be at least 2 for the ROC grid.")

    frame = _read_dataset(dataset, labels_only=other_methods is not None)
    defaults = config["source_defaults"]
    split_options = defaults["data_split"]
    splits = make_splits(frame, seeds, outer_cv_folds=split_options["outer_cv_folds"],
                         inner_cv_folds=split_options["inner_cv_folds"])
    if other_methods is None:
        X, _ = encode_features(frame)
        if num_thread > 1:
            # Avoid each concurrent fold starting another full set of stacking jobs.
            config = {**config, "stacking": {**config["stacking"], "n_jobs": 1}}
        _evaluate_model(
            frame, X, splits, output_dir, fit=partial(_fit_stack, config=config),
            n_points=n_points, logit_adjustment=logit_adjustment, tau_options=tau_options,
            num_thread=num_thread,
        )
        return

    scores = _read_vep_scores(other_methods, frame["mutation"])
    fit = partial(train.train_vep_lr, source_defaults=defaults)
    models = {name: scores[:, [i]] for i, name in enumerate(VEP_METHODS)}
    models["combined_L2_LR"] = scores
    for name, X in models.items():
        print(f"Evaluating {name}", flush=True)
        _evaluate_model(
            frame, X, splits, output_dir / name, fit=fit, n_points=n_points,
            logit_adjustment=logit_adjustment, tau_options=tau_options, num_thread=num_thread,
        )


def main() -> None:
    """Train and evaluate models using the dataset and output paths from the CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Feature CSV produced by dataset_generation.py")
    parser.add_argument("output_dir", type=Path, help="Directory for five evaluation CSVs per model")
    parser.add_argument(
        "--num-thread", "--num_thread", type=int, default=1,
        help="Maximum number of outer CV folds to run concurrently per model (default: 1)",
    )
    parser.add_argument(
        "--other-methods", type=Path, metavar="CSV",
        help="Use VEP scores from this CSV for eight unpenalized LRs and one joint L2 LR",
    )
    parser.add_argument(
        "--logit-adjustment", metavar="TAU|tune|optuna", nargs="?", const="1",
        help="Post-hoc logit adjustment changes labels only. 'optuna' maximizes inner "
             "macro F1 over tau in [0, 1] with TPE for either model type. The stack "
             "uses TPE by default and with 'tune'. VEPs default to no adjustment "
             "and use a 0.05 grid with 'tune'. A number fixes tau "
             "(0 disables adjustment, bare flag = 1).",
    )
    args = parser.parse_args()
    if args.num_thread < 1:
        parser.error("--num-thread must be a positive integer")
    run_ml(args.dataset, args.output_dir, config=load_config("ml"), other_methods=args.other_methods,
           logit_adjustment=args.logit_adjustment, num_thread=args.num_thread)
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
