"""Train five stacking models and export repeated-holdout evaluation results."""

import argparse
import fcntl
import os
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import LabelEncoder

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ml_pipeline import train
from src.ml_pipeline.data import encode_features, make_variant_split
from src.ml_pipeline.evaluation import evaluate_predictions
from src.utils.feature_schema import FEATURE_IDS
from src.utils.project_config import load_config


TRAINERS = (
    ("elastic_net", train.train_elastic_net),
    ("rbf_svm", train.train_rbf_svm),
    ("extra_trees", train.train_extra_trees),
    ("xgboost", train.train_xgboost),
)
METRICS = ("MCC", "balanced_accuracy", "AUROC", "AP", "F1")


def _read_dataset(path: Path) -> pd.DataFrame:
    """Read a feature CSV and validate the fields needed for training.

    Args:
        path: CSV file produced by dataset generation.

    Returns:
        A data frame with string mutation IDs and labels, and missing values
        for empty feature cells.

    Raises:
        ValueError: If a required column is absent or a mutation or label is blank.
    """
    frame = pd.read_csv(
        path, dtype={"mutation": str, "label": str}, keep_default_na=False,
        na_values={name: [""] for name in FEATURE_IDS},
    )
    missing = [name for name in ("mutation", *FEATURE_IDS, "label") if name not in frame]
    if missing:
        raise ValueError(f"Missing dataset columns: {', '.join(missing)}")
    for name in ("mutation", "label"):
        if frame[name].str.strip().eq("").any():
            raise ValueError(f"Every sample requires a nonempty {name}.")
    return frame


def _write_summary(results: list[dict], directory: Path) -> None:
    """Average test metrics and macro curves with equal weight for each holdout.

    Args:
        results: Nonempty sequence of holdout scores from evaluate_predictions.
            ROC curves share a grid. PR curves are aligned by recall.
        directory: Existing directory for summary.csv, roc.csv, and pr.csv.
    """
    means = {metric: np.mean([r[metric] for r in results]) for metric in METRICS}
    pd.DataFrame([means]).to_csv(directory / "summary.csv", index=False)

    fpr = results[0]["ROC"][0]
    tpr = np.mean([r["ROC"][1] for r in results], axis=0)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(directory / "roc.csv", index=False)

    # Apply the same recall-step convention used for the within-holdout macro PR.
    curves = [r["PR"] for r in results]
    recall = np.unique(np.concatenate([x for x, _ in curves]))
    precision = np.mean([y[np.searchsorted(x, recall)] for x, y in curves], axis=0)
    pd.DataFrame({"recall": recall, "precision": precision}).to_csv(directory / "pr.csv", index=False)


def _publish(staged: Path, output_dir: Path) -> None:
    """Publish staged files while holding an exclusive lock on the output directory.

    Args:
        staged: Directory containing the completed models and CSV files.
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


def run_ml(dataset: Path, output_dir: Path, *, config: dict) -> None:
    """Train five stacking models and evaluate each on its held-out rows.

    Args:
        dataset: Feature CSV with a mutation identifier and class label per row.
        output_dir: Directory for fitted models, predictions for all rows,
            and aggregate holdout metrics and curves.
        config: ML configuration defining the splits, tuning, estimators,
            stacking, and evaluation grid.

    Raises:
        ValueError: If the configuration specifies a seed count other than five
            or fewer than two ROC grid points, or the dataset cannot supply
            the required features, labels, or stratified partitions.
    """
    seeds = config["data_split"]["holdout_seeds"]
    if len(seeds) != 5:
        raise ValueError("Configure five holdout_seeds, one for each model_1.pkl through model_5.pkl.")
    n_points = config["evaluation"]["n_points"]
    if n_points < 2:
        raise ValueError("evaluation.n_points must be at least 2 for the ROC grid.")

    frame = _read_dataset(dataset)
    X, groups = encode_features(frame)
    label_encoder = LabelEncoder().fit(frame["label"])
    y = label_encoder.transform(frame["label"])
    defaults = config["source_defaults"]
    split_options = defaults["data_split"]
    splits = [
        make_variant_split(frame, i, seed, test_size=split_options["test_size"],
                           inner_cv_folds=split_options["inner_cv_folds"])
        for i, seed in enumerate(seeds, 1)
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with TemporaryDirectory(prefix=".ml-run-", dir=output_dir) as scratch:
        staged = Path(scratch)
        for split in splits:
            print(f"Training model {split.split_id}/5 (seed {split.seed})", flush=True)
            X_train, y_train = X[split.train_idx], y[split.train_idx]
            estimators = []
            for name, fit in TRAINERS:
                tuned = fit(
                    split.cv_splits, X_train, y_train, feature_groups=groups,
                    source_defaults=defaults, **config["tuning"],
                )
                # Stacking refits each estimator. Keep only its chosen parameters here.
                estimators.append((name, clone(tuned)))
            model = train.train_stacking(
                estimators, X_train, y_train, cv_splits=split.cv_splits,
                source_defaults=defaults, **config["stacking"],
            )
            model.label_encoder_ = label_encoder
            model.feature_ids_ = FEATURE_IDS
            with (staged / f"model_{split.split_id}.pkl").open("wb") as stream:
                pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)

            probabilities = model.predict_proba(X)
            predicted = model.predict(X)
            test = split.test_idx
            results.append(evaluate_predictions(
                y[test], predicted[test], probabilities[test], n_points=n_points,
            ))

            is_test = np.zeros(len(frame), dtype=bool)
            is_test[test] = True
            predictions = pd.DataFrame({
                "split_id": split.split_id, "seed": split.seed,
                "sample_id": np.arange(1, len(frame) + 1), "mutation": frame["mutation"],
                "subset": np.where(is_test, "test", "train"), "true_label": frame["label"],
                "predicted_label": label_encoder.inverse_transform(predicted),
                **{f"proba_{name}": probabilities[:, i] for i, name in enumerate(label_encoder.classes_)},
            })
            predictions.to_csv(staged / "prediction.csv", mode="a", header=split.split_id == 1, index=False)

        _write_summary(results, staged)
        _publish(staged, output_dir)


def main() -> None:
    """Train and evaluate models using the dataset and output paths from the CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Feature CSV produced by dataset_generation.py")
    parser.add_argument("output_dir", type=Path, help="Directory for four CSVs and five fitted models")
    args = parser.parse_args()
    run_ml(args.dataset, args.output_dir, config=load_config("ml"))
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
