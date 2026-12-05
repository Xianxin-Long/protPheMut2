"""Tune and refit the four base models, then fit grouped stacking.

Returned estimators retain their selected hyperparameters when sklearn clones
them for stacking. The SVM rebuilds grouped calibration folds on every fit;
train_stacking routes each fitting subset's groups without using them as features.
X_train and y_train are NumPy arrays; all split indices are positional.
"""

from collections.abc import Callable, Iterable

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
from sklearn.utils.validation import check_is_fitted
import xgboost


def _make_pipeline(estimator, *, standardize: bool = False):
    """将缺失值填补、可选的标准化和分类器组成同一条训练流水线。

    Args:
        estimator: 放在预处理步骤之后的分类器。
        standardize: 是否在按列中位数填补后进行标准化。

    Returns:
        尚未拟合的流水线。各预处理步骤仅使用传给 fit 的样本。
    """
    steps = [impute.SimpleImputer(strategy="median", keep_empty_features=True)]
    if standardize:
        steps.append(preprocessing.StandardScaler())
    return pipeline.make_pipeline(*steps, estimator)


class GroupedCalibratedSVM(base.ClassifierMixin, base.BaseEstimator):
    """Cloneable RBF-SVM with fit-local grouped sigmoid probability calibration.

    Only hyperparameters are constructor arguments. Pass groups to each fit,
    aligned with that call's X/y; sklearn metadata routing slices them for OOF
    fits. Calibration indices live in calibrator_ and are never cloned.
    Prediction needs only the original feature columns, without site labels.
    """

    __metadata_request__fit = {"groups": True}

    def __init__(
        self, C: float = 1.0, gamma: str | float = "scale",
    ):
        """设置用于每次拟合的 RBF 核 SVM 超参数。

        Args:
            C: SVM 的正则化强度倒数。
            gamma: RBF 核系数，接受数值或 SVC 支持的计算方式。
        """
        self.C = C
        self.gamma = gamma

    def fit(self, X, y, *, groups=None):
        """在当前样本内按位点构造两折，用折外分数拟合概率校准器。

        Args:
            X: 当前训练子集的二维特征矩阵。
            y: 与特征矩阵逐行对应的类别标签。
            groups: 与训练行对应的位点标识，拟合时须提供。

        Returns:
            已拟合 SVM 和 sigmoid 概率校准器的当前实例。

        Raises:
            ValueError: 当前训练子集包含的类别少于两个。
        """
        sites = np.asarray(groups)
        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError("SVM calibration requires at least two classes.")
        splitter = model_selection.StratifiedGroupKFold(
            n_splits=2, shuffle=True,
        )
        folds = list(splitter.split(X, y, sites))
        raw_svm = _make_pipeline(svm.SVC(
            C=self.C, gamma=self.gamma, kernel="rbf",
            decision_function_shape="ovr",
        ), standardize=True)
        self.calibrator_ = calibration.CalibratedClassifierCV(
            estimator=raw_svm, method="sigmoid", cv=folds,
            ensemble=False, n_jobs=1,
        ).fit(X, y)
        self.classes_ = self.calibrator_.classes_
        return self

    def predict_proba(self, X):
        """计算每个样本经 sigmoid 校准后的类别概率。

        Args:
            X: 与训练特征列顺序一致的二维特征矩阵。

        Returns:
            形状为 (样本数, 类别数) 的概率矩阵，列顺序与 classes_ 一致。

        Raises:
            NotFittedError: 当前实例尚未拟合校准器。
        """
        check_is_fitted(self, "calibrator_")
        return self.calibrator_.predict_proba(X)

    def predict(self, X):
        """返回每个样本校准概率最大的类别。

        Args:
            X: 与训练特征列顺序一致的二维特征矩阵。

        Returns:
            与输入行一一对应的类别标签数组。
        """
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]

    def __sklearn_tags__(self):
        """返回当前分类器在 scikit-learn 中的能力标签。

        Returns:
            标记了输入特征允许包含 NaN 的标签对象。
        """
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags


class _StackingLogisticRegression(linear_model.LogisticRegression):
    """L2 meta-classifier that accepts, but does not learn from, site metadata.

    sklearn 1.9 forwards the original stacking fit metadata to the final
    estimator as well. Only the base SVM uses groups; the LR fits OOF columns.
    """

    def fit(self, X, y, sample_weight=None, *, groups=None):
        """用基模型的折外预测拟合逻辑回归元分类器。

        Args:
            X: 堆叠分类器生成的折外预测特征矩阵。
            y: 对应各行的类别标签。
            sample_weight: 可选的逐样本拟合权重。
            groups: 堆叠分类器传递的位点元数据，元分类器拟合时忽略此参数。

        Returns:
            已拟合的逻辑回归元分类器。
        """
        del groups
        return super().fit(X, y, sample_weight=sample_weight)


def _select_best_trial(study: optuna.Study) -> optuna.trial.FrozenTrial:
    """在损失距最小值不超过 1e-6 的已完成试验中选择编号最小者。

    Args:
        study: 以最小化损失为目标的单目标 Optuna 调参研究。

    Returns:
        选定试验的记录，其中包含用于最终拟合的超参数。

    Raises:
        ValueError: 研究中没有已完成的试验。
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
    sites: np.ndarray | None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """保存交叉验证的折划分，并在提供位点时检查训练与验证位点是否重叠。

    Args:
        cv_splits: 各折训练行和验证行的位置索引，均相对于当前训练集。
        sites: 与当前训练行对齐的位点数组。传入 None 时跳过位点检查。

    Returns:
        依原顺序排列的各折训练和验证索引对。

    Raises:
        ValueError: 同一折的训练集和验证集含有相同位点。
    """
    splits = list(cv_splits)
    if sites is not None:
        for fold, (fit, valid) in enumerate(splits, start=1):
            if not set(sites[fit]).isdisjoint(sites[valid]):
                raise ValueError(f"CV fold {fold} has a site in both training and validation.")
    return splits


def _tune_and_refit(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    suggest_params: Callable,
    make_model: Callable,
    n_trials: int,
    *,
    groups: ArrayLike | None = None,
):
    """按验证样本数加权的 Brier 损失调参，再用全部训练行重新拟合。

    Args:
        cv_splits: 各折训练和验证行相对于 X_train 的位置索引。
        X_train: 完整训练集的数值特征矩阵。
        y_train: 与训练行对齐的整数类别标签，类别索引对应概率矩阵各列。
        suggest_params: 接收一次 Optuna 试验并返回候选超参数字典的函数。
        make_model: 接收超参数字典和当前拟合行位置，返回新分类器的函数。
        n_trials: 顺序执行的 Optuna 试验次数。
        groups: 可选的逐行位点标识，用于检查各折并传给分类器的 fit 方法。

    Returns:
        使用选定超参数在完整训练集上拟合的模型。
    """
    sites = None if groups is None else np.asarray(groups)
    splits = _prepare_cv_splits(cv_splits, sites)
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(n_startup_trials=10),
        pruner=optuna.pruners.NopPruner(),
    )

    def objective(trial: optuna.Trial) -> float:
        """评估该次试验的候选超参数。

        Args:
            trial: 用于采样一组候选超参数的 Optuna 试验。

        Returns:
            按各折验证样本数加权的平均 Brier 损失。
        """
        params = suggest_params(trial)
        fold_losses = []
        fold_sizes = []
        for fit_idx, val_idx in splits:
            model = make_model(params, fit_idx)
            fit_kwargs = {} if sites is None else {"groups": sites[fit_idx]}
            model.fit(X_train[fit_idx], y_train[fit_idx], **fit_kwargs)
            probabilities = model.predict_proba(X_train[val_idx])
            fold_losses.append(brier_loss(y_train[val_idx], probabilities))
            fold_sizes.append(len(val_idx))
        return float(np.average(fold_losses, weights=fold_sizes))

    study.optimize(
        objective, n_trials=n_trials, n_jobs=1,
        catch=(ValueError, FloatingPointError),
    )
    best_trial = _select_best_trial(study)
    model = make_model(best_trial.params, np.arange(len(y_train)))
    fit_kwargs = {} if sites is None else {"groups": sites}
    model.fit(X_train, y_train, **fit_kwargs)
    return model


def train_elastic_net(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = 50,
) -> pipeline.Pipeline:
    """Tune Elastic Net logistic regression and refit on all training rows.

    Args:
        cv_splits: Fixed grouped fit/validation positions relative to X_train.
        X_train: Numeric training features; NaN is imputed within each fit.
        y_train: Integer labels 0..K-1 in the predefined class order.
        n_trials: Number of Optuna attempts, defaulting to 50.

    Returns:
        Fitted imputation/scaling/classifier pipeline with selected parameters.
    """
    def suggest_params(trial: optuna.Trial) -> dict:
        """采样 Elastic Net 逻辑回归的正则化参数。

        Args:
            trial: 当前的 Optuna 试验。

        Returns:
            包含正则化强度倒数 C 和 L1 混合比例 l1_ratio 的字典。
        """
        return {
            "C": trial.suggest_float("C", 0.01, 10.0, log=True),
            "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
        }

    def make_model(params: dict, fit_idx: np.ndarray) -> pipeline.Pipeline:
        """构造使用给定参数的 Elastic Net 逻辑回归流水线。

        Args:
            params: 传给逻辑回归的正则化参数。
            fit_idx: 调参流程传入的拟合行位置，本模型构造时无需使用。

        Returns:
            包含中位数填补、标准化和逻辑回归的未拟合流水线。
        """
        del fit_idx
        # sklearn < 1.8 also requires an explicit Elastic Net penalty.
        legacy = {}
        if tuple(map(int, sklearn.__version__.split(".")[:2])) < (1, 8):
            legacy["penalty"] = "elasticnet"
        return _make_pipeline(linear_model.LogisticRegression(
            **params, **legacy, solver="saga", max_iter=10000,
        ), standardize=True)

    return _tune_and_refit(cv_splits, X_train, y_train, suggest_params,
                          make_model, n_trials)


def train_rbf_svm(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = 50,
    *,
    groups: ArrayLike,
) -> GroupedCalibratedSVM:
    """Tune RBF-SVM with training-only grouped sigmoid probability calibration.

    Args:
        cv_splits: Fixed grouped CV row positions within X_train.
        X_train: Numeric training features, allowing NaN.
        y_train: Integer labels 0..K-1 in the predefined class order.
        n_trials: Number of Optuna attempts, defaulting to 50.
        groups: Required site values aligned with the training rows.

    Returns:
        Fitted GroupedCalibratedSVM with the selected SVM parameters.
        Two-fold grouped scores train sigmoid mappings; preprocessing and raw
        SVM are then refitted on the full current training partition. Multiclass
        OvR sigmoid probabilities are normalized to sum to one.

        Use train_stacking(..., groups=...) to refit clones on grouped OOF
        subsets. Each clone rebuilds calibration folds from its own fit groups.
    """
    sites = np.asarray(groups)

    def suggest_params(trial: optuna.Trial) -> dict:
        """采样 RBF 核 SVM 的正则化和核参数。

        Args:
            trial: 当前的 Optuna 试验。

        Returns:
            包含正则化强度倒数 C 和核系数 gamma 的字典。
        """
        return {
            "C": trial.suggest_float("C", 0.1, 10.0, log=True),
            "gamma": trial.suggest_categorical(
                "gamma", ["scale", 0.001, 0.01, 0.1]
            ),
        }

    def make_model(params: dict, fit_idx: np.ndarray):
        """构造在拟合时按位点分折校准的 SVM。

        Args:
            params: SVM 的正则化和 RBF 核参数。
            fit_idx: 调参流程传入的拟合行位置，位点分组由 fit 接收。

        Returns:
            使用给定超参数的未拟合 GroupedCalibratedSVM 实例。
        """
        del fit_idx
        return GroupedCalibratedSVM(**params)

    return _tune_and_refit(cv_splits, X_train, y_train, suggest_params,
                          make_model, n_trials, groups=sites)


def train_extra_trees(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = 50,
) -> pipeline.Pipeline:
    """Tune 500-tree ExtraTrees with fold-local median imputation, then refit.

    Args:
        cv_splits: Fixed grouped CV row positions within X_train.
        X_train: Numeric training features, allowing NaN.
        y_train: Integer labels 0..K-1 in the predefined class order.
        n_trials: Number of Optuna attempts, defaulting to 50.

    Returns:
        Fitted imputation/classifier pipeline with selected parameters.
    """
    def suggest_params(trial: optuna.Trial) -> dict:
        """采样极端随机树的叶节点、特征和深度参数。

        Args:
            trial: 当前的 Optuna 试验。

        Returns:
            包含 min_samples_leaf、max_features 和 max_depth 的字典。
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

    def make_model(params: dict, fit_idx: np.ndarray) -> pipeline.Pipeline:
        """构造包含 500 棵极端随机树的分类流水线。

        Args:
            params: 传给 ExtraTreesClassifier 的树结构参数。
            fit_idx: 调参流程传入的拟合行位置，本模型构造时无需使用。

        Returns:
            包含中位数填补和极端随机树分类器的未拟合流水线。
        """
        del fit_idx
        return _make_pipeline(ensemble.ExtraTreesClassifier(
            **params, n_estimators=500,
            class_weight=None, n_jobs=1,
        ))

    return _tune_and_refit(cv_splits, X_train, y_train, suggest_params,
                          make_model, n_trials)


def train_xgboost(
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = 50,
) -> pipeline.Pipeline:
    """Tune binary/multiclass XGBoost without early stopping, then refit.

    Args:
        cv_splits: Fixed grouped CV row positions within X_train.
        X_train: Numeric training features, allowing NaN.
        y_train: Integer labels 0..K-1 in the predefined class order.
        n_trials: Number of Optuna attempts, defaulting to 50.

    Returns:
        Fitted imputation/classifier pipeline with selected parameters.
    """
    n_classes = len(np.unique(y_train))

    def suggest_params(trial: optuna.Trial) -> dict:
        """采样 XGBoost 的树结构、学习率与正则化参数。

        Args:
            trial: 当前的 Optuna 试验。

        Returns:
            本次试验的树深、树数量、学习率、最小子节点权重和 L2 正则化参数。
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

    def make_model(params: dict, fit_idx: np.ndarray) -> pipeline.Pipeline:
        """依训练集类别数构造二分类或多分类 XGBoost 流水线。

        Args:
            params: 传给 XGBClassifier 的候选超参数。
            fit_idx: 调参流程传入的拟合行位置，目标函数使用完整训练集类别数。

        Returns:
            包含中位数填补和 XGBoost 分类器的未拟合流水线。
        """
        del fit_idx
        objective_params = {"objective": "binary:logistic"}
        if n_classes > 2:
            objective_params = {
                "objective": "multi:softprob", "num_class": n_classes,
            }
        return _make_pipeline(xgboost.XGBClassifier(
            **params, **objective_params, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.0, n_jobs=1,
        ))

    return _tune_and_refit(cv_splits, X_train, y_train, suggest_params,
                          make_model, n_trials)


def train_stacking(
    estimators: list,
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    cv_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    groups: ArrayLike,
    n_jobs: int = -1,
) -> ensemble.StackingClassifier:
    """Fit grouped OOF stacking with a fixed L2 logistic-regression meta-model.

    Base models retain their selected hyperparameters and generate OOF
    features using the supplied folds. The meta-model uses C=1.0 without
    tuning. Metadata routing is enabled only inside this call; site labels
    never become features.

    Args:
        estimators: Named (name, model) pairs with selected base-model
            hyperparameters, such as outputs of the four train_* functions.
        X_train: Numeric training feature array, allowing NaN.
        y_train: Integer label array with values 0..K-1 in class order.
        cv_splits: Frozen grouped fit/validation positions within X_train.
            Validation folds must partition the rows. Each training fold
            needs enough sites/classes for any SVM calibration.
        groups: Site values aligned with the training rows. A site shared
            between a fold's training and validation rows raises ValueError.
        n_jobs: Number of parallel stacking jobs; -1 uses all processors.

    Returns:
        Fitted StackingClassifier with base models refitted on all rows and
        a meta-model trained on OOF features. Predictions require only
        feature arrays.
    """
    sites = np.asarray(groups)
    splits = _prepare_cv_splits(cv_splits, sites)

    stack = ensemble.StackingClassifier(
        estimators=estimators,
        final_estimator=_StackingLogisticRegression(
            C=1.0, solver="lbfgs", max_iter=2000,
        ),
        cv=splits,
        stack_method="predict_proba",
        passthrough=False,
        n_jobs=n_jobs,
    )

    with sklearn.config_context(enable_metadata_routing=True):
        # Passing unrequested metadata fails when no base estimator uses groups.
        uses_groups = stack.get_metadata_routing().consumes("fit", ["groups"])
        fit_kwargs = {"groups": sites} if uses_groups else {}
        stack.fit(X_train, y_train, **fit_kwargs)

    return stack
