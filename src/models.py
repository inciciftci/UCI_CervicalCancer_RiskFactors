from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

# Models without native cost-sensitive class_weight / scale_pos_weight support.
NO_NATIVE_IMBALANCE_HANDLING = frozenset({"Baseline", "NaiveBayes", "kNN", "GradBoost"})


def _scaled(clf):
    return Pipeline([("sc", StandardScaler()), ("clf", clf)])


def fold_scale_pos_weight(y_train) -> float:
    """Compute scale_pos_weight from training fold only."""
    counts = y_train.value_counts()
    n_neg = float(counts.get(0, 0))
    n_pos = float(counts.get(1, 0))
    return n_neg / max(n_pos, 1.0)


def get_model_zoo(
    neg_pos_ratio: float,
    random_state: int = 42,
    *,
    model_names: list[str] | None = None,
) -> dict:
    """
    Model zoo with model-specific cost-sensitive imbalance handling.

    LogReg / SVM → class_weight='balanced'
    RandomForest / ExtraTrees → class_weight='balanced_subsample'
    XGBoost / LightGBM → scale_pos_weight (should be fold-specific in production)
    NaiveBayes / kNN → no native cost-sensitive weighting (marked separately)
    """
    models = {
        "Baseline": DummyClassifier(strategy="stratified", random_state=random_state),
        "LogReg-L2": _scaled(
            LogisticRegression(
                class_weight="balanced", C=0.01, max_iter=2000, random_state=random_state
            )
        ),
        "LogReg-L1": _scaled(
            LogisticRegression(
                penalty="l1",
                solver="liblinear",
                class_weight="balanced",
                C=0.5,
                max_iter=2000,
                random_state=random_state,
            )
        ),
        "ElasticNet": _scaled(
            LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                l1_ratio=0.5,
                class_weight="balanced",
                C=0.1,
                max_iter=5000,
                random_state=random_state,
            )
        ),
        "NaiveBayes": GaussianNB(),
        "kNN": _scaled(KNeighborsClassifier(n_neighbors=15, weights="distance")),
        "SVM-RBF": _scaled(
            SVC(
                kernel="rbf",
                class_weight="balanced",
                C=1.0,
                probability=True,
                random_state=random_state,
            )
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        "GradBoost": GradientBoostingClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=random_state,
        ),
    }

    if LGBMClassifier is not None:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=300,
            num_leaves=15,
            min_child_samples=20,
            learning_rate=0.05,
            scale_pos_weight=neg_pos_ratio,
            verbose=-1,
            random_state=random_state,
        )

    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            min_child_weight=5,
            learning_rate=0.05,
            scale_pos_weight=neg_pos_ratio,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="aucpr",
            random_state=random_state,
        )

    if "XGBoost" in models:
        models["Stacking"] = StackingClassifier(
            estimators=[
                ("lr", models["LogReg-L2"]),
                ("rf", models["RandomForest"]),
                ("xgb", models["XGBoost"]),
            ],
            final_estimator=LogisticRegression(
                class_weight="balanced", C=0.1, max_iter=2000, random_state=random_state
            ),
            cv=3,
            n_jobs=-1,
        )

    if model_names is not None:
        return {k: v for k, v in models.items() if k in model_names}
    return models


def clone_model_for_fold(name: str, template, y_train, random_state: int = 42):
    """Re-instantiate fold-specific models (especially scale_pos_weight)."""
    from sklearn.base import clone

    ratio = fold_scale_pos_weight(y_train)
    if name == "LightGBM" and LGBMClassifier is not None:
        return LGBMClassifier(
            n_estimators=300,
            num_leaves=15,
            min_child_samples=20,
            learning_rate=0.05,
            scale_pos_weight=ratio,
            verbose=-1,
            random_state=random_state,
        )
    if name == "XGBoost" and XGBClassifier is not None:
        return XGBClassifier(
            n_estimators=300,
            max_depth=4,
            min_child_weight=5,
            learning_rate=0.05,
            scale_pos_weight=ratio,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="aucpr",
            random_state=random_state,
        )
    if name == "Stacking" and XGBClassifier is not None:
        xgb = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            min_child_weight=5,
            learning_rate=0.05,
            scale_pos_weight=ratio,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="aucpr",
            random_state=random_state,
        )
        return StackingClassifier(
            estimators=[
                ("lr", get_model_zoo(ratio, random_state)["LogReg-L2"]),
                ("rf", get_model_zoo(ratio, random_state)["RandomForest"]),
                ("xgb", xgb),
            ],
            final_estimator=LogisticRegression(
                class_weight="balanced", C=0.1, max_iter=2000, random_state=random_state
            ),
            cv=3,
            n_jobs=-1,
        )
    return clone(template)


def get_scorers():
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        make_scorer,
        matthews_corrcoef,
        precision_score,
        recall_score,
    )

    def specificity_score(y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        denom = tn + fp
        return float(tn / denom) if denom > 0 else 0.0

    return {
        "PR_AUC_AP": "average_precision",
        "ROC_AUC": "roc_auc",
        "Balanced_Accuracy": make_scorer(balanced_accuracy_score),
        "Accuracy": make_scorer(accuracy_score),
        "MCC": make_scorer(matthews_corrcoef),
        "Precision": make_scorer(precision_score, pos_label=1, zero_division=0),
        "Recall": make_scorer(recall_score, pos_label=1, zero_division=0),
        "F1": make_scorer(f1_score, pos_label=1, zero_division=0),
        "Specificity": make_scorer(specificity_score),
    }
