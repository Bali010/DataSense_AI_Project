"""Model interpretation and detailed evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix, roc_curve
from sklearn.pipeline import Pipeline


def builtin_importance(pipe: Pipeline, top: int = 20) -> pd.DataFrame | None:
    """Importance that the model itself exposes, on encoded features.

    * Tree models: impurity-based importance (fast, but biased towards
      features with many distinct values).
    * Linear models: absolute coefficients. These are comparable only
      because numeric inputs are standardised.
    Returns None for models without either attribute (e.g. KNN, baseline).
    """
    model = pipe.named_steps["model"]
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        values, kind = model.feature_importances_, "Impurity importance"
    elif hasattr(model, "coef_"):
        coef = np.atleast_2d(model.coef_)
        values, kind = np.abs(coef).mean(axis=0), "|Coefficient| (standardised)"
    else:
        return None
    if len(values) != len(names):
        return None
    out = pd.DataFrame({"Feature": [n.split("__", 1)[-1] for n in names], kind: values})
    return out.sort_values(kind, ascending=False).head(top).reset_index(drop=True)


def permutation_importance_table(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, problem_type: str,
                                 seed: int = 42, n_repeats: int = 5) -> pd.DataFrame:
    """Model-agnostic importance on the original columns, using the test set.

    Each column is shuffled in turn and the drop in score is recorded. A
    large drop means the model relies on that column. Because the full
    pipeline is used, the result is per original column (e.g. 'Sex'),
    not per one-hot column (e.g. 'Sex_male'), which is easier to explain.
    """
    scoring = "f1_weighted" if problem_type == "Classification" else "r2"
    res = permutation_importance(pipe, X, y, scoring=scoring, n_repeats=n_repeats,
                                 random_state=seed, n_jobs=-1)
    out = pd.DataFrame({"Feature": X.columns, "Importance (mean score drop)": res.importances_mean,
                        "Std": res.importances_std})
    return out.sort_values("Importance (mean score drop)", ascending=False).reset_index(drop=True)


def confusion_frame(y_true, y_pred, labels) -> pd.DataFrame:
    m = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(m, index=[f"Actual {l}" for l in labels], columns=[f"Pred {l}" for l in labels])


def per_class_report(y_true, y_pred) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    df = pd.DataFrame(rep).T
    return df.round(4)


def binary_roc(pipe: Pipeline, X, y) -> tuple[pd.DataFrame, str] | None:
    """ROC curve points for binary problems (positive = second sorted class)."""
    classes = list(pipe.classes_)
    if len(classes) != 2 or not hasattr(pipe, "predict_proba"):
        return None
    scores = pipe.predict_proba(X)[:, 1]
    fpr, tpr, _ = roc_curve(y, scores, pos_label=classes[1])
    return pd.DataFrame({"False positive rate": fpr, "True positive rate": tpr}), str(classes[1])


def residual_frame(y_true, y_pred) -> pd.DataFrame:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return pd.DataFrame({"Actual": y_true, "Predicted": y_pred, "Residual": y_true - y_pred})
