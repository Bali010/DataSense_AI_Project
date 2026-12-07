"""Turning a raw DataFrame into model-ready features.

Key design decision: every preprocessing step (imputation, scaling and
encoding) sits inside a scikit-learn Pipeline. Pipelines are fitted on
training data only, so test-set information cannot leak into the
preprocessing (for example, test values affecting the imputation median).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import data_quality as dq
from .data_loader import column_types


@dataclass
class PreparedData:
    X: pd.DataFrame
    y: pd.Series
    numeric: list[str]
    categorical: list[str]
    dropped: dict[str, str] = field(default_factory=dict)  # column -> reason
    notes: list[str] = field(default_factory=list)
    leakage_warnings: list[str] = field(default_factory=list)


def prepare_features(df: pd.DataFrame, target: str, problem_type: str,
                     user_excluded: list[str] | None = None,
                     drop_duplicates: bool = True) -> PreparedData:
    """Select usable feature columns and clean the target.

    Columns are excluded, with the reason recorded, when they are:
    chosen by the user, constant, identifier-like, high-cardinality text,
    or date-like. Rows with a missing target are removed because a target
    value cannot be imputed honestly. Exact duplicate rows are removed by
    default: otherwise one copy can land in training and the other in the
    test set, which inflates the test score.
    """
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")
    user_excluded = [c for c in (user_excluded or []) if c != target]
    notes: list[str] = []

    work = df.copy()
    if drop_duplicates:
        n_dup = int(work.duplicated().sum())
        if n_dup:
            work = work.drop_duplicates()
            notes.append(f"Removed {n_dup} exact duplicate rows before splitting.")
    before = len(work)
    work = work.dropna(subset=[target])
    removed = before - len(work)
    if removed:
        notes.append(f"Removed {removed} rows with a missing target value.")

    y = work[target]
    if problem_type == "Regression":
        y = pd.to_numeric(y, errors="coerce")
        bad = int(y.isna().sum())
        if bad:
            notes.append(f"Removed {bad} rows whose target could not be read as a number.")
        work, y = work[y.notna()], y[y.notna()]
        if y.nunique() < 2:
            raise ValueError("Regression needs at least two distinct numeric target values.")
    else:
        y = y.astype(str)
        if y.nunique() < 2:
            raise ValueError("Classification needs at least two target classes.")
        if y.nunique() > 50:
            raise ValueError(f"The target has {y.nunique()} distinct values, which is too many for "
                             "classification. Did you mean Regression?")

    X = work.drop(columns=[target])
    types = column_types(X)
    dropped: dict[str, str] = {}
    for c in user_excluded:
        if c in X.columns:
            dropped[c] = "excluded by user"
    for c in dq.constant_columns(X):
        dropped.setdefault(c, "constant (single value)")
    for c in dq.id_like_columns(X):
        dropped.setdefault(c, "identifier-like")
    for c in types["datetime"]:
        dropped.setdefault(c, "date/time (not supported yet)")
    for c in dq.high_cardinality_columns(X, types["categorical"]):
        dropped.setdefault(c, "high-cardinality text")

    X = X.drop(columns=list(dropped))
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after exclusions.")
    if len(X) < 20:
        raise ValueError(f"Only {len(X)} usable rows. At least 20 are needed for a train/test split with cross-validation.")

    types = column_types(X)
    numeric = types["numeric"]
    categorical = types["categorical"] + types["boolean"]
    # Categorical values are converted to plain Python strings (missing
    # stays missing). OneHotEncoder rejects columns that mix types such as
    # True/False and 'yes', and pandas 3 'str' dtypes are normalised this way.
    for c in categorical:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan).map(lambda v: v if pd.isna(v) else str(v))

    leakage = detect_leakage(X, y, numeric, categorical, problem_type)
    return PreparedData(X=X, y=y.loc[X.index], numeric=numeric, categorical=categorical,
                        dropped=dropped, notes=notes, leakage_warnings=leakage)


def detect_leakage(X: pd.DataFrame, y: pd.Series, numeric: list[str], categorical: list[str],
                   problem_type: str) -> list[str]:
    """Flag features that predict the target suspiciously well.

    A feature that almost perfectly matches the target is often a
    leakage column, for example 'final_grade' when predicting
    'pass_fail'. The tool warns but does not drop: the analyst decides.
    """
    warnings = []
    if problem_type == "Regression":
        for c in numeric:
            r = X[c].corr(y)
            if pd.notna(r) and abs(r) >= 0.95:
                warnings.append(f"'{c}' has correlation {r:.3f} with the target. Check that it is not derived from the target.")
    else:
        for c in numeric + categorical:
            s = X[c]
            if s.nunique(dropna=True) < 2:
                continue
            # Purity: how well does each feature value map to a single class?
            purity = pd.crosstab(s.astype(str), y).max(axis=1).sum() / len(y)
            if purity >= 0.98 and s.nunique() < len(y) * 0.5:
                warnings.append(f"'{c}' alone predicts the target with {purity:.1%} purity. Check for target leakage.")
    return warnings


def build_preprocessor(numeric: list[str], categorical: list[str], scale: bool = True) -> ColumnTransformer:
    """Imputation, scaling and one-hot encoding, fitted on training data only.

    * Numeric: median imputation (robust to outliers), then standardisation
      (mean 0, std 1). Distance-based models (KNN) and regularised linear
      models need comparable feature scales.
    * Categorical: most-frequent imputation, then one-hot encoding. Unseen
      categories at prediction time are ignored instead of causing errors,
      and categories rarer than 1% of rows are grouped together.
    """
    transformers = []
    if numeric:
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01,
                                      sparse_output=False)),
        ]), categorical))
    if not transformers:
        raise ValueError("No usable feature columns.")
    return ColumnTransformer(transformers, verbose_feature_names_out=True)
