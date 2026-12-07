"""Exploratory data analysis: distributions, correlations and target relationships."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


def overview(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 2),
    }


def column_info(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Column": df.columns.astype(str),
        "Type": df.dtypes.astype(str).values,
        "Non-null": df.notna().sum().values,
        "Unique": df.nunique().values,
        "Example": [df[c].dropna().iloc[0] if df[c].notna().any() else None for c in df.columns],
    }).astype({"Example": str})


def skew_label(skew: float) -> str:
    """Common rule of thumb (Bulmer, 1979) for interpreting skewness."""
    if pd.isna(skew):
        return "n/a"
    a = abs(skew)
    if a < 0.5:
        return "Approximately symmetric"
    side = "right (positive)" if skew > 0 else "left (negative)"
    return f"{'Moderately' if a < 1 else 'Highly'} skewed {side}"


def distribution_summary(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Descriptive statistics plus shape measures for each numeric column.

    Normality test: Shapiro-Wilk for n <= 5000, otherwise D'Agostino-Pearson.
    A p-value below 0.05 means normality is rejected at the 5% level. With
    large samples almost any deviation becomes 'significant', so the
    skewness value is the more practical guide.
    """
    rows = []
    for col in numeric_cols:
        s = df[col].dropna().astype(float)
        if len(s) < 3:
            continue
        skew, kurt = s.skew(), s.kurt()
        p_value = np.nan
        if s.nunique() > 2:
            try:
                p_value = stats.shapiro(s).pvalue if len(s) <= 5000 else stats.normaltest(s).pvalue
            except Exception:
                pass
        rows.append({
            "Column": col,
            "Mean": s.mean(), "Median": s.median(), "Std": s.std(),
            "Min": s.min(), "Max": s.max(),
            "Skewness": skew, "Excess kurtosis": kurt,
            "Shape": skew_label(skew),
            "Normality p-value": p_value,
            "Looks normal (p>0.05)": bool(p_value > 0.05) if not pd.isna(p_value) else None,
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        num = out.select_dtypes(include=np.number).columns
        out[num] = out[num].round(4)
    return out


def correlation_matrix(df: pd.DataFrame, numeric_cols: list[str], method: str = "pearson") -> pd.DataFrame:
    """Pearson measures linear association; Spearman measures monotonic
    association using ranks and is less sensitive to outliers."""
    return df[numeric_cols].corr(method=method)


def strong_correlations(corr: pd.DataFrame, threshold: float = 0.8) -> pd.DataFrame:
    """Pairs of different features with |r| >= threshold (multicollinearity)."""
    if corr.empty:
        return pd.DataFrame(columns=["Feature A", "Feature B", "Correlation"])
    mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pairs = corr.where(mask).stack().reset_index()
    pairs.columns = ["Feature A", "Feature B", "Correlation"]
    pairs = pairs[pairs["Correlation"].abs() >= threshold]
    return pairs.reindex(pairs["Correlation"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def target_relationships(df: pd.DataFrame, target: str, problem_type: str,
                         numeric_cols: list[str], categorical_cols: list[str],
                         seed: int = 42) -> pd.DataFrame:
    """How strongly each feature relates to the target, before any modelling.

    * Mutual information (MI) works for numeric and categorical features and
      captures non-linear relationships. MI = 0 means independence.
    * For regression, Pearson correlation with the target is also shown
      because it is easier to interpret (direction and linear strength).
    """
    data = df.dropna(subset=[target])
    y = data[target]
    if problem_type == "Regression":
        y = pd.to_numeric(y, errors="coerce")
        keep = y.notna()
        data, y = data[keep], y[keep]
    else:
        y = y.astype(str)
    features = [c for c in numeric_cols + categorical_cols if c != target]
    if not features or len(data) < 5:
        return pd.DataFrame()

    x = pd.DataFrame(index=data.index)
    discrete = []
    for c in features:
        if c in numeric_cols:
            x[c] = data[c].fillna(data[c].median())
            discrete.append(False)
        else:
            x[c] = data[c].astype(str).astype("category").cat.codes
            discrete.append(True)

    mi_func = mutual_info_regression if problem_type == "Regression" else mutual_info_classif
    mi = mi_func(x, y, discrete_features=np.array(discrete), random_state=seed)
    out = pd.DataFrame({"Feature": features, "Mutual information": np.round(mi, 4),
                        "Feature type": ["numeric" if not d else "categorical" for d in discrete]})
    if problem_type == "Regression":
        out["Pearson r with target"] = [
            round(data[c].corr(y), 4) if c in numeric_cols else np.nan for c in features
        ]
    return out.sort_values("Mutual information", ascending=False).reset_index(drop=True)


def class_balance(series: pd.Series) -> pd.DataFrame:
    counts = series.astype(str).value_counts(dropna=False)
    return pd.DataFrame({"Class": counts.index, "Count": counts.values,
                         "Share %": (100 * counts.values / counts.sum()).round(2)})
