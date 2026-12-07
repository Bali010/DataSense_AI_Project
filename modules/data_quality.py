"""Data quality checks: missing values, duplicates, outliers and a quality score."""

from __future__ import annotations

import numpy as np
import pandas as pd


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    """Missing values per column, sorted with the worst columns first."""
    table = pd.DataFrame({
        "Column": df.columns.astype(str),
        "Type": df.dtypes.astype(str).values,
        "Missing": df.isna().sum().values,
        "Missing %": (df.isna().mean().values * 100).round(2),
        "Unique values": df.nunique().values,
    })
    return table.sort_values(["Missing %", "Column"], ascending=[False, True]).reset_index(drop=True)


def duplicate_summary(df: pd.DataFrame) -> dict:
    n = int(df.duplicated().sum())
    return {"duplicate_rows": n, "duplicate_pct": round(100 * n / max(len(df), 1), 2)}


def outlier_table(df: pd.DataFrame, numeric_cols: list[str], z_threshold: float = 3.0) -> pd.DataFrame:
    """Flag potential outliers with two standard rules.

    * IQR rule (Tukey's fences): below Q1 - 1.5*IQR or above Q3 + 1.5*IQR.
      Robust because quartiles are not pulled by extreme values.
    * Z-score rule: |x - mean| / std > 3. Assumes rough normality, so it
      is reported alongside the IQR rule rather than instead of it.

    Flags are prompts for investigation, not proof that a value is wrong.
    """
    rows = []
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) < 4 or s.nunique() < 3:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_flags = int(((s < lower) | (s > upper)).sum())
        std = s.std()
        z_flags = int(((s - s.mean()).abs() / std > z_threshold).sum()) if std > 0 else 0
        rows.append({
            "Column": col,
            "Lower fence": round(lower, 4),
            "Upper fence": round(upper, 4),
            "IQR outliers": iqr_flags,
            "IQR outliers %": round(100 * iqr_flags / len(s), 2),
            f"|z| > {z_threshold:g}": z_flags,
        })
    return pd.DataFrame(rows)


def constant_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if df[c].nunique(dropna=True) <= 1]


def id_like_columns(df: pd.DataFrame) -> list[str]:
    """Columns that look like record identifiers.

    Identifiers carry no general pattern a model can learn. They often let a
    model memorise rows instead, so they are excluded from training by default.
    """
    out = []
    n = len(df)
    for c in df.columns:
        name = str(c).strip()
        lower = name.lower()
        s = df[c].dropna()
        integer_or_text = pd.api.types.is_integer_dtype(s) or not pd.api.types.is_numeric_dtype(s)
        unique_ratio = s.nunique() / max(n, 1)
        # Explicit names: id, ID, customer_id, "order id"
        explicit = lower in {"id", "index", "uuid", "key"} or lower.endswith(("_id", " id"))
        # CamelCase names such as PassengerId or CustomerID, when values are nearly unique
        camel = (name.endswith("Id") or name.endswith("ID")) and unique_ratio >= 0.9
        # Text that is (almost) unique per row, e.g. order codes
        is_text = not pd.api.types.is_numeric_dtype(s)
        unique_text = n >= 20 and is_text and unique_ratio >= 0.95
        # Whole numbers forming a running row number (1, 2, 3, ...). A real
        # integer feature such as 'population' is not sequential, so it is kept.
        sequential = (n >= 20 and pd.api.types.is_integer_dtype(s) and s.is_unique
                      and s.is_monotonic_increasing and (s.max() - s.min() + 1) == len(s))
        if explicit or unique_text or sequential or (camel and integer_or_text):
            out.append(c)
    return out


def high_cardinality_columns(df: pd.DataFrame, categorical_cols: list[str],
                             max_levels: int = 50, max_ratio: float = 0.5) -> list[str]:
    """Text columns with too many distinct values for one-hot encoding.

    Example: 'Name' or 'Ticket' in Titanic. One-hot encoding them creates
    hundreds of sparse columns that encourage memorisation (overfitting).
    """
    out = []
    for c in categorical_cols:
        k = df[c].nunique(dropna=True)
        if k > max_levels or (len(df) >= 20 and k / max(len(df), 1) > max_ratio):
            out.append(c)
    return out


def quality_score(df: pd.DataFrame) -> dict:
    """A transparent 0-100 data quality heuristic.

    score = 100 * mean(completeness, uniqueness, informativeness)
      completeness    = 1 - missing cells / total cells
      uniqueness      = 1 - duplicate rows / rows
      informativeness = 1 - constant columns / columns

    It is a summary indicator for the dashboard, not a standard metric.
    """
    cells = max(df.size, 1)
    completeness = 1 - df.isna().sum().sum() / cells
    uniqueness = 1 - df.duplicated().sum() / max(len(df), 1)
    informativeness = 1 - len(constant_columns(df)) / max(df.shape[1], 1)
    score = 100 * np.mean([completeness, uniqueness, informativeness])
    return {
        "score": round(float(score), 1),
        "completeness": round(float(completeness) * 100, 1),
        "uniqueness": round(float(uniqueness) * 100, 1),
        "informativeness": round(float(informativeness) * 100, 1),
    }
