"""Loading uploaded files and describing their columns."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls")


def load_dataset(file_obj, filename: str) -> pd.DataFrame:
    """Read a CSV or Excel file into a DataFrame.

    CSV files are tried with UTF-8 first and Latin-1 as a fallback, because
    files exported from Excel on Windows are often not UTF-8. If a CSV parses
    into a single column that contains semicolons, it is re-read with ';'
    (the default separator in many European locales).
    """
    name = filename.lower()
    if not name.endswith(SUPPORTED_EXTENSIONS):
        raise ValueError(f"Unsupported file type. Please upload one of: {', '.join(SUPPORTED_EXTENSIONS)}")

    raw = file_obj.read() if hasattr(file_obj, "read") else file_obj
    if not raw:
        raise ValueError("The uploaded file is empty.")

    if name.endswith(".csv"):
        last_error = None
        for encoding in ("utf-8", "latin-1"):
            try:
                df = pd.read_csv(io.BytesIO(raw), encoding=encoding)
                if df.shape[1] == 1 and ";" in str(df.columns[0]):
                    df = pd.read_csv(io.BytesIO(raw), encoding=encoding, sep=";")
                return df
            except UnicodeDecodeError as exc:
                last_error = exc
        raise ValueError(f"Could not decode the CSV file: {last_error}")
    return pd.read_excel(io.BytesIO(raw))


def clean_basic(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Light, non-destructive clean-up applied to every upload.

    Returns the cleaned frame and a list of human-readable notes describing
    exactly what was changed, so nothing happens silently.
    """
    notes: list[str] = []
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if df.columns.duplicated().any():
        dupes = df.columns[df.columns.duplicated()].tolist()
        df = df.loc[:, ~df.columns.duplicated()]
        notes.append(f"Removed duplicated column names (kept first occurrence): {dupes}")

    empty_cols = df.columns[df.isna().all()].tolist()
    if empty_cols:
        df = df.drop(columns=empty_cols)
        notes.append(f"Removed completely empty columns: {empty_cols}")

    empty_rows = int(df.isna().all(axis=1).sum())
    if empty_rows:
        df = df.dropna(how="all")
        notes.append(f"Removed {empty_rows} completely empty rows.")

    # Text columns that are really numbers (e.g. "12", "15.5") are converted,
    # but only when every non-missing value converts successfully.
    for col in df.columns:
        if _is_text(df[col]):
            converted = pd.to_numeric(df[col], errors="coerce")
            if df[col].notna().sum() > 0 and converted.notna().sum() == df[col].notna().sum():
                df[col] = converted
                notes.append(f"Converted text column '{col}' to numeric.")

    return df.reset_index(drop=True), notes


def _is_text(series: pd.Series) -> bool:
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    ) and not pd.api.types.is_bool_dtype(series)


def looks_like_datetime(series: pd.Series, threshold: float = 0.9) -> bool:
    """True if a text column mostly parses as dates (checked on a sample)."""
    if not _is_text(series):
        return False
    sample = series.dropna().astype(str).head(200)
    if sample.empty or sample.str.fullmatch(r"-?\d+(\.\d+)?").mean() > 0.5:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return parsed.notna().mean() >= threshold


def column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    """Split columns into numeric, categorical, boolean and datetime groups.

    Uses `exclude=np.number` instead of listing 'object' explicitly. This
    works on pandas 2 and pandas 3 (where text columns have the new 'str'
    dtype and selecting 'object' is deprecated).
    """
    datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    datetime_cols += [c for c in df.columns if c not in datetime_cols and looks_like_datetime(df[c])]
    boolean_cols = [c for c in df.columns if pd.api.types.is_bool_dtype(df[c])]
    numeric_cols = [c for c in df.select_dtypes(include=np.number).columns if c not in boolean_cols]
    categorical_cols = [
        c for c in df.columns if c not in numeric_cols + boolean_cols + datetime_cols
    ]
    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "boolean": boolean_cols,
        "datetime": datetime_cols,
    }


def suggest_problem_type(target: pd.Series) -> tuple[str, str]:
    """Suggest Classification or Regression for a target column, with a reason.

    Rules (simple and explainable):
      * non-numeric or boolean target -> Classification
      * numeric with at most 10 distinct values -> Classification
      * integer-valued with at most 20 distinct values that make up under
        5% of rows -> Classification (e.g. ratings 1-15)
      * otherwise -> Regression
    """
    s = target.dropna()
    if s.empty:
        return "Classification", "The target has no non-missing values."
    if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
        return "Classification", "The target is categorical (text or boolean)."
    n_unique = s.nunique()
    if n_unique <= 10:
        return "Classification", f"The target is numeric but has only {n_unique} distinct values."
    is_integer = np.allclose(s, np.round(s))
    if is_integer and n_unique <= 20 and n_unique / len(s) < 0.05:
        return "Classification", f"The target holds {n_unique} distinct whole numbers, which look like class codes."
    return "Regression", f"The target is numeric with {n_unique} distinct values (continuous)."


def dataset_signature(df: pd.DataFrame, name: str) -> str:
    """A cheap fingerprint used to detect when a different dataset is loaded."""
    hashed = pd.util.hash_pandas_object(df.head(500), index=False).sum()
    return f"{name}|{df.shape}|{hashed}"
