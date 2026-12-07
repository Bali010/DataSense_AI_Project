"""Rule-based automated insights.

Each rule is a transparent statistical check with a fixed threshold, so
every insight can be explained and reproduced. No language model is involved.
"""

from __future__ import annotations

import pandas as pd

from . import data_quality as dq
from . import eda


def generate_insights(df: pd.DataFrame, types: dict[str, list[str]],
                      target: str | None = None, problem_type: str | None = None) -> list[dict]:
    """Return a list of {'level': 'info'|'warning', 'text': str} items."""
    out: list[dict] = []
    add = lambda level, text: out.append({"level": level, "text": text})
    n_rows, n_cols = df.shape
    num, cat = types["numeric"], types["categorical"]

    # 1. Missing values
    missing = df.isna().mean().sort_values(ascending=False)
    if missing.iloc[0] == 0:
        add("info", "No missing values were detected.")
    else:
        heavy = missing[missing > 0.4]
        moderate = missing[(missing > 0.05) & (missing <= 0.4)]
        if not heavy.empty:
            add("warning", f"{len(heavy)} column(s) are more than 40% missing ({', '.join(map(str, heavy.index[:5]))}). "
                           "Consider dropping them, because imputing that much data adds mostly assumed values.")
        if not moderate.empty:
            add("warning", f"{len(moderate)} column(s) are 5-40% missing ({', '.join(map(str, moderate.index[:5]))}). "
                           "They are imputed during modelling (median for numeric, most frequent for categorical).")
        if heavy.empty and moderate.empty:
            add("info", f"Missing values are minor: the worst column, '{missing.index[0]}', is {missing.iloc[0]:.1%} missing.")

    # 2. Duplicates
    dup = dq.duplicate_summary(df)
    if dup["duplicate_rows"]:
        add("warning", f"{dup['duplicate_rows']} duplicate rows ({dup['duplicate_pct']}%) found. Duplicates can leak "
                       "between the training and test sets and inflate scores.")
    else:
        add("info", "No duplicate rows were detected.")

    # 3. Skewness
    dist = eda.distribution_summary(df, num)
    if not dist.empty:
        skewed = dist[dist["Skewness"].abs() >= 1]
        if not skewed.empty:
            cols = ", ".join(f"{r.Column} ({r.Skewness:+.2f})" for r in skewed.head(5).itertuples())
            add("warning", f"Highly skewed numeric columns: {cols}. A log or Box-Cox transform can help linear models.")

    # 4. Outliers
    outliers = dq.outlier_table(df, num)
    if not outliers.empty:
        worst = outliers.sort_values("IQR outliers %", ascending=False).iloc[0]
        if worst["IQR outliers %"] > 0:
            add("info", f"'{worst['Column']}' has the most IQR-rule outliers: {int(worst['IQR outliers'])} "
                        f"({worst['IQR outliers %']}%). Check whether they are errors or genuine extremes.")

    # 5. Multicollinearity
    if len(num) > 1:
        corr = eda.correlation_matrix(df, num)
        strong = eda.strong_correlations(corr, 0.8)
        if not strong.empty:
            r = strong.iloc[0]
            add("warning", f"{len(strong)} feature pair(s) have |r| >= 0.8 (strongest: {r['Feature A']} and "
                           f"{r['Feature B']}, r = {r['Correlation']:.2f}). Multicollinearity makes linear-model "
                           "coefficients unstable, though predictions may be unaffected.")
        else:
            pairs = eda.strong_correlations(corr, 0.0)
            if not pairs.empty:
                r = pairs.iloc[0]
                add("info", f"The strongest numeric correlation is {r['Feature A']} and {r['Feature B']} "
                            f"(r = {r['Correlation']:.2f}). Correlation does not imply causation.")

    # 6. Structural issues
    const = dq.constant_columns(df)
    if const:
        add("warning", f"Constant columns carry no information and are excluded from modelling: {const}.")
    ids = dq.id_like_columns(df)
    if ids:
        add("info", f"Identifier-like columns are excluded from modelling by default: {ids}.")
    high_card = dq.high_cardinality_columns(df, cat)
    if high_card:
        add("warning", f"High-cardinality text columns (for example names or free text): {high_card}. "
                       "They are excluded from modelling by default because one-hot encoding them invites overfitting.")
    if types["datetime"]:
        add("info", f"Date-like columns detected: {types['datetime']}. They are excluded from modelling in this version.")

    # 7. Sample size
    if n_rows < 10 * max(n_cols - 1, 1):
        add("warning", f"Only {n_rows} rows for {n_cols - 1} candidate features. With fewer than about "
                       "10 rows per feature, models are prone to overfitting and results vary between splits.")

    # 8. Target-specific checks
    if target and target in df.columns and problem_type:
        if problem_type == "Classification":
            shares = df[target].astype(str).value_counts(normalize=True)
            if len(shares) > 1 and shares.min() < 0.2:
                add("warning", f"Class imbalance: the smallest class '{shares.index[-1]}' is {shares.min():.1%} of rows. "
                               "Accuracy can mislead here; weighted F1 and per-class recall are more informative.")
        rel = eda.target_relationships(df, target, problem_type, [c for c in num if c != target],
                                       [c for c in cat if c != target and c not in high_card])
        if not rel.empty and rel["Mutual information"].iloc[0] > 0:
            top = rel.head(3)["Feature"].tolist()
            add("info", f"Features most associated with '{target}' (mutual information): {', '.join(map(str, top))}.")
    return out
