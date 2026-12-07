"""Downloadable reports (TXT and HTML) and model export."""

from __future__ import annotations

import html
import io
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import __version__
from . import data_quality as dq
from . import eda

LIMITATIONS = [
    "Model selection uses k-fold cross-validation on the training set; when tuning is enabled the same folds "
    "are used for tuning and scoring, so CV scores of tuned models are slightly optimistic (nested CV would remove this).",
    "Date/time columns and free text are excluded rather than engineered into features.",
    "Insights are transparent statistical rules, not causal conclusions.",
    "Results on a single dataset should not be generalised without external validation.",
]


def _section_data(df: pd.DataFrame, filename: str, types: dict, insights: list[dict], result=None,
                  permutation: pd.DataFrame | None = None) -> dict:
    return {
        "filename": filename,
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "overview": eda.overview(df),
        "quality": dq.quality_score(df),
        "types": types,
        "missing": dq.missing_table(df),
        "outliers": dq.outlier_table(df, types["numeric"]),
        "distribution": eda.distribution_summary(df, types["numeric"]),
        "insights": insights,
        "result": result,
        "permutation": permutation,
    }


def build_text_report(df, filename, types, insights, result=None, permutation=None) -> str:
    d = _section_data(df, filename, types, insights, result, permutation)
    ov, q = d["overview"], d["quality"]
    lines = [
        "DATASENSE AI - ANALYSIS REPORT", f"Generated: {d['generated']}  |  DataSense AI v{__version__}",
        "=" * 70, f"File: {filename}",
        f"Rows: {ov['rows']}   Columns: {ov['columns']}   Missing cells: {ov['missing_cells']}   "
        f"Duplicate rows: {ov['duplicate_rows']}",
        f"Data quality score: {q['score']}/100 (completeness {q['completeness']}%, uniqueness "
        f"{q['uniqueness']}%, informativeness {q['informativeness']}%)", "",
        "COLUMN TYPES", *[f"  {k}: {', '.join(map(str, v)) or '-'}" for k, v in types.items()], "",
        "MISSING VALUES", d["missing"].to_string(index=False), "",
    ]
    if not d["distribution"].empty:
        lines += ["DISTRIBUTIONS", d["distribution"][["Column", "Mean", "Median", "Std", "Skewness", "Shape"]].to_string(index=False), ""]
    if not d["outliers"].empty:
        lines += ["POTENTIAL OUTLIERS (IQR and z-score rules)", d["outliers"].to_string(index=False), ""]
    lines += ["AUTOMATED INSIGHTS", *[f"  [{i['level'].upper()}] {i['text']}" for i in insights], ""]
    if result is not None:
        s = result.settings
        lines += [
            "AUTOML", f"Target: {result.target}   Problem type: {result.problem_type}",
            f"Train/test: {s['train_rows']}/{s['test_rows']} rows   CV folds: {s['cv_folds']}   Seed: {s['seed']}   "
            f"Tuning: {'yes' if s['tuning'] else 'no'}",
            f"Features used ({len(s['features'])}): {', '.join(map(str, s['features']))}",
            "Excluded columns: " + (", ".join(f"{k} ({v})" for k, v in s["dropped_columns"].items()) or "none"),
            "", "Leaderboard (ranked by " + result.primary_metric + ")",
            result.leaderboard.drop(columns=["Tuned"]).round(4).to_string(index=False), "",
            f"Selected model: {result.best_name}",
            "Beats naive baseline: " + ("yes" if result.beats_baseline else "NO"),
        ]
        if result.tuned_params:
            lines += ["", "Tuned hyperparameters:", *[f"  {k}: {v}" for k, v in result.tuned_params.items()]]
        if result.notes:
            lines += ["", "Notes:", *[f"  - {n}" for n in result.notes]]
        if permutation is not None:
            lines += ["", "Permutation importance (test set)", permutation.round(4).head(15).to_string(index=False)]
    lines += ["", "LIMITATIONS", *[f"  - {l}" for l in LIMITATIONS]]
    return "\n".join(lines)


def _table(df: pd.DataFrame, max_rows: int = 50) -> str:
    if df is None or df.empty:
        return "<p class='muted'>Not available.</p>"
    return df.head(max_rows).round(4).to_html(index=False, classes="tbl", border=0, na_rep="-")


def build_html_report(df, filename, types, insights, result=None, permutation=None) -> str:
    """A self-contained HTML report (opens in any browser, prints to PDF)."""
    d = _section_data(df, filename, types, insights, result, permutation)
    ov, q = d["overview"], d["quality"]
    e = html.escape
    cards = "".join(f"<div class='card'><div class='v'>{v}</div><div class='l'>{l}</div></div>" for l, v in [
        ("Rows", f"{ov['rows']:,}"), ("Columns", ov["columns"]), ("Missing cells", ov["missing_cells"]),
        ("Duplicate rows", ov["duplicate_rows"]), ("Quality score", f"{q['score']}/100")])
    ins = "".join(f"<li class='{i['level']}'>{e(i['text'])}</li>" for i in insights)
    automl = ""
    if result is not None:
        s = result.settings
        dropped = ", ".join(f"{e(str(k))} ({e(v)})" for k, v in s["dropped_columns"].items()) or "none"
        tuned = "".join(f"<li><b>{e(k)}</b>: {e(str(v))}</li>" for k, v in result.tuned_params.items())
        notes = "".join(f"<li>{e(n)}</li>" for n in result.notes)
        automl = f"""
<h2>4. Automated machine learning</h2>
<p><b>Target:</b> {e(result.target)} &nbsp; <b>Problem type:</b> {result.problem_type} &nbsp;
<b>Train/test rows:</b> {s['train_rows']}/{s['test_rows']} &nbsp; <b>CV folds:</b> {s['cv_folds']} &nbsp;
<b>Seed:</b> {s['seed']} &nbsp; <b>Tuning:</b> {'yes' if s['tuning'] else 'no'}</p>
<p><b>Excluded columns:</b> {dropped}</p>
<h3>Leaderboard (ranked by {e(result.primary_metric)})</h3>{_table(result.leaderboard.drop(columns=['Tuned']))}
<p class='best'>Selected model: <b>{e(result.best_name)}</b>.
{'It beats the naive baseline.' if result.beats_baseline else 'Warning: no model beat the naive baseline.'}</p>
{'<h3>Tuned hyperparameters</h3><ul>' + tuned + '</ul>' if tuned else ''}
{'<h3>Notes</h3><ul>' + notes + '</ul>' if notes else ''}
<h3>Permutation importance (held-out test set)</h3>{_table(permutation, 15) if permutation is not None else '<p class=muted>Not computed.</p>'}"""
    lim = "".join(f"<li>{e(l)}</li>" for l in LIMITATIONS)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>DataSense AI report - {e(filename)}</title>
<style>
body{{font-family:Segoe UI,Helvetica,Arial,sans-serif;max-width:1100px;margin:32px auto;padding:0 20px;color:#1f2933;line-height:1.5}}
h1{{margin-bottom:0}} h2{{border-bottom:2px solid #e4e7eb;padding-bottom:4px;margin-top:36px}}
.muted{{color:#7b8794}} .cards{{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0}}
.card{{border:1px solid #e4e7eb;border-radius:8px;padding:12px 18px;min-width:140px}}
.card .v{{font-size:24px;font-weight:600}} .card .l{{color:#7b8794;font-size:13px}}
.tbl{{border-collapse:collapse;font-size:13px;width:100%;margin:8px 0}}
.tbl th{{background:#f5f7fa;text-align:left}} .tbl th,.tbl td{{padding:5px 8px;border-bottom:1px solid #e4e7eb}}
li.warning{{color:#9a3412}} .best{{background:#ecfdf5;padding:10px 14px;border-radius:6px}}
</style></head><body>
<h1>DataSense AI report</h1>
<p class="muted">{e(filename)} &middot; generated {d['generated']} &middot; DataSense AI v{__version__}</p>
<div class="cards">{cards}</div>
<h2>1. Data quality</h2>{_table(d['missing'])}<h3>Potential outliers</h3>{_table(d['outliers'])}
<h2>2. Distributions</h2>{_table(d['distribution'])}
<h2>3. Automated insights</h2><ul>{ins}</ul>
{automl}
<h2>Limitations</h2><ul>{lim}</ul>
</body></html>"""


def feature_defaults(X: pd.DataFrame) -> dict:
    """Typical values per feature, used to pre-fill the prediction form:
    median/min/max for numeric columns, most common categories otherwise."""
    out = {}
    for c in X.columns:
        s = X[c].dropna()
        if pd.api.types.is_numeric_dtype(X[c]):
            is_int = bool(len(s)) and bool((s == s.round()).all())
            out[c] = {"kind": "numeric", "median": float(s.median()) if len(s) else 0.0,
                      "min": float(s.min()) if len(s) else 0.0, "max": float(s.max()) if len(s) else 0.0,
                      "integer": is_int}
        else:
            out[c] = {"kind": "categorical", "options": s.astype(str).value_counts().index[:50].tolist()}
    return out


def export_model(result, permutation: pd.DataFrame | None = None) -> bytes:
    """Serialise the selected pipeline with the metadata needed to reuse it.

    The bundle stores the full pipeline (preprocessing and model), so raw
    data with the same columns can be passed straight to predict().
    """
    pipe = result.best_pipeline
    bundle = {
        "pipeline": pipe,
        "model_name": result.best_name,
        "problem_type": result.problem_type,
        "target": result.target,
        "feature_columns": list(result.X_train.columns),
        "feature_dtypes": {c: str(t) for c, t in result.X_train.dtypes.items()},
        "classes": [str(c) for c in getattr(pipe, "classes_", [])],
        "feature_defaults": feature_defaults(result.X_train),
        "leaderboard_row": result.leaderboard[result.leaderboard["Model"] == result.best_name].to_dict("records")[0],
        "sklearn_version": sklearn.__version__,
        "datasense_version": __version__,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    buf = io.BytesIO()
    joblib.dump(bundle, buf, compress=3)
    return buf.getvalue()


def load_model(data: bytes) -> dict:
    """Load a bundle written by export_model.

    Security note: joblib/pickle files can run code when loaded. Only load
    model files you created yourself.
    """
    bundle = joblib.load(io.BytesIO(data))
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError("This file is not a DataSense AI model bundle.")
    return bundle


def align_features(bundle: dict, new_data: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Put new data into the exact column layout and types used in training.
    Missing feature columns are added as empty values (the pipeline imputes
    them); extra columns are ignored."""
    cols = bundle["feature_columns"]
    missing = [c for c in cols if c not in new_data.columns]
    X = new_data.copy()
    for c in missing:
        X[c] = np.nan
    X = X[cols].copy()
    for c, t in bundle["feature_dtypes"].items():
        if t.startswith(("int", "float", "uint")):
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        else:
            X[c] = X[c].astype(object).map(lambda v: np.nan if pd.isna(v) else str(v))
    return X, missing


def predict_proba_with_bundle(bundle: dict, new_data: pd.DataFrame) -> pd.DataFrame | None:
    """Class probabilities for each row (classification only)."""
    pipe = bundle["pipeline"]
    if bundle["problem_type"] != "Classification" or not hasattr(pipe, "predict_proba"):
        return None
    X, _ = align_features(bundle, new_data)
    return pd.DataFrame(pipe.predict_proba(X), columns=[str(c) for c in pipe.classes_])


def predict_with_bundle(bundle: dict, new_data: pd.DataFrame) -> pd.DataFrame:
    """Predict on new rows and append the prediction (and confidence) columns."""
    X, missing = align_features(bundle, new_data)
    pipe = bundle["pipeline"]
    out = new_data.copy()
    out[f"Predicted {bundle['target']}"] = pipe.predict(X)
    if bundle["problem_type"] == "Classification" and hasattr(pipe, "predict_proba"):
        out["Confidence"] = pipe.predict_proba(X).max(axis=1).round(4)
    if missing:
        out.attrs["missing_columns"] = missing
    return out
