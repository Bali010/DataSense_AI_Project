"""DataSense AI - Streamlit user interface.

This file only handles layout and user interaction. All analysis is
done by the tested functions in the `modules` package.

Run with:   streamlit run app.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules import __version__
from modules import automl, data_quality as dq, eda, explain, insights as ins, reporting
from modules import data_loader as dl
from modules import preprocessing as pp

warnings.filterwarnings("ignore", category=FutureWarning)
DATA_DIR = Path(__file__).parent / "data"
SAMPLES = {
    "Diabetes progression (regression)": ("sample_regression.csv", "target"),
    "Breast cancer diagnosis (binary classification)": ("sample_classification.csv", "diagnosis"),
    "Wine cultivar (multiclass classification)": ("sample_multiclass.csv", "cultivar"),
    "Messy passenger data (data-quality demo)": ("sample_messy.csv", "Survived"),
}

# Streamlit 1.52+ replaced use_container_width with width="stretch".
_ST_VERSION = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
STRETCH = {"width": "stretch"} if _ST_VERSION >= (1, 52) else {"use_container_width": True}


def show_table(df: pd.DataFrame, **kwargs):
    st.dataframe(df, **STRETCH, **kwargs)


def show_chart(fig):
    st.plotly_chart(fig, **STRETCH)


st.set_page_config(page_title="DataSense AI", page_icon="🧠", layout="wide")


# ----------------------------------------------------------------------------
# Cached computations (re-run only when the data changes)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_bytes(raw: bytes, name: str):
    df = dl.load_dataset(raw, name)
    return dl.clean_basic(df)


@st.cache_data(show_spinner=False)
def cached_types(df: pd.DataFrame):
    return dl.column_types(df)


@st.cache_data(show_spinner=False)
def cached_distribution(df: pd.DataFrame, cols: tuple):
    return eda.distribution_summary(df, list(cols))


@st.cache_data(show_spinner=False)
def cached_insights(df: pd.DataFrame, types: dict, target, problem_type):
    return ins.generate_insights(df, types, target, problem_type)


@st.cache_data(show_spinner=False)
def cached_relationships(df, target, problem_type, num, cat):
    return eda.target_relationships(df, target, problem_type, list(num), list(cat))


def reset_model_state():
    for key in ("automl", "perm", "bundle", "model_bytes", "leakage"):
        st.session_state.pop(key, None)


# ----------------------------------------------------------------------------
# Sidebar: data source
# ----------------------------------------------------------------------------
st.title("🧠 DataSense AI")
st.caption("Automated exploratory data analysis and machine learning: from raw data to an explained model.")

with st.sidebar:
    st.header("1. Load data")
    source = st.radio("Data source", ["Upload a file", "Use a sample dataset"], key="source")
    raw, name, suggested_target = None, None, None
    if source == "Upload a file":
        file = st.file_uploader("CSV or Excel (.csv, .xlsx, .xls)", type=["csv", "xlsx", "xls"], key="uploader")
        if file is not None:
            raw, name = file.getvalue(), file.name
    else:
        choice = st.selectbox("Sample dataset", list(SAMPLES), key="sample_choice")
        fname, suggested_target = SAMPLES[choice]
        path = DATA_DIR / fname
        if not path.exists():
            st.error(f"{fname} not found. Run `python scripts/create_test_data.py` first.")
        else:
            raw, name = path.read_bytes(), fname
    st.divider()
    st.caption(f"DataSense AI v{__version__} · academic prototype")
    st.caption("Do not upload confidential or personal data to an unapproved environment.")

if raw is None:
    st.info("Upload a CSV or Excel file, or pick a sample dataset in the sidebar, to begin.")
    st.markdown("""
    #### Workflow
    1. **Overview**: size, column types, data preview.
    2. **Explore**: distributions, skewness, correlations, relationships with the target.
    3. **Data quality**: missing values, duplicates, outliers, quality score, automated insights.
    4. **AutoML**: cross-validated comparison of 6 to 7 algorithms with optional tuning and overfitting diagnosis.
    5. **Predict**: score new records with the selected model, or download the model for reuse.
    6. **Report**: download a TXT or HTML report of the full analysis.
    """)
    st.stop()

try:
    data, load_notes = load_bytes(raw, name)
except Exception as exc:
    st.error(f"Unable to read the file: {exc}")
    st.stop()
if data.empty or data.shape[1] == 0:
    st.error("The dataset has no usable rows or columns.")
    st.stop()

# A new dataset invalidates any model trained on the previous one.
signature = dl.dataset_signature(data, name)
if st.session_state.get("signature") != signature:
    reset_model_state()
    st.session_state["signature"] = signature

types = cached_types(data)
num_cols, cat_cols = types["numeric"], types["categorical"] + types["boolean"]
for note in load_notes:
    st.toast(note)

tab_overview, tab_eda, tab_quality, tab_automl, tab_predict, tab_report = st.tabs(
    ["📋 Overview", "📊 Explore", "🧹 Data quality", "🤖 AutoML", "🎯 Predict", "📄 Report"])

# ----------------------------------------------------------------------------
# Overview
# ----------------------------------------------------------------------------
with tab_overview:
    ov, q = eda.overview(data), dq.quality_score(data)
    c = st.columns(5)
    c[0].metric("Rows", f"{ov['rows']:,}")
    c[1].metric("Columns", ov["columns"])
    c[2].metric("Missing cells", f"{ov['missing_cells']:,}")
    c[3].metric("Duplicate rows", ov["duplicate_rows"])
    c[4].metric("Quality score", f"{q['score']}/100", help="Mean of completeness, uniqueness and informativeness. See the Data quality tab.")
    if load_notes:
        with st.expander("Automatic clean-up applied on load", expanded=False):
            for n in load_notes:
                st.markdown(f"- {n}")
    st.markdown("#### Data preview")
    show_table(data.head(100))
    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### Column information")
        show_table(eda.column_info(data), hide_index=True)
    with right:
        st.markdown("#### Detected column types")
        for k, v in types.items():
            st.markdown(f"**{k.capitalize()}** ({len(v)}): {', '.join(map(str, v)) if v else '-'}")

# ----------------------------------------------------------------------------
# Explore (EDA)
# ----------------------------------------------------------------------------
with tab_eda:
    st.subheader("Exploratory data analysis")
    if num_cols:
        st.markdown("#### Distribution and shape of numeric columns")
        dist = cached_distribution(data, tuple(num_cols))
        show_table(dist, hide_index=True)
        st.caption("Skewness: |s| < 0.5 approximately symmetric, 0.5 to 1 moderate, > 1 high. Normality test: "
                   "Shapiro-Wilk (n ≤ 5000) or D'Agostino-Pearson. With large samples, small deviations are "
                   "'significant', so judge practical normality from the histogram and skewness.")
        a, b = st.columns(2)
        with a:
            col = st.selectbox("Column to inspect", num_cols, key="eda_num")
            can_log = not bool((data[col].dropna() <= 0).any())
            log_x = st.checkbox("Log scale (x axis)", key="eda_log", value=False, disabled=not can_log,
                                help=None if can_log else "Only available when all values are positive.") and can_log
            fig = px.histogram(data, x=col, marginal="box", nbins=40, log_x=log_x, title=f"Distribution of {col}")
            show_chart(fig)
        with b:
            if len(num_cols) > 1:
                method = st.radio("Correlation method", ["pearson", "spearman"], horizontal=True, key="corr_method",
                                  help="Pearson: linear association. Spearman: monotonic association on ranks (robust to outliers).")
                corr = eda.correlation_matrix(data, num_cols, method)
                show_chart(px.imshow(corr, text_auto=".2f" if len(num_cols) <= 15 else False, zmin=-1, zmax=1,
                                     color_continuous_scale="RdBu_r", aspect="auto", title=f"{method.title()} correlation"))
        if len(num_cols) > 1:
            strong = eda.strong_correlations(corr, 0.8)
            if not strong.empty:
                st.warning(f"{len(strong)} highly correlated pair(s) (|r| ≥ 0.8). This can indicate multicollinearity.")
                show_table(strong.round(3), hide_index=True)
    if cat_cols:
        st.markdown("#### Categorical columns")
        chosen_cat = st.selectbox("Column", cat_cols, key="eda_cat")
        counts = data[chosen_cat].astype(str).value_counts().head(25).rename_axis(chosen_cat).reset_index(name="Count")
        show_chart(px.bar(counts, x=chosen_cat, y="Count", title=f"Top categories: {chosen_cat}"))

    st.markdown("#### Relationship with a target")
    default_t = list(data.columns).index(suggested_target) if suggested_target in data.columns else len(data.columns) - 1
    eda_target = st.selectbox("Target column", list(data.columns), index=default_t, key="eda_target")
    eda_ptype, eda_reason = dl.suggest_problem_type(data[eda_target])
    st.caption(f"Treated as **{eda_ptype}**: {eda_reason}")
    feat_num = [c for c in num_cols if c != eda_target]
    feat_cat = [c for c in cat_cols if c != eda_target and c not in dq.high_cardinality_columns(data, cat_cols)]
    rel = cached_relationships(data, eda_target, eda_ptype, tuple(feat_num), tuple(feat_cat))
    if rel.empty:
        st.info("Not enough data to estimate relationships.")
    else:
        r1, r2 = st.columns([2, 3])
        with r1:
            show_table(rel, hide_index=True)
            st.caption("Mutual information measures any (including non-linear) dependence; 0 means independent.")
        with r2:
            show_chart(px.bar(rel.head(15).iloc[::-1], x="Mutual information", y="Feature", orientation="h",
                              title=f"Top features related to {eda_target}"))
        pick = st.selectbox("Plot a feature against the target", rel["Feature"].tolist(), key="eda_pair")
        if eda_ptype == "Regression":
            if pick in num_cols:
                show_chart(px.scatter(data, x=pick, y=eda_target, opacity=0.6, title=f"{eda_target} vs {pick}"))
            else:
                show_chart(px.box(data, x=pick, y=eda_target, title=f"{eda_target} by {pick}"))
        else:
            tgt = data[eda_target].astype(str)
            if pick in num_cols:
                show_chart(px.box(data.assign(**{eda_target: tgt}), x=eda_target, y=pick, color=eda_target,
                                  title=f"{pick} by {eda_target}"))
            else:
                ct = pd.crosstab(data[pick].astype(str), tgt, normalize="index").reset_index().melt(id_vars=pick)
                show_chart(px.bar(ct, x=pick, y="value", color=eda_target, barmode="stack",
                                  labels={"value": "Share"}, title=f"{eda_target} share by {pick}"))
            st.markdown("**Class balance**")
            show_table(eda.class_balance(data[eda_target]), hide_index=True)

# ----------------------------------------------------------------------------
# Data quality
# ----------------------------------------------------------------------------
with tab_quality:
    st.subheader("Data quality checks")
    q = dq.quality_score(data)
    c = st.columns(4)
    c[0].metric("Quality score", f"{q['score']}/100")
    c[1].metric("Completeness", f"{q['completeness']}%")
    c[2].metric("Uniqueness", f"{q['uniqueness']}%")
    c[3].metric("Informativeness", f"{q['informativeness']}%")
    st.caption("Score = mean of completeness (non-missing cells), uniqueness (non-duplicate rows) and informativeness "
               "(non-constant columns). It is a heuristic summary, not a standard metric.")
    st.markdown("#### Missing values")
    mt = dq.missing_table(data)
    show_table(mt, hide_index=True)
    if mt["Missing"].sum() > 0:
        show_chart(px.bar(mt[mt["Missing"] > 0], x="Column", y="Missing %", title="Missing values by column"))
    st.markdown("#### Potential outliers")
    ot = dq.outlier_table(data, num_cols)
    if ot.empty:
        st.info("No numeric columns suitable for outlier screening.")
    else:
        show_table(ot, hide_index=True)
        st.caption("IQR rule: outside [Q1 − 1.5·IQR, Q3 + 1.5·IQR]. Z-score rule: more than 3 standard deviations from the mean. "
                   "Flags are prompts for investigation, not proof that a value is wrong.")
    st.markdown("#### Structural checks")
    s1, s2, s3 = st.columns(3)
    s1.markdown("**Constant columns**  \n" + (", ".join(map(str, dq.constant_columns(data))) or "None"))
    s2.markdown("**Identifier-like columns**  \n" + (", ".join(map(str, dq.id_like_columns(data))) or "None"))
    s3.markdown("**High-cardinality text**  \n" + (", ".join(map(str, dq.high_cardinality_columns(data, types['categorical']))) or "None"))
    dups = dq.duplicate_summary(data)
    if dups["duplicate_rows"]:
        with st.expander(f"Show the {dups['duplicate_rows']} duplicate rows"):
            show_table(data[data.duplicated(keep=False)].sort_values(list(data.columns)).head(200))
    st.markdown("#### Automated insights")
    for item in cached_insights(data, types, None, None):
        (st.warning if item["level"] == "warning" else st.info)(item["text"])

# ----------------------------------------------------------------------------
# AutoML
# ----------------------------------------------------------------------------
with tab_automl:
    st.subheader("Automated machine learning")
    left, right = st.columns([1, 1])
    with left:
        default_t = list(data.columns).index(suggested_target) if suggested_target in data.columns else len(data.columns) - 1
        target = st.selectbox("Target variable (what to predict)", list(data.columns), index=default_t, key="ml_target")
        suggested, reason = dl.suggest_problem_type(data[target])
        task = st.radio("Problem type", ["Classification", "Regression"], horizontal=True,
                        index=0 if suggested == "Classification" else 1, key=f"ml_task_{target}")
        st.caption(f"Suggested: **{suggested}**. {reason}")
        if task != suggested:
            st.warning(f"You selected {task}, but the target looks like a {suggested.lower()} problem.")
    with right:
        all_models = list(automl.get_models(task))
        chosen_models = st.multiselect("Models to compare", all_models[1:], default=all_models[1:], key=f"ml_models_{task}",
                                       help="A naive baseline is always included for reference.")
        tune = st.toggle("Hyperparameter tuning (randomised search, slower)", value=False, key="ml_tune")
        balance = task == "Classification" and st.toggle("Balance class weights", value=False, key="ml_balance",
                                                         help="Gives minority classes more weight. Useful for imbalanced targets.")
    with st.expander("Advanced settings"):
        a1, a2, a3, a4 = st.columns(4)
        test_size = a1.slider("Test set size", 0.1, 0.4, 0.2, 0.05, key="ml_test")
        folds = a2.slider("Cross-validation folds", 3, 10, 5, key="ml_folds")
        seed = int(a3.number_input("Random seed", 0, 9999, 42, key="ml_seed"))
        n_iter = int(a4.slider("Tuning iterations per model", 5, 30, 10, key="ml_iter", disabled=not tune))
        excluded = st.multiselect("Exclude columns from the features", [c for c in data.columns if c != target], key="ml_excl",
                                  help="For example, columns that would not be known at prediction time (leakage).")
        dedupe = st.checkbox("Remove exact duplicate rows before splitting", value=True, key="ml_dedupe")

    if st.button("Train and compare models", type="primary", key="ml_train"):
        reset_model_state()
        try:
            prepared = pp.prepare_features(data, target, task, excluded, drop_duplicates=dedupe)
            bar, status = st.progress(0.0), st.empty()

            def progress(frac, msg):
                bar.progress(min(frac, 1.0))
                status.caption(msg)

            result = automl.run_automl(prepared, task, target, test_size=test_size, seed=seed, cv_folds=folds,
                                       tune=tune, tune_iterations=n_iter, model_names=chosen_models,
                                       balance_classes=bool(balance), progress=progress)
            status.caption("Computing permutation importance...")
            perm = explain.permutation_importance_table(result.best_pipeline, result.X_test, result.y_test, task, seed)
            bar.empty(); status.empty()
            st.session_state.update(automl=result, perm=perm, leakage=prepared.leakage_warnings)
        except Exception as exc:
            st.error(f"Training failed: {exc}")

    result = st.session_state.get("automl")
    if result is not None:
        board, pm = result.leaderboard, result.primary_metric
        best_row = board[board["Model"] == result.best_name].iloc[0]
        base_row = board[board["Model"] == automl.BASELINE].iloc[0]
        cls = result.problem_type == "Classification"
        test_col = "Test F1 (w)" if cls else "Test RMSE"
        std_col = "CV F1 (w) std" if cls else "CV RMSE std"

        st.markdown(f"### Results: predicting **{result.target}** ({result.problem_type.lower()})")
        m = st.columns(4)
        m[0].metric("Selected model", result.best_name)
        m[1].metric(pm, f"{best_row[pm]:.4f}", help=f"± {best_row[std_col]:.4f} standard deviation across folds")
        m[2].metric(test_col + " (held-out)", f"{best_row[test_col]:.4f}")
        m[3].metric(f"Baseline {test_col}", f"{base_row[test_col]:.4f}")
        if result.beats_baseline:
            st.success(f"{result.best_name} ranks first by cross-validated score and beats the naive baseline. "
                       f"Overfitting risk: **{best_row['Overfitting']}** (train − CV gap {best_row['Overfit gap']:.3f}).")
        for w in st.session_state.get("leakage", []):
            st.warning("Possible leakage: " + w)
        for n in result.notes:
            st.info(n)
        if result.failures:
            st.error("Some models failed: " + "; ".join(f"{k}: {v}" for k, v in result.failures.items()))

        st.markdown("#### Leaderboard")
        show_table(board.round(4), hide_index=True)
        st.caption(f"Ranked by {pm} on the training set ({result.settings['cv_folds']}-fold CV). The test columns come from "
                   f"the {result.settings['test_rows']} held-out rows, which were never used for selection. Overfit gap = mean "
                   f"training-fold score − mean validation-fold score ({'F1' if cls else 'R²'}): Low ≤ 0.05 < Moderate ≤ 0.10 < High.")

        g1, g2 = st.columns(2)
        with g1:
            fs = result.fold_scores
            show_chart(px.box(fs, x="Model", y="Score", points="all",
                              title=f"Cross-validation scores per fold ({'weighted F1, higher is better' if cls else 'RMSE, lower is better'})"))
        with g2:
            trn_col, val_col = ("Train F1 (w)", "CV F1 (w) mean") if cls else ("Train R²", "CV R² mean")
            ov_df = board[board["Model"] != automl.BASELINE].melt(id_vars="Model", value_vars=[trn_col, val_col],
                                                                   var_name="Set", value_name="Score")
            show_chart(px.bar(ov_df, x="Model", y="Score", color="Set", barmode="group",
                              title="Overfitting check: training vs validation score"))

        if result.tuned_params:
            with st.expander("Tuned hyperparameters"):
                st.json(json.loads(json.dumps(result.tuned_params, default=str)))

        st.markdown("#### Inspect a model")
        names = [n for n in board["Model"] if n in result.pipelines]
        inspect = st.selectbox("Model", names, index=names.index(result.best_name), key="ml_inspect")
        pipe = result.pipelines[inspect]
        pred = pipe.predict(result.X_test)
        if cls:
            labels = list(pipe.classes_)
            e1, e2 = st.columns(2)
            with e1:
                cm = explain.confusion_frame(result.y_test, pred, labels)
                show_chart(px.imshow(cm.values, x=labels, y=labels, text_auto=True, color_continuous_scale="Blues",
                                     labels={"x": "Predicted", "y": "Actual", "color": "Count"},
                                     title="Confusion matrix (test set)"))
            with e2:
                roc = explain.binary_roc(pipe, result.X_test, result.y_test)
                if roc is not None:
                    roc_df, pos = roc
                    fig = px.line(roc_df, x="False positive rate", y="True positive rate",
                                  title=f"ROC curve (positive class: {pos})")
                    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), name="Chance"))
                    show_chart(fig)
                else:
                    st.markdown("**Per-class metrics**")
            show_table(explain.per_class_report(result.y_test, pred))
        else:
            res_df = explain.residual_frame(result.y_test, pred)
            e1, e2 = st.columns(2)
            with e1:
                fig = px.scatter(res_df, x="Actual", y="Predicted", opacity=0.7, title="Actual vs predicted (test set)")
                lo, hi = res_df[["Actual", "Predicted"]].min().min(), res_df[["Actual", "Predicted"]].max().max()
                fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash"), name="Perfect prediction"))
                show_chart(fig)
            with e2:
                show_chart(px.scatter(res_df, x="Predicted", y="Residual", opacity=0.7,
                                      title="Residuals vs predicted (look for patterns)").add_hline(y=0, line_dash="dash"))

        st.markdown("#### What drives the selected model?")
        i1, i2 = st.columns(2)
        perm = st.session_state.get("perm")
        with i1:
            if perm is not None:
                show_chart(px.bar(perm.head(15).iloc[::-1], x="Importance (mean score drop)", y="Feature", orientation="h",
                                  error_x="Std", title=f"Permutation importance: {result.best_name}"))
                st.caption("How much the test score drops when each column is randomly shuffled. Model-agnostic, "
                           "computed on held-out data, reported per original column.")
        with i2:
            bi = explain.builtin_importance(result.best_pipeline)
            if bi is not None:
                kind = bi.columns[1]
                show_chart(px.bar(bi.head(15).iloc[::-1], x=kind, y="Feature", orientation="h", title=f"Built-in: {kind}"))
                st.caption("Tree impurity importance or absolute standardised coefficients, per encoded feature.")
            else:
                st.info(f"{result.best_name} has no built-in importance; use permutation importance.")

        st.markdown("#### Downloads")
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Test-set predictions (CSV)", result.predictions_frame().to_csv(index=False).encode(),
                           "datasense_predictions.csv", "text/csv", key="dl_pred")
        if "model_bytes" not in st.session_state:
            st.session_state["model_bytes"] = reporting.export_model(result)
        d2.download_button("⬇️ Selected model (.joblib)", st.session_state["model_bytes"],
                           f"datasense_{result.best_name.lower().replace(' ', '_')}.joblib",
                           "application/octet-stream", key="dl_model")

    with st.expander("How does this AutoML work? (methodology)"):
        st.markdown("""
1. **Hold-out split.** The data is split into training and test sets (stratified for classification). The test set is only used at the end.
2. **Preprocessing pipeline.** Median imputation and standardisation for numeric columns; most-frequent imputation and one-hot encoding for categorical columns. The pipeline is fitted inside each training fold, so test data cannot leak into it.
3. **Cross-validation.** Each model is evaluated with k-fold CV on the training set. The CV mean decides the ranking, and the CV standard deviation shows stability.
4. **Tuning (optional).** Randomised search over a small, documented hyperparameter grid, using the same CV.
5. **Final evaluation.** Each model is refitted on the full training set and scored once on the test set.
6. **Diagnostics.** The training-vs-validation gap detects overfitting; the naive baseline shows whether the model learned anything useful.
""")

# ----------------------------------------------------------------------------
# Predict
# ----------------------------------------------------------------------------
with tab_predict:
    st.subheader("Use a model on new data")
    result = st.session_state.get("automl")
    model_source = st.radio("Model", ["Model trained in this session", "Upload a saved model (.joblib)"],
                            horizontal=True, key="pred_source")
    bundle = None
    if model_source == "Model trained in this session":
        if result is None:
            st.info("Train models in the AutoML tab first, or upload a saved model.")
        else:
            if "bundle" not in st.session_state:
                if "model_bytes" not in st.session_state:
                    st.session_state["model_bytes"] = reporting.export_model(result)
                st.session_state["bundle"] = reporting.load_model(st.session_state["model_bytes"])
            bundle = st.session_state["bundle"]
    else:
        st.caption("⚠️ Model files can execute code when loaded. Only upload models that you created with DataSense AI.")
        up = st.file_uploader("Saved model", type=["joblib"], key="pred_model_file")
        if up is not None:
            try:
                bundle = reporting.load_model(up.getvalue())
            except Exception as exc:
                st.error(f"Could not load model: {exc}")

    if bundle is not None:
        st.success(f"Using **{bundle['model_name']}** to predict **{bundle['target']}** ({bundle['problem_type'].lower()}). "
                   f"Trained with scikit-learn {bundle['sklearn_version']}.")
        single, batch = st.tabs(["Single record", "Batch (CSV)"])
        with single:
            with st.form("single_pred"):
                values, defaults = {}, bundle.get("feature_defaults", {})
                cols = st.columns(3)
                for i, feat in enumerate(bundle["feature_columns"]):
                    d = defaults.get(feat, {"kind": "numeric", "median": 0.0, "integer": False})
                    with cols[i % 3]:
                        if d["kind"] == "numeric":
                            if d.get("integer"):
                                values[feat] = st.number_input(str(feat), value=int(round(d["median"])), step=1, key=f"in_{feat}")
                            else:
                                values[feat] = st.number_input(str(feat), value=float(d["median"]), format="%.4f", key=f"in_{feat}")
                            if "min" in d:
                                st.caption(f"Training range: {d['min']:.4g} to {d['max']:.4g}")
                        else:
                            values[feat] = st.selectbox(str(feat), d.get("options") or [""], key=f"in_{feat}")
                submitted = st.form_submit_button("Predict", type="primary")
            if submitted:
                record = pd.DataFrame([values])
                pred_col = f"Predicted {bundle['target']}"
                prediction = reporting.predict_with_bundle(bundle, record).iloc[0][pred_col]
                is_cls = bundle["problem_type"] == "Classification"
                st.metric(pred_col, str(prediction) if is_cls else f"{float(prediction):,.4f}")
                probs = reporting.predict_proba_with_bundle(bundle, record)
                if probs is not None:
                    long = probs.T.reset_index()
                    long.columns = ["Class", "Probability"]
                    show_chart(px.bar(long, x="Class", y="Probability", range_y=[0, 1],
                                      title="Predicted class probabilities"))
                st.caption("A prediction for one record is an estimate from patterns in the training data, not a guarantee.")
        with batch:
            new_file = st.file_uploader("CSV with the same feature columns", type=["csv"], key="pred_batch")
            if new_file is not None:
                try:
                    new_df, _ = dl.clean_basic(dl.load_dataset(new_file.getvalue(), new_file.name))
                    out = reporting.predict_with_bundle(bundle, new_df)
                    if out.attrs.get("missing_columns"):
                        st.warning(f"Missing columns were treated as missing values and imputed: {out.attrs['missing_columns']}")
                    show_table(out.head(200))
                    st.download_button("⬇️ Download predictions", out.to_csv(index=False).encode(),
                                       "datasense_new_predictions.csv", "text/csv", key="dl_batch")
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
with tab_report:
    st.subheader("Downloadable analysis report")
    result = st.session_state.get("automl")
    rep_target = result.target if result is not None else None
    rep_type = result.problem_type if result is not None else None
    rep_insights = cached_insights(data, types, rep_target, rep_type)
    perm = st.session_state.get("perm")
    if result is None:
        st.info("The report covers data exploration and quality. Train models in the AutoML tab to add model results.")
    text_report = reporting.build_text_report(data, name, types, rep_insights, result, perm)
    html_report = reporting.build_html_report(data, name, types, rep_insights, result, perm)
    r1, r2 = st.columns(2)
    r1.download_button("⬇️ HTML report (open in browser, print to PDF)", html_report.encode(), "datasense_report.html",
                       "text/html", key="dl_html", type="primary")
    r2.download_button("⬇️ Text report (TXT)", text_report.encode(), "datasense_report.txt", "text/plain", key="dl_txt")
    st.text_area("Preview", text_report, height=420, key="rep_preview")

st.divider()
st.caption("Academic prototype. Review data quality, leakage risks and evaluation metrics before acting on model results.")
