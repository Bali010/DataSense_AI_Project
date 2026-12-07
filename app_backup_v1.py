
import io
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score,
                             confusion_matrix)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier

st.set_page_config(page_title="DataSense AI", page_icon="🧠", layout="wide")
st.title("🧠 DataSense AI")
st.caption("Exploratory Data Analysis + Automated Machine Learning")

with st.sidebar:
    st.header("Upload your dataset")
    file = st.file_uploader("CSV or Excel", type=["csv", "xlsx", "xls"])

if file is None:
    st.info("Upload a CSV or Excel file to begin.")
    st.markdown("""
    ### Your analysis workflow
    1. Upload and profile your data.
    2. Explore descriptive statistics and visualisations.
    3. Inspect missing values, duplicates and potential outliers.
    4. Train and compare classification or regression models.
    5. Download predictions and an analysis report.
    """)
    st.stop()

try:
    data = pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)
except Exception as e:
    st.error(f"Unable to read file: {e}")
    st.stop()

if data.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

empty_columns = data.columns[data.isna().all()].tolist()
if empty_columns:
    data = data.drop(columns=empty_columns)
    st.warning(f"Excluded completely empty columns: {empty_columns}")

num_cols = data.select_dtypes(include=np.number).columns.tolist()
cat_cols = data.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

def make_preprocessor(x):
    nums = x.select_dtypes(include=np.number).columns.tolist()
    cats = x.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    transformers = []
    if nums:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), nums))
    if cats:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore"))
        ]), cats))
    if not transformers:
        raise ValueError("No usable feature columns.")
    return ColumnTransformer(transformers)

def insights(frame):
    output = []
    missing = frame.isna().sum()
    if missing.max() > 0:
        col = missing.idxmax()
        output.append(f"{col} has the most missing values: {missing.max()} ({missing.max()/len(frame):.1%}).")
    else:
        output.append("No missing values were detected.")
    output.append(f"{int(frame.duplicated().sum())} duplicate rows were detected.")
    nums = frame.select_dtypes(include=np.number)
    if len(nums.columns) > 1:
        corr = nums.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        pairs = upper.stack()
        if not pairs.empty:
            pair = pairs.idxmax()
            output.append(f"The strongest absolute numerical correlation is between {pair[0]} and {pair[1]} ({pairs.max():.2f}). Correlation does not imply causation.")
    return output

eda_tab, quality_tab, automl_tab, report_tab = st.tabs(
    ["📊 Explore Data", "🧹 Data Quality", "🤖 AutoML", "📄 Report"]
)

with eda_tab:
    st.subheader("Dataset overview")
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{len(data):,}")
    b.metric("Columns", len(data.columns))
    c.metric("Missing cells", int(data.isna().sum().sum()))
    d.metric("Duplicate rows", int(data.duplicated().sum()))
    st.markdown("#### Data preview")
    st.dataframe(data.head(100), use_container_width=True)
    st.markdown("#### Descriptive statistics")
    st.dataframe(data.describe(include="all").T, use_container_width=True)
    st.markdown("#### Column information")
    info = pd.DataFrame({
        "Column": data.columns.astype(str),
        "Type": data.dtypes.astype(str).values,
        "Non-null": data.notna().sum().values,
        "Unique": data.nunique().values
    })
    st.dataframe(info, use_container_width=True, hide_index=True)
    if num_cols:
        chosen = st.selectbox("Numerical column distribution", num_cols)
        st.plotly_chart(px.histogram(data, x=chosen, marginal="box", title=f"Distribution: {chosen}"), use_container_width=True)
    if cat_cols:
        chosen_cat = st.selectbox("Categorical column counts", cat_cols)
        counts = data[chosen_cat].astype(str).value_counts().head(20).rename_axis(chosen_cat).reset_index(name="Count")
        st.plotly_chart(px.bar(counts, x=chosen_cat, y="Count", title=f"Top categories: {chosen_cat}"), use_container_width=True)
    if len(num_cols) > 1:
        st.plotly_chart(px.imshow(data[num_cols].corr(), text_auto=".2f", title="Numerical correlation heatmap", aspect="auto"), use_container_width=True)

with quality_tab:
    st.subheader("Data quality checks")
    quality = pd.DataFrame({
        "Column": data.columns.astype(str),
        "Missing": data.isna().sum().values,
        "Missing %": (data.isna().mean().values * 100).round(2),
        "Unique values": data.nunique().values
    }).sort_values("Missing %", ascending=False)
    st.dataframe(quality, use_container_width=True, hide_index=True)
    st.markdown("#### Potential numerical outliers (IQR rule)")
    outlier_results = []
    for col in num_cols:
        s = data[col].dropna()
        if len(s):
            q1, q3 = s.quantile([.25, .75])
            iqr = q3 - q1
            n = int(((s < q1 - 1.5*iqr) | (s > q3 + 1.5*iqr)).sum())
            outlier_results.append({"Column": col, "Potential outliers": n})
    if outlier_results:
        st.dataframe(pd.DataFrame(outlier_results), use_container_width=True, hide_index=True)
    else:
        st.info("No numerical columns available for IQR screening.")
    st.markdown("#### Automatically generated insights")
    for item in insights(data):
        st.markdown(f"- {item}")
    st.caption("Outlier flags are prompts for investigation, not proof that a value is erroneous.")

with automl_tab:
    st.subheader("Automated Machine Learning")
    target = st.selectbox("Target variable", data.columns.tolist())
    task = st.radio("Problem type", ["Classification", "Regression"], horizontal=True)
    test_fraction = st.slider("Test set size", .1, .4, .2, .05)
    seed = st.number_input("Random seed", 0, 9999, 42)
    if st.button("Train and compare models", type="primary"):
        try:
            work = data.dropna(subset=[target]).copy()
            y = work[target]
            x = work.drop(columns=[target])
            constant = [col for col in x if x[col].nunique(dropna=True) <= 1]
            x = x.drop(columns=constant)
            id_cols = [col for col in x if str(col).lower() == "id" or str(col).lower().endswith("_id")]
            x = x.drop(columns=id_cols)
            if x.empty:
                raise ValueError("No usable feature columns remain.")
            if len(work) < 10:
                raise ValueError("At least 10 rows are recommended for this prototype.")
            if task == "Classification":
                y = y.astype(str)
                if y.nunique() < 2:
                    raise ValueError("Classification needs at least two target classes.")
                strat = y if y.value_counts().min() >= 2 else None
                if strat is None:
                    st.warning("A target class has fewer than two rows; using a non-stratified split.")
            else:
                y = pd.to_numeric(y, errors="coerce")
                valid = y.notna()
                x, y = x.loc[valid], y.loc[valid]
                if y.nunique() < 2:
                    raise ValueError("Regression needs at least two distinct numeric target values.")
                strat = None
            x_train, x_test, y_train, y_test = train_test_split(
                x, y, test_size=test_fraction, random_state=int(seed),
                stratify=strat if task == "Classification" else None
            )
            if task == "Classification":
                models = {
                    "Logistic Regression": LogisticRegression(max_iter=1000),
                    "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
                    "Random Forest": RandomForestClassifier(n_estimators=120, random_state=42, class_weight="balanced"),
                    "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=5)
                }
            else:
                models = {
                    "Linear Regression": LinearRegression(),
                    "Ridge Regression": Ridge(),
                    "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=42),
                    "Random Forest": RandomForestRegressor(n_estimators=120, random_state=42)
                }
            results, fitted = [], {}
            bar = st.progress(0)
            for i, (name, estimator) in enumerate(models.items(), 1):
                pipe = Pipeline([("preprocess", make_preprocessor(x_train)), ("model", estimator)])
                pipe.fit(x_train, y_train)
                pred = pipe.predict(x_test)
                fitted[name] = pipe
                if task == "Classification":
                    results.append({
                        "Model": name,
                        "Accuracy": accuracy_score(y_test, pred),
                        "Precision (weighted)": precision_score(y_test, pred, average="weighted", zero_division=0),
                        "Recall (weighted)": recall_score(y_test, pred, average="weighted", zero_division=0),
                        "F1 (weighted)": f1_score(y_test, pred, average="weighted", zero_division=0)
                    })
                else:
                    results.append({
                        "Model": name,
                        "MAE": mean_absolute_error(y_test, pred),
                        "RMSE": mean_squared_error(y_test, pred)**.5,
                        "R²": r2_score(y_test, pred)
                    })
                bar.progress(i / len(models))
            result_df = pd.DataFrame(results)
            if task == "Classification":
                result_df = result_df.sort_values("F1 (weighted)", ascending=False)
            else:
                result_df = result_df.sort_values("RMSE")
            best_name = result_df.iloc[0]["Model"]
            st.session_state["results"] = result_df
            st.session_state["best_name"] = best_name
            st.session_state["best_model"] = fitted[best_name]
            st.session_state["task"] = task
            st.session_state["y_test"] = y_test
            st.session_state["predictions"] = fitted[best_name].predict(x_test)
            st.session_state["feature_names"] = x.columns.tolist()
        except Exception as e:
            st.error(f"Training failed: {e}")

    if "results" in st.session_state:
        results = st.session_state["results"]
        best_name = st.session_state["best_name"]
        st.markdown("#### Model comparison")
        st.dataframe(results.round(4), use_container_width=True, hide_index=True)
        st.success(f"Top model by the selected ranking metric: {best_name}")
        score_col = "F1 (weighted)" if st.session_state["task"] == "Classification" else "RMSE"
        st.plotly_chart(px.bar(results, x="Model", y=score_col, title=f"Comparison by {score_col}"), use_container_width=True)
        actual = st.session_state["y_test"].reset_index(drop=True)
        predicted = pd.Series(st.session_state["predictions"]).reset_index(drop=True)
        output = pd.DataFrame({"Actual": actual, "Predicted": predicted})
        if st.session_state["task"] == "Classification":
            labels = sorted(actual.astype(str).unique())
            matrix = confusion_matrix(actual, predicted, labels=labels)
            st.plotly_chart(px.imshow(matrix, text_auto=True, x=labels, y=labels,
                labels={"x": "Predicted", "y": "Actual", "color": "Count"},
                title="Confusion matrix"), use_container_width=True)
        else:
            st.plotly_chart(px.scatter(output, x="Actual", y="Predicted", title="Actual vs predicted"), use_container_width=True)
        st.markdown("#### Predictions on held-out test records")
        st.dataframe(output.head(100), use_container_width=True)
        st.download_button("Download test predictions CSV", output.to_csv(index=False).encode(),
                           "datasense_predictions.csv", "text/csv")
        model = st.session_state["best_model"].named_steps["model"]
        importance = getattr(model, "feature_importances_", None)
        if importance is not None:
            try:
                names = st.session_state["best_model"].named_steps["preprocess"].get_feature_names_out()
                imp = pd.DataFrame({"Feature": names, "Importance": importance}).sort_values("Importance", ascending=False).head(20)
                st.plotly_chart(px.bar(imp, x="Importance", y="Feature", orientation="h", title="Top feature importances"), use_container_width=True)
            except Exception:
                st.info("Feature importance labels could not be generated for this dataset.")

with report_tab:
    st.subheader("Downloadable dataset report")
    report = [
        "DATASENSE AI — DATASET REPORT",
        f"File: {file.name}",
        f"Rows: {len(data)}",
        f"Columns: {len(data.columns)}",
        f"Missing cells: {int(data.isna().sum().sum())}",
        f"Duplicate rows: {int(data.duplicated().sum())}",
        "",
        "COLUMN TYPES",
        data.dtypes.astype(str).to_string(),
        "",
        "DESCRIPTIVE STATISTICS",
        data.describe(include="all").to_string(),
        "",
        "AUTOMATED INSIGHTS",
        *[f"- {line}" for line in insights(data)]
    ]
    if "results" in st.session_state:
        report += ["", "AUTOML MODEL RESULTS", st.session_state["results"].to_string(index=False),
                   f"Top model: {st.session_state['best_name']}"]
    report_text = "\n".join(report)
    st.text_area("Report preview", report_text, height=300)
    st.download_button("Download report TXT", report_text.encode(), "datasense_report.txt", "text/plain")

st.divider()
st.caption("Academic prototype. Review data quality, leakage risks, and evaluation metrics before interpreting model results.")
