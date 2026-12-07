"""Unit tests for the analysis engine. Run with:  python -m pytest -q"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modules import automl, data_loader as dl, data_quality as dq, eda, explain, insights, preprocessing as pp, reporting

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def diabetes():
    return pd.read_csv(DATA / "sample_regression.csv")


@pytest.fixture(scope="module")
def messy():
    return pd.read_csv(DATA / "sample_messy.csv")


# --- data_loader --------------------------------------------------------------
def test_load_csv_and_semicolon_and_latin1():
    assert dl.load_dataset(b"a,b\n1,2\n", "x.csv").shape == (1, 2)
    assert dl.load_dataset(b"a;b\n1;2\n", "x.csv").shape == (1, 2)
    assert dl.load_dataset("name,v\nJos\xe9,1\n".encode("latin-1"), "x.csv").iloc[0, 0] == "Jos\xe9"


def test_load_rejects_bad_input():
    with pytest.raises(ValueError):
        dl.load_dataset(b"x", "data.json")
    with pytest.raises(ValueError):
        dl.load_dataset(b"", "data.csv")


def test_load_excel_roundtrip():
    buf = io.BytesIO()
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_excel(buf, index=False)
    assert dl.load_dataset(buf.getvalue(), "f.xlsx").shape == (2, 2)


def test_clean_basic_reports_every_change():
    df = pd.DataFrame({"a": [1, 2, None], " b ": [None, None, None], "c": ["1", "2", None]})
    df.loc[3] = [None, None, None]
    out, notes = dl.clean_basic(df)
    # row 2 becomes completely empty once empty column ' b ' is gone, so it is removed too
    assert "b" not in out.columns and len(out) == 2
    assert pd.api.types.is_numeric_dtype(out["c"])
    # Check the notes that must always appear. Whether column 'a' also needs converting
    # depends on the pandas version, so the total number of notes is not fixed.
    assert any("empty columns" in n for n in notes)
    assert any("empty rows" in n for n in notes)
    assert any("'c' to numeric" in n for n in notes)

def test_column_types_pandas3_safe(messy):
    t = dl.column_types(messy)
    assert "Sex" in t["categorical"] and "Age" in t["numeric"] and "BookingDate" in t["datetime"]


@pytest.mark.parametrize("values,expected", [
    (["a", "b"] * 20, "Classification"),
    ([0, 1] * 20, "Classification"),
    (list(range(1, 6)) * 10, "Classification"),
    (np.linspace(0, 1, 100), "Regression"),
    (list(range(100)), "Regression"),
])
def test_suggest_problem_type(values, expected):
    assert dl.suggest_problem_type(pd.Series(values))[0] == expected


# --- data_quality -------------------------------------------------------------
def test_outliers_iqr_rule():
    s = pd.DataFrame({"x": list(range(1, 21)) + [1000]})
    row = dq.outlier_table(s, ["x"]).iloc[0]
    assert row["IQR outliers"] == 1


def test_id_and_high_cardinality_detection(messy):
    ids = dq.id_like_columns(messy)
    assert {"PassengerId", "Name", "Ticket"} <= set(ids)
    assert "Age" not in ids and "Fare" not in ids
    real_int = pd.DataFrame({"population": np.random.default_rng(0).integers(100, 90000, 500)})
    assert dq.id_like_columns(real_int) == []


def test_quality_score_bounds(diabetes, messy):
    assert dq.quality_score(diabetes)["score"] == 100.0
    assert 0 < dq.quality_score(messy)["score"] < 100


# --- eda / insights -------------------------------------------------------------
def test_distribution_summary_skew(messy):
    d = eda.distribution_summary(messy, ["Fare"]).iloc[0]
    assert d["Skewness"] > 1 and d["Shape"].startswith("Highly")


def test_strong_correlations_detects_pair(diabetes):
    corr = eda.correlation_matrix(diabetes, list(diabetes.columns))
    pairs = eda.strong_correlations(corr, 0.85)
    assert {"s1", "s2"} == set(pairs.iloc[0][["Feature A", "Feature B"]])


def test_target_relationships_ranks_signal(messy):
    rel = eda.target_relationships(messy, "Survived", "Classification", ["Age", "Fare", "Pclass"], ["Sex", "Embarked"])
    # the synthetic data was generated with Sex and Pclass as the true drivers
    assert set(rel.head(2)["Feature"]) == {"Sex", "Pclass"}


def test_insights_flag_known_problems(messy):
    texts = " ".join(i["text"] for i in insights.generate_insights(messy, dl.column_types(messy), "Survived", "Classification"))
    for expected in ["duplicate", "Age", "Fare", "Ship", "Date-like"]:
        assert expected in texts


# --- preprocessing ---------------------------------------------------------------
def test_prepare_features_exclusions(messy):
    p = pp.prepare_features(messy, "Survived", "Classification", user_excluded=["Embarked"])
    assert set(p.dropped) == {"Embarked", "Ship", "PassengerId", "Name", "Ticket", "BookingDate"}
    assert set(p.X.columns) == {"Pclass", "Sex", "Age", "Fare"}
    assert len(p.X) == 600  # 12 duplicates removed


def test_prepare_features_errors():
    df = pd.DataFrame({"x": range(30), "y": ["a"] * 30})
    with pytest.raises(ValueError, match="two target classes"):
        pp.prepare_features(df, "y", "Classification")
    with pytest.raises(ValueError, match="too many"):
        pp.prepare_features(pd.DataFrame({"x": range(100), "y": np.linspace(0, 1, 100)}), "y", "Classification")


def test_leakage_detection():
    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    df = pd.DataFrame({"honest": rng.normal(size=200), "leak": y * 2 + 0.01 * rng.normal(size=200), "y": y})
    p = pp.prepare_features(df, "y", "Regression")
    assert any("leak" in w for w in p.leakage_warnings) and not any("honest" in w for w in p.leakage_warnings)


def test_preprocessor_fits_only_on_training_data():
    tr = pd.DataFrame({"n": [1.0, 2.0, np.nan], "c": ["a", "b", np.nan]})
    te = pd.DataFrame({"n": [1000.0], "c": ["unseen"]})
    pre = pp.build_preprocessor(["n"], ["c"]).fit(tr)
    assert pre.named_transformers_["num"].named_steps["imputer"].statistics_[0] == 1.5
    assert pre.transform(te).shape[1] == pre.transform(tr).shape[1]  # unseen category handled


# --- automl / explain / reporting ------------------------------------------------
@pytest.fixture(scope="module")
def reg_result(diabetes):
    p = pp.prepare_features(diabetes, "target", "Regression")
    return automl.run_automl(p, "Regression", "target", seed=42, cv_folds=5)


def test_regression_automl(reg_result):
    b = reg_result.leaderboard
    assert reg_result.beats_baseline and reg_result.best_name != automl.BASELINE
    assert {"CV RMSE mean", "Test MAE", "Test MSE", "Test RMSE", "Test R²", "Overfit gap"} <= set(b.columns)
    assert b["CV RMSE mean"].is_monotonic_increasing  # ranked by CV RMSE
    assert np.allclose(b["Test RMSE"] ** 2, b["Test MSE"])
    tree = b[b["Model"] == "Decision Tree"].iloc[0]
    assert tree["Overfitting"] == "High"  # the Day 1 overfitting finding is detected
    assert len(reg_result.fold_scores) == 5 * len(b)


def test_results_are_reproducible(diabetes, reg_result):
    p = pp.prepare_features(diabetes, "target", "Regression")
    again = automl.run_automl(p, "Regression", "target", seed=42, cv_folds=5)
    pd.testing.assert_series_equal(reg_result.leaderboard["CV RMSE mean"], again.leaderboard["CV RMSE mean"])


def test_classification_with_tuning(messy):
    p = pp.prepare_features(messy, "Survived", "Classification")
    r = automl.run_automl(p, "Classification", "Survived", seed=1, cv_folds=3, tune=True, tune_iterations=4,
                          model_names=["Logistic Regression", "Decision Tree"])
    assert set(r.tuned_params) == {"Logistic Regression", "Decision Tree"}
    assert r.leaderboard["Test ROC-AUC"].notna().all()
    assert r.y_test.value_counts(normalize=True).round(1).equals(r.y_train.value_counts(normalize=True).round(1))
    perm = explain.permutation_importance_table(r.best_pipeline, r.X_test, r.y_test, "Classification")
    assert set(perm.head(2)["Feature"]) == {"Sex", "Pclass"}


def test_tiny_class_falls_back_safely():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=60), "y": ["a"] * 30 + ["b"] * 29 + ["c"]})
    p = pp.prepare_features(df, "y", "Classification")
    r = automl.run_automl(p, "Classification", "y", cv_folds=5, model_names=["Logistic Regression"])
    assert any("stratif" in n for n in r.notes)


def test_export_and_reload_model(reg_result, diabetes):
    bundle = reporting.load_model(reporting.export_model(reg_result))
    preds = reporting.predict_with_bundle(bundle, diabetes.drop(columns="target").head(10))
    direct = reg_result.best_pipeline.predict(diabetes.drop(columns="target").head(10))
    assert np.allclose(preds["Predicted target"], direct)
    partial = reporting.predict_with_bundle(bundle, diabetes[["age", "bmi"]].head(3))  # missing columns get imputed
    assert partial.attrs["missing_columns"] and len(partial) == 3


def test_reports_contain_key_sections(reg_result, diabetes):
    types = dl.column_types(diabetes)
    ins = insights.generate_insights(diabetes, types)
    txt = reporting.build_text_report(diabetes, "d.csv", types, ins, reg_result)
    html = reporting.build_html_report(diabetes, "d.csv", types, ins, reg_result)
    for section in ["AUTOML", "Leaderboard", "LIMITATIONS", reg_result.best_name]:
        assert section in txt
    assert html.startswith("<!DOCTYPE html>") and reg_result.best_name in html


def test_builtin_importance_variants(reg_result):
    assert explain.builtin_importance(reg_result.pipelines["Random Forest"]) is not None
    assert explain.builtin_importance(reg_result.pipelines["Ridge Regression"]) is not None
    assert explain.builtin_importance(reg_result.pipelines["K-Nearest Neighbours"]) is None
