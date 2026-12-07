# DataSense AI: development log (v1 → v2)

This log explains every change made after the Day 1 prototype: **what** changed, **why**, and **how to check it**. The original file is kept as `app_backup_v1.py`.

---

## Day 1: validation of the v1 prototype

The v1 training logic was re-run outside Streamlit on the Diabetes dataset (442 × 11, no missing values, no duplicates) with `test_size=0.2` and `random_state=42`.

| Model (v1) | MAE | RMSE | Test R² | Train R² |
|---|---|---|---|---|
| Linear Regression | 42.79 | 53.85 | 0.453 | 0.528 |
| Ridge Regression | 42.81 | 53.78 | 0.454 | 0.528 |
| Decision Tree | 48.72 | 61.83 | 0.278 | **0.873** |
| Random Forest | 44.27 | 54.57 | 0.438 | **0.923** |

**Finding 1: one split is unreliable.** Linear Regression's test R² across seeds 0–4 was 0.332, 0.438, 0.440, 0.416 and 0.461. The "best model" can change because of the random split alone. → Motivates cross-validation (Day 3).

**Finding 2: overfitting was invisible.** The Decision Tree explains 87% of the variance on the data it trained on but only 28% on new data. v1 showed only test scores, so this went unnoticed. → Motivates the train-vs-validation gap (Day 3).

### Bugs and limitations found in v1

| # | Issue | Effect | Fixed in |
|---|---|---|---|
| B1 | Results stayed in `session_state` after a new file was uploaded | The AutoML tab and the report showed models from the *previous* dataset | `app.py`: dataset signature check |
| B2 | ID detection covered only `id` and names ending in `_id` | `PassengerId` became a feature; the model could memorise rows | `data_quality.id_like_columns` |
| B3 | Every text column was one-hot encoded | `Name`/`Ticket` in Titanic create hundreds of columns → overfitting | `high_cardinality_columns` |
| B4 | Duplicate rows were kept for training | A copy in train and a copy in test inflates the test score | `prepare_features(drop_duplicates=True)` |
| B5 | `select_dtypes(include="object")` | Deprecated under pandas 3, the version a fresh `pip install` gives; will stop finding text columns | `column_types` uses `exclude=np.number` |
| B6 | No check that the problem type matches the target | Choosing Classification on a continuous target produced hundreds of "classes" | `suggest_problem_type` and a class-count guard |
| B7 | The random seed was used for the split but models were fixed at 42 | The seed control was only partly effective | Models now take the seed |
| B8 | MSE was missing from the metrics (it was on the checklist) | Incomplete regression evaluation | Added `Test MSE` |
| B9 | No baseline | No way to tell whether a model learned anything | `DummyClassifier`/`DummyRegressor` |
| B10 | Feature importance existed only for tree models | Nothing for the linear models, which often win | Permutation importance and coefficients |
| B11 | Predictions CSV had only Actual/Predicted | Errors could not be traced back to records | Feature values, error and confidence added |
| B12 | One model failing stopped the whole run | Fragile on unusual data | Per-model try/except; failures are reported |

---

## Change 1: modular architecture

**What.** The 300-line `app.py` was split into a `modules/` package (data_loader, data_quality, eda, insights, preprocessing, automl, explain, reporting). `app.py` now contains only UI code.
**Why.** (a) Analysis functions can be unit-tested without a browser; (b) each module maps to a report chapter; (c) this is the structure the v1 README already proposed.
**Check.** `python -m pytest -q` → 34 tests pass.

## Change 2: robust loading (`data_loader.py`)

- UTF-8 first, Latin-1 fallback (Excel-on-Windows CSVs); automatic `;` separator detection.
- `clean_basic` removes empty columns and rows, de-duplicates column names, and converts numeric-looking text. **Every change is reported as a note**, and the app shows the notes in an expander.
- `column_types` adds **datetime** and **boolean** groups.
- `suggest_problem_type` applies documented rules (≤10 distinct values → classification, etc.), and the app warns when the user's choice disagrees.

## Change 3: data quality (Day 2), `data_quality.py`

- **Outliers:** the IQR rule (robust) and the |z| > 3 rule (assumes rough normality) side by side, with the fence values shown.
- **Structural checks:** constant columns, identifier-like columns (B2), high-cardinality text (B3).
- **Quality score (0–100):** mean of completeness, uniqueness and informativeness. Labelled as a heuristic, not a standard metric.

## Change 4: EDA (Day 2), `eda.py`

- Skewness with an interpretation label (|s| < 0.5 symmetric, 0.5–1 moderate, > 1 high), excess kurtosis, and a normality test (Shapiro-Wilk for n ≤ 5000, otherwise D'Agostino-Pearson).
- Pearson **and** Spearman correlation, plus a list of pairs with |r| ≥ 0.8 (multicollinearity).
- **Feature–target relationships** using mutual information, which captures non-linear dependence and works for categorical features. Pearson r is added for regression.
- Class-balance table, box plots by class, and stacked category shares.

## Change 5: automated insights (Day 2), `insights.py`

v1 produced three statements; v2 applies 8 rule groups (missing severity, duplicates, skew, outliers, multicollinearity, structural issues, sample size, and target checks such as class imbalance). Each insight is tagged *info* or *warning* and gives the threshold it used, so it can be justified in a viva.

## Change 6: preprocessing and leakage safeguards, `preprocessing.py`

- `prepare_features` records **why** each column was excluded (user, constant, identifier, date, high cardinality) and shows the reasons in the app and the report.
- Rows with a missing target are removed (a target cannot be imputed honestly). Exact duplicates are removed before splitting (B4).
- **Leakage warnings:** |r| ≥ 0.95 with the target (regression) or ≥ 98% class purity (classification). The tool warns but does not drop; the analyst decides.
- The preprocessing `Pipeline` is fitted inside each CV fold, so test data cannot influence imputation or scaling values. A unit test confirms the imputer median comes from training rows only.
- `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01)`: unseen categories at prediction time no longer cause errors.

## Change 7: AutoML (Day 3), `automl.py`

| Capability | v1 | v2 |
|---|---|---|
| Models | 4 per task | Baseline + 5 (classification) or + 6 (regression); Gradient Boosting and KNN regression added |
| Validation | One split | Hold-out test set **plus** k-fold CV on the training set (stratified for classification) |
| Ranking | Test score | **CV mean**; the test score is reported as the final unbiased estimate |
| Stability | None | CV standard deviation and a per-fold box plot |
| Tuning | None | Optional `RandomizedSearchCV` over documented grids |
| Overfitting | None | Train − validation gap, labelled Low / Moderate / High |
| Classification metrics | Acc, P, R, F1 | Adds ROC-AUC (binary and one-vs-rest multiclass), per-class report and ROC curve |
| Regression metrics | MAE, RMSE, R² | Adds MSE and residual plots |

**Why rank on CV instead of test?** If the test set is used to choose the model, it is no longer an unbiased estimate of performance on new data. On Diabetes, Gradient Boosting has the best *test* RMSE (53.73) but ranks only 4th by CV. Its mean training R² is 0.874 against a CV R² of 0.365 (High overfitting), so its good test score on this one split is partly luck.

## Change 8: explainability (Day 4), `explain.py`

- **Permutation importance** on the held-out set, per *original* column (for example "Sex" rather than "Sex_male"). It is model-agnostic, so it works for KNN and the linear models too.
- **Built-in importance:** impurity importance for trees, |standardised coefficient| for linear models.

## Change 9: model reuse (Day 4), `reporting.export_model`

- Download the selected pipeline as `.joblib`: preprocessing, model, feature list, dtypes, default values, classes and scikit-learn version, all in one file.
- **Predict tab:** a form for a single record, pre-filled with training medians and categories and showing class probabilities; or batch scoring of a CSV. Missing columns are imputed and reported.
- A security note warns that pickle files can execute code, so users should load only their own models.

## Change 10: interface and reporting (Day 5)

- Six tabs: Overview · Explore · Data quality · AutoML · Predict · Report.
- **Built-in sample datasets** in the sidebar, so a demo does not depend on finding files.
- Methodology expander in the AutoML tab, written to double as viva notes.
- **HTML report:** self-contained, opens in any browser, prints to PDF. The TXT report was extended with settings, excluded columns, tuned parameters, notes and limitations.
- `@st.cache_data` so EDA is not recomputed on every click; the model file is serialised once per training run.
- Compatibility with Streamlit 1.52+: `width="stretch"` replaces the deprecated `use_container_width`, selected automatically by version.

## Change 11: tests and experiments (Day 6)

- `tests/test_modules.py`: 28 unit tests, each tied to a rule above (IQR, ID detection, leakage, no test-data leakage into preprocessing, reproducibility, export round-trip, and others).
- `tests/test_app_smoke.py`: runs the whole `app.py` with a stand-in for Streamlit on all four sample datasets: training, re-rendering, single and batch prediction, and the dataset-switch reset (B1).
- `experiments/run_experiments.py` regenerates every table in `experiments/results/`.
