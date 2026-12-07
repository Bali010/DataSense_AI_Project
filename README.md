# 🧠 DataSense AI

**Automated exploratory data analysis and machine learning for tabular data.**
Upload a CSV or Excel file → profile and clean it → compare cross-validated models → explain the selected model → predict on new data → download a report.

*MS Data Science, Tools and Techniques in Data Science: course project.*

## Features

| Area | What it does |
|---|---|
| Loading | CSV/Excel, UTF-8 or Latin-1, `;` or `,` separators, automatic clean-up with a log of every change |
| EDA | Descriptive statistics, skewness and kurtosis with interpretation, normality tests, Pearson/Spearman correlation, multicollinearity pairs, mutual information with the target |
| Data quality | Missing values, duplicates, IQR and z-score outliers, identifier, constant and high-cardinality detection, 0–100 quality score |
| Insights | 8 rule groups of transparent, threshold-based insights (no black box) |
| AutoML | Naive baseline + 5–6 algorithms, stratified k-fold CV, optional randomised tuning, overfitting diagnosis, leakage warnings |
| Evaluation | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curve / MAE, MSE, RMSE, R², residual plots |
| Explainability | Permutation importance (model-agnostic) and built-in tree or coefficient importance |
| Deployment | Download the model (.joblib), single-record prediction form, batch CSV scoring |
| Reporting | Self-contained HTML report (prints to PDF) and a TXT report |

## Quick start (Windows / VS Code)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/create_test_data.py  # creates the 4 sample datasets in data/
streamlit run app.py
```

Open http://localhost:8501. No file to hand? Choose **Use a sample dataset** in the sidebar.

## Project structure

```text
datasense_ai/
├── app.py                     Streamlit UI (layout and interaction only)
├── app_backup_v1.py           Original prototype, kept for comparison
├── modules/
│   ├── data_loader.py         Reading files, column types, problem-type suggestion
│   ├── data_quality.py        Missing values, duplicates, outliers, IDs, quality score
│   ├── eda.py                 Distributions, correlations, target relationships
│   ├── insights.py            Rule-based automated insights
│   ├── preprocessing.py       Feature selection, leakage checks, sklearn pipeline
│   ├── automl.py              Models, CV, tuning, overfitting, ranking
│   ├── explain.py             Importance, confusion matrix, ROC, residuals
│   └── reporting.py           TXT/HTML reports, model export and reuse
├── data/                      Sample datasets (generated)
├── scripts/create_test_data.py
├── experiments/
│   ├── run_experiments.py     Reproduces every results table
│   └── results/               summary.csv, leaderboards.csv, split_stability.csv, RESULTS.md
├── tests/                     34 automated tests (unit + full-app smoke test)
└── docs/
    ├── DEVELOPMENT_LOG.md     Every change from v1, with the reason for it
    ├── METHODOLOGY.md         Methods, justifications, results, viva Q&A
    └── TESTING.md             Automated and manual test checklist
```

## Testing

```powershell
python -m pytest -q                       # 34 tests, about 40 seconds
python experiments/run_experiments.py     # regenerates experiments/results/ (about 3 minutes)
```

## Sample datasets

| File | Rows × cols | Task | Source |
|---|---|---|---|
| sample_regression.csv | 442 × 11 | Regression (`target`) | scikit-learn Diabetes |
| sample_classification.csv | 569 × 31 | Binary (`diagnosis`) | scikit-learn Breast Cancer Wisconsin |
| sample_multiclass.csv | 178 × 14 | 3-class (`cultivar`) | scikit-learn Wine |
| sample_messy.csv | 612 × 11 | Binary (`Survived`) | Synthetic, with deliberate quality problems |

The Diabetes and Breast Cancer datasets are for teaching only. They are not clinical tools.

## Limitations

Tuned CV scores are slightly optimistic (no nested CV) · date and free-text columns are excluded rather than engineered · insights are statistical, not causal · see `docs/METHODOLOGY.md` §9 for future work. Do not upload confidential or personal data to an unapproved environment.
