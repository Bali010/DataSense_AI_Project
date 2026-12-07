# Testing

## 1. Automated tests

```powershell
python -m pytest -q
```

| File | Tests | Covers |
|---|---|---|
| `tests/test_modules.py` | 28 | Loading (CSV, `;`, Latin-1, Excel, bad input), clean-up notes, pandas-3 column typing, problem-type rules, IQR outliers, ID and high-cardinality detection, quality score, skewness, correlation pairs, mutual information ranking, insights, feature exclusions, error messages, leakage warnings, train-only preprocessing, regression AutoML, reproducibility, tuning, tiny-class fallback, model export and reload, reports, importance |
| `tests/test_app_smoke.py` | 6 | Runs the entire `app.py` with a stand-in for Streamlit (`tests/fake_streamlit.py`): landing page; train → re-render → single prediction → batch prediction on all 4 sample datasets; and the dataset-switch reset (bug B1) |

The smoke test checks that the code runs end to end without errors. It cannot check visual layout, so complete the manual checklist below once in a real browser.

## 2. Manual browser checklist (`streamlit run app.py`)

### Regression: Diabetes (the Day 1 checklist, extended)
- [ ] Sample "Diabetes progression" loads; Overview shows 442 rows, 11 columns, quality score 100/100
- [ ] All 11 columns are listed as numeric
- [ ] Explore: histogram and box plot render; Pearson and Spearman heatmaps switch; s1–s2 flagged (r ≈ 0.90)
- [ ] AutoML: target `target`, Regression suggested automatically
- [ ] Training completes; leaderboard shows CV RMSE mean/std, CV R², Train R², Overfit gap, Test MAE/MSE/RMSE/R²
- [ ] Selected model is Ridge or Linear Regression, with CV RMSE ≈ 55.4 (seed 42)
- [ ] Decision Tree shows Overfitting = High
- [ ] Fold box plot, train-vs-validation chart, actual-vs-predicted and residual plots render
- [ ] Permutation and built-in importance charts render
- [ ] Predictions CSV and model .joblib download
- [ ] Predict tab: form submits and shows a number; batch upload of `data/sample_regression.csv` works
- [ ] Report: HTML opens in a browser and contains the leaderboard; TXT downloads

### Classification
- [ ] Breast cancer: ROC curve shown, ROC-AUC ≈ 0.99, confusion matrix 2×2
- [ ] Wine: 3×3 confusion matrix, per-class report, no ROC curve (multiclass), ROC-AUC still listed
- [ ] Messy data: Data quality flags PassengerId/Name/Ticket, Ship (constant), BookingDate (date), 12 duplicates; Age 20% missing; Fare highly skewed
- [ ] Messy data, AutoML: notes say 12 duplicates removed; excluded columns listed
- [ ] Toggle tuning on → "Tuned hyperparameters" expander appears

### Robustness
- [ ] Upload your own Titanic CSV → no errors; Name/Ticket/PassengerId excluded
- [ ] Choose Classification for the Diabetes target → warning, then a clear error (too many classes)
- [ ] Switch dataset after training → old results disappear
- [ ] Upload the downloaded .joblib in the Predict tab → predictions work
- [ ] Upload an empty .csv file → friendly error message, no crash

## 3. Day 1 validation record

See `docs/DEVELOPMENT_LOG.md`, "Day 1": v1 results, seed sensitivity, and bugs B1–B12.
