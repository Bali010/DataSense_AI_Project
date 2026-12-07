# DataSense AI: methodology and viva preparation

This document explains the reasoning behind each analytical choice, so it can be defended in the examination. Every rule described here is implemented in `modules/` and covered by a unit test.

## 1. Pipeline overview

```
Upload → clean_basic → EDA + data quality + insights
       → prepare_features (exclusions, de-duplication, target cleaning, leakage warnings)
       → hold-out split (stratified) ─────────────────────────────┐
       → k-fold CV on training set → [optional tuning] → ranking   │
       → refit on full training set → evaluate once on test set ◄─┘
       → diagnostics (overfitting gap, baseline, importance) → report / export
```

## 2. Data quality

| Check | Rule | Justification |
|---|---|---|
| Missing values | % per column; > 40% flagged for dropping, 5–40% flagged for imputation | Imputing most of a column mainly adds assumed values |
| Duplicates | Exact row matches | A copy on each side of the split leaks information |
| Outliers (IQR) | Outside [Q1 − 1.5·IQR, Q3 + 1.5·IQR] (Tukey's fences) | Quartiles are robust to the extremes being detected |
| Outliers (z) | \|z\| > 3 | Simple, but assumes approximate normality, so shown alongside IQR |
| Identifiers | Named like `id`, `*_id`, `*Id`, `*ID`; or text unique per row; or a sequential integer row number | IDs carry no generalisable pattern |
| High cardinality | > 50 levels or > 50% unique | One-hot encoding would create many sparse, memorisable columns |
| Quality score | mean(completeness, uniqueness, informativeness) × 100 | Transparent dashboard summary; not a published standard |

Outliers are **flagged, not removed**: an extreme value can be genuine (for example a first-class fare), and removing it would bias the data.

## 3. Exploratory analysis

- **Skewness** (Fisher–Pearson, as computed by pandas): |s| < 0.5 symmetric, 0.5–1 moderate, > 1 high (Bulmer's rule of thumb). Strong skew can hurt linear models; a log transform is suggested.
- **Normality:** Shapiro-Wilk for n ≤ 5000, otherwise D'Agostino-Pearson. Large samples make tiny deviations "significant", so practical judgement relies on skewness and the histogram.
- **Correlation:** Pearson (linear) and Spearman (monotonic, rank-based, robust to outliers). |r| ≥ 0.8 is flagged as multicollinearity, which makes linear coefficients unstable but does not necessarily harm prediction.
- **Mutual information** with the target: zero only under independence, and it detects non-linear and categorical relationships. It is used for screening, not as proof of a causal effect.

## 4. Preprocessing

| Step | Numeric | Categorical |
|---|---|---|
| Imputation | Median (robust to skew and outliers) | Most frequent |
| Transformation | Standardisation (z-scores) | One-hot encoding; categories under 1% grouped; unseen categories handled |

**Why a Pipeline?** The imputer and scaler learn their values (medians, means, standard deviations) during `fit`. Inside a `Pipeline` evaluated with cross-validation, `fit` sees only the training folds, so no information from validation or test rows leaks into preprocessing.

**Why scale?** KNN uses distances, and regularised models (Ridge, Logistic Regression) penalise coefficient size. Both assume comparable feature scales. Tree models do not need scaling, and it does them no harm.

## 5. Model selection

### Candidate algorithms

| Family | Classification | Regression | Why include it |
|---|---|---|---|
| Naive baseline | Most frequent class | Mean | The minimum any real model must beat |
| Linear | Logistic Regression | Linear, Ridge (L2) | Interpretable; strong when relationships are roughly linear |
| Single tree | Decision Tree (depth 8) | Decision Tree (depth 8) | Interpretable rules; prone to overfitting |
| Bagging | Random Forest | Random Forest | Averages many trees to reduce variance |
| Boosting | Gradient Boosting | Gradient Boosting | Sequentially corrects errors to reduce bias |
| Instance-based | KNN (k = 5) | KNN (k = 5) | Non-parametric; sensitive to scaling and dimensionality |

### Validation protocol

1. **Hold-out test set** (default 20%, stratified for classification), used once at the end.
2. **k-fold cross-validation** (default k = 5) on the training set. StratifiedKFold keeps class proportions in every fold. If the smallest class has fewer than k rows, k is reduced automatically and a note is shown.
3. **Ranking metric:** weighted F1 for classification (robust to imbalance, unlike accuracy) and RMSE for regression (in the target's units, and penalises large errors).
4. **Test metrics** are reported for every model but **never used for selection**.

### Hyperparameter tuning

`RandomizedSearchCV` samples up to *n* (default 10) combinations from a small, documented grid per model, scored by the same CV. Randomised search covers large spaces more efficiently than a full grid for the same budget (Bergstra & Bengio, 2012).
*Known limitation:* tuning and CV scoring share the same folds, so tuned CV scores are slightly optimistic. Nested CV would remove this bias at about k times the cost; it is listed as future work. The untouched test set still gives an unbiased final check.

### Overfitting diagnosis

Gap = mean training-fold score − mean validation-fold score (F1 for classification, R² for regression). ≤ 0.05 is Low, ≤ 0.10 is Moderate, > 0.10 is High. These thresholds are pragmatic conventions for this tool, not universal standards.
*Caveat:* KNN with distance weighting always scores perfectly on its own training points, so a High gap is partly structural for that model.

## 6. Evaluation metrics

| Metric | Formula / meaning | Notes |
|---|---|---|
| Accuracy | correct / total | Misleading on imbalanced data |
| Precision (weighted) | TP / (TP + FP), per class, weighted by support | "When the model says X, how often is it right?" |
| Recall (weighted) | TP / (TP + FN) | "Of all true X, how many were found?" |
| F1 (weighted) | Harmonic mean of precision and recall | Primary classification metric |
| ROC-AUC | Probability that a random positive is scored above a random negative | Threshold-independent; one-vs-rest weighted for multiclass |
| MAE | mean \|y − ŷ\| | In target units; robust to outliers |
| MSE | mean (y − ŷ)² | Penalises large errors heavily |
| RMSE | √MSE | In target units; primary regression metric |
| R² | 1 − SS_res / SS_tot | Share of variance explained; can be negative (worse than predicting the mean) |

## 7. Explainability

- **Permutation importance:** the drop in test score when one column is shuffled, repeated 5 times. It is model-agnostic and measured on unseen data. It is shared between correlated features (shuffling one leaves its twin intact), so read it together with the correlation analysis.
- **Impurity importance (trees):** fast, but biased towards features with many split points.
- **Standardised coefficients (linear):** comparable across features only because inputs are standardised.

## 8. Results summary (from `experiments/results/`)

| Dataset | Task | Selected model | CV score (mean ± std) | Test score | Baseline test |
|---|---|---|---|---|---|
| Diabetes | Regression | Ridge Regression | RMSE 55.37 ± 2.37 | RMSE 53.78 | RMSE 73.22 |
| Breast cancer | Binary | Logistic Regression | F1 0.974 ± 0.015 | F1 0.965 | F1 0.489 |
| Wine | Multiclass | Random Forest | F1 0.979 ± 0.027 | F1 1.000 | F1 0.218 |
| Messy passengers | Binary | Logistic Regression | F1 0.717 ± 0.063 | F1 0.698 | F1 0.430 |

**Split stability (5 seeds):** on Diabetes, the Decision Tree's test RMSE ranged over 16.5 units between seeds, against 8.3 for its CV estimate. For Linear Regression the figures were 4.7 and 1.5. CV estimates were more stable than single-split test scores for every regression model, which supports ranking by CV.

**Effect of tuning:** small. Weighted F1 rose by +0.002 on Messy passengers, and on the other datasets the selected model's CV score did not change (on Breast cancer, tuned Gradient Boosting tied with Logistic Regression). On small, clean tabular datasets, algorithm choice and data preparation matter more than hyperparameters.

**Effect of data preparation:** on the messy dataset (with tuning enabled), before identifier and duplicate handling, a distance-weighted KNN ranked first with a High overfitting gap (0.26). After `PassengerId` and the 12 duplicate rows were removed, the simpler Logistic Regression ranked first with a Low gap (0.015), and every tree model showed a High gap.

## 9. Limitations and future work

1. Nested cross-validation for unbiased tuned estimates.
2. Date feature engineering (year, month, weekday) instead of exclusion.
3. Text features (TF-IDF) for free-text columns.
4. SHAP values for per-prediction explanations.
5. Probability calibration and decision-threshold selection for classification.
6. Time-series-aware validation (no shuffling) for temporal data.
7. An optional LLM narrative layer over the rule-based insights.

## 10. Likely viva questions

- **Why not choose the model with the best test score?** Doing so uses the test set for selection, which turns it into a validation set and makes the reported score optimistically biased.
- **Why weighted F1 rather than accuracy?** With a 90/10 class split, predicting only the majority class gives 90% accuracy. The baseline row makes that visible.
- **How do you prevent data leakage?** Through preprocessing inside the pipeline, duplicate removal before splitting, exclusion of ID columns, leakage warnings, and a test set used only once.
- **Why median imputation?** It is robust to skew and outliers. The mean would be pulled by extreme values (see Fare in the messy data, with skewness +2.8).
- **Is "feature importance" causal?** No. It measures what the model relies on, which can reflect correlation, proxies or leakage.
- **Why is there a baseline?** A model is only useful if it beats a trivial rule. The app warns explicitly if no model does.
