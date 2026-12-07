"""Automated model training, validation, tuning and comparison.

Methodology, in order:
  1. Hold out a test set (stratified for classification). It is not used
     again until the final evaluation.
  2. For each candidate model, run k-fold cross-validation (CV) on the
     training set only. The CV mean is the model-selection score; the CV
     standard deviation shows how stable that score is.
  3. Optionally tune hyperparameters with randomised search, also using CV
     on the training set only.
  4. Rank models by CV score, refit each on the full training set, and
     report held-out test metrics as the final, unbiased estimate.
  5. Compare training-fold and validation-fold scores to diagnose
     overfitting, and compare every model against a naive baseline.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import (KFold, RandomizedSearchCV, StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .preprocessing import PreparedData, build_preprocessor

BASELINE = "Baseline (naive)"


def get_models(problem_type: str, seed: int = 42, balance_classes: bool = False) -> dict:
    """Candidate algorithms, chosen to span different model families:
    a naive baseline, linear models, a single tree, two tree ensembles
    (bagging and boosting) and a distance-based method."""
    if problem_type == "Classification":
        cw = "balanced" if balance_classes else None
        return {
            BASELINE: DummyClassifier(strategy="most_frequent"),
            "Logistic Regression": LogisticRegression(max_iter=2000, class_weight=cw),
            "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=seed, class_weight=cw),
            "Random Forest": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1, class_weight=cw),
            "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
            "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=5),
        }
    return {
        BASELINE: DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=seed),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=seed),
        "K-Nearest Neighbours": KNeighborsRegressor(n_neighbors=5),
    }


# Small search spaces keep tuning fast enough for an interactive app.
PARAM_GRIDS = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10, 100]},
    "Ridge Regression": {"model__alpha": [0.01, 0.1, 1, 10, 100]},
    "Decision Tree": {"model__max_depth": [3, 5, 8, 12, None], "model__min_samples_leaf": [1, 5, 10, 20]},
    "Random Forest": {"model__n_estimators": [100, 200, 300], "model__max_depth": [None, 5, 10, 20],
                      "model__min_samples_leaf": [1, 2, 5], "model__max_features": ["sqrt", 0.5, 1.0]},
    "Gradient Boosting": {"model__n_estimators": [100, 200], "model__learning_rate": [0.03, 0.1, 0.2],
                          "model__max_depth": [2, 3, 4]},
    "K-Nearest Neighbours": {"model__n_neighbors": [3, 5, 7, 11, 15, 21], "model__weights": ["uniform", "distance"]},
}


def _grid_size(grid: dict) -> int:
    return int(np.prod([len(v) for v in grid.values()]))


@dataclass
class AutoMLResult:
    problem_type: str
    target: str
    leaderboard: pd.DataFrame
    fold_scores: pd.DataFrame
    pipelines: dict
    best_name: str
    primary_metric: str
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    settings: dict
    tuned_params: dict = field(default_factory=dict)
    failures: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    beats_baseline: bool = True

    @property
    def best_pipeline(self) -> Pipeline:
        return self.pipelines[self.best_name]

    def predictions_frame(self, model_name: str | None = None) -> pd.DataFrame:
        """Held-out test records with actual and predicted values."""
        pipe = self.pipelines[model_name or self.best_name]
        out = self.X_test.copy()
        out.insert(0, "Actual", self.y_test.values)
        out.insert(1, "Predicted", pipe.predict(self.X_test))
        if self.problem_type == "Classification" and hasattr(pipe, "predict_proba"):
            out.insert(2, "Confidence", pipe.predict_proba(self.X_test).max(axis=1).round(4))
        else:
            out.insert(2, "Error", (out["Predicted"] - out["Actual"]).round(4))
        return out.reset_index(drop=True)


def _cv_splitter(problem_type: str, y_train: pd.Series, folds: int, seed: int, notes: list[str]):
    if problem_type == "Classification":
        min_class = int(y_train.value_counts().min())
        if min_class >= 2:
            k = min(folds, min_class)
            if k < folds:
                notes.append(f"Cross-validation reduced to {k} folds because the smallest class has only {min_class} training rows.")
            return StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        notes.append("Smallest class has fewer than 2 training rows; using non-stratified K-fold.")
    k = min(folds, len(y_train) // 2)
    return KFold(n_splits=max(k, 2), shuffle=True, random_state=seed)


def _test_metrics(problem_type: str, pipe: Pipeline, X_test, y_test) -> dict:
    pred = pipe.predict(X_test)
    if problem_type == "Regression":
        mse = mean_squared_error(y_test, pred)
        return {"Test MAE": mean_absolute_error(y_test, pred), "Test MSE": mse,
                "Test RMSE": float(np.sqrt(mse)), "Test R²": r2_score(y_test, pred)}
    metrics = {
        "Test Accuracy": accuracy_score(y_test, pred),
        "Test Precision (w)": precision_score(y_test, pred, average="weighted", zero_division=0),
        "Test Recall (w)": recall_score(y_test, pred, average="weighted", zero_division=0),
        "Test F1 (w)": f1_score(y_test, pred, average="weighted", zero_division=0),
        "Test ROC-AUC": np.nan,
    }
    try:
        proba = pipe.predict_proba(X_test)
        classes = pipe.classes_
        if len(classes) == 2:
            metrics["Test ROC-AUC"] = roc_auc_score(y_test, proba[:, 1])
        else:
            metrics["Test ROC-AUC"] = roc_auc_score(y_test, proba, multi_class="ovr",
                                                    average="weighted", labels=classes)
    except Exception:
        pass  # e.g. a class missing from the test set
    return metrics


def overfit_label(gap: float) -> str:
    """Thresholds on the train-minus-validation gap (F1 or R² units)."""
    if pd.isna(gap):
        return "n/a"
    if gap > 0.10:
        return "High"
    if gap > 0.05:
        return "Moderate"
    return "Low"


def run_automl(prepared: PreparedData, problem_type: str, target: str, test_size: float = 0.2,
               seed: int = 42, cv_folds: int = 5, tune: bool = False, tune_iterations: int = 10,
               model_names: list[str] | None = None, balance_classes: bool = False,
               progress: Callable[[float, str], None] | None = None) -> AutoMLResult:
    """Train, cross-validate, optionally tune, and evaluate candidate models."""
    progress = progress or (lambda *_: None)
    notes = list(prepared.notes)
    X, y = prepared.X, prepared.y

    # 1. Hold-out split
    stratify = None
    if problem_type == "Classification":
        counts = y.value_counts()
        n_test = int(np.ceil(test_size * len(y)))
        if counts.min() >= 2 and n_test >= len(counts):
            stratify = y
        else:
            notes.append("Using a non-stratified split because some classes are too small to stratify.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=stratify)

    cv = _cv_splitter(problem_type, y_train, cv_folds, seed, notes)
    if problem_type == "Classification":
        scoring = {"f1": "f1_weighted", "accuracy": "accuracy"}
        primary_metric, refit_metric = "CV F1 (w) mean", "f1"
    else:
        scoring = {"rmse": "neg_root_mean_squared_error", "r2": "r2"}
        primary_metric, refit_metric = "CV RMSE mean", "rmse"

    all_models = get_models(problem_type, seed, balance_classes)
    chosen = model_names or list(all_models)
    if BASELINE not in chosen:
        chosen = [BASELINE] + chosen  # the baseline is always included for reference
    models = {k: v for k, v in all_models.items() if k in chosen}

    rows, fold_rows, pipelines, tuned_params, failures = [], [], {}, {}, {}
    for i, (name, estimator) in enumerate(models.items()):
        progress(i / len(models), f"Training {name}...")
        start = time.perf_counter()
        try:
            pipe = Pipeline([("preprocess", build_preprocessor(prepared.numeric, prepared.categorical)),
                             ("model", clone(estimator))])
            was_tuned = False
            if tune and name in PARAM_GRIDS:
                grid = PARAM_GRIDS[name]
                search = RandomizedSearchCV(pipe, grid, n_iter=min(tune_iterations, _grid_size(grid)),
                                            cv=cv, scoring=scoring[refit_metric], random_state=seed,
                                            n_jobs=-1, error_score=np.nan)
                search.fit(X_train, y_train)
                pipe = search.best_estimator_
                tuned_params[name] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
                was_tuned = True

            cvres = cross_validate(clone(pipe), X_train, y_train, cv=cv, scoring=scoring,
                                   return_train_score=True, n_jobs=None, error_score="raise")
            pipe.fit(X_train, y_train)
            elapsed = time.perf_counter() - start

            row = {"Model": name}
            if problem_type == "Classification":
                val, trn = cvres["test_f1"], cvres["train_f1"]
                row.update({"CV F1 (w) mean": val.mean(), "CV F1 (w) std": val.std(),
                            "CV Accuracy mean": cvres["test_accuracy"].mean(),
                            "Train F1 (w)": trn.mean()})
                gap = trn.mean() - val.mean()
                fold_vals = val
            else:
                val_rmse, val_r2, trn_r2 = -cvres["test_rmse"], cvres["test_r2"], cvres["train_r2"]
                row.update({"CV RMSE mean": val_rmse.mean(), "CV RMSE std": val_rmse.std(),
                            "CV R² mean": val_r2.mean(), "Train R²": trn_r2.mean()})
                gap = trn_r2.mean() - val_r2.mean()
                fold_vals = val_rmse
            row["Overfit gap"] = gap
            row["Overfitting"] = overfit_label(gap) if name != BASELINE else "n/a"
            row.update(_test_metrics(problem_type, pipe, X_test, y_test))
            row["Tuned"] = was_tuned
            row["Fit time (s)"] = elapsed
            rows.append(row)
            fold_rows += [{"Model": name, "Fold": f + 1, "Score": s} for f, s in enumerate(fold_vals)]
            pipelines[name] = pipe
        except Exception as exc:  # one failing model must not stop the others
            failures[name] = str(exc)

    progress(1.0, "Done")
    if not rows or all(r["Model"] == BASELINE for r in rows):
        raise RuntimeError(f"All models failed to train. Errors: {failures}")

    board = pd.DataFrame(rows)
    ascending = problem_type == "Regression"
    board = board.sort_values(primary_metric, ascending=ascending).reset_index(drop=True)
    board.insert(0, "Rank", range(1, len(board) + 1))

    candidates = board[board["Model"] != BASELINE]
    best_name = candidates.iloc[0]["Model"]
    base_score = board.loc[board["Model"] == BASELINE, primary_metric].iloc[0]
    best_score = candidates.iloc[0][primary_metric]
    beats = best_score < base_score if ascending else best_score > base_score
    if not beats:
        notes.append("No model beat the naive baseline. The features may carry little signal for this target.")

    return AutoMLResult(
        problem_type=problem_type, target=target, leaderboard=board,
        fold_scores=pd.DataFrame(fold_rows), pipelines=pipelines, best_name=best_name,
        primary_metric=primary_metric, X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test, tuned_params=tuned_params, failures=failures,
        notes=notes, beats_baseline=bool(beats),
        settings={"test_size": test_size, "seed": seed, "cv_folds": cv.get_n_splits(),
                  "tuning": tune, "tune_iterations": tune_iterations if tune else 0,
                  "balance_classes": balance_classes, "train_rows": len(X_train),
                  "test_rows": len(X_test), "features": list(X.columns),
                  "dropped_columns": prepared.dropped},
    )
