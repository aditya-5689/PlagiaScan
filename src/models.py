"""Supervised ML models, cosine threshold baseline, hyperparameter tuning, ablation study, and persistence."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from src.features import (
    ALL_FEATURE_COLUMNS,
    LEXICAL_FEATURE_COLUMNS,
    SEMANTIC_FEATURE_COLUMNS,
)


FEATURE_SET_MAP: dict[str, list[str]] = {
    "lexical": list(LEXICAL_FEATURE_COLUMNS),
    "semantic": list(SEMANTIC_FEATURE_COLUMNS),
    "combined": list(ALL_FEATURE_COLUMNS),
}


class CosineThresholdClassifier(BaseEstimator, ClassifierMixin):
    """Simple threshold baseline classifier over a single similarity feature column."""

    def __init__(self, threshold: float = 0.25, feature_index: int = 0) -> None:
        self.threshold = float(threshold)
        self.feature_index = int(feature_index)
        self.classes_ = np.array([0, 1], dtype=int)

    def fit(self, X: np.ndarray | pd.DataFrame, y: Sequence[int]) -> "CosineThresholdClassifier":
        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y_arr)
        if len(self.classes_) < 2:
            self.classes_ = np.array([0, 1], dtype=int)
        return self

    def _extract_scores(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            return np.clip(arr, 0.0, 1.0)
        return np.clip(arr[:, self.feature_index], 0.0, 1.0)

    def decision_function(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        return self._extract_scores(X) - self.threshold

    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        scores = self._extract_scores(X)
        return np.column_stack([1.0 - scores, scores])

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        scores = self._extract_scores(X)
        return (scores >= self.threshold).astype(int)


def compute_binary_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Sequence[float] | None = None,
) -> dict[str, float]:
    """Compute standard binary classification metrics safely on edge-case splits."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, zero_division=0)),
        "recall": float(recall_score(yt, yp, zero_division=0)),
        "f1": float(f1_score(yt, yp, zero_division=0)),
    }
    if y_score is not None and len(np.unique(yt)) >= 2:
        ys = np.asarray(y_score, dtype=float)
        metrics["roc_auc"] = float(roc_auc_score(yt, ys))
        metrics["average_precision"] = float(average_precision_score(yt, ys))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["average_precision"] = float("nan")
    return metrics


def get_model_score_vector(model: Any, X: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Return probability of positive class or normalized decision score."""
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X), dtype=float)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(X), dtype=float)
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
    return np.asarray(model.predict(X), dtype=float)


def _select_best_candidate(
    candidates: list[tuple[dict[str, Any], Any, float]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    groups_train: np.ndarray | None = None,
    cv_folds: int = 3,
    use_group_cv: bool = False,
) -> tuple[Any, dict[str, Any], float, dict[str, float]]:
    """Evaluate candidate configs via group-CV or validation split, keeping test untouched."""
    best_model = None
    best_params: dict[str, Any] = {}
    best_score = -1.0
    best_train_time = 0.0
    best_val_metrics: dict[str, float] = {}

    can_group_cv = (
        use_group_cv
        and groups_train is not None
        and len(np.unique(groups_train)) >= cv_folds
        and len(np.unique(y_train)) >= 2
    )

    for params, estimator_factory in candidates:
        cv_f1 = None
        if can_group_cv:
            try:
                splitter = StratifiedGroupKFold(n_splits=cv_folds)
                fold_f1s: list[float] = []
                for tr_idx, va_idx in splitter.split(X_train, y_train, groups_train):
                    if len(np.unique(y_train[tr_idx])) < 2 or len(np.unique(y_train[va_idx])) < 2:
                        continue
                    est = estimator_factory()
                    est.fit(X_train[tr_idx], y_train[tr_idx])
                    pred_cv = est.predict(X_train[va_idx])
                    fold_f1s.append(float(f1_score(y_train[va_idx], pred_cv, zero_division=0)))
                if fold_f1s:
                    cv_f1 = float(np.mean(fold_f1s))
            except Exception:
                cv_f1 = None

        t0 = time.perf_counter()
        model = estimator_factory()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        val_pred = model.predict(X_val)
        val_score = get_model_score_vector(model, X_val)
        val_metrics = compute_binary_metrics(y_val, val_pred, val_score)

        selection_score = cv_f1 if cv_f1 is not None else val_metrics["f1"]
        # Tie-break smoothly on validation F1 and average precision
        tie_key = (
            round(selection_score, 6),
            round(val_metrics["f1"], 6),
            round(0.0 if np.isnan(val_metrics["average_precision"]) else val_metrics["average_precision"], 6),
        )
        best_tie_key = (
            round(best_score, 6),
            round(best_val_metrics.get("f1", -1.0), 6),
            round(0.0 if np.isnan(best_val_metrics.get("average_precision", 0.0)) else best_val_metrics.get("average_precision", 0.0), 6),
        )
        if best_model is None or tie_key > best_tie_key:
            best_model = model
            best_params = dict(params)
            best_score = selection_score
            best_train_time = train_time
            best_val_metrics = val_metrics

    assert best_model is not None
    return best_model, best_params, float(best_train_time), best_val_metrics


def _build_svm_factory(
    *,
    variant: str,
    C: float,
    seed: int,
    n_train_samples: int,
) -> Any:
    def _factory() -> Pipeline:
        cv_splits = min(3, max(2, n_train_samples // 6))
        if variant == "rbf":
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            SVC(kernel="rbf", C=C, random_state=seed),
                            cv=cv_splits,
                            ensemble=False,
                        ),
                    ),
                ]
            )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=C, random_state=seed, max_iter=5000, dual="auto"),
                        cv=cv_splits,
                        ensemble=False,
                    ),
                ),
            ]
        )

    return _factory


def train_and_tune_models_for_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    feature_set_name: str,
    config: dict[str, Any] | None = None,
    seed: int = 42,
    use_group_cv: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train and tune Baseline, Logistic Regression, Random Forest, and SVM on one feature set."""
    cfg_models = (config or {}).get("models", {})
    cv_folds = int(cfg_models.get("cv_folds", 3))
    thresholds = cfg_models.get("baseline_tfidf_threshold", {}).get(
        "thresholds", [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    )
    lr_cfg = cfg_models.get("logistic_regression", {})
    rf_cfg = cfg_models.get("random_forest", {})
    svm_cfg = cfg_models.get("svm", {})

    X_train = train_df[list(feature_cols)].to_numpy(dtype=np.float32)
    y_train = train_df["label"].to_numpy(dtype=int)
    X_val = val_df[list(feature_cols)].to_numpy(dtype=np.float32)
    y_val = val_df["label"].to_numpy(dtype=int)

    groups_train = (
        train_df["suspicious_document_id"].to_numpy()
        if "suspicious_document_id" in train_df.columns
        else None
    )

    fitted_models: dict[str, Any] = {}
    records: list[dict[str, Any]] = []

    # 1. Cosine Threshold Baseline (on word_tfidf_cosine if present, else first feature e.g. semantic_cosine)
    target_col = "word_tfidf_cosine" if "word_tfidf_cosine" in feature_cols else feature_cols[0]
    feat_idx = list(feature_cols).index(target_col)
    base_candidates = [
        ({"threshold": float(thr), "baseline_feature": target_col}, lambda t=float(thr): CosineThresholdClassifier(threshold=t, feature_index=feat_idx))
        for thr in thresholds
    ]
    b_mod, b_params, b_time, b_metrics = _select_best_candidate(
        base_candidates, X_train, y_train, X_val, y_val, use_group_cv=False
    )
    fitted_models["tfidf_threshold"] = b_mod
    records.append(
        {
            "feature_set": feature_set_name,
            "model_name": "tfidf_threshold",
            "n_features": len(feature_cols),
            "best_params": json.dumps(b_params),
            "train_time_sec": round(b_time, 4),
            **{f"val_{k}": v for k, v in b_metrics.items()},
        }
    )

    # 2. Logistic Regression
    lr_c_grid = lr_cfg.get("C_grid", [0.1, 1.0, 10.0])
    lr_cw_grid = lr_cfg.get("class_weight", ["balanced", None])
    lr_max_iter = int(lr_cfg.get("max_iter", 1000))
    lr_candidates = [
        (
            {"C": float(c), "class_weight": cw},
            lambda c_val=float(c), cw_val=cw: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=c_val, class_weight=cw_val, max_iter=lr_max_iter, random_state=seed)),
                ]
            ),
        )
        for c in lr_c_grid
        for cw in lr_cw_grid
    ]
    lr_mod, lr_params, lr_time, lr_metrics = _select_best_candidate(
        lr_candidates, X_train, y_train, X_val, y_val, groups_train=groups_train, cv_folds=cv_folds, use_group_cv=use_group_cv
    )
    fitted_models["logistic_regression"] = lr_mod
    records.append(
        {
            "feature_set": feature_set_name,
            "model_name": "logistic_regression",
            "n_features": len(feature_cols),
            "best_params": json.dumps(lr_params),
            "train_time_sec": round(lr_time, 4),
            **{f"val_{k}": v for k, v in lr_metrics.items()},
        }
    )

    # 3. Random Forest Classifier
    rf_n_est = rf_cfg.get("n_estimators_grid", [100, 200])
    rf_depths = rf_cfg.get("max_depth_grid", [8, 16, None])
    rf_leaves = rf_cfg.get("min_samples_leaf_grid", [1, 3])
    rf_n_jobs = 1 if len(X_train) < 5000 else 2
    rf_candidates = [
        (
            {"n_estimators": int(ne), "max_depth": md, "min_samples_leaf": int(msl)},
            lambda ne_val=int(ne), md_val=md, msl_val=int(msl): RandomForestClassifier(
                n_estimators=ne_val,
                max_depth=md_val,
                min_samples_leaf=msl_val,
                random_state=seed,
                n_jobs=rf_n_jobs,
            ),
        )
        for ne in rf_n_est
        for md in rf_depths
        for msl in rf_leaves
    ]
    rf_mod, rf_params, rf_time, rf_metrics = _select_best_candidate(
        rf_candidates, X_train, y_train, X_val, y_val, groups_train=groups_train, cv_folds=cv_folds, use_group_cv=use_group_cv
    )
    fitted_models["random_forest"] = rf_mod
    records.append(
        {
            "feature_set": feature_set_name,
            "model_name": "random_forest",
            "n_features": len(feature_cols),
            "best_params": json.dumps(rf_params),
            "train_time_sec": round(rf_time, 4),
            **{f"val_{k}": v for k, v in rf_metrics.items()},
        }
    )

    # 4. Support Vector Machine (RBF when dataset fits budget; calibrated LinearSVC always available)
    svm_c_grid = svm_cfg.get("C_grid", [0.1, 1.0, 10.0])
    rbf_limit = int(svm_cfg.get("rbf_max_train_samples", 5000))
    svm_variants = ["linear", "rbf"] if len(X_train) <= rbf_limit else ["linear"]
    svm_candidates = [
        (
            {"variant": var, "C": float(c)},
            _build_svm_factory(variant=var, C=float(c), seed=seed, n_train_samples=len(X_train)),
        )
        for var in svm_variants
        for c in svm_c_grid
    ]
    svm_mod, svm_params, svm_time, svm_metrics = _select_best_candidate(
        svm_candidates, X_train, y_train, X_val, y_val, groups_train=groups_train, cv_folds=cv_folds, use_group_cv=use_group_cv
    )
    fitted_models["svm"] = svm_mod
    records.append(
        {
            "feature_set": feature_set_name,
            "model_name": "svm",
            "n_features": len(feature_cols),
            "best_params": json.dumps(svm_params),
            "train_time_sec": round(svm_time, 4),
            **{f"val_{k}": v for k, v in svm_metrics.items()},
        }
    )

    return fitted_models, pd.DataFrame(records)


def run_ablation_experiments(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    config: dict[str, Any] | None = None,
    seed: int = 42,
    use_group_cv: bool = False,
) -> dict[str, Any]:
    """Train all models across lexical-only, semantic-only, and combined feature sets.

    Selects the best model strictly by validation F1-score.
    """
    all_models: dict[str, dict[str, Any]] = {}
    all_frames: list[pd.DataFrame] = []

    for fset_name, cols in FEATURE_SET_MAP.items():
        models_map, res_df = train_and_tune_models_for_features(
            train_df,
            val_df,
            cols,
            feature_set_name=fset_name,
            config=config,
            seed=seed,
            use_group_cv=use_group_cv,
        )
        all_models[fset_name] = models_map
        all_frames.append(res_df)

    ablation_df = pd.concat(all_frames, ignore_index=True)

    # Select best supervised model (or overall model) strictly via validation F1-score, tie-broken by AP & recall
    ablation_sorted = ablation_df.sort_values(
        by=["val_f1", "val_average_precision", "val_recall", "val_precision"],
        ascending=False,
    ).reset_index(drop=True)
    best_row = ablation_sorted.iloc[0].to_dict()

    # Best combined-feature model (used by detection engine requiring all 9 metrics cleanly)
    combined_sorted = (
        ablation_df[ablation_df["feature_set"] == "combined"]
        .sort_values(by=["val_f1", "val_average_precision", "val_recall"], ascending=False)
        .reset_index(drop=True)
    )
    best_combined_row = combined_sorted.iloc[0].to_dict()

    return {
        "models_by_feature_set": all_models,
        "ablation_results_df": ablation_df,
        "best_overall": best_row,
        "best_combined": best_combined_row,
    }


def save_trained_artifacts(
    experiment_output: dict[str, Any],
    models_dir: str | Path,
    *,
    feature_pipeline: Any | None = None,
    dataset_provenance: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Persist trained models, vectorizers, schema, thresholds, and metadata via Joblib and JSON."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    if feature_pipeline is not None:
        feat_paths = feature_pipeline.save_artifacts(out_dir)
        saved.update(feat_paths)

    ablation_df: pd.DataFrame = experiment_output["ablation_results_df"]
    ablation_csv = out_dir / "validation_ablation_results.csv"
    ablation_df.to_csv(ablation_csv, index=False)
    saved["ablation_results_csv"] = ablation_csv

    # Save all combined-feature models so Phase 6 can evaluate every model on untouched test split
    combined_models: dict[str, Any] = experiment_output["models_by_feature_set"]["combined"]
    for model_name, estimator in combined_models.items():
        m_path = out_dir / f"model_{model_name}.joblib"
        joblib.dump(estimator, m_path)
        saved[f"model_{model_name}"] = m_path

    # Save overall best model and best combined model
    best_ov = experiment_output["best_overall"]
    best_comb = experiment_output["best_combined"]
    best_estimator = experiment_output["models_by_feature_set"][best_ov["feature_set"]][best_ov["model_name"]]
    best_combined_estimator = combined_models[best_comb["model_name"]]

    best_path = out_dir / "best_model.joblib"
    joblib.dump(best_estimator, best_path)
    saved["best_model"] = best_path

    best_combined_path = out_dir / "best_combined_model.joblib"
    joblib.dump(best_combined_estimator, best_combined_path)
    saved["best_combined_model"] = best_combined_path

    baseline_row = ablation_df[
        (ablation_df["feature_set"] == "combined") & (ablation_df["model_name"] == "tfidf_threshold")
    ].iloc[0]

    metadata = {
        "selection_metric": "validation_f1",
        "best_overall": {
            "feature_set": best_ov["feature_set"],
            "model_name": best_ov["model_name"],
            "feature_columns": FEATURE_SET_MAP[best_ov["feature_set"]],
            "best_params": json.loads(best_ov["best_params"]),
            "val_f1": float(best_ov["val_f1"]),
            "val_precision": float(best_ov["val_precision"]),
            "val_recall": float(best_ov["val_recall"]),
            "val_accuracy": float(best_ov["val_accuracy"]),
        },
        "best_combined": {
            "feature_set": "combined",
            "model_name": best_comb["model_name"],
            "feature_columns": FEATURE_SET_MAP["combined"],
            "best_params": json.loads(best_comb["best_params"]),
            "val_f1": float(best_comb["val_f1"]),
            "val_precision": float(best_comb["val_precision"]),
            "val_recall": float(best_comb["val_recall"]),
            "val_accuracy": float(best_comb["val_accuracy"]),
        },
        "baseline_tfidf_threshold": json.loads(baseline_row["best_params"]),
        "saved_combined_models": list(combined_models.keys()),
        "dataset_provenance": dataset_provenance or {},
    }
    meta_path = out_dir / "training_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    saved["training_metadata"] = meta_path
    return saved


def load_trained_model_bundle(models_dir: str | Path) -> dict[str, Any]:
    """Load saved best model, comparison models, feature extractors, and metadata."""
    in_dir = Path(models_dir)
    meta_path = in_dir / "training_metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Trained model metadata not found at {meta_path}. Run Notebook 04 on real data first."
        )

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    schema_path = in_dir / "feature_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8")) if schema_path.is_file() else {}
    tfidf_path = in_dir / "tfidf_extractors.joblib"
    tfidf_extractor = joblib.load(tfidf_path) if tfidf_path.is_file() else None

    combined_models: dict[str, Any] = {}
    for m_name in metadata.get("saved_combined_models", []):
        mp = in_dir / f"model_{m_name}.joblib"
        if mp.is_file():
            combined_models[m_name] = joblib.load(mp)

    return {
        "metadata": metadata,
        "feature_schema": schema,
        "tfidf_extractor": tfidf_extractor,
        "best_model": joblib.load(in_dir / "best_model.joblib"),
        "best_combined_model": joblib.load(in_dir / "best_combined_model.joblib"),
        "combined_models": combined_models,
    }
