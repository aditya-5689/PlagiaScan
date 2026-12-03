"""Model evaluation, error analysis, corpus retrieval Recall@K, character-span metrics, and figures."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.features import ALL_FEATURE_COLUMNS
from src.models import get_model_score_vector


def evaluate_models_on_test(
    models: dict[str, Any],
    test_df: pd.DataFrame,
    feature_cols: Sequence[str] = ALL_FEATURE_COLUMNS,
    *,
    train_times: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate all trained models on untouched test data without fitting or tuning."""
    X_test = test_df[list(feature_cols)].to_numpy(dtype=np.float32)
    y_test = test_df["label"].to_numpy(dtype=int)

    comparison_rows: list[dict[str, Any]] = []
    per_model_details: dict[str, Any] = {}

    for model_name, model in models.items():
        t0 = time.perf_counter()
        y_pred = np.asarray(model.predict(X_test), dtype=int)
        y_score = get_model_score_vector(model, X_test)
        infer_time = time.perf_counter() - t0

        has_both_classes = len(np.unique(y_test)) >= 2
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_score)) if has_both_classes else float("nan")
        ap = float(average_precision_score(y_test, y_score)) if has_both_classes else float("nan")
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        cls_rep_dict = classification_report(y_test, y_pred, labels=[0, 1], output_dict=True, zero_division=0)
        cls_rep_text = classification_report(y_test, y_pred, labels=[0, 1], zero_division=0)

        row = {
            "model_name": model_name,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "roc_auc": roc_auc,
            "average_precision": ap,
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
            "train_time_sec": float(train_times.get(model_name, np.nan)) if train_times else float("nan"),
            "inference_time_sec": float(infer_time),
        }
        comparison_rows.append(row)
        per_model_details[model_name] = {
            "metrics": row,
            "confusion_matrix": cm.tolist(),
            "classification_report": cls_rep_dict,
            "classification_report_text": cls_rep_text,
            "y_pred": y_pred,
            "y_score": y_score,
        }

    comparison_df = pd.DataFrame(comparison_rows).sort_values(by="f1", ascending=False).reset_index(drop=True)
    return {
        "comparison_df": comparison_df,
        "per_model": per_model_details,
        "y_test": y_test,
        "X_test": X_test,
    }


def extract_feature_importance(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Extract tree feature importances, linear coefficients, or permutation importances."""
    est = model[-1] if hasattr(model, "__getitem__") and hasattr(model, "steps") else model
    importances: np.ndarray
    method: str

    if hasattr(est, "feature_importances_"):
        importances = np.asarray(est.feature_importances_, dtype=float)
        method = "gini_importance"
    elif hasattr(est, "coef_"):
        coef = np.asarray(est.coef_, dtype=float).ravel()
        importances = np.abs(coef)
        method = "abs_coefficient"
    else:
        perm = permutation_importance(model, X, y, n_repeats=10, random_state=seed, scoring="f1")
        importances = np.asarray(perm.importances_mean, dtype=float)
        method = "permutation_f1"

    return (
        pd.DataFrame(
            {
                "feature": list(feature_names),
                "importance": importances,
                "method": method,
            }
        )
        .sort_values(by="importance", ascending=False)
        .reset_index(drop=True)
    )


def evaluate_by_plagiarism_type(
    test_df: pd.DataFrame,
    y_pred: Sequence[int],
    y_score: Sequence[float],
) -> pd.DataFrame:
    """Break down classification performance by plagiarism_type and obfuscation category."""
    if "plagiarism_type" not in test_df.columns:
        return pd.DataFrame()

    df = test_df.reset_index(drop=True).copy()
    df["_pred"] = np.asarray(y_pred, dtype=int)
    df["_score"] = np.asarray(y_score, dtype=float)
    if "obfuscation" not in df.columns:
        df["obfuscation"] = "unknown"

    rows: list[dict[str, Any]] = []
    for (ptype, obf), grp in df.groupby(["plagiarism_type", "obfuscation"], dropna=False):
        yt = grp["label"].to_numpy(dtype=int)
        yp = grp["_pred"].to_numpy(dtype=int)
        rows.append(
            {
                "plagiarism_type": str(ptype),
                "obfuscation": str(obf),
                "count": int(len(grp)),
                "positive_count": int((yt == 1).sum()),
                "accuracy": float(accuracy_score(yt, yp)),
                "precision": float(precision_score(yt, yp, zero_division=0)),
                "recall": float(recall_score(yt, yp, zero_division=0)),
                "f1": float(f1_score(yt, yp, zero_division=0)),
                "mean_predicted_score": float(grp["_score"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(by="count", ascending=False).reset_index(drop=True)


def extract_misclassified_examples(
    test_df: pd.DataFrame,
    y_pred: Sequence[int],
    y_score: Sequence[float],
    *,
    limit: int = 10,
) -> pd.DataFrame:
    """Return false positives and false negatives with similarity scores and text previews."""
    df = test_df.reset_index(drop=True).copy()
    df["predicted_label"] = np.asarray(y_pred, dtype=int)
    df["predicted_score"] = np.asarray(y_score, dtype=float)
    df["error_type"] = np.where(
        (df["label"] == 0) & (df["predicted_label"] == 1),
        "False Positive",
        np.where((df["label"] == 1) & (df["predicted_label"] == 0), "False Negative", "Correct"),
    )
    err_df = df[df["error_type"] != "Correct"].copy()
    if err_df.empty:
        return err_df

    if "suspicious_text" in err_df.columns:
        err_df["suspicious_preview"] = err_df["suspicious_text"].astype(str).str.slice(0, 120)
    if "source_text" in err_df.columns:
        err_df["source_preview"] = err_df["source_text"].astype(str).str.slice(0, 120)

    cols = [
        c
        for c in [
            "pair_id",
            "error_type",
            "label",
            "predicted_label",
            "predicted_score",
            "plagiarism_type",
            "obfuscation",
            "word_tfidf_cosine",
            "jaccard_unigram",
            "semantic_cosine",
            "suspicious_preview",
            "source_preview",
        ]
        if c in err_df.columns
    ]
    return err_df[cols].head(limit).reset_index(drop=True)


def compute_recall_at_k(
    retrieved_per_query: Sequence[Sequence[str]],
    relevant_per_query: Sequence[set[str]],
    k_values: Sequence[int] = (1, 5, 10, 20),
) -> dict[str, float]:
    """Compute Recall@K over corpus retrieval queries having >= 1 relevant source document."""
    if len(retrieved_per_query) != len(relevant_per_query):
        raise ValueError("retrieved_per_query and relevant_per_query must have equal length.")

    results: dict[str, float] = {}
    for k in k_values:
        recalls: list[float] = []
        for ret, rel in zip(retrieved_per_query, relevant_per_query):
            if not rel:
                continue
            top_k = set(ret[:k])
            recalls.append(len(top_k & rel) / len(rel))
        results[f"recall@{k}"] = float(np.mean(recalls)) if recalls else 0.0
    return results


def merge_intervals(
    intervals: Sequence[tuple[int, int]],
    *,
    merge_gap: int = 0,
) -> list[tuple[int, int]]:
    """Merge overlapping or closely adjacent [start, end) character intervals."""
    valid = sorted((int(s), int(e)) for s, e in intervals if int(e) > int(s))
    if not valid:
        return []
    merged: list[tuple[int, int]] = [valid[0]]
    for start, end in valid[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e + merge_gap:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def _intervals_char_length(intervals: Sequence[tuple[int, int]]) -> int:
    return sum(max(0, e - s) for s, e in merge_intervals(intervals))


def _intervals_overlap_chars(
    a_intervals: Sequence[tuple[int, int]],
    b_intervals: Sequence[tuple[int, int]],
) -> int:
    a_merged = merge_intervals(a_intervals)
    b_merged = merge_intervals(b_intervals)
    overlap = 0
    i = j = 0
    while i < len(a_merged) and j < len(b_merged):
        a_s, a_e = a_merged[i]
        b_s, b_e = b_merged[j]
        lo, hi = max(a_s, b_s), min(a_e, b_e)
        if hi > lo:
            overlap += hi - lo
        if a_e < b_e:
            i += 1
        else:
            j += 1
    return overlap


def compute_character_span_prf1(
    predicted_spans: Sequence[tuple[int, int]],
    ground_truth_spans: Sequence[tuple[int, int]],
) -> dict[str, float]:
    """Compute character-level precision, recall, and F1 between predicted and PAN gold spans."""
    pred_chars = _intervals_char_length(predicted_spans)
    gold_chars = _intervals_char_length(ground_truth_spans)
    overlap_chars = _intervals_overlap_chars(predicted_spans, ground_truth_spans)

    precision = float(overlap_chars / pred_chars) if pred_chars > 0 else (1.0 if gold_chars == 0 else 0.0)
    recall = float(overlap_chars / gold_chars) if gold_chars > 0 else (1.0 if pred_chars == 0 else 0.0)
    f1 = float((2.0 * precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "char_tp": int(overlap_chars),
        "pred_chars": int(pred_chars),
        "gold_chars": int(gold_chars),
        "char_precision": precision,
        "char_recall": recall,
        "char_f1": f1,
    }


def generate_evaluation_figures(
    eval_output: dict[str, Any],
    *,
    figures_dir: str | Path | None = None,
    ablation_df: pd.DataFrame | None = None,
    feature_importance_df: pd.DataFrame | None = None,
    type_breakdown_df: pd.DataFrame | None = None,
    title_context: str = "",
    dpi: int = 150,
    show: bool = False,
) -> list[Path]:
    """Generate and optionally save all required evaluation and comparison figures."""
    comp_df: pd.DataFrame = eval_output["comparison_df"]
    per_model: dict[str, Any] = eval_output["per_model"]
    y_test: np.ndarray = eval_output["y_test"]
    suffix = f" ({title_context})" if title_context else ""

    saved_paths: list[Path] = []
    out_dir = Path(figures_dir) if figures_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    def _finish(fig: plt.Figure, filename: str) -> None:
        plt.tight_layout()
        if out_dir is not None:
            p = out_dir / filename
            fig.savefig(p, dpi=dpi, bbox_inches="tight")
            saved_paths.append(p)
        if show:
            plt.show()
        else:
            plt.close(fig)

    # 1. Accuracy comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    sns.barplot(data=comp_df, x="model_name", y="accuracy", ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_title(f"Model Accuracy{suffix}")
    ax.set_ylabel("Accuracy")
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom", fontsize=9)
    _finish(fig, "05_model_accuracy_comparison.png")

    # 2. Precision, Recall, and F1 comparison
    melted = comp_df.melt(id_vars=["model_name"], value_vars=["precision", "recall", "f1"], var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    sns.barplot(data=melted, x="model_name", y="score", hue="metric", ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_title(f"Precision, Recall & F1-Score{suffix}")
    ax.set_ylabel("Score")
    _finish(fig, "05_precision_recall_f1_comparison.png")

    # 3. Confusion matrices grid
    n_models = len(per_model)
    ncols = 2
    nrows = int(np.ceil(n_models / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(8.5, 3.4 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, (m_name, details) in enumerate(per_model.items()):
        cm = np.array(details["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
            ax=axes_flat[idx],
        )
        axes_flat[idx].set_title(f"{m_name} (F1={details['metrics']['f1']:.3f})")
    for j in range(n_models, len(axes_flat)):
        axes_flat[j].axis("off")
    fig.suptitle(f"Confusion Matrices{suffix}", y=1.02)
    _finish(fig, "05_confusion_matrices.png")

    # 4. ROC curves & Precision-Recall curves
    if len(np.unique(y_test)) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
        for m_name, details in per_model.items():
            ys = details["y_score"]
            fpr, tpr, _ = roc_curve(y_test, ys)
            auc_val = details["metrics"]["roc_auc"]
            axes[0].plot(fpr, tpr, label=f"{m_name} (AUC={auc_val:.3f})", linewidth=2)

            prec_arr, rec_arr, _ = precision_recall_curve(y_test, ys)
            ap_val = details["metrics"]["average_precision"]
            axes[1].plot(rec_arr, prec_arr, label=f"{m_name} (AP={ap_val:.3f})", linewidth=2)

        axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
        axes[0].set_title(f"ROC Curves{suffix}")
        axes[0].set_xlabel("False Positive Rate")
        axes[0].set_ylabel("True Positive Rate")
        axes[0].legend(loc="lower right")

        axes[1].set_title(f"Precision-Recall Curves{suffix}")
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].legend(loc="lower left")
        _finish(fig, "05_roc_and_pr_curves.png")

    # 5. Feature importance
    if feature_importance_df is not None and not feature_importance_df.empty:
        fig, ax = plt.subplots(figsize=(8.0, 4.0))
        sns.barplot(data=feature_importance_df, x="importance", y="feature", ax=ax)
        method_lbl = feature_importance_df["method"].iloc[0]
        ax.set_title(f"Feature Importance ({method_lbl}){suffix}")
        ax.set_xlabel("Importance")
        _finish(fig, "05_feature_importance.png")

    # 6. Lexical vs Semantic vs Combined comparison
    if ablation_df is not None and not ablation_df.empty:
        fig, ax = plt.subplots(figsize=(8.0, 4.0))
        sns.barplot(
            data=ablation_df,
            x="model_name",
            y="val_f1",
            hue="feature_set",
            hue_order=["lexical", "semantic", "combined"],
            ax=ax,
        )
        ax.set_ylim(0, 1.08)
        ax.set_title(f"Lexical vs. Semantic vs. Combined{suffix}")
        ax.set_ylabel("F1-Score")
        _finish(fig, "05_lexical_vs_semantic_ablation.png")

    # 7. Performance by positive plagiarism type
    if type_breakdown_df is not None and not type_breakdown_df.empty:
        tb = type_breakdown_df[type_breakdown_df["positive_count"] > 0].copy()
        if not tb.empty:
            tb["category"] = tb["plagiarism_type"] + " (" + tb["obfuscation"] + ")"
            fig, ax = plt.subplots(figsize=(7.5, 3.8))
            sns.barplot(data=tb, x="category", y="recall", ax=ax)
            ax.set_ylim(0, 1.08)
            ax.set_title(f"Recall by Plagiarism Category{suffix}")
            ax.set_ylabel("Recall")
            ax.tick_params(axis="x", rotation=10)
            _finish(fig, "05_performance_by_plagiarism_type.png")

    return saved_paths


def save_evaluation_outputs(
    eval_output: dict[str, Any],
    results_dir: str | Path,
    *,
    retrieval_metrics: dict[str, float] | None = None,
    span_metrics: dict[str, float] | None = None,
    type_breakdown_df: pd.DataFrame | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Save official evaluation CSV and JSON files under results/."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    comp_path = out_dir / "model_comparison.csv"
    eval_output["comparison_df"].to_csv(comp_path, index=False)

    payload: dict[str, Any] = {
        "pair_classification": {
            m_name: {
                "metrics": details["metrics"],
                "confusion_matrix": details["confusion_matrix"],
                "classification_report": details["classification_report"],
            }
            for m_name, details in eval_output["per_model"].items()
        },
        "corpus_retrieval_metrics": retrieval_metrics or {},
        "passage_character_span_metrics": span_metrics or {},
        "performance_by_plagiarism_type": type_breakdown_df.to_dict("records")
        if type_breakdown_df is not None and not type_breakdown_df.empty
        else [],
        "metadata": extra_metadata or {},
    }
    json_path = out_dir / "evaluation_metrics.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"model_comparison_csv": comp_path, "evaluation_metrics_json": json_path}
