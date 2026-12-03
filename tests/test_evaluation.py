"""Tests for model evaluation metrics, error analysis, Recall@K, character spans, and figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.evaluation import (
    compute_character_span_prf1,
    compute_recall_at_k,
    evaluate_by_plagiarism_type,
    evaluate_models_on_test,
    extract_feature_importance,
    extract_misclassified_examples,
    generate_evaluation_figures,
    merge_intervals,
    save_evaluation_outputs,
)
from src.features import ALL_FEATURE_COLUMNS


def test_interval_merging_and_character_span_metrics() -> None:
    merged = merge_intervals([(10, 50), (30, 80), (100, 120)], merge_gap=0)
    assert merged == [(10, 80), (100, 120)]

    # Gap merging
    assert merge_intervals([(10, 50), (55, 80)], merge_gap=10) == [(10, 80)]

    # Predicted [0, 60) vs Gold [20, 100) -> overlap = 40, pred = 60, gold = 80
    span_res = compute_character_span_prf1([(0, 60)], [(20, 100)])
    assert span_res["char_tp"] == 40
    assert span_res["char_precision"] == pytest.approx(40 / 60)
    assert span_res["char_recall"] == pytest.approx(40 / 80)


def test_recall_at_k() -> None:
    retrieved = [
        ["doc_a", "doc_b", "doc_c", "doc_d", "doc_e"],
        ["doc_x", "doc_y", "doc_z", "doc_w", "doc_k"],
    ]
    relevant = [{"doc_b"}, {"doc_k"}]
    rk = compute_recall_at_k(retrieved, relevant, k_values=(1, 2, 5))
    assert rk["recall@1"] == pytest.approx(0.0)
    assert rk["recall@2"] == pytest.approx(0.5)
    assert rk["recall@5"] == pytest.approx(1.0)


def test_model_evaluation_error_analysis_and_figures(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    rows = []
    for i in range(40):
        lbl = 1 if i < 20 else 0
        val = 0.78 if lbl == 1 else 0.15
        row = {col: float(np.clip(val + rng.normal(0, 0.12), 0.0, 1.0)) for col in ALL_FEATURE_COLUMNS}
        row.update(
            {
                "pair_id": f"p_{i}",
                "suspicious_text": f"Sample suspicious text {i}",
                "source_text": f"Sample source text {i}",
                "plagiarism_type": "artificial" if lbl == 1 else "none",
                "obfuscation": "low" if lbl == 1 else "none",
                "label": lbl,
            }
        )
        rows.append(row)
    df = pd.DataFrame(rows)
    X = df[ALL_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=int)

    lr = LogisticRegression(random_state=42).fit(X[:20], y[:20]) if False else LogisticRegression(random_state=42).fit(X, y)
    rf = RandomForestClassifier(n_estimators=20, random_state=42).fit(X, y)
    # Introduce deliberate imperfect model via shuffled subset so misclassifications exist
    weak_lr = LogisticRegression(C=0.01, random_state=42).fit(X[::2], y[::2])

    eval_out = evaluate_models_on_test(
        {"logistic_regression": weak_lr, "random_forest": rf},
        df,
        train_times={"logistic_regression": 0.01, "random_forest": 0.05},
    )
    assert len(eval_out["comparison_df"]) == 2
    assert "roc_auc" in eval_out["comparison_df"].columns

    imp_df = extract_feature_importance(rf, X, y, ALL_FEATURE_COLUMNS)
    assert len(imp_df) == len(ALL_FEATURE_COLUMNS)

    preds = eval_out["per_model"]["logistic_regression"]["y_pred"]
    scores = eval_out["per_model"]["logistic_regression"]["y_score"]
    tb_df = evaluate_by_plagiarism_type(df, preds, scores)
    assert not tb_df.empty
    _ = extract_misclassified_examples(df, preds, scores, limit=5)

    figs = generate_evaluation_figures(
        eval_out,
        figures_dir=tmp_path / "figs",
        feature_importance_df=imp_df,
        type_breakdown_df=tb_df,
        show=False,
    )
    assert len(figs) >= 5
    for p in figs:
        assert p.is_file()

    saved = save_evaluation_outputs(
        eval_out,
        tmp_path / "results",
        retrieval_metrics={"recall@5": 0.9},
        span_metrics={"char_precision": 0.85, "char_recall": 0.80},
        type_breakdown_df=tb_df,
    )
    assert saved["model_comparison_csv"].is_file()
    assert saved["evaluation_metrics_json"].is_file()
