"""Tests for supervised ML training, baseline comparison, ablation study, and model persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.features import ALL_FEATURE_COLUMNS, LexicalTfidfPairExtractor
from src.models import (
    CosineThresholdClassifier,
    load_trained_model_bundle,
    run_ablation_experiments,
    save_trained_artifacts,
)


def _make_synthetic_feature_split(n_per_class: int, seed: int, split_name: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for label in (0, 1):
        for i in range(n_per_class):
            if label == 1:
                lex_base = float(rng.uniform(0.55, 0.98))
                sem = float(rng.uniform(0.68, 0.99))
            else:
                lex_base = float(rng.uniform(0.0, 0.30))
                sem = float(rng.uniform(-0.05, 0.40))
            rows.append(
                {
                    "pair_id": f"{split_name}_{label}_{i}",
                    "suspicious_document_id": f"{split_name}_susp_{label}_{i // 2}",
                    "word_tfidf_cosine": np.clip(lex_base + rng.normal(0, 0.05), 0.0, 1.0),
                    "char_tfidf_cosine": np.clip(lex_base + 0.05 + rng.normal(0, 0.05), 0.0, 1.0),
                    "jaccard_unigram": np.clip(lex_base + rng.normal(0, 0.06), 0.0, 1.0),
                    "jaccard_bigram": np.clip(lex_base * 0.8 + rng.normal(0, 0.06), 0.0, 1.0),
                    "dice_similarity": np.clip(lex_base + 0.08 + rng.normal(0, 0.05), 0.0, 1.0),
                    "normalized_levenshtein": np.clip(lex_base * 0.9 + rng.normal(0, 0.06), 0.0, 1.0),
                    "token_containment": np.clip(lex_base + 0.12 + rng.normal(0, 0.05), 0.0, 1.0),
                    "length_ratio": float(rng.uniform(0.65, 1.0) if label == 1 else rng.uniform(0.35, 0.95)),
                    "semantic_cosine": sem,
                    "label": label,
                    "split": split_name,
                }
            )
    return pd.DataFrame(rows)


def test_cosine_threshold_baseline() -> None:
    X = np.array([[0.1], [0.2], [0.6], [0.9]], dtype=np.float32)
    y = np.array([0, 0, 1, 1])
    clf = CosineThresholdClassifier(threshold=0.4).fit(X, y)
    assert clf.predict(X).tolist() == [0, 0, 1, 1]
    proba = clf.predict_proba(X)
    assert proba.shape == (4, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_ablation_training_selection_and_model_bundle_persistence(tmp_path: Path) -> None:
    train_df = _make_synthetic_feature_split(30, seed=10, split_name="train")
    val_df = _make_synthetic_feature_split(12, seed=20, split_name="val")

    fast_cfg = {
        "models": {
            "cv_folds": 3,
            "baseline_tfidf_threshold": {"thresholds": [0.2, 0.35, 0.5]},
            "logistic_regression": {"C_grid": [0.5, 2.0], "class_weight": ["balanced"], "max_iter": 500},
            "random_forest": {"n_estimators_grid": [30], "max_depth_grid": [4, None], "min_samples_leaf_grid": [1]},
            "svm": {"C_grid": [1.0], "rbf_max_train_samples": 500},
        }
    }

    exp = run_ablation_experiments(train_df, val_df, config=fast_cfg, seed=42, use_group_cv=True)
    ab_df = exp["ablation_results_df"]
    assert set(ab_df["feature_set"].unique()) == {"lexical", "semantic", "combined"}
    assert set(ab_df["model_name"].unique()) == {"tfidf_threshold", "logistic_regression", "random_forest", "svm"}
    assert len(ab_df) == 12
    assert exp["best_overall"]["val_f1"] >= 0.9

    # Fit dummy TF-IDF extractor to verify full bundle save/load
    tfidf = LexicalTfidfPairExtractor(word_min_df=1, char_min_df=1).fit(["sample training sentence", "another document"])
    from src.features import FeaturePipeline

    fpipe = FeaturePipeline(tfidf_extractor=tfidf)
    saved = save_trained_artifacts(exp, tmp_path / "models", feature_pipeline=fpipe, dataset_provenance={"source": "unit_test"})
    assert saved["best_model"].is_file()
    assert saved["training_metadata"].is_file()

    bundle = load_trained_model_bundle(tmp_path / "models")
    assert bundle["metadata"]["selection_metric"] == "validation_f1"
    assert set(bundle["combined_models"].keys()) == {"tfidf_threshold", "logistic_regression", "random_forest", "svm"}
    preds = bundle["best_combined_model"].predict(val_df[ALL_FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    assert preds.shape == (len(val_df),)
