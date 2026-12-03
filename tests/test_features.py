"""Tests for all 9 similarity features, edge cases, MiniLM caching, and feature consistency."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import (
    ALL_FEATURE_COLUMNS,
    FeaturePipeline,
    LexicalTfidfPairExtractor,
    SemanticEmbedder,
    compute_pairwise_lexical_metrics,
    safe_cosine_from_vectors,
)


def test_similarity_metrics_edge_cases_empty_identical_unrelated() -> None:
    # Empty strings
    empty_res = compute_pairwise_lexical_metrics("", "")
    assert all(v == 0.0 for v in empty_res.values())
    one_empty = compute_pairwise_lexical_metrics("non empty essay sentence", "")
    assert all(v == 0.0 for v in one_empty.values())

    # Identical texts (multi-word and single-word)
    ident_multi = compute_pairwise_lexical_metrics(
        "Machine learning models detect textual overlap effectively.",
        "Machine learning models detect textual overlap effectively.",
    )
    assert all(v == pytest.approx(1.0) for v in ident_multi.values())

    ident_single = compute_pairwise_lexical_metrics("plagiarism", "plagiarism")
    assert ident_single["jaccard_unigram"] == pytest.approx(1.0)
    assert ident_single["jaccard_bigram"] == pytest.approx(1.0)
    assert ident_single["dice_similarity"] == pytest.approx(1.0)

    # Unrelated texts
    unrel = compute_pairwise_lexical_metrics(
        "Quantum electrodynamics describes subatomic photon interactions.",
        "Tropical rainforest ecosystems sustain diverse amphibian species.",
    )
    assert unrel["jaccard_unigram"] == 0.0
    assert unrel["jaccard_bigram"] == 0.0
    assert unrel["dice_similarity"] == 0.0
    assert unrel["token_containment"] == 0.0
    assert 0.0 <= unrel["normalized_levenshtein"] < 0.5
    assert 0.0 < unrel["length_ratio"] <= 1.0

    # Zero vector cosine guard
    assert safe_cosine_from_vectors(np.zeros(10), np.ones(10)) == 0.0
    assert safe_cosine_from_vectors(np.zeros(10), np.zeros(10)) == 0.0


def test_tfidf_sparse_pair_cosines_and_persistence(tmp_path: Path) -> None:
    corpus = [
        "Deep learning optimizes neural architectures over labeled corpora.",
        "Support vector machines maximize decision boundaries in feature space.",
        "Botanical surveys classify alpine flowers across high mountain ridges.",
    ]
    extractor = LexicalTfidfPairExtractor(word_min_df=1, char_min_df=1).fit(corpus)
    w_cos, c_cos = extractor.transform_pair_cosines(
        [
            "Deep learning optimizes neural architectures over labeled corpora.",
            "",
            "Deep learning optimizes neural architectures.",
        ],
        [
            "Deep learning optimizes neural architectures over labeled corpora.",
            "Some non empty text.",
            "Botanical surveys classify alpine flowers across high mountain ridges.",
        ],
    )
    assert w_cos[0] == pytest.approx(1.0, abs=1e-5)
    assert c_cos[0] == pytest.approx(1.0, abs=1e-5)
    assert w_cos[1] == 0.0
    assert c_cos[1] == 0.0
    assert w_cos[2] < 0.3

    save_path = tmp_path / "tfidf.joblib"
    extractor.save(save_path)
    reloaded = LexicalTfidfPairExtractor.load(save_path)
    w2, c2 = reloaded.transform_pair_cosines(["Deep learning optimizes"], ["Deep learning optimizes"])
    assert w2[0] == pytest.approx(1.0, abs=1e-5)
    assert c2[0] == pytest.approx(1.0, abs=1e-5)


def test_semantic_embedder_long_text_caching_and_feature_pipeline(tmp_path: Path) -> None:
    embedder = SemanticEmbedder(
        segment_max_words=20,
        segment_overlap_words=5,
        cache_dir=tmp_path / "emb_cache",
        cache_enabled=True,
    )
    # Build >20 word text to exercise multi-chunk pooling
    long_text = " ".join(["machine learning natural language processing plagiarism detection"] * 6)
    chunks = embedder.split_for_encoding(long_text)
    assert len(chunks) >= 2

    train_df = pd.DataFrame(
        [
            {
                "pair_id": "p1",
                "suspicious_text": long_text,
                "source_text": long_text,
                "label": 1,
                "split": "train",
            },
            {
                "pair_id": "p2",
                "suspicious_text": "Neural networks learn representations automatically from raw text.",
                "source_text": "Artificial neural models extract features automatically from unstructured text.",
                "label": 1,
                "split": "train",
            },
            {
                "pair_id": "p3",
                "suspicious_text": "The solar system contains eight planets orbiting the sun.",
                "source_text": "Renaissance architecture emphasized symmetry and geometric proportion.",
                "label": 0,
                "split": "train",
            },
            {
                "pair_id": "p4",
                "suspicious_text": "",
                "source_text": "Any non empty reference text.",
                "label": 0,
                "split": "train",
            },
        ]
    )

    pipe = FeaturePipeline(
        tfidf_extractor=LexicalTfidfPairExtractor(word_min_df=1, char_min_df=1),
        semantic_embedder=embedder,
    ).fit(train_df)

    feat_df = pipe.transform(train_df)
    for col in ALL_FEATURE_COLUMNS:
        assert col in feat_df.columns
        assert not feat_df[col].isna().any()

    # Identical pair (p1) -> all 9 features near 1.0
    assert feat_df.loc[0, "word_tfidf_cosine"] == pytest.approx(1.0, abs=1e-4)
    assert feat_df.loc[0, "semantic_cosine"] == pytest.approx(1.0, abs=1e-4)

    # Paraphrase pair (p2) -> semantic similarity clearly higher than unrelated pair (p3)
    assert feat_df.loc[1, "semantic_cosine"] > feat_df.loc[2, "semantic_cosine"]

    # Empty input (p4) -> all 0.0
    assert all(feat_df.loc[3, col] == 0.0 for col in ALL_FEATURE_COLUMNS)

    # Verify disk cache persisted and reloads cleanly in a new embedder instance
    cache_files = list((tmp_path / "emb_cache").glob("*.npz"))
    assert len(cache_files) == 1
    embedder2 = SemanticEmbedder(
        segment_max_words=20,
        segment_overlap_words=5,
        cache_dir=tmp_path / "emb_cache",
        cache_enabled=True,
    )
    cos_cached = embedder2.compute_pair_cosines([long_text], [long_text])
    assert cos_cached[0] == pytest.approx(1.0, abs=1e-4)

    # Verify batch-vs-single-row feature consistency
    single_feat_df = pipe.transform(train_df.iloc[[1]])
    for col in ALL_FEATURE_COLUMNS:
        assert single_feat_df.loc[0, col] == pytest.approx(feat_df.loc[1, col], abs=1e-5)
