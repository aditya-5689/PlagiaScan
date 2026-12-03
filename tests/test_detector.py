"""Tests for PlagiarismDetector, TF-IDF SourceCorpusIndex, offsets, HTML escaping, and coverage."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.detector import (
    PlagiarismDetector,
    SourceCorpusIndex,
    evaluate_end_to_end_retrieval_and_detection,
    render_highlighted_html,
)
from src.features import ALL_FEATURE_COLUMNS, FeaturePipeline, LexicalTfidfPairExtractor, SemanticEmbedder
from src.models import run_ablation_experiments, save_trained_artifacts


def _build_fitted_detector(tmp_path: Path) -> tuple[PlagiarismDetector, Path]:
    train_pairs = pd.DataFrame(
        [
            {
                "pair_id": "t1",
                "suspicious_document_id": "s1",
                "suspicious_text": "Supervised learning algorithms fit predictive functions from annotated training data.",
                "source_text": "Supervised learning algorithms fit predictive functions from annotated training data.",
                "label": 1,
            },
            {
                "pair_id": "t2",
                "suspicious_document_id": "s2",
                "suspicious_text": "Neural embeddings capture semantic meaning across paraphrased academic sentences.",
                "source_text": "Deep sentence representations preserve meaning across reworded scholarly clauses.",
                "label": 1,
            },
            {
                "pair_id": "t3",
                "suspicious_document_id": "s3",
                "suspicious_text": "Marine coral ecosystems thrive in warm sunlit tropical coastal waters.",
                "source_text": "Classical Roman architecture pioneered arched aqueduct engineering across Europe.",
                "label": 0,
            },
            {
                "pair_id": "t4",
                "suspicious_document_id": "s4",
                "suspicious_text": "Photosynthesis transforms solar energy inside plant leaf chloroplasts.",
                "source_text": "Linear algebra studies vector spaces, eigenvalues, and matrix decompositions.",
                "label": 0,
            },
        ]
    )
    embedder = SemanticEmbedder(cache_dir=tmp_path / "cache", cache_enabled=True)
    fpipe = FeaturePipeline(
        tfidf_extractor=LexicalTfidfPairExtractor(word_min_df=1, char_min_df=1),
        semantic_embedder=embedder,
    ).fit(train_pairs)
    feat_train = fpipe.transform(train_pairs)

    fast_cfg = {
        "models": {
            "cv_folds": 2,
            "baseline_tfidf_threshold": {"thresholds": [0.25, 0.4]},
            "logistic_regression": {"C_grid": [1.0], "class_weight": [None], "max_iter": 500},
            "random_forest": {"n_estimators_grid": [20], "max_depth_grid": [4], "min_samples_leaf_grid": [1]},
            "svm": {"C_grid": [1.0], "rbf_max_train_samples": 100},
        }
    }
    exp = run_ablation_experiments(feat_train, feat_train, config=fast_cfg, seed=42, use_group_cv=False)
    models_dir = tmp_path / "models"
    save_trained_artifacts(exp, models_dir, feature_pipeline=fpipe)

    detector = PlagiarismDetector.from_saved_artifacts(
        models_dir,
        config={"detection_engine": {"passage_window_words": 18, "passage_overlap_words": 6, "min_sentence_chars": 20, "match_threshold": 0.50, "merge_gap_chars": 15}},
    )
    return detector, models_dir


def test_detector_missing_models_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        PlagiarismDetector.from_saved_artifacts(tmp_path / "empty_models")


def test_detector_modes_a_b_c_offsets_coverage_and_html_escaping(tmp_path: Path) -> None:
    detector, _ = _build_fitted_detector(tmp_path)

    copied = "Supervised learning algorithms fit predictive functions from annotated training data."
    susp_text = (
        "\ufeff<script>alert('xss')</script> Introductory paragraph written originally by the student.\n"
        + copied
        + " Final concluding sentence authored independently."
    )
    src_text = "Book preface explaining history. " + copied + " Later unrelated commentary on geometry."

    # Mode A: compare_texts
    res_a = detector.compare_texts(susp_text, src_text, source_doc_id="src_book_1")
    assert res_a["model_prediction"] == 1
    assert 0.0 < res_a["matched_text_coverage"] <= 1.0
    assert res_a["unique_matched_chars"] <= len(susp_text)
    assert len(res_a["matched_passages"]) >= 1
    # Verify exact raw offsets preserved
    for mp in res_a["matched_passages"]:
        assert susp_text[mp["suspicious_start"] : mp["suspicious_end"]] == mp["suspicious_text"]
        assert src_text[mp["source_start"] : mp["source_end"]] == mp["source_text"]
    # Verify HTML escaping prevents XSS
    assert "<script>" not in res_a["highlighted_html"]
    assert "&lt;script&gt;" in res_a["highlighted_html"]
    assert "<mark " in res_a["highlighted_html"]

    # Unrelated & empty checks
    unrel = detector.compare_texts(
        "Tropical rainforests receive heavy seasonal rainfall near the equator.",
        "Matrix multiplication satisfies the associative property over real fields.",
    )
    assert unrel["matched_text_coverage"] == 0.0
    empty_res = detector.compare_texts("", src_text)
    assert empty_res["model_prediction"] == 0
    assert empty_res["matched_text_coverage"] == 0.0

    # Mode B: compare_files
    susp_file = tmp_path / "essay.txt"
    src_file = tmp_path / "reference.txt"
    with susp_file.open("w", encoding="utf-8", newline="") as fh:
        fh.write(susp_text)
    with src_file.open("w", encoding="utf-8", newline="") as fh:
        fh.write(src_text)
    res_b = detector.compare_files(susp_file, src_file)
    assert res_b["mode"] == "pair_files"
    assert res_b["model_prediction"] == 1
    assert res_b["matched_text_coverage"] == pytest.approx(res_a["matched_text_coverage"])

    # Mode C: SourceCorpusIndex + check_against_corpus + save/load
    extra_file = tmp_path / "extra.txt"
    extra_file.write_text("Astronomy explores exoplanet atmospheres and stellar nucleosynthesis.", encoding="utf-8")
    docs_df = pd.DataFrame(
        [
            {"doc_id": "src_book_1", "role": "source", "txt_path": str(src_file), "has_txt": True, "language": "en", "title": "ML Book", "authors": "A", "char_length": len(src_text), "word_count": len(src_text.split())},
            {"doc_id": "src_extra_2", "role": "source", "txt_path": str(extra_file), "has_txt": True, "language": "en", "title": "Astronomy", "authors": "B", "char_length": 70, "word_count": 8},
        ]
    )
    index = SourceCorpusIndex.build_from_documents_df(docs_df, min_df=1)
    idx_dir = tmp_path / "index"
    index.save(idx_dir)
    loaded_index = SourceCorpusIndex.load(idx_dir)

    res_c = detector.check_against_corpus(susp_text, loaded_index, top_k=2)
    assert res_c["mode"] == "corpus_search"
    assert res_c["model_prediction"] == 1
    assert res_c["source_references"][0]["source_doc_id"] == "src_book_1"

    # Separate retrieval & passage detection evaluation
    gold_start = susp_text.index(copied)
    eval_summary = evaluate_end_to_end_retrieval_and_detection(
        detector,
        loaded_index,
        [
            {
                "case_id": "c1",
                "suspicious_text": susp_text,
                "relevant_source_ids": {"src_book_1"},
                "gold_spans": [(gold_start, gold_start + len(copied))],
            }
        ],
        top_k=2,
        k_values=(1, 2),
    )
    assert eval_summary["retrieval_metrics"]["recall@1"] == pytest.approx(1.0)
    assert eval_summary["passage_detection_metrics"]["mean_char_recall"] > 0.5


def test_render_highlighted_html_merges_overlaps() -> None:
    raw = "0123456789abcdef"
    html_out = render_highlighted_html(raw, [(2, 8), (5, 11)])
    assert html_out.count("<mark ") == 1
    assert "23456789a" in html_out


def test_demo_fallback_detector_distinguishes_cases_without_retraining(tmp_path: Path) -> None:
    det = PlagiarismDetector.create_demo_fallback(
        [
            "Machine learning algorithms identify predictive patterns inside labeled datasets.",
            "Photosynthesis transforms sunlight into chemical glucose inside green chloroplasts.",
        ],
        paths={"embedding_cache_dir": tmp_path / "cache"},
    )
    orig = "Machine learning algorithms identify predictive patterns inside labeled datasets."
    para = "Computational statistical models discover useful regularities within annotated training data."
    unrel = "Photosynthesis transforms sunlight into chemical glucose inside green chloroplasts."

    res_ident = det.compare_texts(orig, orig)
    res_para = det.compare_texts(para, orig)
    res_unrel = det.compare_texts(unrel, orig)
    assert res_ident["model_prediction"] == 1
    assert res_para["semantic_cosine"] > res_unrel["semantic_cosine"]
    assert res_unrel["model_prediction"] == 0


def test_large_book_source_segmentation_preserves_exact_offsets(tmp_path: Path) -> None:
    detector, _ = _build_fitted_detector(tmp_path)
    filler = "Classical literature discusses coastal navigation, harbors, trade winds, and historical chronicles. "
    copied = (
        "Supervised learning algorithms fit predictive functions from annotated training data. "
        "Neural embeddings capture semantic meaning across paraphrased academic sentences."
    )
    big_book = (filler * 360) + copied + " " + (filler * 360)
    assert len(big_book) > 60000

    book_file = tmp_path / "large_source.txt"
    book_file.write_text(big_book, encoding="utf-8")
    docs_df = pd.DataFrame(
        [
            {
                "doc_id": "big_book_1",
                "role": "source",
                "txt_path": str(book_file),
                "has_txt": True,
                "language": "en",
                "title": "Large Source Book",
                "char_length": len(big_book),
                "word_count": len(big_book.split()),
            }
        ]
    )
    index = SourceCorpusIndex.build_from_documents_df(docs_df, min_df=1)
    res = detector.check_against_corpus("Student intro paragraph. " + copied, index, top_k=1)
    assert res["model_prediction"] == 1
    assert res["source_references"][0]["source_doc_id"] == "big_book_1"
    for mp in res["matched_passages"]:
        assert big_book[mp["source_start"] : mp["source_end"]] == mp["source_text"]

