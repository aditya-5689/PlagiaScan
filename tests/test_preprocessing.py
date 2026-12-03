"""Tests for preprocessing, offset preservation, pair deduplication, and leakage-safe splitting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.preprocessing import (
    assign_leakage_safe_splits,
    clean_text,
    deduplicate_pairs,
    generate_char_ngrams,
    generate_within_split_negatives,
    generate_word_ngrams,
    preprocess_text,
    segment_passages_with_offsets,
    segment_sentences_with_offsets,
    tokenize_words,
    verify_no_data_leakage,
)


def test_text_cleaning_tokenization_and_ngrams() -> None:
    raw = "\ufeff  Students   RUNNING\tfaster in  2026! "
    cleaned = clean_text(raw)
    assert cleaned == "students running faster in 2026!"

    tokens_default = tokenize_words(raw, remove_stopwords=False, lemmatize=False)
    assert tokens_default == ["students", "running", "faster", "in", "2026"]

    tokens_sw_lem = tokenize_words(raw, remove_stopwords=True, lemmatize=True)
    assert "in" not in tokens_sw_lem
    assert "students" not in tokens_sw_lem  # lemmatized to student
    assert "student" in tokens_sw_lem

    assert preprocess_text(raw, remove_stopwords=True, lemmatize=True) == " ".join(tokens_sw_lem)
    assert generate_word_ngrams(["a", "b", "c"], 2) == [("a", "b"), ("b", "c")]
    assert generate_char_ngrams("abcd", 3) == ["abc", "bcd"]


def test_sentence_and_passage_segmentation_preserve_exact_offsets() -> None:
    raw = (
        "\ufeffFirst sentence introduces machine learning concepts clearly and accurately.  \n"
        "Second sentence explains natural language processing and vector representations. "
        "Third sentence covers supervised classification and cross-validation metrics. "
        "Fourth sentence summarizes precision, recall, and F1 evaluation criteria."
    )
    sentences = segment_sentences_with_offsets(raw, min_chars=20)
    assert len(sentences) >= 3
    for seg in sentences:
        assert raw[seg["start"] : seg["end"]] == seg["text"]

    passages = segment_passages_with_offsets(raw, window_words=12, overlap_words=4, min_chars=25)
    assert len(passages) >= 2
    for p in passages:
        assert raw[p["start"] : p["end"]] == p["text"]


def test_deduplication_and_leakage_safe_connected_splitting(tmp_path: Path) -> None:
    # Create 8 independent document pairs + 1 shared-source connected component + 1 duplicate doc group
    docs = []
    pos_rows = []
    texts_base = [
        "Artificial neural networks approximate complex nonlinear mappings through layered gradient descent optimization.",
        "Support vector machines maximize geometric margins between classes using kernelized feature spaces.",
        "Random forests combine bootstrap aggregated decision trees to lower prediction variance on tabular features.",
        "Term frequency inverse document frequency weights rare informative tokens higher than common corpus words.",
        "Cosine similarity evaluates angular alignment between vector embeddings independently of vector magnitude.",
        "Sentence transformers encode semantic meaning into dense normalized vectors for paraphrase retrieval tasks.",
        "Precision measures exactness of positive predictions whereas recall quantifies coverage of true positives.",
        "Confusion matrices break down true positives, false positives, true negatives, and false negatives clearly.",
        "Cross validation prevents optimistic generalization estimates when hyperparameter tuning is conducted properly.",
        "Character n-gram models remain robust against minor spelling perturbations and local word reordering edits.",
    ]

    for i, base_text in enumerate(texts_base):
        src_id = f"src_{i}" if i != 1 else "src_0"  # susp_0 and susp_1 share src_0 (connected component!)
        susp_id = f"susp_{i}"
        src_path = tmp_path / f"{src_id}.txt"
        susp_path = tmp_path / f"{susp_id}.txt"

        src_content = f"Intro context for {src_id}. {base_text} Additional reference discussion on topic {i} with extra words for windowing."
        susp_content = f"Essay header for {susp_id}. {base_text} Additional student writing on subject {i} to make passage longer."
        src_path.write_text(src_content, encoding="utf-8")
        susp_path.write_text(susp_content, encoding="utf-8")

        docs.append({"doc_id": susp_id, "role": "suspicious", "txt_path": str(susp_path), "has_txt": True, "language": "en", "duplicate_group_id": f"dup_{susp_id}"})
        if not any(d["doc_id"] == src_id for d in docs):
            docs.append({"doc_id": src_id, "role": "source", "txt_path": str(src_path), "has_txt": True, "language": "en", "duplicate_group_id": f"dup_{src_id}"})

        pos_rows.append(
            {
                "pair_id": f"pos_{i:03d}",
                "suspicious_document_id": susp_id,
                "source_document_id": src_id,
                "suspicious_text": base_text,
                "source_text": base_text,
                "suspicious_offset": susp_content.index(base_text),
                "suspicious_length": len(base_text),
                "source_offset": src_content.index(base_text),
                "source_length": len(base_text),
                "plagiarism_type": "artificial",
                "obfuscation": "none",
                "negative_type": "none",
                "label": 1,
            }
        )

    # Extra unreferenced source docs for within-split negative sampling
    for k in range(10, 16):
        ep = tmp_path / f"extra_src_{k}.txt"
        ep.write_text(
            f"Unrelated botanical taxonomy treatise number {k} examining vascular flora across alpine ecosystems and river valleys.",
            encoding="utf-8",
        )
        docs.append({"doc_id": f"extra_src_{k}", "role": "source", "txt_path": str(ep), "has_txt": True, "language": "en", "duplicate_group_id": f"dup_extra_{k}"})

    # Add an exact duplicate row to verify deduplicate_pairs
    pos_df = pd.DataFrame(pos_rows + [pos_rows[0]])
    dedup_df, dedup_stats = deduplicate_pairs(pos_df)
    assert dedup_stats["before"] == 11
    assert dedup_stats["after"] == 10
    assert dedup_stats["removed"] == 1

    docs_df = pd.DataFrame(docs)
    doc_dup_map = docs_df.set_index("doc_id")["duplicate_group_id"].to_dict()

    pos_split_df, split_info = assign_leakage_safe_splits(
        dedup_df,
        doc_duplicate_groups=doc_dup_map,
        seed=42,
    )
    assert set(pos_split_df["split"].unique()) == {"train", "val", "test"}

    # Connected docs susp_0 & susp_1 (sharing src_0) MUST be in the same split
    s0 = pos_split_df.loc[pos_split_df["suspicious_document_id"] == "susp_0", "split"].iloc[0]
    s1 = pos_split_df.loc[pos_split_df["suspicious_document_id"] == "susp_1", "split"].iloc[0]
    assert s0 == s1

    neg_df = generate_within_split_negatives(
        pos_split_df,
        docs_df,
        unrelated_ratio=1.0,
        hard_negative_ratio=0.5,
        window_words=15,
        overlap_words=5,
        min_chars=30,
        seed=42,
    )
    assert not neg_df.empty
    assert (neg_df["label"] == 0).all()

    full_df = pd.concat([pos_split_df.drop(columns=["component_id"]), neg_df], ignore_index=True)
    report = verify_no_data_leakage(full_df, doc_duplicate_groups=doc_dup_map, raise_on_error=True)
    assert report["passed"] is True

    # Deliberately introduce cross-split leakage and confirm verify_no_data_leakage catches it
    leaked = full_df.copy()
    leaked.loc[leaked["split"] == "test", "source_document_id"] = leaked.loc[leaked["split"] == "train", "source_document_id"].iloc[0]
    with pytest.raises(AssertionError):
        verify_no_data_leakage(leaked, doc_duplicate_groups=doc_dup_map, raise_on_error=True)
