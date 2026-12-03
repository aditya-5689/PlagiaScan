"""Reusable plagiarism detection engine with TF-IDF corpus retrieval, passage comparison, highlighting, and coverage."""

from __future__ import annotations

import html
import json
import time
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from tqdm.auto import tqdm

from src.config import configure_runtime_env
from src.dataset import read_raw_text
from src.evaluation import compute_character_span_prf1, compute_recall_at_k, merge_intervals
from src.features import (
    ALL_FEATURE_COLUMNS,
    FeaturePipeline,
    LexicalTfidfPairExtractor,
    SemanticEmbedder,
)
from src.models import get_model_score_vector, load_trained_model_bundle
from src.preprocessing import (
    clean_text,
    segment_passages_with_offsets,
    segment_sentences_with_offsets,
)


HUMAN_VERIFICATION_NOTICE = (
    "Note: Similarity scores and model probabilities require human review and do not equal plagiarism percentage."
)


class DemoFallbackScorer:
    """Zero-retraining deterministic scoring fallback used only when models/ has no trained PAN model."""

    def __init__(self, threshold: float = 0.50) -> None:
        self.threshold = float(threshold)
        self.classes_ = np.array([0, 1], dtype=int)
        # Weights aligned to ALL_FEATURE_COLUMNS:
        # [word_tfidf, char_tfidf, jaccard_1, jaccard_2, dice, lev, containment, len_ratio, semantic]
        self._weights = np.array([2.2, 2.0, 1.0, 1.2, 1.5, 1.0, 1.8, 0.2, 6.2], dtype=np.float32)
        self._bias = -3.2

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        logits = np.clip(arr @ self._weights + self._bias, -20.0, 20.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        return np.column_stack([1.0 - probs, probs])

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= self.threshold).astype(int)


class SourceCorpusIndex:
    """Persistent sparse TF-IDF document retriever over PAN source documents."""

    def __init__(
        self,
        *,
        vectorizer: TfidfVectorizer,
        doc_matrix: sparse.csr_matrix,
        metadata_df: pd.DataFrame,
    ) -> None:
        self.vectorizer = vectorizer
        self.doc_matrix = doc_matrix
        self.metadata_df = metadata_df.reset_index(drop=True)

    @classmethod
    def build_from_documents_df(
        cls,
        documents_df: pd.DataFrame,
        *,
        language: str = "en",
        max_docs: int | None = None,
        max_features: int = 60000,
        ngram_range: tuple[int, int] = (1, 1),
        min_df: int = 3,
        max_df: float = 0.90,
        stop_words: str | None = "english",
        seed: int = 42,
        show_progress: bool = False,
    ) -> "SourceCorpusIndex":
        """Build a memory-lean sparse TF-IDF index by streaming source TXT files."""
        src = documents_df[
            (documents_df["role"] == "source") & documents_df["has_txt"]
        ].copy()
        if language:
            src = src[src["language"].fillna("").str.lower() == language.lower()]
        if max_docs is not None and len(src) > max_docs:
            src = src.sample(n=max_docs, random_state=seed)
        src = src.sort_values("doc_id").reset_index(drop=True)
        if src.empty:
            raise ValueError("No eligible source documents found to index.")

        txt_paths = [Path(p) for p in src["txt_path"].tolist()]

        def _text_stream() -> Any:
            for p in tqdm(txt_paths, desc="Indexing PAN source documents", disable=not show_progress):
                yield clean_text(read_raw_text(p))

        eff_min_df = 1 if len(src) < 20 else min_df
        eff_max_df = 1.0 if len(src) < 10 else max_df
        vectorizer = TfidfVectorizer(
            ngram_range=tuple(ngram_range),
            min_df=eff_min_df,
            max_df=eff_max_df,
            max_features=max_features,
            stop_words=stop_words if len(src) >= 10 else None,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
        )
        doc_matrix = vectorizer.fit_transform(_text_stream()).tocsr()

        keep_cols = [
            c
            for c in ["doc_id", "txt_path", "title", "authors", "language", "char_length", "word_count"]
            if c in src.columns
        ]
        metadata_df = src[keep_cols].copy()
        return cls(vectorizer=vectorizer, doc_matrix=doc_matrix, metadata_df=metadata_df)

    def retrieve(self, query_text: str, *, top_k: int = 10) -> list[dict[str, Any]]:
        """Retrieve top-K candidate source documents ordered by TF-IDF cosine similarity."""
        return self.retrieve_multi([query_text], top_k=top_k)

    def retrieve_multi(
        self,
        query_texts: Sequence[str],
        *,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Retrieve top-K candidate source docs by max TF-IDF cosine across query segments."""
        cleaned = [clean_text(str(q)) for q in query_texts if clean_text(str(q))]
        if not cleaned:
            return []
        q_mat = self.vectorizer.transform(cleaned)
        scores_mat = linear_kernel(q_mat, self.doc_matrix)
        scores = np.max(scores_mat, axis=0)
        k = min(int(top_k), len(scores))
        if k <= 0:
            return []
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

        results: list[dict[str, Any]] = []
        for idx in top_idx:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            row = self.metadata_df.iloc[int(idx)].to_dict()
            row["retrieval_cosine"] = score
            results.append(row)
        return results

    def save(self, index_dir: str | Path) -> dict[str, Path]:
        """Persist sparse matrix, vectorizer, and document metadata to disk."""
        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)
        vec_path = out / "source_tfidf_vectorizer.joblib"
        mat_path = out / "source_tfidf_matrix.npz"
        meta_path = out / "source_metadata.parquet"
        info_path = out / "index_info.json"

        joblib.dump(self.vectorizer, vec_path)
        sparse.save_npz(mat_path, self.doc_matrix)
        self.metadata_df.to_parquet(meta_path, index=False)
        info = {
            "num_documents": int(self.doc_matrix.shape[0]),
            "vocab_size": int(self.doc_matrix.shape[1]),
            "nnz": int(self.doc_matrix.nnz),
        }
        info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        return {
            "vectorizer": vec_path,
            "matrix": mat_path,
            "metadata": meta_path,
            "info": info_path,
        }

    @classmethod
    def load(cls, index_dir: str | Path) -> "SourceCorpusIndex":
        """Load a previously saved sparse TF-IDF source index."""
        in_dir = Path(index_dir)
        vectorizer = joblib.load(in_dir / "source_tfidf_vectorizer.joblib")
        doc_matrix = sparse.load_npz(in_dir / "source_tfidf_matrix.npz").tocsr()
        metadata_df = pd.read_parquet(in_dir / "source_metadata.parquet")
        return cls(vectorizer=vectorizer, doc_matrix=doc_matrix, metadata_df=metadata_df)


def render_highlighted_html(
    raw_text: str,
    merged_intervals: Sequence[tuple[int, int]],
    *,
    matched_passages: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Render HTML with escaped raw text and highlighted matched character spans."""
    if not raw_text:
        return "<div><em>Empty text</em></div>"

    spans = merge_intervals(merged_intervals, merge_gap=0)
    parts: list[str] = [
        '<div style="font-family: Georgia, serif; line-height: 1.65; white-space: pre-wrap; '
        'padding: 12px; border: 1px solid #d0d7de; border-radius: 6px; background: #fafbfc;">'
    ]
    cursor = 0
    for start, end in spans:
        start = max(cursor, min(start, len(raw_text)))
        end = max(start, min(end, len(raw_text)))
        if start > cursor:
            parts.append(html.escape(raw_text[cursor:start]))
        tooltip = "Matched passage"
        if matched_passages:
            overlapping = [
                m
                for m in matched_passages
                if m["suspicious_start"] < end and m["suspicious_end"] > start
            ]
            if overlapping:
                best = max(overlapping, key=lambda x: x["model_score"])
                tooltip = f"Source: {best['source_doc_id']} | Score: {best['model_score']:.3f}"
        parts.append(
            f'<mark title="{html.escape(tooltip)}" '
            'style="background-color: #fff3b0; padding: 1px 2px; border-bottom: 2px solid #e09f3e;">'
            f"{html.escape(raw_text[start:end])}</mark>"
        )
        cursor = end

    if cursor < len(raw_text):
        parts.append(html.escape(raw_text[cursor:]))
    parts.append("</div>")
    return "".join(parts)


class PlagiarismDetector:
    """Reusable detection engine supporting pairwise texts, TXT files, and indexed corpus checks."""

    def __init__(
        self,
        *,
        model: Any,
        feature_pipeline: FeaturePipeline,
        feature_columns: Sequence[str] = ALL_FEATURE_COLUMNS,
        model_name: str = "unknown",
        passage_window_words: int = 80,
        passage_overlap_words: int = 40,
        min_sentence_chars: int = 25,
        match_threshold: float = 0.50,
        merge_gap_chars: int = 20,
        top_candidate_segments_per_query: int = 3,
    ) -> None:
        self.model = model
        self.feature_pipeline = feature_pipeline
        self.feature_columns = list(feature_columns)
        self.model_name = model_name
        self.passage_window_words = int(passage_window_words)
        self.passage_overlap_words = int(passage_overlap_words)
        self.min_sentence_chars = int(min_sentence_chars)
        self.match_threshold = float(match_threshold)
        self.merge_gap_chars = int(merge_gap_chars)
        self.top_candidate_segments_per_query = int(top_candidate_segments_per_query)

    @classmethod
    def from_saved_artifacts(
        cls,
        models_dir: str | Path,
        *,
        config: dict[str, Any] | None = None,
        paths: dict[str, Path] | None = None,
    ) -> "PlagiarismDetector":
        """Load the trained model bundle and feature extractor artifacts without retraining."""
        configure_runtime_env(config)
        bundle = load_trained_model_bundle(models_dir)
        metadata = bundle["metadata"]
        best_info = metadata.get("best_combined", metadata.get("best_overall", {}))
        feature_cols = best_info.get("feature_columns", ALL_FEATURE_COLUMNS)
        model_name = best_info.get("model_name", "best_combined_model")
        model = bundle["best_combined_model"]
        tfidf_ext = bundle["tfidf_extractor"]
        if tfidf_ext is None:
            raise FileNotFoundError(f"Missing tfidf_extractors.joblib inside {models_dir}")

        sem_cfg = (config or {}).get("features", {}).get("semantic", {})
        prep_cfg = (config or {}).get("preprocessing", {})
        eng_cfg = (config or {}).get("detection_engine", {})

        embedder = SemanticEmbedder(
            model_name=str(sem_cfg.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")),
            device=str(sem_cfg.get("device", "cpu")),
            batch_size=int(sem_cfg.get("batch_size", 32)),
            segment_max_words=int(sem_cfg.get("segment_max_words", 180)),
            segment_overlap_words=int(sem_cfg.get("segment_overlap_words", 30)),
            cache_dir=(paths or {}).get("embedding_cache_dir"),
            cache_enabled=bool(sem_cfg.get("cache_enabled", True)) and (paths is not None),
        )
        fpipe = FeaturePipeline(
            tfidf_extractor=tfidf_ext,
            semantic_embedder=embedder,
            remove_stopwords=bool(prep_cfg.get("remove_stopwords", False)),
            lemmatize=bool(prep_cfg.get("lemmatize", False)),
        )
        return cls(
            model=model,
            feature_pipeline=fpipe,
            feature_columns=feature_cols,
            model_name=model_name,
            passage_window_words=int(eng_cfg.get("passage_window_words", 80)),
            passage_overlap_words=int(eng_cfg.get("passage_overlap_words", 40)),
            min_sentence_chars=int(eng_cfg.get("min_sentence_chars", 25)),
            match_threshold=float(eng_cfg.get("match_threshold", 0.50)),
            merge_gap_chars=int(eng_cfg.get("merge_gap_chars", 20)),
        )

    @classmethod
    def create_demo_fallback(
        cls,
        reference_texts: Sequence[str],
        *,
        config: dict[str, Any] | None = None,
        paths: dict[str, Path] | None = None,
    ) -> "PlagiarismDetector":
        """Create a zero-retraining fallback detector strictly for UI demo when models/ is empty."""
        configure_runtime_env(config)
        sem_cfg = (config or {}).get("features", {}).get("semantic", {})
        prep_cfg = (config or {}).get("preprocessing", {})
        eng_cfg = (config or {}).get("detection_engine", {})

        tfidf_ext = LexicalTfidfPairExtractor(word_min_df=1, char_min_df=1).fit(reference_texts)
        embedder = SemanticEmbedder(
            model_name=str(sem_cfg.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")),
            device=str(sem_cfg.get("device", "cpu")),
            batch_size=int(sem_cfg.get("batch_size", 32)),
            segment_max_words=int(sem_cfg.get("segment_max_words", 180)),
            segment_overlap_words=int(sem_cfg.get("segment_overlap_words", 30)),
            cache_dir=(paths or {}).get("embedding_cache_dir"),
            cache_enabled=bool(sem_cfg.get("cache_enabled", True)) and (paths is not None),
        )
        fpipe = FeaturePipeline(
            tfidf_extractor=tfidf_ext,
            semantic_embedder=embedder,
            remove_stopwords=bool(prep_cfg.get("remove_stopwords", False)),
            lemmatize=bool(prep_cfg.get("lemmatize", False)),
        )
        thr = float(eng_cfg.get("match_threshold", 0.50))
        return cls(
            model=DemoFallbackScorer(threshold=thr),
            feature_pipeline=fpipe,
            feature_columns=ALL_FEATURE_COLUMNS,
            model_name="fallback_scorer",
            passage_window_words=int(eng_cfg.get("passage_window_words", 80)),
            passage_overlap_words=int(eng_cfg.get("passage_overlap_words", 40)),
            min_sentence_chars=int(eng_cfg.get("min_sentence_chars", 25)),
            match_threshold=thr,
            merge_gap_chars=int(eng_cfg.get("merge_gap_chars", 20)),
        )

    def _segment_suspicious(self, raw_text: str) -> list[dict[str, Any]]:
        """Extract both sentence units and overlapping passage windows with exact offsets."""
        passages = segment_passages_with_offsets(
            raw_text,
            window_words=self.passage_window_words,
            overlap_words=self.passage_overlap_words,
            min_chars=self.min_sentence_chars,
        )
        sentences = segment_sentences_with_offsets(raw_text, min_chars=self.min_sentence_chars)

        seen_spans: set[tuple[int, int]] = set()
        units: list[dict[str, Any]] = []
        for item in passages + sentences:
            span = (int(item["start"]), int(item["end"]))
            if span not in seen_spans:
                seen_spans.add(span)
                units.append({"text": item["text"], "start": span[0], "end": span[1]})
        return units

    def _segment_source(self, raw_text: str) -> list[dict[str, Any]]:
        """Segment a source document into overlapping windows + sentences preserving offsets."""
        passages = segment_passages_with_offsets(
            raw_text,
            window_words=self.passage_window_words,
            overlap_words=self.passage_overlap_words,
            min_chars=self.min_sentence_chars,
        )
        if passages:
            return passages
        return segment_sentences_with_offsets(raw_text, min_chars=self.min_sentence_chars)

    def _segment_source_for_query(
        self,
        raw_text: str,
        query_segments: Sequence[str],
        *,
        large_doc_threshold_chars: int = 50000,
        block_chars: int = 4000,
        block_overlap: int = 900,
        max_blocks: int = 12,
    ) -> list[dict[str, Any]]:
        """Segment source docs directly, using coarse TF-IDF block narrowing on long books."""
        if len(raw_text) <= large_doc_threshold_chars:
            return self._segment_source(raw_text)

        stride = max(500, block_chars - block_overlap)
        blocks: list[tuple[int, str]] = []
        pos = 0
        while pos < len(raw_text):
            end = min(len(raw_text), pos + block_chars)
            blocks.append((pos, raw_text[pos:end]))
            if end >= len(raw_text):
                break
            pos += stride

        cleaned_queries = [clean_text(str(q)) for q in query_segments if clean_text(str(q))]
        if cleaned_queries and len(blocks) > max_blocks:
            block_texts_clean = [clean_text(b_txt) for _, b_txt in blocks]
            vec = TfidfVectorizer(
                ngram_range=(1, 1),
                min_df=1,
                max_features=20000,
                dtype=np.float32,
            )
            b_mat = vec.fit_transform(block_texts_clean)
            q_mat = vec.transform(cleaned_queries)
            scores = np.max(linear_kernel(q_mat, b_mat), axis=0)
            top_idx = np.argpartition(scores, -max_blocks)[-max_blocks:]
            top_idx = sorted(int(i) for i in top_idx)
        else:
            top_idx = list(range(min(len(blocks), max_blocks)))

        seen_spans: set[tuple[int, int]] = set()
        units: list[dict[str, Any]] = []
        for bi in top_idx:
            base_start, b_txt = blocks[bi]
            for seg in self._segment_source(b_txt):
                span = (int(seg["start"]) + base_start, int(seg["end"]) + base_start)
                if span not in seen_spans:
                    seen_spans.add(span)
                    units.append(
                        {
                            "text": seg["text"],
                            "start": span[0],
                            "end": span[1],
                        }
                    )
        return units

    def _prefilter_segment_pairs(
        self,
        susp_units: list[dict[str, Any]],
        src_entries: list[tuple[str, list[dict[str, Any]]]],
    ) -> list[dict[str, Any]]:
        """Use fast sparse TF-IDF prefiltering to select top candidate source segments per query unit."""
        flat_src: list[dict[str, Any]] = []
        for src_doc_id, segs in src_entries:
            for seg in segs:
                flat_src.append({"source_doc_id": src_doc_id, **seg})

        if not susp_units or not flat_src:
            return []

        if len(susp_units) * len(flat_src) <= 36:
            return [
                {
                    "susp_unit": su,
                    "src_doc_id": sr["source_doc_id"],
                    "src_unit": sr,
                }
                for su in susp_units
                for sr in flat_src
            ]

        src_clean = [clean_text(s["text"]) for s in flat_src]
        susp_clean = [clean_text(s["text"]) for s in susp_units]
        local_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            max_features=30000,
            dtype=np.float32,
        )
        src_mat = local_vec.fit_transform(src_clean)
        susp_mat = local_vec.transform(susp_clean)
        sims = linear_kernel(susp_mat, src_mat)

        top_m = min(self.top_candidate_segments_per_query, len(flat_src))
        candidates: list[dict[str, Any]] = []
        for i, su in enumerate(susp_units):
            top_js = np.argpartition(sims[i], -top_m)[-top_m:]
            top_js = top_js[np.argsort(sims[i][top_js])[::-1]]
            for j in top_js:
                sr = flat_src[int(j)]
                candidates.append({"susp_unit": su, "src_doc_id": sr["source_doc_id"], "src_unit": sr})
        return candidates

    def _score_candidates(
        self,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Compute all 9 features and model predictions on candidate segment pairs."""
        if not candidates:
            return []

        pair_df = pd.DataFrame(
            [
                {
                    "suspicious_text": c["susp_unit"]["text"],
                    "source_text": c["src_unit"]["text"],
                }
                for c in candidates
            ]
        )
        feat_df = self.feature_pipeline.transform(pair_df, show_progress=False)
        X = feat_df[self.feature_columns].to_numpy(dtype=np.float32)
        preds = np.asarray(self.model.predict(X), dtype=int)
        scores = get_model_score_vector(self.model, X)

        matched: list[dict[str, Any]] = []
        for idx, cand in enumerate(candidates):
            pred = int(preds[idx])
            score = float(scores[idx])
            is_match = (pred == 1) if self.model_name == "tfidf_threshold" else (score >= self.match_threshold)
            if is_match:
                su = cand["susp_unit"]
                ru = cand["src_unit"]
                row_feats = {col: float(feat_df.loc[idx, col]) for col in ALL_FEATURE_COLUMNS}
                matched.append(
                    {
                        "suspicious_start": int(su["start"]),
                        "suspicious_end": int(su["end"]),
                        "suspicious_text": su["text"],
                        "source_doc_id": cand["src_doc_id"],
                        "source_start": int(ru["start"]),
                        "source_end": int(ru["end"]),
                        "source_text": ru["text"],
                        "model_prediction": pred,
                        "model_score": score,
                        **row_feats,
                    }
                )
        matched.sort(key=lambda r: (r["model_score"], r["semantic_cosine"]), reverse=True)
        return matched

    def _compute_document_pair_metrics(
        self,
        suspicious_text: str,
        source_text: str,
    ) -> dict[str, Any]:
        """Compute overall pair-level 9 features and model score between two documents."""
        df = pd.DataFrame([{"suspicious_text": suspicious_text, "source_text": source_text}])
        feat_df = self.feature_pipeline.transform(df, show_progress=False)
        X = feat_df[self.feature_columns].to_numpy(dtype=np.float32)
        pred = int(self.model.predict(X)[0])
        score = float(get_model_score_vector(self.model, X)[0])
        metrics = {col: float(feat_df.loc[0, col]) for col in ALL_FEATURE_COLUMNS}
        return {"model_prediction": pred, "model_score": score, **metrics}

    def compare_texts(
        self,
        suspicious_text: str,
        source_text: str,
        *,
        source_doc_id: str = "reference_text",
    ) -> dict[str, Any]:
        """Mode A: Compare two manually entered text strings."""
        t0 = time.perf_counter()
        total_chars = len(suspicious_text)
        if not clean_text(suspicious_text) or not clean_text(source_text):
            zero_feats = {col: 0.0 for col in ALL_FEATURE_COLUMNS}
            return {
                "mode": "pair_text",
                "model_name": self.model_name,
                **zero_feats,
                "model_prediction": 0,
                "model_score": 0.0,
                "matched_passages": [],
                "merged_suspicious_intervals": [],
                "source_references": [],
                "unique_matched_chars": 0,
                "total_essay_chars": total_chars,
                "matched_text_coverage": 0.0,
                "highlighted_html": render_highlighted_html(suspicious_text, []),
                "elapsed_sec": round(time.perf_counter() - t0, 4),
                "human_verification_notice": HUMAN_VERIFICATION_NOTICE,
            }

        doc_metrics = self._compute_document_pair_metrics(suspicious_text, source_text)
        susp_units = self._segment_suspicious(suspicious_text)
        src_units = self._segment_source(source_text)
        candidates = self._prefilter_segment_pairs(susp_units, [(source_doc_id, src_units)])
        matched = self._score_candidates(candidates)

        merged = merge_intervals(
            [(m["suspicious_start"], m["suspicious_end"]) for m in matched],
            merge_gap=self.merge_gap_chars,
        )
        matched_chars = sum(e - s for s, e in merged)
        coverage = float(matched_chars / max(1, total_chars))
        final_pred = 1 if (doc_metrics["model_prediction"] == 1 or len(matched) > 0) else 0
        best_score = max([doc_metrics["model_score"]] + [m["model_score"] for m in matched])

        return {
            "mode": "pair_text",
            "model_name": self.model_name,
            **{col: doc_metrics[col] for col in ALL_FEATURE_COLUMNS},
            "model_prediction": final_pred,
            "model_score": float(best_score),
            "document_pair_score": float(doc_metrics["model_score"]),
            "matched_passages": matched,
            "merged_suspicious_intervals": merged,
            "source_references": [
                {
                    "source_doc_id": source_doc_id,
                    "matched_passage_count": len(matched),
                    "max_model_score": float(best_score),
                }
            ]
            if matched or final_pred == 1
            else [],
            "unique_matched_chars": int(matched_chars),
            "total_essay_chars": int(total_chars),
            "matched_text_coverage": coverage,
            "highlighted_html": render_highlighted_html(
                suspicious_text, merged, matched_passages=matched
            ),
            "elapsed_sec": round(time.perf_counter() - t0, 4),
            "human_verification_notice": HUMAN_VERIFICATION_NOTICE,
        }

    def compare_files(
        self,
        suspicious_path: str | Path,
        source_path: str | Path,
    ) -> dict[str, Any]:
        """Mode B: Compare two TXT files preserving exact raw character offsets."""
        sp = Path(suspicious_path)
        rp = Path(source_path)
        susp_raw = read_raw_text(sp)
        src_raw = read_raw_text(rp)
        res = self.compare_texts(susp_raw, src_raw, source_doc_id=rp.stem)
        res["mode"] = "pair_files"
        res["suspicious_file"] = str(sp)
        res["source_file"] = str(rp)
        return res

    def check_against_corpus(
        self,
        suspicious_input: str | Path,
        corpus_index: SourceCorpusIndex,
        *,
        top_k: int = 10,
        is_file: bool = False,
    ) -> dict[str, Any]:
        """Mode C: Retrieve top-K PAN source docs and run detailed passage alignment."""
        t0 = time.perf_counter()
        if is_file or (isinstance(suspicious_input, Path) and suspicious_input.is_file()):
            susp_raw = read_raw_text(Path(suspicious_input))
        else:
            susp_raw = str(suspicious_input)

        total_chars = len(susp_raw)
        if not clean_text(susp_raw):
            zero_feats = {col: 0.0 for col in ALL_FEATURE_COLUMNS}
            return {
                "mode": "corpus_search",
                "model_name": self.model_name,
                **zero_feats,
                "model_prediction": 0,
                "model_score": 0.0,
                "matched_passages": [],
                "merged_suspicious_intervals": [],
                "source_references": [],
                "unique_matched_chars": 0,
                "total_essay_chars": total_chars,
                "matched_text_coverage": 0.0,
                "highlighted_html": render_highlighted_html(susp_raw, []),
                "elapsed_sec": round(time.perf_counter() - t0, 4),
                "human_verification_notice": HUMAN_VERIFICATION_NOTICE,
            }

        # Retrieve candidate source docs using full essay + segment queries
        susp_units = self._segment_suspicious(susp_raw)
        query_segments = [susp_raw] + [u["text"] for u in susp_units[:20]]
        retrieved_docs = corpus_index.retrieve_multi(query_segments, top_k=top_k)

        src_entries: list[tuple[str, list[dict[str, Any]]]] = []
        retrieval_map: dict[str, dict[str, Any]] = {}
        for doc_info in retrieved_docs:
            doc_id = str(doc_info["doc_id"])
            retrieval_map[doc_id] = doc_info
            src_raw = read_raw_text(Path(doc_info["txt_path"]))
            src_units = self._segment_source_for_query(src_raw, query_segments)
            src_entries.append((doc_id, src_units))

        candidates = self._prefilter_segment_pairs(susp_units, src_entries)
        matched = self._score_candidates(candidates)

        merged = merge_intervals(
            [(m["suspicious_start"], m["suspicious_end"]) for m in matched],
            merge_gap=self.merge_gap_chars,
        )
        matched_chars = sum(e - s for s, e in merged)
        coverage = float(matched_chars / max(1, total_chars))

        # Summarize similarity metrics from top-scoring matched passage (or top candidate)
        if matched:
            top_m = matched[0]
            summary_feats = {col: float(top_m[col]) for col in ALL_FEATURE_COLUMNS}
            max_score = float(top_m["model_score"])
            final_pred = 1
        else:
            summary_feats = {col: 0.0 for col in ALL_FEATURE_COLUMNS}
            max_score = 0.0
            final_pred = 0

        # Aggregate matched references
        ref_counts: dict[str, dict[str, Any]] = {}
        for m in matched:
            did = m["source_doc_id"]
            if did not in ref_counts:
                meta = retrieval_map.get(did, {})
                ref_counts[did] = {
                    "source_doc_id": did,
                    "title": meta.get("title"),
                    "retrieval_cosine": float(meta.get("retrieval_cosine", 0.0)),
                    "matched_passage_count": 0,
                    "max_model_score": 0.0,
                }
            ref_counts[did]["matched_passage_count"] += 1
            ref_counts[did]["max_model_score"] = max(
                ref_counts[did]["max_model_score"],
                float(m["model_score"]),
            )
        source_refs = sorted(
            ref_counts.values(),
            key=lambda x: (x["max_model_score"], x["matched_passage_count"]),
            reverse=True,
        )

        return {
            "mode": "corpus_search",
            "model_name": self.model_name,
            **summary_feats,
            "model_prediction": final_pred,
            "model_score": max_score,
            "matched_passages": matched,
            "merged_suspicious_intervals": merged,
            "source_references": source_refs,
            "candidate_sources_retrieved": [
                {
                    "source_doc_id": r["doc_id"],
                    "title": r.get("title"),
                    "retrieval_cosine": float(r["retrieval_cosine"]),
                }
                for r in retrieved_docs
            ],
            "unique_matched_chars": int(matched_chars),
            "total_essay_chars": int(total_chars),
            "matched_text_coverage": coverage,
            "highlighted_html": render_highlighted_html(
                susp_raw, merged, matched_passages=matched
            ),
            "elapsed_sec": round(time.perf_counter() - t0, 4),
            "human_verification_notice": HUMAN_VERIFICATION_NOTICE,
        }


def evaluate_end_to_end_retrieval_and_detection(
    detector: PlagiarismDetector,
    corpus_index: SourceCorpusIndex,
    eval_cases: Sequence[dict[str, Any]],
    *,
    top_k: int = 10,
    k_values: Sequence[int] = (1, 5, 10, 20),
) -> dict[str, Any]:
    """Evaluate corpus retrieval (Recall@K) and passage localization (char P/R/F1) separately."""
    retrieved_lists: list[list[str]] = []
    relevant_sets: list[set[str]] = []
    all_char_precisions: list[float] = []
    all_char_recalls: list[float] = []
    all_char_f1s: list[float] = []
    case_details: list[dict[str, Any]] = []

    for case in eval_cases:
        susp_text = str(case["suspicious_text"])
        gold_sources = set(case["relevant_source_ids"])
        gold_spans = list(case["gold_spans"])

        susp_units = detector._segment_suspicious(susp_text)
        query_segs = [susp_text] + [u["text"] for u in susp_units[:20]]
        ret = corpus_index.retrieve_multi(query_segs, top_k=max(k_values))
        retrieved_ids = [str(r["doc_id"]) for r in ret]
        retrieved_lists.append(retrieved_ids)
        relevant_sets.append(gold_sources)

        det_res = detector.check_against_corpus(susp_text, corpus_index, top_k=top_k)
        pred_spans = det_res["merged_suspicious_intervals"]
        span_metrics = compute_character_span_prf1(pred_spans, gold_spans)

        all_char_precisions.append(span_metrics["char_precision"])
        all_char_recalls.append(span_metrics["char_recall"])
        all_char_f1s.append(span_metrics["char_f1"])
        case_details.append(
            {
                "case_id": case.get("case_id", ""),
                "top1_retrieved": retrieved_ids[0] if retrieved_ids else None,
                "gold_sources": sorted(gold_sources),
                "matched_sources": [r["source_doc_id"] for r in det_res["source_references"]],
                "matched_text_coverage": det_res["matched_text_coverage"],
                **span_metrics,
            }
        )

    recall_k = compute_recall_at_k(retrieved_lists, relevant_sets, k_values=k_values)
    return {
        "retrieval_metrics": recall_k,
        "passage_detection_metrics": {
            "mean_char_precision": float(np.mean(all_char_precisions)) if all_char_precisions else 0.0,
            "mean_char_recall": float(np.mean(all_char_recalls)) if all_char_recalls else 0.0,
            "mean_char_f1": float(np.mean(all_char_f1s)) if all_char_f1s else 0.0,
        },
        "cases": case_details,
    }
