"""Feature engineering: 8 lexical similarity metrics, TF-IDF vectorizers, and cached MiniLM semantic similarity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm.auto import tqdm

from src.config import configure_runtime_env
from src.preprocessing import clean_text, generate_word_ngrams, tokenize_words


LEXICAL_FEATURE_COLUMNS = [
    "word_tfidf_cosine",
    "char_tfidf_cosine",
    "jaccard_unigram",
    "jaccard_bigram",
    "dice_similarity",
    "normalized_levenshtein",
    "token_containment",
    "length_ratio",
]

SEMANTIC_FEATURE_COLUMNS = ["semantic_cosine"]

ALL_FEATURE_COLUMNS = LEXICAL_FEATURE_COLUMNS + SEMANTIC_FEATURE_COLUMNS


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def safe_cosine_from_vectors(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity safely, returning 0.0 for zero vectors."""
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    score = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    return float(np.clip(score, -1.0, 1.0))


def jaccard_similarity_sets(set_a: set[Any], set_b: set[Any]) -> float:
    """Compute Jaccard similarity |A ∩ B| / |A ∪ B| with empty-set guard."""
    if not set_a or not set_b:
        return 0.0
    union_len = len(set_a | set_b)
    if union_len == 0:
        return 0.0
    return float(len(set_a & set_b) / union_len)


def dice_similarity_sets(set_a: set[Any], set_b: set[Any]) -> float:
    """Compute Sørensen-Dice similarity 2|A ∩ B| / (|A| + |B|) with empty-set guard."""
    if not set_a or not set_b:
        return 0.0
    denom = len(set_a) + len(set_b)
    if denom == 0:
        return 0.0
    return float((2.0 * len(set_a & set_b)) / denom)


def token_containment_similarity(set_a: set[Any], set_b: set[Any]) -> float:
    """Compute overlap/containment coefficient |A ∩ B| / min(|A|, |B|) in [0, 1]."""
    if not set_a or not set_b:
        return 0.0
    min_len = min(len(set_a), len(set_b))
    if min_len == 0:
        return 0.0
    return float(len(set_a & set_b) / min_len)


def text_length_ratio(text_a: str, text_b: str) -> float:
    """Compute symmetric length ratio min(|A|, |B|) / max(|A|, |B|) in [0, 1]."""
    len_a = len(text_a)
    len_b = len(text_b)
    if len_a == 0 or len_b == 0:
        return 0.0
    return float(min(len_a, len_b) / max(len_a, len_b))


def normalized_levenshtein_similarity(text_a: str, text_b: str) -> float:
    """Compute normalized Levenshtein similarity in [0, 1], returning 0.0 for empty inputs."""
    if not text_a or not text_b:
        return 0.0
    return float(Levenshtein.normalized_similarity(text_a, text_b))


def compute_pairwise_lexical_metrics(
    susp_text: str,
    src_text: str,
    *,
    remove_stopwords: bool = False,
    lemmatize: bool = False,
) -> dict[str, float]:
    """Compute the 6 non-TF-IDF lexical similarity metrics for one text pair."""
    c_susp = clean_text(susp_text)
    c_src = clean_text(src_text)
    if not c_susp or not c_src:
        return {
            "jaccard_unigram": 0.0,
            "jaccard_bigram": 0.0,
            "dice_similarity": 0.0,
            "normalized_levenshtein": 0.0,
            "token_containment": 0.0,
            "length_ratio": 0.0,
        }

    toks_susp = tokenize_words(c_susp, remove_stopwords=remove_stopwords, lemmatize=lemmatize)
    toks_src = tokenize_words(c_src, remove_stopwords=remove_stopwords, lemmatize=lemmatize)
    if not toks_susp or not toks_src:
        return {
            "jaccard_unigram": 0.0,
            "jaccard_bigram": 0.0,
            "dice_similarity": 0.0,
            "normalized_levenshtein": normalized_levenshtein_similarity(c_susp, c_src),
            "token_containment": 0.0,
            "length_ratio": text_length_ratio(c_susp, c_src),
        }

    u_susp, u_src = set(toks_susp), set(toks_src)
    b_susp = set(generate_word_ngrams(toks_susp, n=2))
    b_src = set(generate_word_ngrams(toks_src, n=2))

    # For identical single-token non-empty texts where bigram sets are empty, treat bigram Jaccard as 1.0
    if not b_susp and not b_src:
        j_bigram = 1.0 if toks_susp == toks_src else 0.0
    else:
        j_bigram = jaccard_similarity_sets(b_susp, b_src)

    return {
        "jaccard_unigram": jaccard_similarity_sets(u_susp, u_src),
        "jaccard_bigram": j_bigram,
        "dice_similarity": dice_similarity_sets(u_susp, u_src),
        "normalized_levenshtein": normalized_levenshtein_similarity(c_susp, c_src),
        "token_containment": token_containment_similarity(u_susp, u_src),
        "length_ratio": text_length_ratio(c_susp, c_src),
    }


class LexicalTfidfPairExtractor:
    """Sparse word (1,2) and char_wb (3,5) TF-IDF pair cosine similarity extractor."""

    def __init__(
        self,
        *,
        word_ngram_range: tuple[int, int] = (1, 2),
        char_ngram_range: tuple[int, int] = (3, 5),
        word_min_df: int = 2,
        char_min_df: int = 3,
        max_df: float = 0.95,
        word_max_features: int = 50000,
        char_max_features: int = 80000,
        sublinear_tf: bool = True,
    ) -> None:
        self.word_ngram_range = tuple(word_ngram_range)
        self.char_ngram_range = tuple(char_ngram_range)
        self.word_min_df = int(word_min_df)
        self.char_min_df = int(char_min_df)
        self.max_df = float(max_df)
        self.word_max_features = int(word_max_features)
        self.char_max_features = int(char_max_features)
        self.sublinear_tf = bool(sublinear_tf)
        self.word_vectorizer: TfidfVectorizer | None = None
        self.char_vectorizer: TfidfVectorizer | None = None

    def fit(self, texts: Sequence[str]) -> "LexicalTfidfPairExtractor":
        """Fit word and character TF-IDF vectorizers strictly on training texts."""
        cleaned = [clean_text(str(t)) for t in texts if clean_text(str(t))]
        if not cleaned:
            raise ValueError("Cannot fit TF-IDF vectorizers on empty training text collection.")

        n_docs = len(cleaned)
        eff_word_min_df = 1 if n_docs < 20 else min(self.word_min_df, max(1, n_docs // 10))
        eff_char_min_df = 1 if n_docs < 20 else min(self.char_min_df, max(1, n_docs // 10))
        eff_max_df = 1.0 if n_docs < 10 else self.max_df

        self.word_vectorizer = TfidfVectorizer(
            ngram_range=self.word_ngram_range,
            min_df=eff_word_min_df,
            max_df=eff_max_df,
            max_features=self.word_max_features,
            sublinear_tf=self.sublinear_tf,
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=self.char_ngram_range,
            min_df=eff_char_min_df,
            max_df=eff_max_df,
            max_features=self.char_max_features,
            sublinear_tf=self.sublinear_tf,
            dtype=np.float32,
        )
        self.word_vectorizer.fit(cleaned)
        self.char_vectorizer.fit(cleaned)
        return self

    def transform_pair_cosines(
        self,
        susp_texts: Sequence[str],
        src_texts: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute sparse pairwise word and char TF-IDF cosine similarities without dense matrices."""
        if self.word_vectorizer is None or self.char_vectorizer is None:
            raise RuntimeError("LexicalTfidfPairExtractor must be fitted before transform_pair_cosines().")
        if len(susp_texts) != len(src_texts):
            raise ValueError("susp_texts and src_texts must have the same length.")
        if len(susp_texts) == 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

        c_susp = [clean_text(str(t)) for t in susp_texts]
        c_src = [clean_text(str(t)) for t in src_texts]

        w_susp = self.word_vectorizer.transform(c_susp)
        w_src = self.word_vectorizer.transform(c_src)
        word_cos = np.asarray(w_susp.multiply(w_src).sum(axis=1)).ravel().astype(np.float32)

        ch_susp = self.char_vectorizer.transform(c_susp)
        ch_src = self.char_vectorizer.transform(c_src)
        char_cos = np.asarray(ch_susp.multiply(ch_src).sum(axis=1)).ravel().astype(np.float32)

        # Ensure empty strings always map cleanly to 0.0
        non_empty = np.array([bool(a) and bool(b) for a, b in zip(c_susp, c_src)], dtype=bool)
        word_cos = np.where(non_empty, np.clip(word_cos, 0.0, 1.0), 0.0).astype(np.float32)
        char_cos = np.where(non_empty, np.clip(char_cos, 0.0, 1.0), 0.0).astype(np.float32)
        return word_cos, char_cos

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)

    @classmethod
    def load(cls, path: str | Path) -> "LexicalTfidfPairExtractor":
        return joblib.load(Path(path))


class SemanticEmbedder:
    """CPU-friendly batch MiniLM embedder with segment pooling for long texts and disk caching."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        device: str = "cpu",
        batch_size: int = 32,
        segment_max_words: int = 180,
        segment_overlap_words: int = 30,
        cache_dir: str | Path | None = None,
        cache_enabled: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = int(batch_size)
        self.segment_max_words = int(segment_max_words)
        self.segment_overlap_words = int(segment_overlap_words)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.cache_enabled = bool(cache_enabled and self.cache_dir is not None)
        self._model: SentenceTransformer | None = None
        self._embedding_dim: int = 384
        self._cache: dict[str, np.ndarray] = {}
        self._cache_loaded: bool = False

    def _load_model(self) -> SentenceTransformer:
        if self._model is None:
            configure_runtime_env()
            try:
                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                    local_files_only=True,
                )
            except Exception:
                self._model = SentenceTransformer(self.model_name, device=self.device)
            if hasattr(self._model, "get_embedding_dimension"):
                dim = self._model.get_embedding_dimension()
            else:
                dim = self._model.get_sentence_embedding_dimension()
            if dim is not None:
                self._embedding_dim = int(dim)
        return self._model

    def _cache_file_path(self) -> Path:
        assert self.cache_dir is not None
        safe_name = self.model_name.replace("/", "__").replace(":", "_")
        return self.cache_dir / f"{safe_name}_cache.npz"

    def _ensure_cache_loaded(self) -> None:
        if not self.cache_enabled or self._cache_loaded:
            return
        self._cache_loaded = True
        cache_path = self._cache_file_path()
        if cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as data:
                keys = data["keys"].tolist()
                vectors = data["vectors"].astype(np.float32)
                if len(vectors) > 0:
                    self._embedding_dim = int(vectors.shape[1])
                self._cache = {str(k): vectors[i] for i, k in enumerate(keys)}

    def flush_cache(self) -> None:
        """Persist in-memory embedding cache to compressed NumPy storage."""
        if not self.cache_enabled or not self._cache:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self._cache_file_path()
        tmp_path = cache_path.with_suffix(".tmp.npz")
        keys = np.array(list(self._cache.keys()), dtype=str)
        vectors = np.vstack(list(self._cache.values())).astype(np.float32)
        np.savez(tmp_path, keys=keys, vectors=vectors)
        tmp_path.replace(cache_path)

    def split_for_encoding(self, text: str) -> list[tuple[str, int]]:
        """Split long text into overlapping word chunks so MiniLM never silently truncates."""
        cleaned = clean_text(text)
        if not cleaned:
            return []
        words = cleaned.split()
        if len(words) <= self.segment_max_words:
            return [(cleaned, len(words))]

        step = max(1, self.segment_max_words - self.segment_overlap_words)
        chunks: list[tuple[str, int]] = []
        for idx in range(0, len(words), step):
            part = words[idx : idx + self.segment_max_words]
            chunks.append((" ".join(part), len(part)))
            if idx + self.segment_max_words >= len(words):
                break
        return chunks

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode texts into L2-normalized embeddings using batch processing and caching."""
        if len(texts) == 0:
            return np.zeros((0, self._embedding_dim), dtype=np.float32)

        self._ensure_cache_loaded()

        per_doc_chunks: list[list[tuple[str, int]]] = [self.split_for_encoding(str(t)) for t in texts]
        unique_missing: dict[str, str] = {}
        for chunks in per_doc_chunks:
            for chunk_txt, _ in chunks:
                key = _text_sha256(chunk_txt)
                if key not in self._cache and key not in unique_missing:
                    unique_missing[key] = chunk_txt

        if unique_missing:
            model = self._load_model()
            miss_keys = list(unique_missing.keys())
            miss_texts = [unique_missing[k] for k in miss_keys]
            chunk_step = 2048
            for start in range(0, len(miss_texts), chunk_step):
                batch_keys = miss_keys[start : start + chunk_step]
                batch_texts = miss_texts[start : start + chunk_step]
                encoded = model.encode(
                    batch_texts,
                    batch_size=self.batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=show_progress,
                    convert_to_numpy=True,
                ).astype(np.float32)
                for k, vec in zip(batch_keys, encoded):
                    self._cache[k] = vec
                self.flush_cache()

        out = np.zeros((len(texts), self._embedding_dim), dtype=np.float32)
        for idx, chunks in enumerate(per_doc_chunks):
            if not chunks:
                continue
            if len(chunks) == 1:
                vec = self._cache[_text_sha256(chunks[0][0])]
                out[idx] = vec
            else:
                pooled = np.zeros(self._embedding_dim, dtype=np.float32)
                total_w = 0.0
                for chunk_txt, weight in chunks:
                    pooled += float(weight) * self._cache[_text_sha256(chunk_txt)]
                    total_w += float(weight)
                norm = float(np.linalg.norm(pooled))
                if norm > 1e-12:
                    out[idx] = pooled / norm
        return out

    def compute_pair_cosines(
        self,
        susp_texts: Sequence[str],
        src_texts: Sequence[str],
        *,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Compute semantic cosine similarity for paired texts with deduplicated batch encoding."""
        if len(susp_texts) != len(src_texts):
            raise ValueError("susp_texts and src_texts must have the same length.")
        if len(susp_texts) == 0:
            return np.array([], dtype=np.float32)

        all_unique = list(dict.fromkeys([clean_text(str(t)) for t in list(susp_texts) + list(src_texts)]))
        unique_embs = self.encode_texts(all_unique, show_progress=show_progress)
        emb_map = {txt: unique_embs[i] for i, txt in enumerate(all_unique)}

        scores = np.zeros(len(susp_texts), dtype=np.float32)
        for i, (sa, sb) in enumerate(zip(susp_texts, src_texts)):
            ca, cb = clean_text(str(sa)), clean_text(str(sb))
            if not ca or not cb:
                scores[i] = 0.0
            else:
                scores[i] = safe_cosine_from_vectors(emb_map[ca], emb_map[cb])
        return scores


class FeaturePipeline:
    """End-to-end feature extraction pipeline generating all 9 lexical and semantic features."""

    def __init__(
        self,
        *,
        tfidf_extractor: LexicalTfidfPairExtractor | None = None,
        semantic_embedder: SemanticEmbedder | None = None,
        remove_stopwords: bool = False,
        lemmatize: bool = False,
    ) -> None:
        self.tfidf_extractor = tfidf_extractor or LexicalTfidfPairExtractor()
        self.semantic_embedder = semantic_embedder or SemanticEmbedder()
        self.remove_stopwords = bool(remove_stopwords)
        self.lemmatize = bool(lemmatize)

    @classmethod
    def from_config(cls, config: dict[str, Any], paths: dict[str, Path]) -> "FeaturePipeline":
        feat_cfg = config.get("features", {})
        w_cfg = feat_cfg.get("word_tfidf", {})
        c_cfg = feat_cfg.get("char_tfidf", {})
        s_cfg = feat_cfg.get("semantic", {})
        prep_cfg = config.get("preprocessing", {})

        tfidf = LexicalTfidfPairExtractor(
            word_ngram_range=tuple(w_cfg.get("ngram_range", [1, 2])),
            char_ngram_range=tuple(c_cfg.get("ngram_range", [3, 5])),
            word_min_df=int(w_cfg.get("min_df", 2)),
            char_min_df=int(c_cfg.get("min_df", 3)),
            max_df=float(w_cfg.get("max_df", 0.95)),
            word_max_features=int(w_cfg.get("max_features", 50000)),
            char_max_features=int(c_cfg.get("max_features", 80000)),
            sublinear_tf=bool(w_cfg.get("sublinear_tf", True)),
        )
        embedder = SemanticEmbedder(
            model_name=str(s_cfg.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")),
            device=str(s_cfg.get("device", "cpu")),
            batch_size=int(s_cfg.get("batch_size", 32)),
            segment_max_words=int(s_cfg.get("segment_max_words", 180)),
            segment_overlap_words=int(s_cfg.get("segment_overlap_words", 30)),
            cache_dir=paths.get("embedding_cache_dir"),
            cache_enabled=bool(s_cfg.get("cache_enabled", True)),
        )
        return cls(
            tfidf_extractor=tfidf,
            semantic_embedder=embedder,
            remove_stopwords=bool(prep_cfg.get("remove_stopwords", False)),
            lemmatize=bool(prep_cfg.get("lemmatize", False)),
        )

    def fit(self, train_df: pd.DataFrame) -> "FeaturePipeline":
        """Fit TF-IDF vectorizers strictly on the training split texts."""
        train_texts = pd.concat(
            [train_df["suspicious_text"].astype(str), train_df["source_text"].astype(str)],
            ignore_index=True,
        ).tolist()
        self.tfidf_extractor.fit(train_texts)
        return self

    def transform(
        self,
        pairs_df: pd.DataFrame,
        *,
        show_progress: bool = False,
    ) -> pd.DataFrame:
        """Compute all 9 similarity features for a pairs DataFrame."""
        if pairs_df.empty:
            empty_cols = list(pairs_df.columns) + [c for c in ALL_FEATURE_COLUMNS if c not in pairs_df.columns]
            return pd.DataFrame(columns=empty_cols)

        susp_texts = pairs_df["suspicious_text"].astype(str).tolist()
        src_texts = pairs_df["source_text"].astype(str).tolist()

        word_cos, char_cos = self.tfidf_extractor.transform_pair_cosines(susp_texts, src_texts)
        semantic_cos = self.semantic_embedder.compute_pair_cosines(
            susp_texts,
            src_texts,
            show_progress=show_progress,
        )

        lex_rows = [
            compute_pairwise_lexical_metrics(
                sa,
                sb,
                remove_stopwords=self.remove_stopwords,
                lemmatize=self.lemmatize,
            )
            for sa, sb in tqdm(
                zip(susp_texts, src_texts),
                total=len(susp_texts),
                desc="Computing lexical similarity features",
                disable=not show_progress,
            )
        ]
        lex_df = pd.DataFrame(lex_rows)

        out = pairs_df.reset_index(drop=True).copy()
        out["word_tfidf_cosine"] = word_cos
        out["char_tfidf_cosine"] = char_cos
        for col in [
            "jaccard_unigram",
            "jaccard_bigram",
            "dice_similarity",
            "normalized_levenshtein",
            "token_containment",
            "length_ratio",
        ]:
            out[col] = lex_df[col].astype(np.float32)
        out["semantic_cosine"] = semantic_cos.astype(np.float32)
        return out

    def save_artifacts(self, models_dir: str | Path) -> dict[str, Path]:
        """Persist fitted TF-IDF vectorizers and feature schema cleanly."""
        out_dir = Path(models_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tfidf_path = out_dir / "tfidf_extractors.joblib"
        schema_path = out_dir / "feature_schema.json"

        self.tfidf_extractor.save(tfidf_path)
        schema = {
            "lexical_features": LEXICAL_FEATURE_COLUMNS,
            "semantic_features": SEMANTIC_FEATURE_COLUMNS,
            "all_features": ALL_FEATURE_COLUMNS,
            "semantic_model_name": self.semantic_embedder.model_name,
            "word_ngram_range": list(self.tfidf_extractor.word_ngram_range),
            "char_ngram_range": list(self.tfidf_extractor.char_ngram_range),
            "remove_stopwords": self.remove_stopwords,
            "lemmatize": self.lemmatize,
        }
        schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
        return {"tfidf_path": tfidf_path, "schema_path": schema_path}


def save_feature_splits_parquet(
    features_df: pd.DataFrame,
    features_dir: str | Path,
) -> dict[str, Path]:
    """Save train, validation, test, and combined feature datasets as Parquet."""
    out_dir = Path(features_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    all_path = out_dir / "all_features.parquet"
    features_df.to_parquet(all_path, index=False)
    saved["all"] = all_path
    if "split" in features_df.columns:
        for sp in ("train", "val", "test"):
            sp_df = features_df[features_df["split"] == sp]
            if not sp_df.empty:
                sp_path = out_dir / f"{sp}_features.parquet"
                sp_df.to_parquet(sp_path, index=False)
                saved[sp] = sp_path
    return saved
