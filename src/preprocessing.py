"""Text preprocessing, segmentation with offset preservation, negative sampling, and leakage-safe splitting."""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import PunktSentenceTokenizer, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.config import configure_runtime_env
from src.dataset import read_raw_text


_STOPWORDS_CACHE: dict[str, set[str]] = {}
_LEMMATIZER: WordNetLemmatizer | None = None
_SENT_TOKENIZER: PunktSentenceTokenizer | None = None


def _get_stopwords(lang: str = "english") -> set[str]:
    if lang not in _STOPWORDS_CACHE:
        configure_runtime_env()
        _STOPWORDS_CACHE[lang] = set(stopwords.words(lang))
    return _STOPWORDS_CACHE[lang]


def _get_lemmatizer() -> WordNetLemmatizer:
    global _LEMMATIZER
    if _LEMMATIZER is None:
        configure_runtime_env()
        _LEMMATIZER = WordNetLemmatizer()
    return _LEMMATIZER


def _get_sentence_tokenizer() -> PunktSentenceTokenizer:
    global _SENT_TOKENIZER
    if _SENT_TOKENIZER is None:
        configure_runtime_env()
        _SENT_TOKENIZER = PunktSentenceTokenizer()
    return _SENT_TOKENIZER


def clean_text(
    text: str,
    *,
    unicode_norm: str = "NFKC",
    lowercase: bool = True,
    normalize_whitespace: bool = True,
) -> str:
    """Clean and normalize text without mutating original caller strings."""
    if not text:
        return ""
    out = text.replace("\ufeff", "")
    out = unicodedata.normalize(unicode_norm, out) if unicode_norm else out
    if lowercase:
        out = out.lower()
    if normalize_whitespace:
        out = re.sub(r"\s+", " ", out).strip()
    return out


def tokenize_words(
    text: str,
    *,
    unicode_norm: str = "NFKC",
    lowercase: bool = True,
    remove_stopwords: bool = False,
    lemmatize: bool = False,
    keep_punctuation: bool = False,
    stopword_lang: str = "english",
) -> list[str]:
    """Tokenize text into words with optional stopword removal and lemmatization."""
    cleaned = clean_text(
        text,
        unicode_norm=unicode_norm,
        lowercase=lowercase,
        normalize_whitespace=True,
    )
    if not cleaned:
        return []

    configure_runtime_env()
    try:
        tokens = word_tokenize(cleaned)
    except LookupError:
        tokens = re.findall(r"\w+|[^\w\s]", cleaned)

    if not keep_punctuation:
        tokens = [tok for tok in tokens if any(ch.isalnum() for ch in tok)]

    if remove_stopwords:
        sw = _get_stopwords(stopword_lang)
        tokens = [tok for tok in tokens if tok.lower() not in sw]

    if lemmatize:
        lem = _get_lemmatizer()
        tokens = [lem.lemmatize(tok) for tok in tokens]

    return tokens


def preprocess_text(
    text: str,
    *,
    unicode_norm: str = "NFKC",
    lowercase: bool = True,
    normalize_whitespace: bool = True,
    remove_stopwords: bool = False,
    lemmatize: bool = False,
) -> str:
    """Apply configurable cleaning, optional stopword removal, and optional lemmatization."""
    if not remove_stopwords and not lemmatize:
        return clean_text(
            text,
            unicode_norm=unicode_norm,
            lowercase=lowercase,
            normalize_whitespace=normalize_whitespace,
        )
    tokens = tokenize_words(
        text,
        unicode_norm=unicode_norm,
        lowercase=lowercase,
        remove_stopwords=remove_stopwords,
        lemmatize=lemmatize,
    )
    return " ".join(tokens)


def generate_word_ngrams(tokens: Sequence[str], n: int = 2) -> list[tuple[str, ...]]:
    """Generate contiguous word n-grams from a token sequence."""
    if n <= 0 or len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def generate_char_ngrams(text: str, n: int = 3) -> list[str]:
    """Generate character n-grams from normalized text."""
    if n <= 0 or len(text) < n:
        return []
    return [text[i : i + n] for i in range(len(text) - n + 1)]


def segment_sentences_with_offsets(
    raw_text: str,
    *,
    min_chars: int = 20,
) -> list[dict[str, Any]]:
    """Segment raw text into sentences while preserving exact raw character offsets."""
    if not raw_text or not raw_text.strip():
        return []

    tokenizer = _get_sentence_tokenizer()
    spans = list(tokenizer.span_tokenize(raw_text))
    segments: list[dict[str, Any]] = []
    for start, end in spans:
        # Trim leading/trailing whitespace without breaking exact slice alignment
        while start < end and raw_text[start].isspace():
            start += 1
        while end > start and raw_text[end - 1].isspace():
            end -= 1
        if end - start < min_chars:
            continue
        segments.append(
            {
                "text": raw_text[start:end],
                "start": start,
                "end": end,
            }
        )
    return segments


def segment_passages_with_offsets(
    raw_text: str,
    *,
    window_words: int = 120,
    overlap_words: int = 40,
    min_chars: int = 50,
) -> list[dict[str, Any]]:
    """Segment raw text into overlapping word windows preserving exact raw character offsets."""
    if not raw_text or not raw_text.strip():
        return []

    word_spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", raw_text)]
    if not word_spans:
        return []

    if len(word_spans) <= window_words:
        start, end = word_spans[0][0], word_spans[-1][1]
        snippet = raw_text[start:end]
        if len(snippet) < min_chars:
            return []
        return [{"text": snippet, "start": start, "end": end, "word_count": len(word_spans)}]

    step = max(1, window_words - overlap_words)
    passages: list[dict[str, Any]] = []
    for i in range(0, len(word_spans), step):
        chunk = word_spans[i : i + window_words]
        start, end = chunk[0][0], chunk[-1][1]
        snippet = raw_text[start:end]
        if len(snippet) >= min_chars:
            passages.append({"text": snippet, "start": start, "end": end, "word_count": len(chunk)})
        if i + window_words >= len(word_spans):
            break
    return passages


def _normalized_pair_signature(susp_text: str, src_text: str) -> str:
    s1 = clean_text(susp_text)
    s2 = clean_text(src_text)
    return hashlib.sha256(f"{s1}\n<<<>>>\n{s2}".encode("utf-8")).hexdigest()


def deduplicate_pairs(pairs_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove duplicate (suspicious_text, source_text) pairs using normalized text hashes."""
    if pairs_df.empty:
        return pairs_df.copy(), {"before": 0, "after": 0, "removed": 0}

    sigs = [
        _normalized_pair_signature(str(r["suspicious_text"]), str(r["source_text"]))
        for r in pairs_df.to_dict("records")
    ]
    out = pairs_df.copy()
    out["_pair_sig"] = sigs
    before = len(out)
    out = out.drop_duplicates(subset=["_pair_sig"], keep="first").drop(columns=["_pair_sig"]).reset_index(drop=True)
    after = len(out)
    return out, {"before": before, "after": after, "removed": before - after}


class _UnionFind:
    """Disjoint-set structure for connected-component leakage grouping."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        if item not in self.parent:
            self.parent[item] = item
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def assign_leakage_safe_splits(
    positive_pairs_df: pd.DataFrame,
    *,
    doc_duplicate_groups: dict[str, str] | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Split positive pairs into train/val/test by document-relationship connected components.

    Guarantees that suspicious docs, source docs, duplicate content groups, and identical
    passage texts never cross between splits.
    """
    if positive_pairs_df.empty:
        out = positive_pairs_df.copy()
        out["split"] = pd.Series(dtype=str)
        return out, {"components": 0, "counts": {"train": 0, "val": 0, "test": 0}}

    uf = _UnionFind()
    for row in positive_pairs_df.to_dict("records"):
        s_node = f"doc::{row['suspicious_document_id']}"
        r_node = f"doc::{row['source_document_id']}"
        uf.union(s_node, r_node)

        if doc_duplicate_groups:
            if row["suspicious_document_id"] in doc_duplicate_groups:
                uf.union(s_node, f"dup::{doc_duplicate_groups[row['suspicious_document_id']]}")
            if row["source_document_id"] in doc_duplicate_groups:
                uf.union(r_node, f"dup::{doc_duplicate_groups[row['source_document_id']]}")

        s_hash = hashlib.sha256(clean_text(str(row["suspicious_text"])).encode("utf-8")).hexdigest()[:16]
        r_hash = hashlib.sha256(clean_text(str(row["source_text"])).encode("utf-8")).hexdigest()[:16]
        uf.union(s_node, f"txt::{s_hash}")
        uf.union(r_node, f"txt::{r_hash}")

    comp_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(positive_pairs_df.to_dict("records")):
        comp = uf.find(f"doc::{row['suspicious_document_id']}")
        comp_to_indices[comp].append(idx)

    rng = random.Random(seed)
    components = list(comp_to_indices.items())
    rng.shuffle(components)
    # Sort larger components first after deterministic tie-breaking shuffle for closer ratio balance
    components.sort(key=lambda kv: len(kv[1]), reverse=True)

    total = len(positive_pairs_df)
    target_ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    split_counts = {"train": 0, "val": 0, "test": 0}
    idx_to_split: dict[int, str] = {}

    for _, indices in components:
        # Ensure empty splits get populated before filling largest deficit
        empty_splits = [sp for sp, cnt in split_counts.items() if cnt == 0]
        if empty_splits:
            chosen = max(empty_splits, key=lambda sp: target_ratios[sp])
        else:
            chosen = max(
                target_ratios.keys(),
                key=lambda sp: (target_ratios[sp] * total) - split_counts[sp],
            )
        split_counts[chosen] += len(indices)
        for idx in indices:
            idx_to_split[idx] = chosen

    out = positive_pairs_df.copy().reset_index(drop=True)
    out["split"] = [idx_to_split[i] for i in range(len(out))]
    out["component_id"] = [uf.find(f"doc::{d}") for d in out["suspicious_document_id"]]
    return out, {"components": len(components), "counts": split_counts}


def generate_within_split_negatives(
    positive_split_df: pd.DataFrame,
    documents_df: pd.DataFrame,
    *,
    unrelated_ratio: float = 1.0,
    hard_negative_ratio: float = 0.5,
    window_words: int = 120,
    overlap_words: int = 40,
    min_chars: int = 50,
    max_chars: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate unrelated and hard negative pairs strictly within each split.

    Note: Unannotated PAN corpus passages used as negative samples may rarely contain
    unknown or unannotated similarities.
    """
    if positive_split_df.empty:
        return pd.DataFrame()

    rng = random.Random(seed)
    doc_txt_map = documents_df.set_index("doc_id")["txt_path"].to_dict()
    doc_lang_map = documents_df.set_index("doc_id")["language"].to_dict()

    # Track annotated positive (susp, src) pairs so we never sample them as negatives
    known_pos_links = set(
        zip(
            positive_split_df["suspicious_document_id"],
            positive_split_df["source_document_id"],
        )
    )

    # Disjointly assign extra unreferenced English source duplicate-groups across splits
    used_sources = set(positive_split_df["source_document_id"])
    doc_dup_map = (
        documents_df.set_index("doc_id")["duplicate_group_id"].to_dict()
        if "duplicate_group_id" in documents_df.columns
        else {}
    )
    used_dup_groups = {doc_dup_map.get(d, d) for d in used_sources} | {
        doc_dup_map.get(d, d) for d in set(positive_split_df["suspicious_document_id"])
    }
    dup_group_to_extra: dict[str, list[str]] = defaultdict(list)
    for r in documents_df.to_dict("records"):
        did = r["doc_id"]
        dgrp = doc_dup_map.get(did, did)
        if (
            r.get("role") == "source"
            and r.get("has_txt")
            and did not in used_sources
            and dgrp not in used_dup_groups
            and str(r.get("language", "en")).lower() == "en"
        ):
            dup_group_to_extra[dgrp].append(did)

    extra_groups = list(dup_group_to_extra.values())
    rng.shuffle(extra_groups)

    splits = ["train", "val", "test"]
    split_weights = [
        max(1, int((positive_split_df["split"] == sp).sum()))
        for sp in splits
    ]
    extra_by_split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    total_w = sum(split_weights)
    cursor = 0
    for sp, w in zip(splits, split_weights):
        take = int(round(len(extra_groups) * (w / total_w))) if sp != "test" else len(extra_groups) - cursor
        for grp in extra_groups[cursor : cursor + take]:
            extra_by_split[sp].extend(grp)
        cursor += take

    # Build positive exclusion intervals & per-split normalized text sets to guarantee zero cross-split text overlap
    susp_pos_spans: dict[str, list[tuple[int, int]]] = defaultdict(list)
    split_texts: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for r in positive_split_df.to_dict("records"):
        sp = str(r["split"])
        split_texts.setdefault(sp, set()).add(clean_text(str(r["suspicious_text"])))
        split_texts[sp].add(clean_text(str(r["source_text"])))
        if "suspicious_offset" in r and "suspicious_length" in r:
            off = int(r["suspicious_offset"])
            ln = int(r["suspicious_length"])
            susp_pos_spans[r["suspicious_document_id"]].append((off, off + ln))

    def _overlaps_positive(doc_id: str, start: int, end: int) -> bool:
        for ps, pe in susp_pos_spans.get(doc_id, ()):
            if start < pe and end > ps:
                return True
        return False

    def _get_passages(doc_id: str, limit: int = 6, exclude_pos_spans: bool = False) -> list[dict[str, Any]]:
        txt_str = doc_txt_map.get(doc_id)
        if not isinstance(txt_str, str) or not txt_str:
            return []
        raw = read_raw_text(Path(txt_str))
        passages = segment_passages_with_offsets(
            raw,
            window_words=window_words,
            overlap_words=overlap_words,
            min_chars=min_chars,
        )
        if exclude_pos_spans and passages:
            passages = [p for p in passages if not _overlaps_positive(doc_id, int(p["start"]), int(p["end"]))]
        if len(passages) > limit:
            passages = rng.sample(passages, limit)
        return passages

    neg_rows: list[dict[str, Any]] = []
    neg_counter = 0

    for split_name in splits:
        sp_pos = positive_split_df[positive_split_df["split"] == split_name]
        if sp_pos.empty:
            continue

        sp_susp_docs = sorted(set(sp_pos["suspicious_document_id"]))
        sp_src_docs = sorted(set(sp_pos["source_document_id"]).union(extra_by_split[split_name]))
        # Cap source pool per split for laptop RAM & speed while ensuring variety
        if len(sp_src_docs) > max(40, len(sp_susp_docs) * 3):
            rng.shuffle(sp_src_docs)
            sp_src_docs = sp_src_docs[: max(40, len(sp_susp_docs) * 3)]

        # Collect candidate source passages for this split
        src_pool: list[dict[str, Any]] = []
        for sdoc in sp_src_docs:
            for p in _get_passages(sdoc, limit=3):
                src_pool.append({"doc_id": sdoc, **p})

        if not src_pool:
            continue

        # Collect candidate suspicious passages (excluding annotated plagiarism intervals)
        susp_pool: list[dict[str, Any]] = []
        for xdoc in sp_susp_docs:
            for p in _get_passages(xdoc, limit=4, exclude_pos_spans=True):
                susp_pool.append({"doc_id": xdoc, **p})

        if not susp_pool:
            for xdoc in sp_susp_docs:
                for p in _get_passages(xdoc, limit=4, exclude_pos_spans=False):
                    susp_pool.append({"doc_id": xdoc, **p})
        if not susp_pool:
            continue

        other_split_texts = set().union(*(v for k, v in split_texts.items() if k != split_name))

        n_pos = len(sp_pos)
        n_unrelated = int(round(n_pos * unrelated_ratio))
        n_hard = int(round(n_pos * hard_negative_ratio))

        # 1. Sample unrelated negatives
        attempts = 0
        added_unrelated = 0
        max_attempts = max(50, n_unrelated * 12)
        while added_unrelated < n_unrelated and attempts < max_attempts:
            attempts += 1
            sp_item = rng.choice(susp_pool)
            sr_item = rng.choice(src_pool)
            if (sp_item["doc_id"], sr_item["doc_id"]) in known_pos_links:
                continue
            s_txt = sp_item["text"][:max_chars]
            r_txt = sr_item["text"][:max_chars]
            cs, cr = clean_text(s_txt), clean_text(r_txt)
            if cs in other_split_texts or cr in other_split_texts:
                continue
            if _quick_jaccard(cs, cr) > 0.25:
                continue
            split_texts[split_name].update((cs, cr))
            neg_rows.append(
                _make_negative_row(
                    neg_counter,
                    sp_item,
                    sr_item,
                    s_txt,
                    r_txt,
                    split_name,
                    "unrelated",
                )
            )
            neg_counter += 1
            added_unrelated += 1

        # 2. Sample hard negatives via TF-IDF similarity among unlinked documents in same split
        if n_hard > 0 and len(src_pool) >= 2:
            added_hard = _sample_hard_negatives(
                susp_pool=susp_pool,
                src_pool=src_pool,
                known_pos_links=known_pos_links,
                other_split_texts=other_split_texts,
                target_count=n_hard,
                split_name=split_name,
                max_chars=max_chars,
                start_idx=neg_counter,
                rng=rng,
            )
            for hr in added_hard:
                split_texts[split_name].add(clean_text(hr["suspicious_text"]))
                split_texts[split_name].add(clean_text(hr["source_text"]))
            neg_rows.extend(added_hard)
            neg_counter += len(added_hard)

    return pd.DataFrame(neg_rows)


def _quick_jaccard(a: str, b: str) -> float:
    sa = set(clean_text(a).split())
    sb = set(clean_text(b).split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _make_negative_row(
    idx: int,
    susp_item: dict[str, Any],
    src_item: dict[str, Any],
    susp_txt: str,
    src_txt: str,
    split_name: str,
    negative_type: str,
) -> dict[str, Any]:
    return {
        "pair_id": f"neg_{idx:06d}",
        "suspicious_document_id": susp_item["doc_id"],
        "source_document_id": src_item["doc_id"],
        "suspicious_text": susp_txt,
        "source_text": src_txt,
        "suspicious_offset": int(susp_item["start"]),
        "suspicious_length": len(susp_txt),
        "source_offset": int(src_item["start"]),
        "source_length": len(src_txt),
        "plagiarism_type": "none",
        "obfuscation": "none",
        "negative_type": negative_type,
        "label": 0,
        "split": split_name,
    }


def _sample_hard_negatives(
    *,
    susp_pool: list[dict[str, Any]],
    src_pool: list[dict[str, Any]],
    known_pos_links: set[tuple[str, str]],
    other_split_texts: set[str],
    target_count: int,
    split_name: str,
    max_chars: int,
    start_idx: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    src_texts = [clean_text(s["text"][:max_chars]) for s in src_pool]
    susp_sample = susp_pool if len(susp_pool) <= target_count * 3 else rng.sample(susp_pool, target_count * 3)
    susp_texts = [clean_text(s["text"][:max_chars]) for s in susp_sample]

    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=20000, dtype=np.float32)
    try:
        src_mat = vec.fit_transform(src_texts)
        susp_mat = vec.transform(susp_texts)
    except ValueError:
        return []

    rows: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, int, int]] = set()
    idx_counter = start_idx

    # Compute row-batch cosine similarities so large splits never allocate a huge dense matrix
    candidates: list[tuple[float, int, int]] = []
    batch = 256
    for start in range(0, susp_mat.shape[0], batch):
        sims = linear_kernel(susp_mat[start : start + batch], src_mat)
        for bi in range(sims.shape[0]):
            i = start + bi
            top_js = np.argpartition(sims[bi], -min(5, sims.shape[1]))[-min(5, sims.shape[1]):]
            for j in top_js:
                score = float(sims[bi, j])
                if 0.08 <= score < 0.80:
                    candidates.append((score, i, int(j)))

    candidates.sort(key=lambda x: x[0], reverse=True)
    for _, i, j in candidates:
        if len(rows) >= target_count:
            break
        sp_item = susp_sample[i]
        sr_item = src_pool[j]
        if (sp_item["doc_id"], sr_item["doc_id"]) in known_pos_links:
            continue
        key = (sp_item["doc_id"], sr_item["doc_id"], int(sp_item["start"]), int(sr_item["start"]))
        if key in seen_pairs:
            continue
        s_txt = sp_item["text"][:max_chars]
        r_txt = sr_item["text"][:max_chars]
        if clean_text(s_txt) in other_split_texts or clean_text(r_txt) in other_split_texts:
            continue
        seen_pairs.add(key)
        rows.append(_make_negative_row(idx_counter, sp_item, sr_item, s_txt, r_txt, split_name, "hard_negative"))
        idx_counter += 1

    return rows


def apply_preprocessing_columns(
    pairs_df: pd.DataFrame,
    *,
    unicode_norm: str = "NFKC",
    lowercase: bool = True,
    normalize_whitespace: bool = True,
    remove_stopwords: bool = False,
    lemmatize: bool = False,
) -> pd.DataFrame:
    """Attach preprocessed text columns while preserving original raw text columns."""
    out = pairs_df.copy()
    out["suspicious_text_clean"] = [
        preprocess_text(
            str(t),
            unicode_norm=unicode_norm,
            lowercase=lowercase,
            normalize_whitespace=normalize_whitespace,
            remove_stopwords=remove_stopwords,
            lemmatize=lemmatize,
        )
        for t in out["suspicious_text"]
    ]
    out["source_text_clean"] = [
        preprocess_text(
            str(t),
            unicode_norm=unicode_norm,
            lowercase=lowercase,
            normalize_whitespace=normalize_whitespace,
            remove_stopwords=remove_stopwords,
            lemmatize=lemmatize,
        )
        for t in out["source_text"]
    ]
    return out


def verify_no_data_leakage(
    pairs_df: pd.DataFrame,
    *,
    doc_duplicate_groups: dict[str, str] | None = None,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Verify zero cross-split leakage across document IDs, duplicate groups, and exact passages."""
    splits = sorted(pairs_df["split"].dropna().unique())
    report: dict[str, Any] = {
        "passed": True,
        "splits_present": splits,
        "suspicious_doc_overlap": {},
        "source_doc_overlap": {},
        "duplicate_group_overlap": {},
        "passage_text_overlap": {},
    }

    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            pair_key = f"{s1}_vs_{s2}"
            df1 = pairs_df[pairs_df["split"] == s1]
            df2 = pairs_df[pairs_df["split"] == s2]

            susp_ov = set(df1["suspicious_document_id"]) & set(df2["suspicious_document_id"])
            src_ov = set(df1["source_document_id"]) & set(df2["source_document_id"])
            report["suspicious_doc_overlap"][pair_key] = len(susp_ov)
            report["source_doc_overlap"][pair_key] = len(src_ov)

            if doc_duplicate_groups:
                d1 = {doc_duplicate_groups.get(d, d) for d in df1["suspicious_document_id"]} | {
                    doc_duplicate_groups.get(d, d) for d in df1["source_document_id"]
                }
                d2 = {doc_duplicate_groups.get(d, d) for d in df2["suspicious_document_id"]} | {
                    doc_duplicate_groups.get(d, d) for d in df2["source_document_id"]
                }
                dup_ov = d1 & d2
            else:
                dup_ov = set()
            report["duplicate_group_overlap"][pair_key] = len(dup_ov)

            txt1 = {clean_text(str(t)) for t in df1["suspicious_text"]} | {
                clean_text(str(t)) for t in df1["source_text"]
            }
            txt2 = {clean_text(str(t)) for t in df2["suspicious_text"]} | {
                clean_text(str(t)) for t in df2["source_text"]
            }
            txt_ov = txt1 & txt2
            report["passage_text_overlap"][pair_key] = len(txt_ov)

            if susp_ov or src_ov or dup_ov or txt_ov:
                report["passed"] = False

    if raise_on_error and not report["passed"]:
        raise AssertionError(f"Data leakage detected across splits: {report}")
    return report
