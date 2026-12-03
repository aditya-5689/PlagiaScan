"""PAN Plagiarism Corpus discovery, XML annotation parsing, and dataset profiling."""

from __future__ import annotations

import hashlib
import random
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import defusedxml.ElementTree as ET
import pandas as pd
from tqdm.auto import tqdm


class ExternalAnnotationsMissingError(RuntimeError):
    """Raised when external plagiarism annotations with source references are absent."""


NON_DOCUMENT_TEXT_NAMES = {
    "readme.txt",
    "retrieval-task.txt",
    "license.txt",
    "citation.txt",
}


@dataclass(frozen=True)
class ProfileSpec:
    """Dataset profile configuration controlling corpus sampling limits."""

    name: str
    max_suspicious_docs: int | None
    max_pairs: int | None
    description: str


def get_profile_spec(config: dict[str, Any], profile_name: str | None = None) -> ProfileSpec:
    """Return the configured dataset profile specification."""
    ds_cfg = config.get("dataset", {})
    name = profile_name or ds_cfg.get("active_profile", "development")
    profiles = ds_cfg.get("profiles", {})
    if name not in profiles:
        raise ValueError(f"Unknown dataset profile '{name}'. Available: {sorted(profiles.keys())}")
    raw = profiles[name]
    return ProfileSpec(
        name=name,
        max_suspicious_docs=raw.get("max_suspicious_docs"),
        max_pairs=raw.get("max_pairs"),
        description=str(raw.get("description", "")),
    )


def read_raw_text(txt_path: Path) -> str:
    """Read raw text preserving exact newline characters for PAN character offsets."""
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            with txt_path.open("r", encoding=encoding, newline="") as fh:
                return fh.read()
        except UnicodeDecodeError:
            continue
    return txt_path.read_text(encoding="utf-8", errors="replace")


def compute_file_md5(path: Path) -> str:
    """Compute MD5 hex digest of raw file bytes."""
    hasher = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_text_sha256(text: str) -> str:
    """Compute SHA-256 hex digest of normalized whitespace text for duplicate checks."""
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _safe_int(value: str | None) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        return int(str(value).strip())
    except ValueError:
        return None


def parse_document_xml(xml_path: Path) -> dict[str, Any]:
    """Parse a PAN document XML file safely using defusedxml.

    Returns document metadata, parsed plagiarism features, and any parse errors.
    """
    result: dict[str, Any] = {
        "reference": None,
        "authors": None,
        "title": None,
        "language": None,
        "md5_xml": None,
        "annotations": [],
        "invalid_annotations": [],
        "parse_error": None,
    }
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as exc:  # noqa: BLE001 - report malformed XML cleanly
        result["parse_error"] = f"{type(exc).__name__}: {exc}"
        return result

    if root is None or root.tag != "document":
        result["parse_error"] = f"Unexpected root XML element: {getattr(root, 'tag', None)}"
        return result

    result["reference"] = root.attrib.get("reference")

    for feat in root.findall("feature"):
        feat_name = feat.attrib.get("name", "")
        if feat_name == "about":
            result["authors"] = feat.attrib.get("authors")
            result["title"] = feat.attrib.get("title")
            result["language"] = feat.attrib.get("lang")
        elif feat_name == "md5Hash":
            result["md5_xml"] = feat.attrib.get("value")
        elif feat_name == "plagiarism":
            _parse_plagiarism_feature(feat.attrib, xml_path, result)

    return result


def _parse_plagiarism_feature(
    attrib: dict[str, str],
    xml_path: Path,
    out: dict[str, Any],
) -> None:
    """Parse a single <feature name='plagiarism'> element with validation."""
    this_offset = _safe_int(attrib.get("this_offset"))
    this_length = _safe_int(attrib.get("this_length"))
    source_ref = attrib.get("source_reference")
    if source_ref is not None:
        source_ref = source_ref.strip() or None

    source_offset = _safe_int(attrib.get("source_offset"))
    source_length = _safe_int(attrib.get("source_length"))

    obfuscation = attrib.get("obfuscation")
    if not obfuscation:
        if attrib.get("type") == "simulated":
            obfuscation = "simulated"
        else:
            obfuscation = attrib.get("manual_obfuscation", "unknown")

    record = {
        "xml_path": str(xml_path),
        "plagiarism_type": attrib.get("type", "unknown"),
        "obfuscation": obfuscation or "unknown",
        "this_language": attrib.get("this_language") or out.get("language") or "unknown",
        "this_offset": this_offset,
        "this_length": this_length,
        "source_reference": source_ref,
        "source_language": attrib.get("source_language"),
        "source_offset": source_offset,
        "source_length": source_length,
        "is_external": bool(source_ref),
    }

    reasons: list[str] = []
    if this_offset is None or this_length is None:
        reasons.append("missing_or_non_integer_this_span")
    elif this_offset < 0 or this_length <= 0:
        reasons.append("non_positive_or_negative_this_span")

    if source_ref is not None:
        if source_offset is None or source_length is None:
            reasons.append("missing_or_non_integer_source_span")
        elif source_offset < 0 or source_length <= 0:
            reasons.append("non_positive_or_negative_source_span")

    if reasons:
        out["invalid_annotations"].append({**record, "invalid_reason": ";".join(reasons)})
    else:
        out["annotations"].append(record)


def _infer_corpus_subset(path: Path, corpus_root: Path) -> str:
    """Infer PAN subset label (external/intrinsic/flat) from relative path."""
    try:
        rel_parts = [p.lower() for p in path.relative_to(corpus_root).parts]
    except ValueError:
        rel_parts = [p.lower() for p in path.parts]
    for part in rel_parts:
        if "external" in part:
            return "external-detection-corpus"
        if "intrinsic" in part:
            return "intrinsic-detection-corpus"
    return "unspecified"


def _infer_role(
    stem: str,
    path: Path,
    has_plagiarism_features: bool,
) -> str:
    """Determine whether a document is a source or suspicious document."""
    lowered_stem = stem.lower()
    lowered_parts = " ".join(p.lower() for p in path.parts)
    if "source-document" in lowered_stem or "source-document" in lowered_parts or "source" in lowered_parts:
        if "suspicious" not in lowered_stem:
            return "source"
    if (
        "suspicious-document" in lowered_stem
        or "suspicious-document" in lowered_parts
        or "suspicious" in lowered_parts
        or has_plagiarism_features
    ):
        return "suspicious"
    return "unknown"


def resolve_source_reference(
    source_ref: str | None,
    source_lookup: dict[str, str],
) -> str | None:
    """Resolve an XML source_reference string to a canonical source doc_id."""
    if not source_ref:
        return None
    ref_name = Path(source_ref.replace("\\", "/")).name
    ref_stem = Path(ref_name).stem
    return source_lookup.get(ref_name) or source_lookup.get(ref_stem)


def discover_corpus(
    corpus_root: str | Path,
    *,
    compute_text_stats: bool = True,
    max_suspicious_docs: int | None = None,
    seed: int = 42,
    show_progress: bool = False,
) -> dict[str, Any]:
    """Recursively discover PAN TXT/XML files, parse metadata & annotations, and audit quality.

    Works without assuming a fixed internal folder hierarchy (supports PAN-PC-11, PAN-PC-10,
    or custom nested layouts).
    """
    root = Path(corpus_root)
    if not root.exists():
        raise FileNotFoundError(f"Corpus root does not exist: {root}")

    all_txts: list[Path] = []
    all_xmls: list[Path] = []
    skipped_meta_files: list[str] = []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".txt":
            if path.name.lower() in NON_DOCUMENT_TEXT_NAMES:
                skipped_meta_files.append(str(path))
            else:
                all_txts.append(path)
        elif suffix == ".xml":
            all_xmls.append(path)

    txt_by_dir_name: dict[tuple[Path, str], Path] = {(p.parent, p.name): p for p in all_txts}
    txt_by_dir_stem: dict[tuple[Path, str], Path] = {(p.parent, p.stem): p for p in all_txts}
    txt_by_subset_role_name: dict[tuple[str, str, str], Path] = {}
    txt_by_subset_role_stem: dict[tuple[str, str, str], Path] = {}
    for p in all_txts:
        sub = _infer_corpus_subset(p, root)
        rl = _infer_role(p.stem, p, False)
        txt_by_subset_role_name.setdefault((sub, rl, p.name), p)
        txt_by_subset_role_stem.setdefault((sub, rl, p.stem), p)
    matched_txts: set[Path] = set()

    doc_rows: list[dict[str, Any]] = []
    raw_annotations: list[dict[str, Any]] = []
    invalid_annotations: list[dict[str, Any]] = []

    xml_iter = tqdm(all_xmls, desc="Parsing PAN XML files", disable=not show_progress)
    for xml_path in xml_iter:
        parsed = parse_document_xml(xml_path)
        has_plag = bool(parsed["annotations"] or parsed["invalid_annotations"])
        role = _infer_role(xml_path.stem, xml_path, has_plag)
        subset = _infer_corpus_subset(xml_path, root)

        ref = parsed["reference"]
        txt_path: Path | None = None
        if ref:
            candidate = (xml_path.parent / ref).resolve()
            if candidate.is_file():
                txt_path = candidate
            else:
                txt_path = txt_by_dir_name.get((xml_path.parent, Path(ref).name))
        if txt_path is None:
            txt_path = txt_by_dir_stem.get((xml_path.parent, xml_path.stem))
        if txt_path is None and ref:
            txt_path = txt_by_subset_role_name.get((subset, role, Path(ref).name))
        if txt_path is None:
            txt_path = txt_by_subset_role_stem.get((subset, role, xml_path.stem))
        if txt_path is not None:
            matched_txts.add(txt_path)

        doc_id = f"{subset}::{xml_path.stem}" if role == "suspicious" else xml_path.stem

        doc_rows.append(
            {
                "doc_id": doc_id,
                "stem": xml_path.stem,
                "role": role,
                "corpus_subset": subset,
                "txt_path": str(txt_path) if txt_path else None,
                "xml_path": str(xml_path),
                "has_txt": txt_path is not None,
                "has_xml": True,
                "reference": ref,
                "authors": parsed["authors"],
                "title": parsed["title"],
                "language": parsed["language"] or "unknown",
                "md5_xml": parsed["md5_xml"],
                "xml_parse_error": parsed["parse_error"],
            }
        )

        for ann in parsed["annotations"]:
            raw_annotations.append(
                {
                    **ann,
                    "suspicious_doc_id": doc_id,
                    "suspicious_stem": xml_path.stem,
                    "corpus_subset": subset,
                }
            )
        for inv in parsed["invalid_annotations"]:
            invalid_annotations.append(
                {
                    **inv,
                    "suspicious_doc_id": doc_id,
                    "suspicious_stem": xml_path.stem,
                    "corpus_subset": subset,
                }
            )

    # Record orphan .txt files lacking an XML partner
    for txt_path in all_txts:
        if txt_path in matched_txts:
            continue
        role = _infer_role(txt_path.stem, txt_path, False)
        subset = _infer_corpus_subset(txt_path, root)
        doc_id = f"{subset}::{txt_path.stem}" if role == "suspicious" else txt_path.stem
        doc_rows.append(
            {
                "doc_id": doc_id,
                "stem": txt_path.stem,
                "role": role,
                "corpus_subset": subset,
                "txt_path": str(txt_path),
                "xml_path": None,
                "has_txt": True,
                "has_xml": False,
                "reference": None,
                "authors": None,
                "title": None,
                "language": "unknown",
                "md5_xml": None,
                "xml_parse_error": None,
            }
        )

    docs_df = pd.DataFrame(doc_rows)
    if docs_df.empty:
        return _empty_inventory(root, skipped_meta_files)

    # Optional profile subsampling of suspicious docs (deterministic)
    if max_suspicious_docs is not None:
        docs_df = _apply_suspicious_limit(docs_df, max_suspicious_docs, seed)
        kept_susp_ids = set(docs_df.loc[docs_df["role"] == "suspicious", "doc_id"])
        raw_annotations = [a for a in raw_annotations if a["suspicious_doc_id"] in kept_susp_ids]

    # Build source lookup and resolve source references
    source_docs = docs_df[docs_df["role"] == "source"]
    source_lookup: dict[str, str] = {}
    for row in source_docs.to_dict("records"):
        source_lookup[row["stem"]] = row["doc_id"]
        if isinstance(row["txt_path"], str) and row["txt_path"]:
            source_lookup[Path(row["txt_path"]).name] = row["doc_id"]
        if isinstance(row["reference"], str) and row["reference"]:
            source_lookup[Path(row["reference"]).name] = row["doc_id"]

    # Compute text lengths & MD5 hashes (using txt when present, else md5_xml)
    if compute_text_stats:
        docs_df = _populate_text_and_hash_stats(docs_df, show_progress=show_progress)
    else:
        docs_df["char_length"] = pd.NA
        docs_df["word_count"] = pd.NA
        docs_df["md5_actual"] = pd.NA

    docs_df = _assign_duplicate_groups(docs_df)

    # Validate annotation bounds and source resolution
    doc_char_len = docs_df.set_index("doc_id")["char_length"].to_dict()
    doc_has_txt = docs_df.set_index("doc_id")["has_txt"].to_dict()
    valid_anns: list[dict[str, Any]] = []

    for ann in raw_annotations:
        susp_id = ann["suspicious_doc_id"]
        src_doc_id = resolve_source_reference(ann["source_reference"], source_lookup)
        ann["source_doc_id"] = src_doc_id

        invalid_reasons: list[str] = []
        susp_len = doc_char_len.get(susp_id)
        if not doc_has_txt.get(susp_id, False):
            invalid_reasons.append("missing_suspicious_txt")
        elif pd.notna(susp_len) and ann["this_offset"] + ann["this_length"] > int(susp_len):
            invalid_reasons.append("suspicious_offset_out_of_bounds")

        if ann["is_external"]:
            if src_doc_id is None:
                invalid_reasons.append("unresolved_source_reference")
            elif not doc_has_txt.get(src_doc_id, False):
                invalid_reasons.append("missing_source_txt")
            else:
                src_len = doc_char_len.get(src_doc_id)
                if pd.notna(src_len) and ann["source_offset"] + ann["source_length"] > int(src_len):
                    invalid_reasons.append("source_offset_out_of_bounds")

        if invalid_reasons:
            invalid_annotations.append({**ann, "invalid_reason": ";".join(invalid_reasons)})
        else:
            valid_anns.append(ann)

    anns_df = pd.DataFrame(valid_anns)
    invalid_df = pd.DataFrame(invalid_annotations)

    stats = _summarize_inventory(docs_df, anns_df, invalid_df, skipped_meta_files)
    return {
        "corpus_root": root,
        "documents_df": docs_df,
        "annotations_df": anns_df,
        "invalid_annotations_df": invalid_df,
        "stats": stats,
    }


def _apply_suspicious_limit(
    docs_df: pd.DataFrame,
    max_suspicious_docs: int,
    seed: int,
) -> pd.DataFrame:
    susp_mask = docs_df["role"] == "suspicious"
    susp_df = docs_df[susp_mask]
    ext_susp = susp_df[susp_df["corpus_subset"] == "external-detection-corpus"]
    pool = ext_susp if not ext_susp.empty else susp_df
    if len(pool) <= max_suspicious_docs:
        return pd.concat([docs_df[~susp_mask], pool], ignore_index=True)
    sampled_susp = pool.sample(n=max_suspicious_docs, random_state=seed)
    return pd.concat([docs_df[~susp_mask], sampled_susp], ignore_index=True)


def _populate_text_and_hash_stats(
    docs_df: pd.DataFrame,
    show_progress: bool = False,
) -> pd.DataFrame:
    char_lengths: list[int | None] = []
    word_counts: list[int | None] = []
    md5_actuals: list[str | None] = []

    rows = docs_df.to_dict("records")
    for row in tqdm(rows, desc="Reading document lengths & hashes", disable=not show_progress):
        txt_str = row.get("txt_path")
        if isinstance(txt_str, str) and txt_str:
            p = Path(txt_str)
            text = read_raw_text(p)
            char_lengths.append(len(text))
            word_counts.append(len(text.split()))
            md5_actuals.append(compute_file_md5(p))
        else:
            char_lengths.append(None)
            word_counts.append(None)
            md5_actuals.append(None)

    out = docs_df.copy()
    out["char_length"] = pd.Series(char_lengths, dtype="Int64")
    out["word_count"] = pd.Series(word_counts, dtype="Int64")
    out["md5_actual"] = md5_actuals
    return out


def _assign_duplicate_groups(docs_df: pd.DataFrame) -> pd.DataFrame:
    out = docs_df.copy()
    effective_hash = out["md5_actual"].fillna(out["md5_xml"]).fillna(out["doc_id"])
    counts = effective_hash.value_counts()
    dup_hashes = set(counts[counts > 1].index)
    out["effective_md5"] = effective_hash
    out["is_duplicate_content"] = effective_hash.isin(dup_hashes)
    out["duplicate_group_id"] = [f"dup_{h[:12]}" for h in effective_hash]
    return out


def _empty_inventory(root: Path, skipped_meta_files: list[str]) -> dict[str, Any]:
    empty_docs = pd.DataFrame(
        columns=[
            "doc_id", "stem", "role", "corpus_subset", "txt_path", "xml_path",
            "has_txt", "has_xml", "reference", "authors", "title", "language",
            "md5_xml", "xml_parse_error", "char_length", "word_count",
            "md5_actual", "effective_md5", "is_duplicate_content", "duplicate_group_id",
        ]
    )
    empty_anns = pd.DataFrame()
    empty_inv = pd.DataFrame()
    return {
        "corpus_root": root,
        "documents_df": empty_docs,
        "annotations_df": empty_anns,
        "invalid_annotations_df": empty_inv,
        "stats": _summarize_inventory(empty_docs, empty_anns, empty_inv, skipped_meta_files),
    }


def _summarize_inventory(
    docs_df: pd.DataFrame,
    anns_df: pd.DataFrame,
    invalid_df: pd.DataFrame,
    skipped_meta_files: list[str],
) -> dict[str, Any]:
    source_df = docs_df[docs_df["role"] == "source"]
    susp_df = docs_df[docs_df["role"] == "suspicious"]
    ext_anns = (
        anns_df[anns_df["is_external"] == True]  # noqa: E712
        if not anns_df.empty and "is_external" in anns_df.columns
        else pd.DataFrame()
    )
    int_anns = (
        anns_df[anns_df["is_external"] == False]  # noqa: E712
        if not anns_df.empty and "is_external" in anns_df.columns
        else pd.DataFrame()
    )
    return {
        "total_discovered_records": int(len(docs_df)),
        "source_documents": {
            "total": int(len(source_df)),
            "matched_txt_and_xml": int((source_df["has_txt"] & source_df["has_xml"]).sum()) if not source_df.empty else 0,
            "txt_only": int((source_df["has_txt"] & ~source_df["has_xml"]).sum()) if not source_df.empty else 0,
            "xml_only": int((~source_df["has_txt"] & source_df["has_xml"]).sum()) if not source_df.empty else 0,
            "languages": source_df["language"].value_counts().to_dict() if not source_df.empty else {},
        },
        "suspicious_documents": {
            "total": int(len(susp_df)),
            "matched_txt_and_xml": int((susp_df["has_txt"] & susp_df["has_xml"]).sum()) if not susp_df.empty else 0,
            "txt_only": int((susp_df["has_txt"] & ~susp_df["has_xml"]).sum()) if not susp_df.empty else 0,
            "xml_only": int((~susp_df["has_txt"] & susp_df["has_xml"]).sum()) if not susp_df.empty else 0,
            "subsets": susp_df["corpus_subset"].value_counts().to_dict() if not susp_df.empty else {},
            "languages": susp_df["language"].value_counts().to_dict() if not susp_df.empty else {},
        },
        "annotations": {
            "valid_total": int(len(anns_df)),
            "external_valid": int(len(ext_anns)),
            "intrinsic_valid": int(len(int_anns)),
            "invalid_total": int(len(invalid_df)),
            "plagiarism_types": anns_df["plagiarism_type"].value_counts().to_dict() if not anns_df.empty else {},
            "obfuscation_types": anns_df["obfuscation"].value_counts().to_dict() if not anns_df.empty else {},
        },
        "duplicate_documents": int(docs_df["is_duplicate_content"].sum()) if "is_duplicate_content" in docs_df.columns else 0,
        "xml_parse_errors": int(docs_df["xml_parse_error"].notna().sum()) if "xml_parse_error" in docs_df.columns else 0,
        "skipped_meta_files": skipped_meta_files,
    }


def extract_external_plagiarism_pairs(
    inventory: dict[str, Any],
    *,
    language: str = "en",
    min_chars: int = 50,
    max_chars: int = 5000,
    max_suspicious_docs: int | None = None,
    max_pairs: int | None = None,
    seed: int = 42,
    require_real_external: bool = True,
) -> pd.DataFrame:
    """Extract positive external plagiarism passage pairs preserving raw character offsets."""
    docs_df: pd.DataFrame = inventory["documents_df"]
    anns_df: pd.DataFrame = inventory["annotations_df"]
    stats: dict[str, Any] = inventory["stats"]

    if anns_df.empty or "is_external" not in anns_df.columns:
        if require_real_external:
            raise ExternalAnnotationsMissingError(
                "No valid plagiarism annotations found in corpus. "
                f"Stats: {stats['annotations']}"
            )
        return pd.DataFrame()

    ext = anns_df[anns_df["is_external"] == True].copy()  # noqa: E712
    if ext.empty:
        if require_real_external:
            raise ExternalAnnotationsMissingError(
                "No external plagiarism annotations with 'source_reference' were found. "
                f"Detected {stats['annotations']['intrinsic_valid']} intrinsic annotations without "
                "source_reference and 0 external annotations. Ensure "
                "'external-detection-corpus/suspicious-document/' is extracted under data/raw/PAN-PC-11/."
            )
        return pd.DataFrame()

    if language:
        lang_low = language.lower()
        susp_langs = ext["this_language"].fillna("").str.lower()
        src_langs = ext["source_language"].fillna(lang_low).str.lower()
        ext = ext[(susp_langs == lang_low) & (src_langs == lang_low)]

    if ext.empty:
        if require_real_external:
            raise ExternalAnnotationsMissingError(
                f"External annotations exist, but 0 matched language='{language}'."
            )
        return pd.DataFrame()

    if max_suspicious_docs is not None:
        rng = random.Random(seed)
        unique_susp = sorted(ext["suspicious_doc_id"].unique())
        if len(unique_susp) > max_suspicious_docs:
            kept_susp = set(rng.sample(unique_susp, max_suspicious_docs))
            ext = ext[ext["suspicious_doc_id"].isin(kept_susp)].copy()

    # Sort by source_doc_id + suspicious_doc_id so bounded LRU text cache stays under ~80 MB RAM
    ext = ext.sort_values(["source_doc_id", "suspicious_doc_id"]).reset_index(drop=True)

    doc_txt_map = docs_df.set_index("doc_id")["txt_path"].to_dict()
    doc_dup_map = docs_df.set_index("doc_id")["duplicate_group_id"].to_dict()
    text_cache: OrderedDict[str, str] = OrderedDict()

    def _get_text(did: str) -> str:
        if did in text_cache:
            text_cache.move_to_end(did)
            return text_cache[did]
        txt = read_raw_text(Path(doc_txt_map[did]))
        text_cache[did] = txt
        if len(text_cache) > 256:
            text_cache.popitem(last=False)
        return txt

    rows: list[dict[str, Any]] = []
    for idx, ann in enumerate(ext.to_dict("records")):
        susp_id = ann["suspicious_doc_id"]
        src_id = ann["source_doc_id"]
        if not susp_id or not src_id or not doc_txt_map.get(susp_id) or not doc_txt_map.get(src_id):
            continue

        susp_raw = _get_text(susp_id)
        src_raw = _get_text(src_id)
        s_off = int(ann["this_offset"])
        s_len = int(ann["this_length"])
        r_off = int(ann["source_offset"])
        r_len = int(ann["source_length"])

        susp_passage = susp_raw[s_off : s_off + s_len]
        src_passage = src_raw[r_off : r_off + r_len]

        if len(susp_passage.strip()) < min_chars or len(src_passage.strip()) < min_chars:
            continue
        if max_chars is not None and (len(susp_passage) > max_chars or len(src_passage) > max_chars):
            susp_passage = susp_passage[:max_chars]
            src_passage = src_passage[:max_chars]

        rows.append(
            {
                "pair_id": f"pos_{idx:06d}",
                "suspicious_document_id": susp_id,
                "source_document_id": src_id,
                "suspicious_duplicate_group": doc_dup_map.get(susp_id, susp_id),
                "source_duplicate_group": doc_dup_map.get(src_id, src_id),
                "suspicious_text": susp_passage,
                "source_text": src_passage,
                "suspicious_offset": s_off,
                "suspicious_length": len(susp_passage),
                "source_offset": r_off,
                "source_length": len(src_passage),
                "plagiarism_type": ann["plagiarism_type"],
                "obfuscation": ann["obfuscation"],
                "negative_type": "none",
                "label": 1,
            }
        )

    pairs_df = pd.DataFrame(rows)
    if max_pairs is not None and len(pairs_df) > max_pairs:
        pairs_df = pairs_df.sample(n=max_pairs, random_state=seed).reset_index(drop=True)
    return pairs_df
