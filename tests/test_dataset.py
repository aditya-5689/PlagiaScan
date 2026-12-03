"""Tests for PAN dataset discovery, XML parsing, offset resolution, and duplicate detection."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.dataset import (
    ExternalAnnotationsMissingError,
    discover_corpus,
    extract_external_plagiarism_pairs,
    parse_document_xml,
    read_raw_text,
    resolve_source_reference,
)


def _write_pan_doc(path: Path, text: str, xml_body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    path.with_suffix(".xml").write_text(xml_body, encoding="utf-8")


def test_xml_parsing_and_invalid_annotation_handling(tmp_path: Path) -> None:
    bad_xml = tmp_path / "malformed.xml"
    bad_xml.write_text("<document><unclosed></document>", encoding="utf-8")
    parsed_bad = parse_document_xml(bad_xml)
    assert parsed_bad["parse_error"] is not None

    mixed_xml = tmp_path / "suspicious-document00001.xml"
    mixed_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<document reference="suspicious-document00001.txt">
  <feature name="about" authors="Tester" title="Sample" lang="en" />
  <feature name="md5Hash" value="deadbeef" />
  <feature name="plagiarism" type="artificial" obfuscation="low"
           this_language="en" this_offset="10" this_length="60"
           source_reference="source-document00001.txt" source_language="en"
           source_offset="5" source_length="60" />
  <feature name="plagiarism" type="artificial" obfuscation="none"
           this_language="en" this_offset="-5" this_length="20"
           source_reference="source-document00001.txt"
           source_offset="0" source_length="20" />
  <feature name="plagiarism" type="artificial" obfuscation="none"
           this_language="en" this_offset="50" this_length="0" />
</document>
""",
        encoding="utf-8",
    )
    parsed = parse_document_xml(mixed_xml)
    assert parsed["parse_error"] is None
    assert parsed["language"] == "en"
    assert len(parsed["annotations"]) == 1
    assert len(parsed["invalid_annotations"]) == 2


def test_recursive_corpus_discovery_and_pair_extraction(tmp_path: Path) -> None:
    src_text = (
        "\ufeffHeader padding. "
        "Machine learning enables computers to learn patterns from historical datasets without explicit rules. "
        "Trailing filler text."
    )
    plag_slice = "Machine learning enables computers to learn patterns from historical datasets without explicit rules."
    src_offset = src_text.index(plag_slice)

    susp_text = (
        "\ufeffStudent introduction paragraph discussing modern computational approaches. "
        + plag_slice
        + " Student concluding remarks."
    )
    susp_offset = susp_text.index(plag_slice)

    src_path = tmp_path / "external-detection-corpus" / "source-document" / "part1" / "source-document00001.txt"
    src_md5 = hashlib.md5(src_text.encode("utf-8")).hexdigest()
    _write_pan_doc(
        src_path,
        src_text,
        f"""<?xml version="1.0" encoding="UTF-8"?>
<document reference="source-document00001.txt">
  <feature name="about" authors="Author A" title="ML Intro" lang="en" />
  <feature name="md5Hash" value="{src_md5}" />
</document>""",
    )

    # Duplicate copy of source-document00001
    dup_src_path = tmp_path / "external-detection-corpus" / "source-document" / "part2" / "source-document00002.txt"
    _write_pan_doc(
        dup_src_path,
        src_text,
        f"""<?xml version="1.0" encoding="UTF-8"?>
<document reference="source-document00002.txt">
  <feature name="about" authors="Author A" title="ML Intro Copy" lang="en" />
  <feature name="md5Hash" value="{src_md5}" />
</document>""",
    )

    susp_path = tmp_path / "external-detection-corpus" / "suspicious-document" / "part1" / "suspicious-document00001.txt"
    _write_pan_doc(
        susp_path,
        susp_text,
        f"""<?xml version="1.0" encoding="UTF-8"?>
<document reference="suspicious-document00001.txt">
  <feature name="about" authors="Student B" title="Essay 1" lang="en" />
  <feature name="plagiarism" type="artificial" obfuscation="none"
           this_language="en" this_offset="{susp_offset}" this_length="{len(plag_slice)}"
           source_reference="source-document00001.txt" source_language="en"
           source_offset="{src_offset}" source_length="{len(plag_slice)}" />
  <feature name="plagiarism" type="artificial" obfuscation="none"
           this_language="en" this_offset="999999" this_length="80"
           source_reference="source-document00001.txt" source_language="en"
           source_offset="0" source_length="80" />
</document>""",
    )

    inv = discover_corpus(tmp_path, compute_text_stats=True)
    assert inv["stats"]["source_documents"]["total"] == 2
    assert inv["stats"]["suspicious_documents"]["total"] == 1
    assert inv["stats"]["duplicate_documents"] == 2
    assert inv["stats"]["annotations"]["external_valid"] == 1
    assert inv["stats"]["annotations"]["invalid_total"] == 1

    # Verify BOM-preserving offset extraction
    assert read_raw_text(susp_path).startswith("\ufeff")
    pairs = extract_external_plagiarism_pairs(inv, language="en", min_chars=30)
    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert row["suspicious_text"] == plag_slice
    assert row["source_text"] == plag_slice
    assert row["suspicious_offset"] == susp_offset
    assert row["source_offset"] == src_offset
    assert row["label"] == 1


def test_intrinsic_only_raises_external_missing_error(tmp_path: Path) -> None:
    susp_text = "Sample suspicious document text for intrinsic plagiarism detection testing purposes."
    susp_path = tmp_path / "intrinsic-detection-corpus" / "suspicious-document" / "part1" / "suspicious-document00001.txt"
    _write_pan_doc(
        susp_path,
        susp_text,
        """<?xml version="1.0" encoding="UTF-8"?>
<document reference="suspicious-document00001.txt">
  <feature name="about" lang="en" />
  <feature name="plagiarism" type="artificial" obfuscation="none"
           this_language="en" this_offset="0" this_length="60" />
</document>""",
    )
    inv = discover_corpus(tmp_path)
    assert inv["stats"]["annotations"]["intrinsic_valid"] == 1
    assert inv["stats"]["annotations"]["external_valid"] == 0
    with pytest.raises(ExternalAnnotationsMissingError):
        extract_external_plagiarism_pairs(inv, require_real_external=True)


def test_resolve_source_reference_variants() -> None:
    lookup = {"source-document00010.txt": "source-document00010", "source-document00010": "source-document00010"}
    assert resolve_source_reference("part1/source-document00010.txt", lookup) == "source-document00010"
    assert resolve_source_reference("source-document00010", lookup) == "source-document00010"
    assert resolve_source_reference("missing.txt", lookup) is None


def test_orphan_xml_and_orphan_txt_handling(tmp_path: Path) -> None:
    src_dir = tmp_path / "external-detection-corpus" / "source-document" / "part10"
    src_dir.mkdir(parents=True, exist_ok=True)
    # Orphan XML without TXT
    (src_dir / "source-document00001.xml").write_text(
        '<document reference="source-document00001.txt"><feature name="about" lang="en" /></document>',
        encoding="utf-8",
    )
    # Orphan TXT without XML
    (src_dir / "source-document00002.txt").write_text(
        "Orphan source document text without XML companion file.",
        encoding="utf-8",
    )
    inv = discover_corpus(tmp_path, compute_text_stats=True)
    assert inv["stats"]["source_documents"]["total"] == 2
    assert inv["stats"]["source_documents"]["xml_only"] == 1
    assert inv["stats"]["source_documents"]["txt_only"] == 1


def test_cross_directory_part1_part2_matching_and_simulated_type(tmp_path: Path) -> None:
    src_txt_dir = tmp_path / "part1" / "external-detection-corpus" / "source-document" / "part10"
    src_xml_dir = tmp_path / "part2" / "external-detection-corpus" / "source-document" / "part10"
    susp_dir = tmp_path / "part2" / "external-detection-corpus" / "suspicious-document" / "part1"
    src_txt_dir.mkdir(parents=True, exist_ok=True)
    src_xml_dir.mkdir(parents=True, exist_ok=True)
    susp_dir.mkdir(parents=True, exist_ok=True)

    src_text = "Original academic treatise explaining gradient descent optimization in neural architectures."
    (src_txt_dir / "source-document04813.txt").write_text(src_text, encoding="utf-8")
    (src_xml_dir / "source-document04813.xml").write_text(
        '<document reference="source-document04813.txt"><feature name="about" lang="en" /></document>',
        encoding="utf-8",
    )
    susp_text = "A student rewrote the original treatise explaining optimization methods in modern neural models."
    (susp_dir / "suspicious-document00032.txt").write_text(susp_text, encoding="utf-8")
    (susp_dir / "suspicious-document00032.xml").write_text(
        f"""<document reference="suspicious-document00032.txt">
  <feature name="about" lang="en" />
  <feature name="plagiarism" type="simulated" this_language="en" this_offset="0" this_length="{len(susp_text)}"
           source_reference="source-document04813.txt" source_language="en" source_offset="0" source_length="{len(src_text)}" />
</document>""",
        encoding="utf-8",
    )

    inv = discover_corpus(tmp_path, compute_text_stats=True)
    assert inv["stats"]["source_documents"]["total"] == 1
    assert inv["stats"]["source_documents"]["matched_txt_and_xml"] == 1
    pairs = extract_external_plagiarism_pairs(inv, language="en", min_chars=20)
    assert len(pairs) == 1
    assert pairs.loc[0, "obfuscation"] == "simulated"


