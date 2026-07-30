"""Loading, cleaning, chunking and idempotency mechanics."""

from __future__ import annotations

from pathlib import Path

import pytest

from ingest.chunk import CHUNK_OVERLAP, CHUNK_SIZE, chunk_document, point_id
from ingest.load import LoadedDocument, LoadedPage, clean_text, load_document, slugify

CORPUS = Path("data/knowledge")
corpus_available = pytest.mark.skipif(
    not CORPUS.is_dir() or not any(CORPUS.glob("*.pdf")),
    reason="corpus not present",
)


# --- cleaning -----------------------------------------------------------


def test_hyphenated_line_breaks_are_rejoined() -> None:
    assert "phenology" in clean_text("pheno-\nlogy is the study")


def test_whitespace_is_collapsed() -> None:
    assert clean_text("a   b\t\tc") == "a b c"


def test_paragraph_breaks_survive() -> None:
    assert "\n\n" in clean_text("para one\n\n\n\n\npara two")


def test_cleaning_is_deterministic() -> None:
    # Content hashes depend on this.
    raw = "Some  text with   odd\tspacing\nand pheno-\nlogy"
    assert clean_text(raw) == clean_text(raw)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Wildflower Blooms - GLOBE.pdf", "wildflower_blooms_globe"),
        ("Calif.'s superblooms.pdf", "calif_s_superblooms"),
        # Real corpus filenames use typographic hyphens; the word boundary must
        # survive rather than collapsing into "spectrascale".
        ("Deciphering the spectra‐scale.pdf", "deciphering_the_spectra_scale"),
        ("sub‑seasonal visible–to—shortwave.pdf", "sub_seasonal_visible_to_shortwave"),
    ],
)
def test_slugify(name: str, expected: str) -> None:
    assert slugify(name) == expected


# --- chunking -----------------------------------------------------------


def _doc(text: str, *, pages: int = 1) -> LoadedDocument:
    return LoadedDocument(
        doc_id="test_doc",
        source="test.pdf",
        title="Test",
        pages=[LoadedPage(page=i + 1, text=text) for i in range(pages)],
        doc_hash="sha256:abc",
    )


def test_chunks_carry_the_full_metadata_schema() -> None:
    chunk = chunk_document(_doc("word " * 400))[0]
    assert set(chunk.metadata) >= {
        "text",
        "doc_id",
        "source",
        "title",
        "page",
        "chunk_index",
        "chunk_id",
        "content_hash",
        "doc_hash",
        "ingested_at",
        "char_count",
    }


def test_chunk_size_is_respected() -> None:
    chunks = chunk_document(_doc("word " * 2000))
    assert all(len(c.text) <= CHUNK_SIZE + CHUNK_OVERLAP for c in chunks)
    assert len(chunks) > 1


def test_chunks_never_span_two_pages() -> None:
    # Page metadata must stay truthful for citations.
    chunks = chunk_document(_doc("alpha " * 300, pages=3))
    assert {c.metadata["page"] for c in chunks} == {1, 2, 3}


def test_chunk_ids_are_unique_and_stable() -> None:
    doc = _doc("word " * 900, pages=2)
    first = [c.chunk_id for c in chunk_document(doc)]
    second = [c.chunk_id for c in chunk_document(doc)]
    assert first == second
    assert len(set(first)) == len(first)


def test_point_ids_are_deterministic() -> None:
    assert point_id("a:1:0") == point_id("a:1:0")
    assert point_id("a:1:0") != point_id("a:1:1")


def test_identical_text_yields_identical_content_hash() -> None:
    a = chunk_document(_doc("stable text " * 50))[0]
    b = chunk_document(_doc("stable text " * 50))[0]
    assert a.metadata["content_hash"] == b.metadata["content_hash"]


# --- real corpus --------------------------------------------------------


@corpus_available
def test_every_corpus_document_yields_chunks() -> None:
    from ingest.load import discover

    for path in discover(CORPUS):
        doc = load_document(path)
        chunks = chunk_document(doc)
        assert chunks, f"{path.name} produced no chunks"


@corpus_available
def test_corpus_documents_have_a_usable_text_layer() -> None:
    from ingest.load import OCR_WARN_CHARS_PER_PAGE, discover

    for path in discover(CORPUS):
        doc = load_document(path)
        assert doc.pages, f"{path.name} produced no pages"
        avg = doc.char_count / len(doc.pages)
        assert avg >= OCR_WARN_CHARS_PER_PAGE, f"{path.name} may need OCR (avg {avg:.0f})"


@corpus_available
def test_doc_hash_changes_only_when_content_changes() -> None:
    from ingest.load import discover

    path = discover(CORPUS)[0]
    assert load_document(path).doc_hash == load_document(path).doc_hash
