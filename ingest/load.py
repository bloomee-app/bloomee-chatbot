"""Document loading and cleaning.

Cleaning must stay deterministic: its output feeds the content hashes that make
re-ingestion idempotent.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.observability import get_logger

log = get_logger(__name__)

#: Pages under this many characters are figure-only and carry no retrievable text.
MIN_PAGE_CHARS = 100
#: A line repeated on at least this share of pages is running header/footer furniture.
HEADER_FOOTER_RATIO = 0.6
#: Below this average, the PDF probably has no usable text layer.
OCR_WARN_CHARS_PER_PAGE = 200

_HYPHEN_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")


@dataclass(frozen=True, slots=True)
class LoadedPage:
    page: int | None
    text: str


@dataclass(frozen=True, slots=True)
class LoadedDocument:
    doc_id: str
    source: str
    title: str
    pages: list[LoadedPage]
    doc_hash: str

    @property
    def char_count(self) -> int:
        return sum(len(p.text) for p in self.pages)


#: Corpus filenames use typographic hyphens (U+2010, U+2011, en/em dashes).
#: Mapping them to a separator first preserves the word boundary that a plain
#: ascii-strip would silently swallow ("landscape‐scale" -> "landscapescale").
_DASH_LIKE = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")


def slugify(name: str) -> str:
    stem = Path(name).stem.lower().translate(_DASH_LIKE)
    stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode()
    stem = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return re.sub(r"_+", "_", stem)[:60].strip("_") or "document"


def clean_text(raw: str) -> str:
    text = unicodedata.normalize("NFKC", raw)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _MULTI_SPACE.sub(" ", text)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def _strip_running_lines(pages: list[str]) -> list[str]:
    if len(pages) < 3:
        return pages
    counts: Counter[str] = Counter()
    for page in pages:
        for line in {ln.strip() for ln in page.splitlines() if ln.strip()}:
            counts[line] += 1
    threshold = max(2, int(len(pages) * HEADER_FOOTER_RATIO))
    furniture = {line for line, n in counts.items() if n >= threshold and len(line) < 200}
    if not furniture:
        return pages
    return [
        "\n".join(ln for ln in page.splitlines() if ln.strip() not in furniture) for page in pages
    ]


def _load_pdf(path: Path) -> list[str]:
    import fitz  # PyMuPDF

    with fitz.open(path) as doc:
        return [page.get_text("text") for page in doc]


def _load_txt(path: Path) -> list[str]:
    return [path.read_text(encoding="utf-8", errors="replace")]


def load_document(path: Path, *, title: str | None = None) -> LoadedDocument:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        raw_pages = _load_pdf(path)
        numbered = True
    elif suffix in {".txt", ".md"}:
        raw_pages = _load_txt(path)
        numbered = False
    else:
        raise ValueError(f"unsupported document type: {path.name}")

    cleaned = _strip_running_lines([clean_text(p) for p in raw_pages])

    pages: list[LoadedPage] = []
    for i, text in enumerate(cleaned, start=1):
        if len(text) < MIN_PAGE_CHARS:
            continue
        pages.append(LoadedPage(page=i if numbered else None, text=text))

    if pages and numbered:
        avg = sum(len(p.text) for p in pages) / len(pages)
        if avg < OCR_WARN_CHARS_PER_PAGE:
            log.warning(
                "low text density; document may need OCR",
                extra={"event": "ingest.ocr_candidate", "source": path.name, "avg_chars": avg},
            )

    body = "\n\n".join(p.text for p in pages)
    return LoadedDocument(
        doc_id=slugify(path.name),
        source=path.name,
        title=title or path.stem,
        pages=pages,
        doc_hash="sha256:" + hashlib.sha256(body.encode("utf-8")).hexdigest(),
    )


def discover(source_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in source_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"}
    )


__all__ = [
    "HEADER_FOOTER_RATIO",
    "MIN_PAGE_CHARS",
    "OCR_WARN_CHARS_PER_PAGE",
    "LoadedDocument",
    "LoadedPage",
    "clean_text",
    "discover",
    "load_document",
    "slugify",
]
