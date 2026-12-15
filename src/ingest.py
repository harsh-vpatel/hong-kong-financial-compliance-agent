"""Basic PDF ingester for Hong Kong financial & regulatory compliance documents.

Reads document metadata from ``data/manifest.csv``, extracts page-level text and
bookmark/TOC context from PDFs in ``data/raw/`` using PyMuPDF, splits documents
into overlapping chunks with full provenance metadata, and writes JSONL outputs
plus a summary report to ``data/processed/``.

Usage:
    python -m src.ingest
    python src/ingest.py --chunk-size 1200 --chunk-overlap 200
    python src/ingest.py --only-current --doc-id circular_25EC62
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "processed"

DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 200


@dataclass(frozen=True)
class ManifestEntry:
    """Single document row parsed from ``data/manifest.csv``."""

    doc_id: str
    filename: str
    title: str
    regulator: str
    doc_type: str
    version_label: str | None = None
    effective_date: str | None = None
    valid_to: str | None = None
    superseded_by: str | None = None
    status: str = "current"
    source_url: str | None = None
    expected_pages: int | None = None
    expected_sha: str | None = None

    def to_metadata(self, actual_sha: str | None = None) -> dict[str, Any]:
        """Return clean metadata dictionary attached to each output chunk."""
        return {
            "filename": self.filename,
            "title": self.title,
            "regulator": self.regulator,
            "doc_type": self.doc_type,
            "version_label": self.version_label,
            "effective_date": self.effective_date,
            "valid_to": self.valid_to,
            "superseded_by": self.superseded_by,
            "status": self.status,
            "source_url": self.source_url,
            "sha": actual_sha or self.expected_sha,
        }


@dataclass(frozen=True)
class PageRecord:
    """Extracted text and context for a single PDF page."""

    doc_id: str
    filename: str
    page_number: int
    total_pages: int
    section_path: list[str]
    char_count: int
    text: str
    is_toc: bool = False


@dataclass(frozen=True)
class ChunkRecord:
    """Chunk ready for downstream indexing (BM25 / dense embeddings)."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    page_start: int
    page_end: int
    section_path: list[str]
    char_count: int
    text: str
    metadata: dict[str, Any]


@dataclass
class IngestReport:
    """Summary of an ingestion run."""

    generated_at: str
    manifest_path: str
    raw_dir: str
    out_dir: str
    chunk_size: int
    chunk_overlap: int
    only_current: bool
    documents_in_manifest: int = 0
    documents_ingested: int = 0
    documents_skipped: int = 0
    documents_missing: list[dict[str, str]] = field(default_factory=list)
    unregistered_raw_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    total_pages: int = 0
    empty_pages: int = 0
    total_chunks: int = 0
    documents: list[dict[str, Any]] = field(default_factory=list)


def _clean_optional(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _parse_optional_int(value: str | None) -> int | None:
    cleaned = _clean_optional(value)
    if cleaned is None:
        return None
    try:
        return int(float(cleaned))
    except ValueError:
        return None


def compute_short_sha(path: Path, length: int = 12) -> str:
    """Return the truncated SHA-256 hex digest matching ``manifest.csv``."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()[:length]


def load_manifest(manifest_path: Path) -> tuple[list[ManifestEntry], list[str]]:
    """Load and lightly normalize ``manifest.csv`` rows.

    Returns a tuple of ``(entries, warnings)``.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    entries: list[ManifestEntry] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row_num, row in enumerate(reader, start=2):
            doc_id = _clean_optional(row.get("doc_id"))
            filename = _clean_optional(row.get("filename"))
            if not doc_id or not filename:
                warnings.append(f"Row {row_num}: missing doc_id or filename; skipping.")
                continue
            if doc_id in seen_ids:
                warnings.append(f"Row {row_num}: duplicate doc_id '{doc_id}'.")
            seen_ids.add(doc_id)

            raw_status = _clean_optional(row.get("status"))
            superseded_by = _clean_optional(row.get("superseded_by"))
            valid_to = _clean_optional(row.get("valid_to"))
            if raw_status is None:
                inferred = "superseded" if (superseded_by or valid_to) else "current"
                warnings.append(
                    f"doc_id '{doc_id}': blank status in manifest; defaulting to '{inferred}'."
                )
                status = inferred
            else:
                status = raw_status.lower()

            entries.append(
                ManifestEntry(
                    doc_id=doc_id,
                    filename=filename,
                    title=_clean_optional(row.get("title")) or doc_id,
                    regulator=_clean_optional(row.get("regulator")) or "Unknown",
                    doc_type=_clean_optional(row.get("doc_type")) or "unknown",
                    version_label=_clean_optional(row.get("version_label")),
                    effective_date=_clean_optional(row.get("effective_date")),
                    valid_to=valid_to,
                    superseded_by=superseded_by,
                    status=status,
                    source_url=_clean_optional(row.get("source_url")),
                    expected_pages=_parse_optional_int(row.get("pages")),
                    expected_sha=_clean_optional(row.get("sha")),
                )
            )

    return entries, warnings


_RUNNING_DATE_PAGE_RE = re.compile(
    r"(?:^|\n)(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\n(?:\d+|[ivxlcdm]+)(?=\n|$)",
    re.IGNORECASE,
)
_HEADING_CHAPTER_RE = re.compile(
    r"^(Chapter\s+\d+[^\n]{0,80}|Part\s+[IVX0-9]+[^\n]{0,80}|Schedule\s+\d+[^\n]{0,80}|Appendix\s+[A-Z0-9]+[^\n]{0,80})$",
    re.MULTILINE,
)
_TOC_INDEX_LINE_RE = re.compile(r"^.+\s+(?:\d+|[ivxlcdm]+)\s*$", re.IGNORECASE)
_PARA_REF_RE = re.compile(r"(?<![\d.$])(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)(?![\d.%])")
_STATUTE_REF_RE = re.compile(
    r"\b(Cap\.?\s*\d+|s\.\s*\d+(?:\(\d+\))?|Sch\.?\s*\d+|Schedule\s+\d+|\d{2}EC\d+)\b",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Clean extracted PDF text while preserving paragraph breaks and citations."""
    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    lines = [re.sub(r"[ \t]+$", "", line) for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = _RUNNING_DATE_PAGE_RE.sub("\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def is_toc_page(text: str, section_path: Sequence[str]) -> bool:
    """Heuristically detect Table of Contents / front-matter index pages."""
    if any("table of contents" in s.lower() for s in section_path):
        return True
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    if any(ln.lower() == "table of contents" for ln in lines[:10]):
        return True
    if len(lines) >= 8:
        index_lines = sum(1 for ln in lines if _TOC_INDEX_LINE_RE.match(ln))
        if index_lines / len(lines) >= 0.65:
            return True
    return False


def extract_chunk_refs(text: str) -> tuple[list[str], list[str]]:
    """Extract paragraph numbers and statute/circular references from chunk text."""
    para_refs = list(dict.fromkeys(_PARA_REF_RE.findall(text)))[:20]
    statute_refs = list(
        dict.fromkeys(re.sub(r"\s+", " ", m.strip()) for m in _STATUTE_REF_RE.findall(text))
    )[:20]
    return para_refs, statute_refs


def build_page_section_map(
    toc: Sequence[Sequence[Any]], total_pages: int
) -> dict[int, list[str]]:
    """Map 1-based page numbers to hierarchical section breadcrumbs from PDF TOC."""
    if not toc or total_pages <= 0:
        return {}

    toc_by_page: dict[int, list[tuple[int, str]]] = {}
    for item in toc:
        if len(item) < 3:
            continue
        level, title, page_num = int(item[0]), str(item[1]).strip(), int(item[2])
        if not title or page_num < 1 or page_num > total_pages:
            continue
        toc_by_page.setdefault(page_num, []).append((level, title))

    page_sections: dict[int, list[str]] = {}
    stack: list[tuple[int, str]] = []
    for page_num in range(1, total_pages + 1):
        for level, title in toc_by_page.get(page_num, ()):
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        if stack:
            page_sections[page_num] = [t for _, t in stack]

    return page_sections


def extract_pdf_pages(
    pdf_path: Path,
    doc_id: str,
    *,
    sort_text: bool = False,
) -> list[PageRecord]:
    """Extract normalized page-level text and bookmark paths from a PDF."""
    try:
        import pymupdf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF ('pymupdf') is required to extract PDFs. "
            "Install it with: pip install pymupdf"
        ) from exc

    pages: list[PageRecord] = []
    running_heading: list[str] = []
    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)
        section_map = build_page_section_map(doc.get_toc(simple=True), total_pages)
        for idx in range(total_pages):
            page_number = idx + 1
            raw_text = doc[idx].get_text("text", sort=sort_text)
            cleaned = normalize_text(raw_text)
            section_path = section_map.get(page_number, [])
            if not section_path:
                headings = [m.strip() for m in _HEADING_CHAPTER_RE.findall(cleaned)]
                if headings:
                    running_heading = [headings[-1]]
                section_path = list(running_heading)
            toc_flag = is_toc_page(cleaned, section_path)
            pages.append(
                PageRecord(
                    doc_id=doc_id,
                    filename=pdf_path.name,
                    page_number=page_number,
                    total_pages=total_pages,
                    section_path=section_path,
                    char_count=len(cleaned),
                    text=cleaned,
                    is_toc=toc_flag,
                )
            )
    return pages


def _find_split_point(text: str, start: int, target_end: int, min_end: int) -> int:
    """Pick a clean split boundary (paragraph -> newline -> sentence -> space)."""
    if target_end >= len(text):
        return len(text)

    separators = ("\n\n", "\n", ". ", "; ", " ")
    for sep in separators:
        idx = text.rfind(sep, min_end, target_end)
        if idx != -1:
            return idx + len(sep)
    return target_end


def _page_range_for_span(
    start: int,
    end: int,
    page_spans: Sequence[tuple[int, int, PageRecord]],
) -> tuple[int, int, list[str], bool]:
    """Return ``(page_start, page_end, section_path, is_toc)`` overlapping ``[start, end)``."""
    overlapping = [
        record
        for span_start, span_end, record in page_spans
        if span_end > start and span_start < end
    ]
    if not overlapping:
        fallback = page_spans[0][2]
        return fallback.page_number, fallback.page_number, list(fallback.section_path), fallback.is_toc
    return (
        overlapping[0].page_number,
        overlapping[-1].page_number,
        list(overlapping[0].section_path),
        all(r.is_toc for r in overlapping),
    )


def chunk_pages(
    pages: Sequence[PageRecord],
    entry: ManifestEntry,
    *,
    actual_sha: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[ChunkRecord]:
    """Split a document's extracted pages into overlapping, page-aware chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    non_empty_pages = [p for p in pages if p.text]
    if not non_empty_pages:
        return []

    parts: list[str] = []
    page_spans: list[tuple[int, int, PageRecord]] = []
    cursor = 0
    for i, page in enumerate(non_empty_pages):
        if i > 0:
            parts.append("\n\n")
            cursor += 2
        start_offset = cursor
        parts.append(page.text)
        cursor += len(page.text)
        page_spans.append((start_offset, cursor, page))

    full_text = "".join(parts)
    text_len = len(full_text)
    metadata = entry.to_metadata(actual_sha=actual_sha)

    chunks: list[ChunkRecord] = []
    pos = 0
    chunk_idx = 0

    while pos < text_len:
        target_end = min(pos + chunk_size, text_len)
        min_end = pos + max(1, chunk_size // 2)
        end = _find_split_point(full_text, pos, target_end, min_end)
        if end <= pos:
            end = target_end

        raw_slice = full_text[pos:end]
        stripped = raw_slice.strip()
        if stripped:
            leading_ws = len(raw_slice) - len(raw_slice.lstrip())
            trailing_ws = len(raw_slice) - len(raw_slice.rstrip())
            trimmed_start = pos + leading_ws
            trimmed_end = end - trailing_ws

            page_start, page_end, section_path, chunk_is_toc = _page_range_for_span(
                trimmed_start, trimmed_end, page_spans
            )
            para_refs, statute_refs = extract_chunk_refs(stripped)
            chunk_meta = dict(metadata)
            chunk_meta["is_toc"] = chunk_is_toc
            chunk_meta["para_refs"] = para_refs
            chunk_meta["statute_refs"] = statute_refs
            chunks.append(
                ChunkRecord(
                    chunk_id=f"{entry.doc_id}::c{chunk_idx:04d}",
                    doc_id=entry.doc_id,
                    chunk_index=chunk_idx,
                    page_start=page_start,
                    page_end=page_end,
                    section_path=section_path,
                    char_count=len(stripped),
                    text=stripped,
                    metadata=chunk_meta,
                )
            )
            chunk_idx += 1

        if end >= text_len:
            break

        next_pos = max(pos + 1, end - chunk_overlap)
        # Advance next_pos to a whitespace boundary if we landed mid-word.
        if next_pos < end and not full_text[next_pos].isspace() and not full_text[next_pos - 1].isspace():
            ws_pos = full_text.find(" ", next_pos, end)
            if ws_pos != -1:
                next_pos = ws_pos + 1
        pos = next_pos

    return chunks


def _write_jsonl(path: Path, records: Iterable[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            payload = asdict(record) if hasattr(record, "__dataclass_fields__") else record
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def ingest_corpus(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    only_current: bool = False,
    doc_ids: set[str] | None = None,
    sort_text: bool = False,
    extractor: Callable[..., list[PageRecord]] = extract_pdf_pages,
) -> IngestReport:
    """Run the full manifest-driven PDF ingestion pipeline."""
    entries, manifest_warnings = load_manifest(manifest_path)

    report = IngestReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        manifest_path=str(manifest_path),
        raw_dir=str(raw_dir),
        out_dir=str(out_dir),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        only_current=only_current,
        documents_in_manifest=len(entries),
        warnings=list(manifest_warnings),
    )

    # Identify PDF files in raw_dir that are not referenced in manifest.csv.
    manifest_filenames = {entry.filename for entry in entries}
    if raw_dir.exists():
        raw_pdfs = sorted(p.name for p in raw_dir.glob("*.pdf"))
        unregistered = [name for name in raw_pdfs if name not in manifest_filenames]
        report.unregistered_raw_files = unregistered
        for name in unregistered:
            msg = f"Unregistered PDF in {raw_dir}: '{name}' (not listed in manifest.csv)."
            logger.warning(msg)
            report.warnings.append(msg)

    all_pages: list[PageRecord] = []
    all_chunks: list[ChunkRecord] = []

    for entry in entries:
        if doc_ids is not None and entry.doc_id not in doc_ids:
            report.documents_skipped += 1
            continue
        if only_current and entry.status != "current":
            report.documents_skipped += 1
            continue

        pdf_path = raw_dir / entry.filename
        if not pdf_path.exists():
            msg = (
                f"Missing raw file for doc_id '{entry.doc_id}': "
                f"expected '{pdf_path}'."
            )
            logger.warning(msg)
            report.warnings.append(msg)
            report.documents_missing.append(
                {"doc_id": entry.doc_id, "filename": entry.filename}
            )
            continue

        actual_sha = compute_short_sha(pdf_path)
        if entry.expected_sha and actual_sha != entry.expected_sha:
            msg = (
                f"SHA mismatch for '{entry.doc_id}' ({entry.filename}): "
                f"manifest={entry.expected_sha}, actual={actual_sha}."
            )
            logger.warning(msg)
            report.warnings.append(msg)

        logger.info("Ingesting %s (%s)...", entry.doc_id, entry.filename)
        pages = extractor(pdf_path, entry.doc_id, sort_text=sort_text)
        empty_page_count = sum(1 for p in pages if not p.text)
        if entry.expected_pages is not None and len(pages) != entry.expected_pages:
            msg = (
                f"Page count mismatch for '{entry.doc_id}': "
                f"manifest={entry.expected_pages}, actual={len(pages)}."
            )
            logger.warning(msg)
            report.warnings.append(msg)

        chunks = chunk_pages(
            pages,
            entry,
            actual_sha=actual_sha,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        all_pages.extend(pages)
        all_chunks.extend(chunks)
        report.documents_ingested += 1
        report.total_pages += len(pages)
        report.empty_pages += empty_page_count
        report.total_chunks += len(chunks)
        report.documents.append(
            {
                "doc_id": entry.doc_id,
                "filename": entry.filename,
                "status": entry.status,
                "regulator": entry.regulator,
                "doc_type": entry.doc_type,
                "pages": len(pages),
                "empty_pages": empty_page_count,
                "chunks": len(chunks),
                "sha": actual_sha,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "pages.jsonl", all_pages)
    _write_jsonl(out_dir / "chunks.jsonl", all_chunks)
    (out_dir / "ingest_report.json").write_text(
        json.dumps(asdict(report), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest Hong Kong regulatory PDFs listed in data/manifest.csv."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to manifest CSV (default: data/manifest.csv).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing raw PDFs (default: data/raw).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for JSONL and report (default: data/processed).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Target chunk size in characters (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Overlap between consecutive chunks in characters (default: {DEFAULT_CHUNK_OVERLAP}).",
    )
    parser.add_argument(
        "--only-current",
        action="store_true",
        help="Skip superseded documents and ingest only current ones.",
    )
    parser.add_argument(
        "--doc-id",
        action="append",
        dest="doc_ids",
        help="Ingest only the given doc_id (repeatable).",
    )
    parser.add_argument(
        "--sort-text",
        action="store_true",
        help="Pass sort=True to PyMuPDF get_text() for spatial reading order.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with non-zero status if any manifest files are missing or warnings occur.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    doc_ids = set(args.doc_ids) if args.doc_ids else None
    report = ingest_corpus(
        manifest_path=args.manifest,
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        only_current=args.only_current,
        doc_ids=doc_ids,
        sort_text=args.sort_text,
    )

    logger.info(
        "Done: %d/%d documents ingested (%d pages, %d chunks). Output written to %s",
        report.documents_ingested,
        report.documents_in_manifest,
        report.total_pages,
        report.total_chunks,
        args.out_dir,
    )
    if report.documents_missing:
        logger.warning(
            "Missing %d manifest file(s): %s",
            len(report.documents_missing),
            ", ".join(d["filename"] for d in report.documents_missing),
        )
    if report.unregistered_raw_files:
        logger.warning(
            "Found %d unregistered PDF(s) in %s: %s",
            len(report.unregistered_raw_files),
            args.raw_dir,
            ", ".join(report.unregistered_raw_files),
        )

    if args.strict and (report.documents_missing or report.warnings):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
