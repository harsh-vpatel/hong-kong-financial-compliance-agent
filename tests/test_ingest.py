"""Unit tests for src.ingest."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.ingest import (
    DEFAULT_MANIFEST_PATH,
    ManifestEntry,
    PageRecord,
    build_page_section_map,
    chunk_pages,
    compute_short_sha,
    extract_chunk_refs,
    ingest_corpus,
    is_toc_page,
    load_manifest,
    normalize_text,
)


class TestManifestLoading(unittest.TestCase):
    def test_load_repo_manifest(self) -> None:
        entries, warnings = load_manifest(DEFAULT_MANIFEST_PATH)
        self.assertEqual(len(entries), 18)

        by_id = {e.doc_id: e for e in entries}
        self.assertEqual(by_id["sfc_coc_2026"].status, "current")
        self.assertEqual(by_id["sfc_coc_old"].status, "superseded")
        self.assertEqual(by_id["sfc_coc_old"].superseded_by, "sfc_coc_2026")
        self.assertEqual(by_id["circular_25EC62"].status, "current")
        self.assertEqual(by_id["aml_guidelines_lc"].filename, "aml_guidelines_lc.pdf")
        self.assertEqual(warnings, [])


class TestTextAndToc(unittest.TestCase):
    def test_normalize_text(self) -> None:
        raw = "Para 4.1.9\u00a0CDD trigger: $120,000  \r\nJuly 2012\r\n28\r\n\r\n\r\nLine 2\x00\t \n"
        self.assertEqual(normalize_text(raw), "Para 4.1.9 CDD trigger: $120,000\n\nLine 2")

    def test_is_toc_page_and_extract_refs(self) -> None:
        self.assertTrue(is_toc_page("Chapter 1 1\nChapter 2 5", ["Table of Contents"]))
        self.assertFalse(is_toc_page("4.1.9 CDD must be carried out before $120,000.", []))
        paras, statutes = extract_chunk_refs(
            "See para 4.1.9 and 12.16 under Cap. 615 s.3, Sch. 2 and circular 25EC62."
        )
        self.assertEqual(paras, ["4.1.9", "12.16"])
        self.assertIn("Cap. 615", statutes)
        self.assertIn("25EC62", statutes)

    def test_build_page_section_map(self) -> None:
        toc = [
            [1, "Chapter 1 Overview", 1],
            [2, "1.1 Scope", 2],
            [2, "1.2 Definitions", 3],
            [1, "Chapter 2 Controls", 5],
        ]
        section_map = build_page_section_map(toc, total_pages=6)
        self.assertEqual(section_map[1], ["Chapter 1 Overview"])
        self.assertEqual(section_map[2], ["Chapter 1 Overview", "1.1 Scope"])
        self.assertEqual(section_map[4], ["Chapter 1 Overview", "1.2 Definitions"])
        self.assertEqual(section_map[5], ["Chapter 2 Controls"])
        self.assertEqual(section_map[6], ["Chapter 2 Controls"])


class TestChunking(unittest.TestCase):
    def test_chunk_pages_tracks_page_span_and_metadata(self) -> None:
        entry = ManifestEntry(
            doc_id="circular_25EC62",
            filename="circular_25EC62.pdf",
            title="AML CFT Circular",
            regulator="SFC",
            doc_type="circular",
            effective_date="2025-11-17",
            status="current",
            expected_sha="dd4d03991cf6",
        )
        pages = [
            PageRecord(
                doc_id="circular_25EC62",
                filename="circular_25EC62.pdf",
                page_number=1,
                total_pages=3,
                section_path=["Section 1"],
                char_count=54,
                text="Paragraph one on page one. " * 2,
            ),
            PageRecord(
                doc_id="circular_25EC62",
                filename="circular_25EC62.pdf",
                page_number=2,
                total_pages=3,
                section_path=["Section 2"],
                char_count=0,
                text="",
            ),
            PageRecord(
                doc_id="circular_25EC62",
                filename="circular_25EC62.pdf",
                page_number=3,
                total_pages=3,
                section_path=["Section 3"],
                char_count=174,
                text="Paragraph two on page three. " * 6,
            ),
        ]

        chunks = chunk_pages(pages, entry, chunk_size=150, chunk_overlap=30)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0].chunk_id, "circular_25EC62::c0000")
        self.assertEqual(chunks[0].page_start, 1)
        self.assertEqual(chunks[0].page_end, 3)
        self.assertEqual(chunks[0].metadata["regulator"], "SFC")
        self.assertEqual(chunks[0].metadata["status"], "current")
        self.assertEqual(chunks[-1].page_end, 3)


class TestIngestCorpusPipeline(unittest.TestCase):
    def test_ingest_corpus_writes_outputs_and_flags_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            out_dir = root / "processed"
            raw_dir.mkdir()

            doc_a = raw_dir / "doc_a.pdf"
            doc_a.write_bytes(b"%PDF-1.4 sample content A")
            sha_a = compute_short_sha(doc_a)

            doc_old = raw_dir / "doc_old.pdf"
            doc_old.write_bytes(b"%PDF-1.4 sample content old")

            orphan = raw_dir / "unlisted.pdf"
            orphan.write_bytes(b"%PDF-1.4 orphan")

            manifest = root / "manifest.csv"
            manifest.write_text(
                "doc_id,filename,title,regulator,doc_type,version_label,effective_date,valid_to,superseded_by,status,source_url,pages,sha\n"
                f"doc_a,doc_a.pdf,Doc A,SFC,guideline,2026-01-01,2026-01-01,,,current,https://example.com/a,2,{sha_a}\n"
                "doc_old,doc_old.pdf,Doc Old,SFC,guideline,2021-01-01,2021-01-01,2025-12-31,doc_a,superseded,https://example.com/old,1,deadbeef0000\n"
                "doc_missing,missing.pdf,Missing Doc,HKMA,guideline,2023-05-01,2023-05-01,,,current,https://example.com/m,,\n",
                encoding="utf-8",
            )

            def fake_extractor(pdf_path: Path, doc_id: str, *, sort_text: bool = False) -> list[PageRecord]:
                return [
                    PageRecord(
                        doc_id=doc_id,
                        filename=pdf_path.name,
                        page_number=1,
                        total_pages=2,
                        section_path=["Chapter 1"],
                        char_count=32,
                        text=f"Content page 1 of {doc_id}.",
                    ),
                    PageRecord(
                        doc_id=doc_id,
                        filename=pdf_path.name,
                        page_number=2,
                        total_pages=2,
                        section_path=["Chapter 2"],
                        char_count=32,
                        text=f"Content page 2 of {doc_id}.",
                    ),
                ]

            report = ingest_corpus(
                manifest_path=manifest,
                raw_dir=raw_dir,
                out_dir=out_dir,
                chunk_size=100,
                chunk_overlap=20,
                only_current=True,
                extractor=fake_extractor,
            )

            self.assertEqual(report.documents_in_manifest, 3)
            self.assertEqual(report.documents_ingested, 1)
            self.assertEqual(report.documents_skipped, 1)
            self.assertEqual(len(report.documents_missing), 1)
            self.assertEqual(report.documents_missing[0]["doc_id"], "doc_missing")
            self.assertEqual(report.unregistered_raw_files, ["unlisted.pdf"])

            pages_lines = (out_dir / "pages.jsonl").read_text(encoding="utf-8").splitlines()
            chunks_lines = (out_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
            saved_report = json.loads((out_dir / "ingest_report.json").read_text(encoding="utf-8"))

            self.assertEqual(len(pages_lines), 2)
            self.assertGreaterEqual(len(chunks_lines), 1)
            first_chunk = json.loads(chunks_lines[0])
            self.assertEqual(first_chunk["doc_id"], "doc_a")
            self.assertEqual(first_chunk["metadata"]["sha"], sha_a)
            self.assertEqual(saved_report["documents_ingested"], 1)


if __name__ == "__main__":
    unittest.main()
