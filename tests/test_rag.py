"""Unit tests for hybrid indexing, retrieval filtering, routing, and agent guardrails."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.agent import ComplianceAgent
from src.index import build_index
from src.retriever import HybridRetriever, RetrievalFilter
from src.router import route_query


class _FakeLLM:
    name = "fake-llm"

    def __init__(self) -> None:
        self.last_prompt = ""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.last_prompt = user_prompt
        return "CDD is required at $120,000 [aml_guidelines_lc, p. 30]."


class TestRouter(unittest.TestCase):
    def test_temporal_and_out_of_scope_routing(self) -> None:
        r_hist = route_query("Did the 30 September 2021 version cover unhosted wallets?")
        self.assertTrue(r_hist.include_superseded)
        self.assertIn("superseded", r_hist.filters.statuses or ())

        r_curr = route_query("What does circular 25EC62 require for wallet whitelisting?")
        self.assertFalse(r_curr.include_superseded)
        self.assertEqual(r_curr.filters.statuses, ("current",))
        self.assertEqual(r_curr.mentioned_circulars, ("25EC62",))

        r_oos = route_query("What do the percentage ratios in HKEX Listing Rule 14.07 require?")
        self.assertTrue(r_oos.likely_out_of_scope)


class TestHybridIndexAndAgent(unittest.TestCase):
    def _build_fixture_index(self, root: Path) -> Path:
        chunks_path = root / "chunks.jsonl"
        index_dir = root / "index"
        records = [
            {
                "chunk_id": "aml_guidelines_lc::c0001",
                "doc_id": "aml_guidelines_lc",
                "chunk_index": 0,
                "page_start": 30,
                "page_end": 30,
                "section_path": ["Chapter 4"],
                "char_count": 120,
                "text": "4.1.9 CDD is required before an occasional transaction of $120,000 or more, or a wire transfer of $8,000 or more.",
                "metadata": {
                    "title": "AML/CFT Guideline (LCs)",
                    "regulator": "SFC",
                    "doc_type": "guideline",
                    "status": "current",
                },
            },
            {
                "chunk_id": "aml_guidelines_lc_old::c0001",
                "doc_id": "aml_guidelines_lc_old",
                "chunk_index": 0,
                "page_start": 25,
                "page_end": 25,
                "section_path": ["Chapter 4"],
                "char_count": 90,
                "text": "Legacy 2021 guideline without virtual asset transfer chapter.",
                "metadata": {
                    "title": "AML/CFT Guideline (LCs Old)",
                    "regulator": "SFC",
                    "doc_type": "guideline",
                    "status": "superseded",
                },
            },
            {
                "chunk_id": "sfc_coc_2026::c0001",
                "doc_id": "sfc_coc_2026",
                "chunk_index": 0,
                "page_start": 2,
                "page_end": 2,
                "section_path": ["Table of Contents"],
                "char_count": 40,
                "text": "Table of Contents\n1.1 Definitions 3",
                "metadata": {
                    "title": "Code of Conduct (SFC)",
                    "regulator": "SFC",
                    "doc_type": "code",
                    "status": "current",
                },
            },
        ]
        chunks_path.write_text(
            "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
        )
        build_index(chunks_path=chunks_path, index_dir=index_dir, embedder_backend="local")
        return index_dir

    def test_retrieval_filters_superseded_and_toc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = self._build_fixture_index(Path(tmp))
            retriever = HybridRetriever(index_dir=index_dir)

            hits = retriever.retrieve("occasional transaction 4.1.9 $120,000")
            self.assertEqual(hits[0].doc_id, "aml_guidelines_lc")
            self.assertTrue(all(h.metadata["status"] == "current" for h in hits))
            self.assertTrue(all(not h.metadata["is_toc"] for h in hits))

            hist_hits = retriever.retrieve(
                "2021 guideline virtual asset",
                filters=RetrievalFilter(statuses=("current", "superseded")),
            )
            self.assertTrue(any(h.doc_id == "aml_guidelines_lc_old" for h in hist_hits))

    def test_agent_answers_and_refuses_out_of_scope(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = self._build_fixture_index(Path(tmp))
            retriever = HybridRetriever(index_dir=index_dir)
            llm = _FakeLLM()
            agent = ComplianceAgent(retriever=retriever, llm=llm)

            ans = agent.answer("What is the CDD trigger in para 4.1.9?")
            self.assertFalse(ans.refused)
            self.assertEqual(ans.citations[0]["doc_id"], "aml_guidelines_lc")

            refusal = agent.answer("What do HKEX Listing Rule 14.07 percentage ratios require?")
            self.assertTrue(refusal.refused)
            self.assertEqual(refusal.citations, [])


if __name__ == "__main__":
    unittest.main()
