"""Unit tests for the FastAPI Web UI prototype (src.web)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.index import build_index
from src.retriever import HybridRetriever
from src.web import create_app


class _StructuredStubLLM:
    """Stub LLM returning structured JSON matching Phase 1 AgentResponse contract."""

    name = "stub-structured-llm"

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return json.dumps(self._payload)


def _build_test_corpus(root: Path) -> tuple[Path, Path, HybridRetriever]:
    chunks_path = root / "chunks.jsonl"
    pages_path = root / "pages.jsonl"
    index_dir = root / "index"

    chunks_path.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {
                    "chunk_id": "aml_guidelines_lc::c0000",
                    "doc_id": "aml_guidelines_lc",
                    "chunk_index": 0,
                    "page_start": 30,
                    "page_end": 30,
                    "section_path": ["Chapter 4"],
                    "char_count": 115,
                    "text": "4.1.9 CDD is required before an occasional transaction of $120,000 or more, or a wire transfer of $8,000 or more.",
                    "metadata": {
                        "title": "AML/CFT Guideline (LCs)",
                        "regulator": "SFC",
                        "doc_type": "guideline",
                        "status": "current",
                    },
                },
                {
                    "chunk_id": "sfc_coc_2026::c0000",
                    "doc_id": "sfc_coc_2026",
                    "chunk_index": 0,
                    "page_start": 5,
                    "page_end": 5,
                    "section_path": ["Honesty and fairness"],
                    "char_count": 65,
                    "text": "2.1 Accurate representations when dealing with clients.",
                    "metadata": {
                        "title": "Code of Conduct (SFC)",
                        "regulator": "SFC",
                        "doc_type": "code",
                        "status": "current",
                    },
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pages_path.write_text(
        json.dumps(
            {
                "doc_id": "aml_guidelines_lc",
                "filename": "aml_guidelines_lc.pdf",
                "page_number": 30,
                "total_pages": 211,
                "section_path": ["Chapter 4"],
                "char_count": 115,
                "text": "Full page 30 text about paragraph 4.1.9 CDD triggers.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    build_index(chunks_path=chunks_path, index_dir=index_dir, embedder_backend="local")
    retriever = HybridRetriever(index_dir=index_dir)
    return index_dir, pages_path, retriever


class TestWebPrototype(unittest.TestCase):
    def test_endpoints_structured_answer_and_ui_hooks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            index_dir, pages_path, retriever = _build_test_corpus(Path(tmp))
            llm = _StructuredStubLLM(
                {
                    "status": "answered",
                    "answer": "CDD is required before an occasional transaction of $120,000 or more [1].",
                    "claims": [
                        {
                            "text": "CDD is required before an occasional transaction of $120,000 or more.",
                            "source_ids": [1],
                        }
                    ],
                    "missing_info": None,
                    "premise_correction": None,
                }
            )
            app = create_app(
                index_dir=index_dir,
                pages_path=pages_path,
                retriever=retriever,
                llm=llm,
            )
            client = TestClient(app)

            # Root HTML page includes Phase 1 trust & verifiability UI hooks
            r_root = client.get("/")
            self.assertEqual(r_root.status_code, 200)
            html = r_root.text
            self.assertIn("Hong Kong Financial Compliance Agent", html)
            self.assertIn("renderAnswerWithCitations", html)
            self.assertIn("inline-cite-btn", html)
            self.assertIn("inline-cite-page", html)
            self.assertIn("source-${sourceId}", html)
            self.assertIn("confidenceDetails", html)
            self.assertIn("statusBanner", html)
            self.assertIn("banner-partial", html)
            self.assertIn("banner-premise", html)
            self.assertIn("banner-refused", html)
            self.assertIn("citation-cited", html)
            self.assertIn("citation-uncited", html)

            # Health endpoint
            r_health = client.get("/api/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertEqual(r_health.json()["num_chunks"], 2)
            self.assertEqual(r_health.json()["llm"], "stub-structured-llm")

            # Presets endpoint
            r_presets = client.get("/api/presets")
            self.assertEqual(r_presets.status_code, 200)
            self.assertGreaterEqual(len(r_presets.json()), 1)

            # In-scope structured question
            r_ask = client.post(
                "/api/ask",
                json={"question": "What is the CDD occasional transaction $120,000 trigger in 4.1.9?"},
            )
            self.assertEqual(r_ask.status_code, 200)
            body = r_ask.json()
            self.assertEqual(body["status"], "answered")
            self.assertFalse(body["refused"])
            self.assertIsNone(body["missing_info"])
            self.assertIsNone(body["premise_correction"])
            self.assertIn("[1]", body["answer"])

            # Confidence structure
            conf = body["confidence"]
            self.assertIsInstance(conf["score"], int)
            self.assertGreaterEqual(conf["score"], 0)
            self.assertLessEqual(conf["score"], 100)
            self.assertIn(conf["band"], {"high", "medium", "low"})
            for key in ("retrieval_score", "citation_coverage", "status_factor", "reason"):
                self.assertIn(key, conf["breakdown"])

            # Citation verification structure
            ver = body["citation_verification"]
            self.assertGreaterEqual(ver["verified_claims"], 1)
            self.assertEqual(ver["uncited_claims"], 0)
            self.assertEqual(ver["invalid_citations"], [])
            self.assertIn(1, ver["cited_source_ids"])

            # Citations include 1-based source_id
            self.assertEqual(body["citations"][0]["source_id"], 1)
            self.assertEqual(body["citations"][0]["doc_id"], "aml_guidelines_lc")
            self.assertIn("4.1.9", body["citations"][0]["snippet"])

            # Out-of-scope refusal
            r_oos = client.post(
                "/api/ask",
                json={"question": "What do HKEX Listing Rule 14.07 percentage ratios require?"},
            )
            self.assertEqual(r_oos.status_code, 200)
            oos_body = r_oos.json()
            self.assertEqual(oos_body["status"], "refused")
            self.assertTrue(oos_body["refused"])
            self.assertTrue(oos_body["refusal_reason"])
            self.assertEqual(oos_body["confidence"]["score"], 0)
            self.assertEqual(oos_body["confidence"]["band"], "low")

            # Page viewer endpoint
            r_page = client.get("/api/page/aml_guidelines_lc/30")
            self.assertEqual(r_page.status_code, 200)
            self.assertIn("Full page 30 text", r_page.json()["text"])

            r_missing = client.get("/api/page/aml_guidelines_lc/9999")
            self.assertEqual(r_missing.status_code, 404)

    def test_partial_and_false_premise_statuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            index_dir, pages_path, retriever = _build_test_corpus(Path(tmp))

            # Partial answer
            partial_app = create_app(
                index_dir=index_dir,
                pages_path=pages_path,
                retriever=retriever,
                llm=_StructuredStubLLM(
                    {
                        "status": "partial",
                        "answer": "Occasional transactions of $120,000 require CDD [1].",
                        "claims": [
                            {
                                "text": "Occasional transactions of $120,000 require CDD.",
                                "source_ids": [1],
                            }
                        ],
                        "missing_info": "The corpus excerpt does not specify the threshold for virtual asset transfers.",
                        "premise_correction": None,
                    }
                ),
            )
            r_partial = TestClient(partial_app).post(
                "/api/ask",
                json={"question": "What is the CDD occasional transaction $120,000 trigger in 4.1.9?"},
            )
            self.assertEqual(r_partial.status_code, 200)
            partial_body = r_partial.json()
            self.assertEqual(partial_body["status"], "partial")
            self.assertFalse(partial_body["refused"])
            self.assertIn("virtual asset", partial_body["missing_info"])

            # False premise corrected
            premise_app = create_app(
                index_dir=index_dir,
                pages_path=pages_path,
                retriever=retriever,
                llm=_StructuredStubLLM(
                    {
                        "status": "false_premise_corrected",
                        "answer": "The wire transfer threshold is $8,000, not $120,000 [1].",
                        "claims": [
                            {
                                "text": "The wire transfer threshold is $8,000.",
                                "source_ids": [1],
                            }
                        ],
                        "missing_info": None,
                        "premise_correction": "The question assumed wire transfers have a $120,000 threshold, but paragraph 4.1.9 sets it at $8,000.",
                    }
                ),
            )
            r_premise = TestClient(premise_app).post(
                "/api/ask",
                json={"question": "Why is the wire transfer CDD trigger $120,000 in 4.1.9?"},
            )
            self.assertEqual(r_premise.status_code, 200)
            premise_body = r_premise.json()
            self.assertEqual(premise_body["status"], "false_premise_corrected")
            self.assertFalse(premise_body["refused"])
            self.assertIn("$8,000", premise_body["premise_correction"])


if __name__ == "__main__":
    unittest.main()
