"""Unit tests for hybrid indexing, retrieval filtering, routing, and agent guardrails."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from unittest.mock import patch

import httpx

from src.agent import (
    ComplianceAgent,
    ExtractiveFallbackLLM,
    GeminiLLM,
    _compute_confidence,
    _parse_structured_output,
    _verify_citations,
    parse_args as parse_agent_args,
)
from src.eval import parse_args as parse_eval_args
from src.index import HuggingFaceEmbedder, build_index, get_embedder
from src.retriever import HybridRetriever, RetrievalFilter
from src.router import route_query
from src.web import parse_args as parse_web_args


class _FakeLLM:
    name = "fake-llm"

    def __init__(self, response: str | None = None) -> None:
        self.last_prompt = ""
        self._response = response

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.last_prompt = user_prompt
        if self._response is not None:
            return self._response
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
            self.assertEqual(ans.status, "answered")
            self.assertEqual(ans.citations[0]["source_id"], 1)
            self.assertEqual(ans.citations[0]["doc_id"], "aml_guidelines_lc")
            self.assertIn("score", ans.confidence)
            self.assertIn("band", ans.confidence)
            self.assertIn("breakdown", ans.confidence)

            refusal = agent.answer("What do HKEX Listing Rule 14.07 percentage ratios require?")
            self.assertTrue(refusal.refused)
            self.assertEqual(refusal.status, "refused")
            self.assertEqual(refusal.confidence["score"], 0)
            self.assertEqual(refusal.confidence["band"], "low")
            self.assertEqual(refusal.citations, [])

    def test_structured_json_parsing_and_fallback(self) -> None:
        fenced = (
            "```json\n"
            '{"status": "answered", "answer": "Threshold is $120,000 [1].", '
            '"claims": [{"text": "Threshold is $120,000", "source_ids": [1]}], '
            '"missing_info": null, "premise_correction": null}\n'
            "```"
        )
        parsed = _parse_structured_output(fenced)
        self.assertEqual(parsed["status"], "answered")
        self.assertEqual(parsed["answer"], "Threshold is $120,000 [1].")
        self.assertEqual(parsed["claims"], [{"text": "Threshold is $120,000", "source_ids": [1]}])
        self.assertIsNone(parsed["missing_info"])
        self.assertIsNone(parsed["premise_correction"])

        wrapped = 'Here is the JSON:\n{"status": "partial", "answer": "Only $120,000 is stated [1].", "claims": [], "missing_info": "No crypto threshold stated.", "premise_correction": null}'
        parsed_wrapped = _parse_structured_output(wrapped)
        self.assertEqual(parsed_wrapped["status"], "partial")
        self.assertEqual(parsed_wrapped["missing_info"], "No crypto threshold stated.")

        plain = _parse_structured_output("Plain text answer without JSON.")
        self.assertEqual(plain["status"], "answered")
        self.assertEqual(plain["answer"], "Plain text answer without JSON.")
        self.assertEqual(plain["claims"], [])

    def test_citation_verification_strips_invalid_markers(self) -> None:
        cleaned, ver = _verify_citations(
            "CDD applies at $120,000 [1] and wire transfers at $8,000 [99] [0].",
            claims=[
                {"text": "CDD applies at $120,000", "source_ids": [1]},
                {"text": "Fabricated claim", "source_ids": [5]},
                {"text": "Uncited claim", "source_ids": []},
            ],
            num_sources=2,
        )
        self.assertEqual(cleaned, "CDD applies at $120,000 [1] and wire transfers at $8,000.")
        self.assertEqual(ver["verified_claims"], 1)
        self.assertEqual(ver["uncited_claims"], 2)
        self.assertEqual(ver["invalid_citations"], [0, 5, 99])
        self.assertEqual(ver["cited_source_ids"], [1])

    def test_composite_confidence_calculation(self) -> None:
        full_ver = {
            "verified_claims": 2,
            "uncited_claims": 0,
            "invalid_citations": [],
            "cited_source_ids": [1],
        }
        high = _compute_confidence(
            status="answered",
            max_bm25=7.0,
            max_dense=0.75,
            citation_verification=full_ver,
        )
        self.assertEqual(high["score"], 100)
        self.assertEqual(high["band"], "high")
        self.assertEqual(high["breakdown"]["status_factor"], 1.0)
        self.assertEqual(high["breakdown"]["citation_coverage"], 1.0)

        partial = _compute_confidence(
            status="partial",
            max_bm25=7.0,
            max_dense=0.75,
            citation_verification=full_ver,
        )
        self.assertLess(partial["score"], high["score"])
        self.assertEqual(partial["band"], "medium")

        invalid_ver = {
            "verified_claims": 1,
            "uncited_claims": 0,
            "invalid_citations": [99],
            "cited_source_ids": [1],
        }
        penalized = _compute_confidence(
            status="answered",
            max_bm25=7.0,
            max_dense=0.75,
            citation_verification=invalid_ver,
        )
        self.assertEqual(penalized["score"], high["score"] - 15)

        refused = _compute_confidence(
            status="refused",
            max_bm25=7.0,
            max_dense=0.75,
            citation_verification=full_ver,
            refusal_reason="Not in corpus.",
        )
        self.assertEqual(refused["score"], 0)
        self.assertEqual(refused["band"], "low")
        self.assertEqual(refused["breakdown"]["status_factor"], 0.0)

    def test_agent_all_four_statuses_and_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = self._build_fixture_index(Path(tmp))
            retriever = HybridRetriever(index_dir=index_dir)

            # 1. answered
            llm_ans = _FakeLLM(
                json.dumps(
                    {
                        "status": "answered",
                        "answer": "Occasional transaction CDD trigger is $120,000 [1].",
                        "claims": [
                            {"text": "Occasional transaction CDD trigger is $120,000", "source_ids": [1]}
                        ],
                        "missing_info": None,
                        "premise_correction": None,
                    }
                )
            )
            r_ans = ComplianceAgent(retriever=retriever, llm=llm_ans).answer(
                "What is the CDD trigger in para 4.1.9?"
            )
            self.assertEqual(r_ans.status, "answered")
            self.assertFalse(r_ans.refused)
            self.assertIsNone(r_ans.refusal_reason)
            self.assertEqual(r_ans.citation_verification["verified_claims"], 1)
            self.assertEqual(r_ans.citation_verification["cited_source_ids"], [1])
            self.assertGreater(r_ans.confidence["score"], 60)

            # 2. partial
            llm_part = _FakeLLM(
                json.dumps(
                    {
                        "status": "partial",
                        "answer": "Occasional transactions trigger CDD at $120,000 [1].",
                        "claims": [
                            {"text": "Occasional transactions trigger CDD at $120,000", "source_ids": [1]}
                        ],
                        "missing_info": "Record-keeping retention period is not in the excerpts.",
                        "premise_correction": None,
                    }
                )
            )
            r_part = ComplianceAgent(retriever=retriever, llm=llm_part).answer(
                "What is the CDD trigger in para 4.1.9 and the retention period?"
            )
            self.assertEqual(r_part.status, "partial")
            self.assertFalse(r_part.refused)
            self.assertEqual(
                r_part.missing_info, "Record-keeping retention period is not in the excerpts."
            )
            self.assertLess(r_part.confidence["score"], r_ans.confidence["score"])

            # 3. false_premise_corrected
            llm_fp = _FakeLLM(
                json.dumps(
                    {
                        "status": "false_premise_corrected",
                        "answer": "The wire transfer CDD threshold is $8,000, not $50,000 [1].",
                        "claims": [
                            {"text": "Wire transfer CDD threshold is $8,000", "source_ids": [1]}
                        ],
                        "missing_info": None,
                        "premise_correction": "The threshold is $8,000, not $50,000.",
                    }
                )
            )
            r_fp = ComplianceAgent(retriever=retriever, llm=llm_fp).answer(
                "Why is the wire transfer CDD threshold $50,000 in para 4.1.9?"
            )
            self.assertEqual(r_fp.status, "false_premise_corrected")
            self.assertFalse(r_fp.refused)
            self.assertEqual(r_fp.premise_correction, "The threshold is $8,000, not $50,000.")
            self.assertEqual(r_fp.citation_verification["verified_claims"], 1)

            # 4. stage-2 refused
            llm_ref = _FakeLLM(
                json.dumps(
                    {
                        "status": "refused",
                        "answer": "The provided excerpts do not state the penalty for breach of para 4.1.9.",
                        "claims": [],
                        "missing_info": "Penalty schedule is not in the provided excerpts.",
                        "premise_correction": None,
                    }
                )
            )
            r_ref = ComplianceAgent(retriever=retriever, llm=llm_ref).answer(
                "What is the criminal penalty under para 4.1.9 for $120,000 CDD?"
            )
            self.assertEqual(r_ref.status, "refused")
            self.assertTrue(r_ref.refused)
            self.assertEqual(r_ref.refusal_reason, "Penalty schedule is not in the provided excerpts.")
            self.assertEqual(r_ref.confidence["score"], 0)
            self.assertEqual(r_ref.confidence["band"], "low")

            # Offline extractive fallback produces valid [1] markers
            r_off = ComplianceAgent(retriever=retriever, llm=ExtractiveFallbackLLM()).answer(
                "What is the CDD trigger in para 4.1.9?"
            )
            self.assertEqual(r_off.status, "answered")
            self.assertFalse(r_off.refused)
            self.assertIn("[1]", r_off.answer)
            self.assertEqual(r_off.citation_verification["cited_source_ids"], [1])
            self.assertEqual(r_off.citation_verification["invalid_citations"], [])

    def test_hf_embedder_selection(self) -> None:
        emb = get_embedder("hf", hf_model="BAAI/bge-small-en-v1.5")
        self.assertIsInstance(emb, HuggingFaceEmbedder)
        self.assertEqual(emb.name, "hf:BAAI/bge-small-en-v1.5")

    def test_gemini_llm_fallback_on_503(self) -> None:
        llm = GeminiLLM(
            api_key="test-key",
            model="gemini-4-hydrogen",
            fallback_models=("gemini-2.5-flash",),
            max_retries=0,
        )
        called_urls: list[str] = []

        def fake_post(self_client: httpx.Client, url: str, json: dict) -> httpx.Response:
            called_urls.append(url)
            req = httpx.Request("POST", url)
            if "gemini-4-hydrogen" in url:
                return httpx.Response(503, request=req, json={"error": {"message": "overloaded"}})
            return httpx.Response(
                200,
                request=req,
                json={"candidates": [{"content": {"parts": [{"text": "Fallback OK"}]}}]},
            )

        with patch.object(httpx.Client, "post", fake_post):
            out = llm.generate("sys", "user")

        self.assertEqual(out, "Fallback OK")
        self.assertEqual(llm.name, "gemini:gemini-2.5-flash")
        self.assertEqual(len(called_urls), 2)

    def test_neighbor_expansion_dedups_and_skips_toc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunks_path = root / "chunks.jsonl"
            index_dir = root / "index"
            records = [
                {
                    "chunk_id": "aml_guidelines_lc::c0000",
                    "doc_id": "aml_guidelines_lc",
                    "chunk_index": 0,
                    "page_start": 2,
                    "page_end": 2,
                    "section_path": ["Table of Contents"],
                    "char_count": 40,
                    "text": "Table of Contents\n4.1 CDD 30",
                    "metadata": {
                        "title": "AML/CFT Guideline (LCs)",
                        "regulator": "SFC",
                        "doc_type": "guideline",
                        "status": "current",
                    },
                },
                {
                    "chunk_id": "aml_guidelines_lc::c0001",
                    "doc_id": "aml_guidelines_lc",
                    "chunk_index": 1,
                    "page_start": 30,
                    "page_end": 30,
                    "section_path": ["Chapter 4"],
                    "char_count": 135,
                    "text": "4.1.9 CDD is required before an occasional transaction of $120,000 or more (see footnote 12 for wire transfer exemptions)...",
                    "metadata": {
                        "title": "AML/CFT Guideline (LCs)",
                        "regulator": "SFC",
                        "doc_type": "guideline",
                        "status": "current",
                    },
                },
                {
                    "chunk_id": "aml_guidelines_lc::c0002",
                    "doc_id": "aml_guidelines_lc",
                    "chunk_index": 2,
                    "page_start": 31,
                    "page_end": 31,
                    "section_path": ["Chapter 4"],
                    "char_count": 110,
                    "text": "Footnote 12: Wire transfers of $8,000 or more require originator and recipient verification.",
                    "metadata": {
                        "title": "AML/CFT Guideline (LCs)",
                        "regulator": "SFC",
                        "doc_type": "guideline",
                        "status": "current",
                    },
                },
            ]
            chunks_path.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
            )
            build_index(chunks_path=chunks_path, index_dir=index_dir, embedder_backend="local")
            retriever = HybridRetriever(index_dir=index_dir)
            agent = ComplianceAgent(retriever=retriever, llm=_FakeLLM())

            hits = retriever.retrieve("occasional transaction 4.1.9 $120,000", top_k=1)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].chunk_id, "aml_guidelines_lc::c0001")

            expanded = agent._expand_neighbors(hits, max_neighbors=3, allowed_statuses=("current",))
            expanded_ids = [c.chunk_id for c in expanded]
            # c0002 (chunk_index + 1) should be appended, c0000 (TOC) should be skipped, no duplicates
            self.assertEqual(expanded_ids, ["aml_guidelines_lc::c0001", "aml_guidelines_lc::c0002"])

            # Calling again with c0002 already present should deduplicate cleanly
            expanded_again = agent._expand_neighbors(
                expanded, max_neighbors=3, allowed_statuses=("current",)
            )
            self.assertEqual(
                [c.chunk_id for c in expanded_again],
                ["aml_guidelines_lc::c0001", "aml_guidelines_lc::c0002"],
            )

    def test_rerank_stage1_abstention_and_citation_scores(self) -> None:
        class _ConstReranker:
            def __init__(self, score: float) -> None:
                self.name = f"const:{score}"
                self._score = score

            def score_pairs(self, query: str, texts: list[str]) -> list[float]:
                return [self._score for _ in texts]

        class _FailIfCalledLLM:
            name = "fail-if-called"

            def generate(self, system_prompt: str, user_prompt: str) -> str:
                raise AssertionError("LLM should not be called on stage-1 rerank refusal")

        with tempfile.TemporaryDirectory() as tmp:
            index_dir = self._build_fixture_index(Path(tmp))

            # Low rerank_score -> hard refusal without hardcoded OOS regex
            low_retriever = HybridRetriever(index_dir=index_dir, reranker=_ConstReranker(0.05))
            low_agent = ComplianceAgent(
                retriever=low_retriever,
                llm=_FailIfCalledLLM(),
                min_rerank_score=0.15,
            )
            self.assertTrue(low_agent.use_reranker)
            refused = low_agent.answer("What is the CDD trigger in para 4.1.9?")
            self.assertTrue(refused.refused)
            self.assertEqual(refused.status, "refused")
            self.assertEqual(refused.confidence["score"], 0)
            self.assertEqual(refused.confidence["band"], "low")
            self.assertIn("max_rerank_score", refused.refusal_reason or "")
            self.assertEqual(refused.citations, [])

            # High rerank_score -> answered with rerank_score populated on citations
            high_retriever = HybridRetriever(index_dir=index_dir, reranker=_ConstReranker(0.88))
            high_llm = _FakeLLM(
                json.dumps(
                    {
                        "status": "answered",
                        "answer": "Occasional transaction CDD trigger is $120,000 [1].",
                        "claims": [
                            {"text": "Occasional transaction CDD trigger is $120,000", "source_ids": [1]}
                        ],
                        "missing_info": None,
                        "premise_correction": None,
                    }
                )
            )
            high_agent = ComplianceAgent(
                retriever=high_retriever,
                llm=high_llm,
                min_rerank_score=0.15,
            )
            answered = high_agent.answer("What is the CDD trigger in para 4.1.9?")
            self.assertFalse(answered.refused)
            self.assertEqual(answered.status, "answered")
            self.assertEqual(answered.citations[0]["rerank_score"], 0.88)
            self.assertIn("rerank", answered.confidence["breakdown"]["reason"].lower())

    def test_rerank_weighted_confidence_scoring(self) -> None:
        full_ver = {
            "verified_claims": 2,
            "uncited_claims": 0,
            "invalid_citations": [],
            "cited_source_ids": [1],
        }
        # High rerank overrides weak BM25/dense
        strong = _compute_confidence(
            status="answered",
            max_bm25=0.5,
            max_dense=0.1,
            citation_verification=full_ver,
            rerank_scores=[0.92, 0.45, 0.12],
        )
        self.assertEqual(strong["band"], "high")
        self.assertGreaterEqual(strong["score"], 95)
        self.assertIn("rerank", strong["breakdown"]["reason"].lower())

        # Weak rerank lowers retrieval_score even if BM25/dense were high
        weak = _compute_confidence(
            status="answered",
            max_bm25=8.0,
            max_dense=0.8,
            citation_verification=full_ver,
            rerank_scores=[0.20, 0.18, 0.16],
        )
        self.assertLess(weak["breakdown"]["retrieval_score"], strong["breakdown"]["retrieval_score"])
        self.assertIn("rerank", weak["breakdown"]["reason"].lower())

        # Sharp top-1/top-3 spread boosts retrieval_score over flat scores with same top-1
        sharp = _compute_confidence(
            status="answered",
            max_bm25=1.0,
            max_dense=0.1,
            citation_verification=full_ver,
            rerank_scores=[0.60, 0.15, 0.10],
        )
        flat = _compute_confidence(
            status="answered",
            max_bm25=1.0,
            max_dense=0.1,
            citation_verification=full_ver,
            rerank_scores=[0.60, 0.58, 0.57],
        )
        self.assertGreater(
            sharp["breakdown"]["retrieval_score"],
            flat["breakdown"]["retrieval_score"],
        )

    def test_cli_rerank_flags(self) -> None:
        self.assertTrue(parse_agent_args(["q", "--rerank"]).rerank)
        self.assertFalse(parse_agent_args(["q", "--no-rerank"]).rerank)
        self.assertTrue(parse_eval_args(["--rerank"]).rerank)
        self.assertFalse(parse_eval_args(["--no-rerank"]).rerank)
        self.assertTrue(parse_web_args(["--rerank"]).rerank)
        self.assertFalse(parse_web_args(["--no-rerank"]).rerank)


if __name__ == "__main__":
    unittest.main()
