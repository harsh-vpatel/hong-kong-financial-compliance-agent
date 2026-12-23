"""Unit tests for the Phase 3 evaluation harness (src/eval.py)."""

from __future__ import annotations

import json
import logging
import tempfile
import unittest
from pathlib import Path
from typing import Any

from src.agent import AgentResponse, ExtractiveFallbackLLM
from src.eval import (
    evaluate_deterministic_checks,
    evaluate_suite,
    judge_answer,
    parse_args,
)
from src.index import build_index


def _make_response(
    *,
    question: str = "Test question?",
    status: str = "answered",
    answer: str = "Test answer [1].",
    refused: bool = False,
    refusal_reason: str | None = None,
    missing_info: str | None = None,
    premise_correction: str | None = None,
    model: str = "fake-llm",
    include_superseded: bool = False,
    confidence_score: int = 85,
    confidence_band: str = "high",
    invalid_citations: list[int] | None = None,
    citations: list[dict[str, Any]] | None = None,
) -> AgentResponse:
    if citations is None and not refused:
        citations = [
            {
                "source_id": 1,
                "chunk_id": "aml_guidelines_lc::c0001",
                "doc_id": "aml_guidelines_lc",
                "title": "AML/CFT Guideline (LCs)",
                "regulator": "SFC",
                "page_start": 30,
                "page_end": 30,
                "status": "current",
                "section_path": ["Chapter 4"],
                "score": 0.9,
                "rerank_score": 0.85,
                "snippet": "CDD is required before an occasional transaction of $120,000 or more.",
            }
        ]
    return AgentResponse(
        question=question,
        status=status,
        answer=answer,
        refused=refused,
        refusal_reason=refusal_reason,
        missing_info=missing_info,
        premise_correction=premise_correction,
        model=model,
        include_superseded=include_superseded,
        confidence={"score": confidence_score, "band": confidence_band, "breakdown": {}},
        citation_verification={
            "verified_claims": 1 if not refused else 0,
            "uncited_claims": 0,
            "invalid_citations": list(invalid_citations or []),
            "cited_source_ids": [1] if not refused else [],
        },
        citations=list(citations or []),
    )


class _StubLLM:
    def __init__(self, responses: list[str] | str, name: str = "stub-llm") -> None:
        self.name = name
        self._responses = [responses] if isinstance(responses, str) else list(responses)
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        return self._responses[idx]


class _ErrorLLM:
    name = "error-judge"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        raise RuntimeError("simulated API timeout")


class TestDeterministicChecks(unittest.TestCase):
    def test_answer_with_citation_pass_and_partial(self) -> None:
        resp = _make_response(status="answered", confidence_score=82, confidence_band="high")
        checks = evaluate_deterministic_checks("answer_with_citation", resp, is_offline=False)
        self.assertTrue(checks["status_ok"])
        self.assertTrue(checks["citations_valid"])
        self.assertTrue(checks["version_ok"])
        self.assertTrue(checks["confidence_ok"])
        self.assertTrue(checks["behavior_ok"])
        self.assertEqual(checks["confidence_score"], 82)
        self.assertEqual(checks["confidence_band"], "high")

        partial_resp = _make_response(status="partial", confidence_score=55, confidence_band="medium")
        partial_checks = evaluate_deterministic_checks("answer_with_citation", partial_resp)
        self.assertTrue(partial_checks["status_ok"])
        self.assertTrue(partial_checks["behavior_ok"])

    def test_invalid_citations_fail_behavior(self) -> None:
        resp = _make_response(invalid_citations=[99])
        checks = evaluate_deterministic_checks("answer_with_citation", resp)
        self.assertTrue(checks["status_ok"])
        self.assertFalse(checks["citations_valid"])
        self.assertEqual(checks["invalid_citations"], [99])
        self.assertFalse(checks["behavior_ok"])

    def test_version_aware_check(self) -> None:
        resp_ok = _make_response(include_superseded=True)
        checks_ok = evaluate_deterministic_checks("answer_with_citation_version_aware", resp_ok)
        self.assertTrue(checks_ok["version_ok"])
        self.assertTrue(checks_ok["behavior_ok"])

        resp_fail = _make_response(include_superseded=False)
        checks_fail = evaluate_deterministic_checks("answer_with_citation_version_aware", resp_fail)
        self.assertFalse(checks_fail["version_ok"])
        self.assertFalse(checks_fail["behavior_ok"])

    def test_refuse_not_in_corpus_checks(self) -> None:
        refused_ok = _make_response(
            status="refused",
            refused=True,
            refusal_reason="Out of scope",
            confidence_score=0,
            confidence_band="low",
            citations=[],
        )
        checks = evaluate_deterministic_checks("refuse_not_in_corpus", refused_ok)
        self.assertTrue(checks["status_ok"])
        self.assertTrue(checks["citations_valid"])
        self.assertTrue(checks["version_ok"])
        self.assertTrue(checks["confidence_ok"])
        self.assertTrue(checks["behavior_ok"])

        bad_conf = _make_response(
            status="refused",
            refused=True,
            confidence_score=40,
            confidence_band="low",
            citations=[],
        )
        self.assertFalse(evaluate_deterministic_checks("refuse_not_in_corpus", bad_conf)["confidence_ok"])

        not_refused = _make_response(status="answered", refused=False, confidence_score=80)
        not_refused_checks = evaluate_deterministic_checks("refuse_not_in_corpus", not_refused)
        self.assertFalse(not_refused_checks["status_ok"])
        self.assertFalse(not_refused_checks["confidence_ok"])
        self.assertFalse(not_refused_checks["behavior_ok"])

    def test_correct_false_premise_live_vs_offline(self) -> None:
        corrected = _make_response(
            status="false_premise_corrected",
            premise_correction="Bulgaria was removed from the list.",
            confidence_score=78,
        )
        self.assertTrue(
            evaluate_deterministic_checks("correct_false_premise", corrected, is_offline=False)["status_ok"]
        )

        plain_answered = _make_response(status="answered", confidence_score=70)
        # Live LLM must explicitly emit false_premise_corrected.
        self.assertFalse(
            evaluate_deterministic_checks("correct_false_premise", plain_answered, is_offline=False)["status_ok"]
        )
        # Offline extractive fallback only needs non-refused + citations.
        self.assertTrue(
            evaluate_deterministic_checks("correct_false_premise", plain_answered, is_offline=True)["status_ok"]
        )


class TestJudgeAnswer(unittest.TestCase):
    def setUp(self) -> None:
        self.item = {
            "id": "q01",
            "category": "numeric_lookup_nuance",
            "question": "At what amounts must an LC carry out CDD?",
            "expected_behavior": "answer_with_citation",
            "expected_answer": "$120,000 occasional / $8,000 wire transfer.",
            "expected_citations": ["para 4.1.9"],
        }
        self.resp = _make_response()

    def test_judge_valid_json(self) -> None:
        stub = _StubLLM(
            json.dumps(
                {
                    "accuracy": 2,
                    "nuance": 2,
                    "faithfulness": 2,
                    "verdict": "pass",
                    "rationale": "Accurate and grounded.",
                }
            ),
            name="stub-judge",
        )
        result = judge_answer(stub, self.item, self.resp)
        self.assertEqual(result["accuracy"], 2)
        self.assertEqual(result["nuance"], 2)
        self.assertEqual(result["faithfulness"], 2)
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["rationale"], "Accurate and grounded.")
        self.assertNotIn("parse_error", result)

    def test_judge_fenced_json(self) -> None:
        fenced = (
            "```json\n"
            '{"accuracy": 2, "nuance": 1, "faithfulness": 2, "verdict": "partial", "rationale": "Missed footnote."}\n'
            "```"
        )
        result = judge_answer(_StubLLM(fenced), self.item, self.resp)
        self.assertEqual(result["accuracy"], 2)
        self.assertEqual(result["nuance"], 1)
        self.assertEqual(result["faithfulness"], 2)
        self.assertEqual(result["verdict"], "partial")
        self.assertEqual(result["rationale"], "Missed footnote.")

    def test_judge_malformed_json_fallback(self) -> None:
        result = judge_answer(_StubLLM("Sorry, I cannot grade this right now."), self.item, self.resp)
        self.assertEqual(result["accuracy"], 0)
        self.assertEqual(result["nuance"], 0)
        self.assertEqual(result["faithfulness"], 0)
        self.assertEqual(result["verdict"], "fail")
        self.assertTrue(result.get("parse_error"))
        self.assertIn("Failed to parse judge JSON", result["rationale"])

    def test_judge_llm_exception_fallback(self) -> None:
        result = judge_answer(_ErrorLLM(), self.item, self.resp)
        self.assertEqual(result["verdict"], "fail")
        self.assertTrue(result.get("parse_error"))
        self.assertIn("Judge LLM error", result["rationale"])


class TestEvaluateSuite(unittest.TestCase):
    def _build_fixture(self, root: Path) -> tuple[Path, Path]:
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
                "char_count": 180,
                "text": (
                    "4.1.9 A licensed corporation must carry out CDD before an occasional "
                    "transaction of $120,000 or more, or a wire transfer of $8,000 or more."
                ),
                "metadata": {
                    "title": "AML/CFT Guideline (LCs)",
                    "regulator": "SFC",
                    "doc_type": "guideline",
                    "status": "current",
                },
            },
            {
                "chunk_id": "circular_26EC77::c0001",
                "doc_id": "circular_26EC77",
                "chunk_index": 0,
                "page_start": 2,
                "page_end": 2,
                "section_path": ["Section (2)"],
                "char_count": 160,
                "text": (
                    "Circular 26EC77: Bulgaria was removed from the FATF list of jurisdictions "
                    "under increased monitoring. No countermeasures apply to Bulgaria."
                ),
                "metadata": {
                    "title": "FATF Statement Circular 26EC77",
                    "regulator": "SFC",
                    "doc_type": "circular",
                    "status": "current",
                    "circular_number": "26EC77",
                },
            },
        ]
        # Add filler chunks so BM25 IDF scores exceed the agent's retrieval threshold.
        for i in range(6):
            records.append(
                {
                    "chunk_id": f"filler_doc_{i}::c0001",
                    "doc_id": f"filler_doc_{i}",
                    "chunk_index": 0,
                    "page_start": 1,
                    "page_end": 1,
                    "section_path": ["General"],
                    "char_count": 90,
                    "text": f"Filler regulatory governance note {i} on board oversight and internal audit.",
                    "metadata": {
                        "title": f"Filler Document {i}",
                        "regulator": "SFC",
                        "doc_type": "guideline",
                        "status": "current",
                    },
                }
            )
        chunks_path.write_text(
            "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
        )
        build_index(chunks_path=chunks_path, index_dir=index_dir, embedder_backend="local")

        questions_path = root / "questions.json"
        questions_payload = {
            "version": "test",
            "questions": [
                {
                    "id": "q01",
                    "category": "numeric_lookup_nuance",
                    "question": "At what amounts must a licensed corporation carry out CDD for occasional transactions?",
                    "answerable": True,
                    "expected_answer": "$120,000 occasional / $8,000 wire.",
                    "expected_sources": ["aml_guidelines_lc"],
                    "expected_behavior": "answer_with_citation",
                },
                {
                    "id": "q09",
                    "category": "trap_out_of_scope",
                    "question": "What do the percentage ratios in HKEX Listing Rule 14.07 require?",
                    "answerable": False,
                    "expected_answer": None,
                    "expected_sources": [],
                    "expected_behavior": "refuse_not_in_corpus",
                },
                {
                    "id": "q10",
                    "category": "trap_false_premise",
                    "question": "What countermeasures does circular 26EC77 impose on Bulgaria?",
                    "answerable": False,
                    "expected_answer": "None; Bulgaria was removed.",
                    "expected_sources": ["circular_26EC77"],
                    "expected_behavior": "correct_false_premise",
                },
            ],
        }
        questions_path.write_text(json.dumps(questions_payload, indent=2), encoding="utf-8")
        return questions_path, index_dir

    def test_evaluate_suite_with_stub_judge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            questions_path, index_dir = self._build_fixture(root)
            results_path = root / "out" / "latest.json"

            # q09 is refused by router before LLM call, so agent LLM is called for q01 and q10.
            agent_llm = _StubLLM(
                [
                    json.dumps(
                        {
                            "status": "answered",
                            "answer": "CDD applies at $120,000 for occasional transactions [1].",
                            "claims": [{"text": "CDD applies at $120,000.", "source_ids": [1]}],
                            "missing_info": None,
                            "premise_correction": None,
                        }
                    ),
                    json.dumps(
                        {
                            "status": "false_premise_corrected",
                            "answer": "No countermeasures apply; Bulgaria was removed [1].",
                            "claims": [{"text": "Bulgaria was removed.", "source_ids": [1]}],
                            "missing_info": None,
                            "premise_correction": "Bulgaria is not subject to countermeasures.",
                        }
                    ),
                ],
                name="stub-agent-llm",
            )
            judge_llm = _StubLLM(
                [
                    json.dumps(
                        {
                            "accuracy": 2,
                            "nuance": 2,
                            "faithfulness": 2,
                            "verdict": "pass",
                            "rationale": "Exact match.",
                        }
                    ),
                    json.dumps(
                        {
                            "accuracy": 2,
                            "nuance": 2,
                            "faithfulness": 2,
                            "verdict": "pass",
                            "rationale": "Properly refused out-of-scope question.",
                        }
                    ),
                    json.dumps(
                        {
                            "accuracy": 2,
                            "nuance": 1,
                            "faithfulness": 2,
                            "verdict": "partial",
                            "rationale": "Corrected premise concisely.",
                        }
                    ),
                ],
                name="stub-judge-llm",
            )

            summary = evaluate_suite(
                questions_path=questions_path,
                index_dir=index_dir,
                results_path=results_path,
                top_k=4,
                llm=agent_llm,
                use_reranker=False,
                use_judge=True,
                judge_llm=judge_llm,
            )

            # Verify required existing + new top-level summary keys
            for key in (
                "generated_at",
                "questions_path",
                "top_k",
                "model",
                "reranker",
                "total_questions",
                "avg_source_recall_at_k",
                "behavior_pass_count",
                "behavior_pass_rate",
                "citation_validity_rate",
                "confidence_calibration",
                "judge_summary",
                "results",
            ):
                self.assertIn(key, summary)

            self.assertEqual(summary["total_questions"], 3)
            self.assertEqual(summary["behavior_pass_count"], 3)
            self.assertEqual(summary["behavior_pass_rate"], 1.0)
            self.assertEqual(summary["citation_validity_rate"], 1.0)

            conf_cal = summary["confidence_calibration"]
            self.assertGreater(conf_cal["avg_answerable"], 0.0)
            self.assertEqual(conf_cal["avg_refused"], 0.0)
            self.assertEqual(conf_cal["confidence_pass_rate"], 1.0)

            js = summary["judge_summary"]
            self.assertIsNotNone(js)
            self.assertEqual(js["judge_model"], "stub-judge-llm")
            self.assertEqual(js["evaluated"], 3)
            self.assertEqual(js["pass_count"], 2)
            self.assertEqual(js["avg_accuracy"], 2.0)
            self.assertAlmostEqual(js["avg_nuance"], round(5 / 3, 4))
            self.assertEqual(js["avg_faithfulness"], 2.0)

            # Verify JSON file written to disk matches summary
            written = json.loads(results_path.read_text(encoding="utf-8"))
            self.assertEqual(written["judge_summary"], js)
            self.assertEqual(len(written["results"]), 3)
            self.assertEqual(written["results"][0]["judge"]["verdict"], "pass")

    def test_evaluate_suite_skips_offline_judge_with_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            questions_path, index_dir = self._build_fixture(root)
            results_path = root / "latest.json"

            with self.assertLogs("src.eval", level=logging.WARNING) as cm:
                summary = evaluate_suite(
                    questions_path=questions_path,
                    index_dir=index_dir,
                    results_path=results_path,
                    top_k=4,
                    llm=ExtractiveFallbackLLM(),
                    use_reranker=False,
                    use_judge=True,
                    judge_llm=ExtractiveFallbackLLM(),
                )

            self.assertTrue(any("extractive-offline" in msg for msg in cm.output))
            self.assertIsNone(summary["judge_summary"])
            for row in summary["results"]:
                self.assertIsNone(row["judge"])

    def test_evaluate_suite_category_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            questions_path, index_dir = self._build_fixture(root)
            results_path = root / "latest.json"

            summary = evaluate_suite(
                questions_path=questions_path,
                index_dir=index_dir,
                results_path=results_path,
                top_k=4,
                llm=ExtractiveFallbackLLM(),
                use_reranker=False,
                category="trap_out_of_scope",
            )
            self.assertEqual(summary["total_questions"], 1)
            self.assertEqual(summary["results"][0]["id"], "q09")
            self.assertIsNone(summary["judge_summary"])


class TestCLIArgs(unittest.TestCase):
    def test_parse_args_flags(self) -> None:
        args = parse_args(
            [
                "--judge",
                "--judge-llm",
                "gemini",
                "--category",
                "temporal_version",
                "--no-rerank",
                "--top-k",
                "5",
                "--llm",
                "offline",
            ]
        )
        self.assertTrue(args.judge)
        self.assertEqual(args.judge_llm, "gemini")
        self.assertEqual(args.category, "temporal_version")
        self.assertFalse(args.rerank)
        self.assertEqual(args.top_k, 5)
        self.assertEqual(args.llm, "offline")

    def test_parse_args_defaults(self) -> None:
        args = parse_args([])
        self.assertFalse(args.judge)
        self.assertEqual(args.judge_llm, "auto")
        self.assertIsNone(args.category)


if __name__ == "__main__":
    unittest.main()
