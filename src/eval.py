"""Automated evaluation harness for the HK Financial Compliance RAG Agent.

Evaluates retrieval source recall@k, deterministic agent behavior checks
(status, citation validity, version awareness, confidence calibration),
and optional LLM-as-a-judge rubric grading against ``eval/questions.json``.

Usage:
    python -m src.eval
    python -m src.eval --top-k 8 --llm offline
    python -m src.eval --judge --judge-llm auto --category temporal_version
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.agent import (
    AgentResponse,
    ComplianceAgent,
    LLMProvider,
    _default_use_reranker,
    get_llm,
)
from src.index import DEFAULT_INDEX_DIR
from src.retriever import HybridRetriever, get_reranker

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.json"
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "eval" / "results" / "latest.json"

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.S | re.I)
_VALID_VERDICTS = ("pass", "partial", "fail")

_JUDGE_SYSTEM_PROMPT = """You are a strict Hong Kong financial and regulatory compliance evaluator.
Grade the assistant's answer against the reference expected answer, expected behavior, and retrieved regulatory excerpts.

You MUST respond with a single valid JSON object (no markdown fences, no extra text outside the JSON) with these exact keys:
{
  "accuracy": 0 | 1 | 2,
  "nuance": 0 | 1 | 2,
  "faithfulness": 0 | 1 | 2,
  "verdict": "pass" | "partial" | "fail",
  "rationale": "1-2 concise sentences explaining the scores."
}

Scoring rubric:
- accuracy (0-2): 2 = core regulatory fact/answer matches expected answer (or properly refuses out-of-scope / corrects false premise); 1 = partially correct; 0 = incorrect or misses the core requirement.
- nuance (0-2): 2 = captures key caveats, dates, entity scope, version distinctions, or premise corrections; 1 = captures some nuance; 0 = misses critical nuance.
- faithfulness (0-2): 2 = strictly grounded in the retrieved regulatory excerpts with no unsupported claims; 1 = mostly grounded with minor unsupported phrasing; 0 = hallucinated or contradicts the excerpts.
- verdict: "pass" if accurate, nuanced, and faithful; "partial" if partially satisfactory; "fail" otherwise."""


def evaluate_deterministic_checks(
    expected_behavior: str,
    resp: AgentResponse,
    *,
    is_offline: bool = False,
) -> dict[str, Any]:
    """Compute deterministic status, citation, version, and confidence checks."""
    if expected_behavior == "refuse_not_in_corpus":
        status_ok = bool(resp.refused)
    elif expected_behavior == "correct_false_premise":
        if is_offline:
            status_ok = (not resp.refused) and bool(resp.citations)
        else:
            status_ok = (not resp.refused) and (resp.status == "false_premise_corrected")
    else:
        # answer_with_citation, answer_with_citation_version_aware, and default
        status_ok = (
            (not resp.refused)
            and (resp.status in ("answered", "partial"))
            and bool(resp.citations)
        )

    verification = resp.citation_verification or {}
    invalid_citations = list(verification.get("invalid_citations") or [])
    citations_valid = len(invalid_citations) == 0

    if expected_behavior == "answer_with_citation_version_aware":
        version_ok = resp.include_superseded is True
    else:
        version_ok = True

    confidence = resp.confidence or {}
    confidence_score = int(confidence.get("score", 0))
    confidence_band = confidence.get("band")
    if expected_behavior == "refuse_not_in_corpus":
        confidence_ok = confidence_score == 0
    else:
        confidence_ok = confidence_score > 0

    behavior_ok = status_ok and citations_valid and version_ok

    return {
        "status_ok": status_ok,
        "citations_valid": citations_valid,
        "invalid_citations": invalid_citations,
        "version_ok": version_ok,
        "confidence_score": confidence_score,
        "confidence_band": confidence_band,
        "confidence_ok": confidence_ok,
        "behavior_ok": behavior_ok,
    }


def _clamp_rubric_score(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    try:
        score = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, min(2, score))


def _parse_judge_json(raw_text: str) -> dict[str, Any]:
    """Parse strict judge JSON output, stripping code fences and handling errors gracefully."""
    text = (raw_text or "").strip()
    if not text:
        return {
            "accuracy": 0,
            "nuance": 0,
            "faithfulness": 0,
            "verdict": "fail",
            "rationale": "Judge returned an empty response.",
            "parse_error": True,
        }

    candidate = text
    fence_match = _CODE_FENCE_RE.match(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()

    parsed: Any = None
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(candidate[start : end + 1])
            except json.JSONDecodeError:
                parsed = None

    if not isinstance(parsed, dict):
        return {
            "accuracy": 0,
            "nuance": 0,
            "faithfulness": 0,
            "verdict": "fail",
            "rationale": f"Failed to parse judge JSON output: {text[:200]}",
            "parse_error": True,
        }

    required_keys = {"accuracy", "nuance", "faithfulness", "verdict"}
    if not required_keys.intersection(parsed.keys()):
        return {
            "accuracy": 0,
            "nuance": 0,
            "faithfulness": 0,
            "verdict": "fail",
            "rationale": f"Judge JSON missing rubric keys: {text[:200]}",
            "parse_error": True,
        }

    accuracy = _clamp_rubric_score(parsed.get("accuracy"))
    nuance = _clamp_rubric_score(parsed.get("nuance"))
    faithfulness = _clamp_rubric_score(parsed.get("faithfulness"))

    raw_verdict = str(parsed.get("verdict") or "").strip().lower()
    if raw_verdict in _VALID_VERDICTS:
        verdict = raw_verdict
    else:
        total = accuracy + nuance + faithfulness
        verdict = "pass" if total >= 5 else ("partial" if total >= 3 else "fail")

    rationale = str(parsed.get("rationale") or "").strip()
    return {
        "accuracy": accuracy,
        "nuance": nuance,
        "faithfulness": faithfulness,
        "verdict": verdict,
        "rationale": rationale,
    }


def judge_answer(
    judge_llm: LLMProvider,
    item: dict[str, Any],
    resp: AgentResponse,
) -> dict[str, Any]:
    """Use an LLM judge to grade an agent response against the evaluation rubric."""
    source_lines: list[str] = []
    for c in resp.citations[:8]:
        sid = c.get("source_id", "?")
        doc_id = c.get("doc_id", "unknown")
        pages = f"pp. {c.get('page_start')}-{c.get('page_end')}"
        snippet = " ".join(str(c.get("snippet") or "").split())[:280]
        source_lines.append(f"[Source {sid}] {doc_id} ({pages}): {snippet}")
    sources_block = "\n".join(source_lines) if source_lines else "(no sources cited)"

    user_prompt = (
        f"Question ({item.get('id', 'unknown')} | category={item.get('category')}):\n"
        f"{item.get('question', resp.question)}\n\n"
        f"Expected Behavior: {item.get('expected_behavior', 'answer_with_citation')}\n"
        f"Expected Answer: {item.get('expected_answer')}\n"
        f"Expected Citations: {item.get('expected_citations')}\n\n"
        f"Agent Status: {resp.status} (refused={resp.refused})\n"
        f"Agent Premise Correction: {resp.premise_correction}\n"
        f"Agent Missing Info: {resp.missing_info}\n"
        f"Agent Answer:\n{resp.answer}\n\n"
        f"Retrieved Sources:\n{sources_block}\n\n"
        "Respond with a single JSON object following the rubric schema:"
    )

    try:
        raw_output = judge_llm.generate(_JUDGE_SYSTEM_PROMPT, user_prompt)
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        logger.warning("Judge LLM failed for %s: %s", item.get("id"), exc)
        return {
            "accuracy": 0,
            "nuance": 0,
            "faithfulness": 0,
            "verdict": "fail",
            "rationale": f"Judge LLM error: {exc}",
            "parse_error": True,
        }

    return _parse_judge_json(raw_output)


def evaluate_suite(
    *,
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    index_dir: Path = DEFAULT_INDEX_DIR,
    results_path: Path = DEFAULT_RESULTS_PATH,
    top_k: int = 8,
    llm_provider: str = "auto",
    llm: LLMProvider | None = None,
    use_reranker: bool | None = None,
    use_judge: bool = False,
    judge_llm: LLMProvider | None = None,
    judge_llm_provider: str | None = None,
    category: str | None = None,
) -> dict[str, Any]:
    """Run the full evaluation suite and write JSON results."""
    payload = json.loads(questions_path.read_text(encoding="utf-8"))
    questions = payload.get("questions", [])
    if category:
        questions = [q for q in questions if q.get("category") == category]

    resolved_use_reranker = _default_use_reranker() if use_reranker is None else use_reranker
    reranker = get_reranker(enabled=resolved_use_reranker)
    retriever = HybridRetriever(index_dir=index_dir, reranker=reranker)
    resolved_llm = llm or get_llm(llm_provider)
    agent = ComplianceAgent(retriever=retriever, llm=resolved_llm)

    resolved_judge_llm: LLMProvider | None = None
    if use_judge:
        if judge_llm is not None:
            resolved_judge_llm = judge_llm
        elif judge_llm_provider is not None:
            resolved_judge_llm = get_llm(judge_llm_provider)
        else:
            resolved_judge_llm = resolved_llm

        if resolved_judge_llm.name == "extractive-offline":
            logger.warning(
                "LLM judge requested, but judge backend resolved to 'extractive-offline'; "
                "skipping rubric grading."
            )
            resolved_judge_llm = None

    is_offline = resolved_llm.name == "extractive-offline"

    rows: list[dict[str, Any]] = []
    source_recalls: list[float] = []
    behavior_passes = 0
    citations_valid_count = 0
    confidence_passes = 0
    answerable_conf_scores: list[int] = []
    refused_conf_scores: list[int] = []
    judge_results: list[dict[str, Any]] = []

    for item in questions:
        qid = item["id"]
        question = item["question"]
        expected_sources = list(item.get("expected_sources") or [])
        expected_behavior = item.get("expected_behavior", "answer_with_citation")

        resp = agent.answer(question, top_k=top_k)
        retrieved_docs = list(dict.fromkeys(c["doc_id"] for c in resp.citations))

        if expected_sources:
            matched = [s for s in expected_sources if s in retrieved_docs]
            recall = len(matched) / len(expected_sources)
            source_recalls.append(recall)
        else:
            recall = None

        checks = evaluate_deterministic_checks(
            expected_behavior,
            resp,
            is_offline=is_offline,
        )

        if checks["behavior_ok"]:
            behavior_passes += 1
        if checks["citations_valid"]:
            citations_valid_count += 1
        if checks["confidence_ok"]:
            confidence_passes += 1

        if expected_behavior == "refuse_not_in_corpus":
            refused_conf_scores.append(checks["confidence_score"])
        else:
            answerable_conf_scores.append(checks["confidence_score"])

        judge_result: dict[str, Any] | None = None
        if resolved_judge_llm is not None:
            judge_result = judge_answer(resolved_judge_llm, item, resp)
            judge_results.append(judge_result)

        rows.append(
            {
                "id": qid,
                "category": item.get("category"),
                "expected_behavior": expected_behavior,
                "expected_sources": expected_sources,
                "retrieved_sources": retrieved_docs,
                "source_recall": recall,
                "status": resp.status,
                "refused": resp.refused,
                "refusal_reason": resp.refusal_reason,
                "include_superseded": resp.include_superseded,
                "status_ok": checks["status_ok"],
                "citations_valid": checks["citations_valid"],
                "invalid_citations": checks["invalid_citations"],
                "version_ok": checks["version_ok"],
                "confidence_score": checks["confidence_score"],
                "confidence_band": checks["confidence_band"],
                "confidence_ok": checks["confidence_ok"],
                "behavior_ok": checks["behavior_ok"],
                "judge": judge_result,
                "answer_preview": resp.answer[:300],
            }
        )

    total = len(questions)
    avg_recall = sum(source_recalls) / len(source_recalls) if source_recalls else 0.0
    citation_validity_rate = round(citations_valid_count / total, 4) if total else 0.0
    confidence_calibration = {
        "avg_answerable": (
            round(sum(answerable_conf_scores) / len(answerable_conf_scores), 2)
            if answerable_conf_scores
            else 0.0
        ),
        "avg_refused": (
            round(sum(refused_conf_scores) / len(refused_conf_scores), 2)
            if refused_conf_scores
            else 0.0
        ),
        "confidence_pass_rate": round(confidence_passes / total, 4) if total else 0.0,
    }

    judge_summary: dict[str, Any] | None = None
    if resolved_judge_llm is not None:
        n_judged = len(judge_results)
        judge_summary = {
            "judge_model": resolved_judge_llm.name,
            "evaluated": n_judged,
            "pass_count": sum(1 for j in judge_results if j.get("verdict") == "pass"),
            "avg_accuracy": (
                round(sum(j["accuracy"] for j in judge_results) / n_judged, 4)
                if n_judged
                else 0.0
            ),
            "avg_nuance": (
                round(sum(j["nuance"] for j in judge_results) / n_judged, 4)
                if n_judged
                else 0.0
            ),
            "avg_faithfulness": (
                round(sum(j["faithfulness"] for j in judge_results) / n_judged, 4)
                if n_judged
                else 0.0
            ),
        }

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "questions_path": str(questions_path),
        "top_k": top_k,
        "model": resolved_llm.name,
        "reranker": retriever.reranker.name if retriever.reranker else None,
        "total_questions": total,
        "avg_source_recall_at_k": round(avg_recall, 4),
        "behavior_pass_count": behavior_passes,
        "behavior_pass_rate": round(behavior_passes / total, 4) if total else 0.0,
        "citation_validity_rate": citation_validity_rate,
        "confidence_calibration": confidence_calibration,
        "judge_summary": judge_summary,
        "results": rows,
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the HK Compliance RAG Agent.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--llm",
        choices=["auto", "gemini", "openai", "ollama", "offline"],
        default="auto",
    )
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=_default_use_reranker(),
        help="Enable cross-encoder reranking (default: USE_RERANKER != '0').",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        default=False,
        help="Enable LLM-as-a-judge rubric grading for each evaluated answer.",
    )
    parser.add_argument(
        "--judge-llm",
        choices=["auto", "gemini", "openai", "ollama", "offline"],
        default="auto",
        help="LLM backend for rubric judging when --judge is enabled.",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Optional question category filter.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    summary = evaluate_suite(
        questions_path=args.questions,
        index_dir=args.index_dir,
        results_path=args.out,
        top_k=args.top_k,
        llm_provider=args.llm,
        use_reranker=args.rerank,
        use_judge=args.judge,
        judge_llm_provider=args.judge_llm if args.judge else None,
        category=args.category,
    )
    conf_cal = summary["confidence_calibration"]
    print(
        f"Eval complete ({summary['model']}): "
        f"avg_source_recall@{summary['top_k']}={summary['avg_source_recall_at_k']:.2%}, "
        f"behavior_pass={summary['behavior_pass_count']}/{summary['total_questions']}, "
        f"citation_valid={summary['citation_validity_rate']:.2%}, "
        f"conf_pass={conf_cal['confidence_pass_rate']:.2%}"
    )
    if summary["judge_summary"] is not None:
        js = summary["judge_summary"]
        print(
            f"Judge ({js['judge_model']}): pass={js['pass_count']}/{js['evaluated']}, "
            f"avg_accuracy={js['avg_accuracy']:.2f}/2, "
            f"avg_nuance={js['avg_nuance']:.2f}/2, "
            f"avg_faithfulness={js['avg_faithfulness']:.2f}/2"
        )
    for row in summary["results"]:
        recall_str = f"{row['source_recall']:.0%}" if row["source_recall"] is not None else "n/a"
        judge_part = f", judge={row['judge']['verdict']}" if row.get("judge") else ""
        print(
            f"  {row['id']} [{row['category']}]: recall={recall_str}, "
            f"status={row['status']}, conf={row['confidence_score']}%, "
            f"ok={row['behavior_ok']}{judge_part}, "
            f"sources={row['retrieved_sources'][:4]}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
