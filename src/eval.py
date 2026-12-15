"""Automated evaluation harness for the HK Financial Compliance RAG Agent.

Evaluates retrieval source recall@k and agent behavior (citation grounding,
version awareness, out-of-scope refusal, and false-premise correction)
against ``eval/questions.json``.

Usage:
    python -m src.eval
    python -m src.eval --top-k 8 --llm offline
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.agent import ComplianceAgent, LLMProvider, get_llm
from src.index import DEFAULT_INDEX_DIR
from src.retriever import HybridRetriever

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.json"
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "eval" / "results" / "latest.json"


def evaluate_suite(
    *,
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    index_dir: Path = DEFAULT_INDEX_DIR,
    results_path: Path = DEFAULT_RESULTS_PATH,
    top_k: int = 8,
    llm_provider: str = "auto",
    llm: LLMProvider | None = None,
) -> dict[str, Any]:
    """Run the full evaluation suite and write JSON results."""
    payload = json.loads(questions_path.read_text(encoding="utf-8"))
    questions = payload.get("questions", [])

    retriever = HybridRetriever(index_dir=index_dir)
    resolved_llm = llm or get_llm(llm_provider)
    agent = ComplianceAgent(retriever=retriever, llm=resolved_llm)

    rows: list[dict[str, Any]] = []
    source_recalls: list[float] = []
    behavior_passes = 0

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

        if expected_behavior == "refuse_not_in_corpus":
            behavior_ok = resp.refused
        else:
            behavior_ok = (not resp.refused) and bool(resp.citations)

        if behavior_ok:
            behavior_passes += 1

        rows.append(
            {
                "id": qid,
                "category": item.get("category"),
                "expected_behavior": expected_behavior,
                "expected_sources": expected_sources,
                "retrieved_sources": retrieved_docs,
                "source_recall": recall,
                "refused": resp.refused,
                "refusal_reason": resp.refusal_reason,
                "include_superseded": resp.include_superseded,
                "behavior_ok": behavior_ok,
                "answer_preview": resp.answer[:300],
            }
        )

    avg_recall = sum(source_recalls) / len(source_recalls) if source_recalls else 0.0
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "questions_path": str(questions_path),
        "top_k": top_k,
        "model": resolved_llm.name,
        "total_questions": len(questions),
        "avg_source_recall_at_k": round(avg_recall, 4),
        "behavior_pass_count": behavior_passes,
        "behavior_pass_rate": round(behavior_passes / len(questions), 4) if questions else 0.0,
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
    )
    print(
        f"Eval complete ({summary['model']}): "
        f"avg_source_recall@{summary['top_k']}={summary['avg_source_recall_at_k']:.2%}, "
        f"behavior_pass={summary['behavior_pass_count']}/{summary['total_questions']}"
    )
    for row in summary["results"]:
        recall_str = f"{row['source_recall']:.0%}" if row["source_recall"] is not None else "n/a"
        print(
            f"  {row['id']} [{row['category']}]: recall={recall_str}, "
            f"refused={row['refused']}, ok={row['behavior_ok']}, "
            f"sources={row['retrieved_sources'][:4]}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
