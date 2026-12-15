"""Citation-grounded RAG agent for Hong Kong financial & regulatory compliance.

Usage:
    python -m src.agent "At what amounts must an LC carry out CDD for occasional transactions?"
    python -m src.agent --top-k 8 --json "What countermeasures does circular 26EC77 impose on Bulgaria?"
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import httpx
from dotenv import load_dotenv

from src.index import DEFAULT_INDEX_DIR
from src.retriever import HybridRetriever, RetrievalFilter, RetrievedChunk
from src.router import QueryRoute, route_query

load_dotenv()

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a Hong Kong financial and regulatory compliance assistant.
Answer the user's question using ONLY the provided regulatory excerpts.

Rules:
1. Every factual claim MUST include an inline citation in the format [doc_id, p. <page>].
2. If the provided excerpts do not contain enough information to answer the question, explicitly state that the answer is not found in the corpus and refuse to speculate.
3. If the question contains a false premise (for example, claiming a jurisdiction is subject to countermeasures when the circular says it was removed or only subject to EDD), explicitly correct the premise and cite the source.
4. Pay close attention to document status ("current" vs "superseded"), effective dates, footnotes, and entity scope (SFC Licensed Corporations / VASPs vs. HKMA Authorized Institutions).
5. Be concise, precise, and legally accurate."""


class LLMProvider(Protocol):
    """Protocol for chat completion backends."""

    name: str

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


class GeminiLLM:
    """Google Gemini REST API chat backend."""

    def __init__(
        self,
        api_key: str,
        model: str | None = None,
        *,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.timeout = timeout
        self.max_retries = max_retries
        self.name = f"gemini:{self.model}"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        headers = {"x-goog-api-key": self.api_key}
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }
        retryable_statuses = {429, 500, 502, 503, 504}
        last_exc: Exception | None = None
        with httpx.Client(timeout=self.timeout, headers=headers) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = client.post(url, json=payload)
                    if resp.status_code in retryable_statuses and attempt < self.max_retries:
                        wait = 2.0 * (2**attempt)
                        logger.warning(
                            "Gemini API returned %d (%s); retrying in %.1fs (attempt %d/%d)...",
                            resp.status_code,
                            self.model,
                            wait,
                            attempt + 1,
                            self.max_retries,
                        )
                        time.sleep(wait)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    break
                except (httpx.ReadTimeout, httpx.ConnectTimeout) as exc:
                    last_exc = exc
                    if attempt < self.max_retries:
                        wait = 2.0 * (2**attempt)
                        logger.warning(
                            "Gemini API timed out (%s); retrying in %.1fs (attempt %d/%d)...",
                            self.model,
                            wait,
                            attempt + 1,
                            self.max_retries,
                        )
                        time.sleep(wait)
                        continue
                    raise
            else:
                if last_exc is not None:
                    raise last_exc
                raise RuntimeError("Gemini API request failed after retries.")

        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = (candidates[0].get("content") or {}).get("parts") or []
        return "".join(p.get("text", "") for p in parts).strip()


class OpenAILLM:
    """OpenAI REST API chat backend."""

    def __init__(self, api_key: str, model: str | None = None) -> None:
        self.api_key = api_key
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.name = f"openai:{self.model}"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=60.0, headers=headers) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"].strip()


class OllamaLLM:
    """Local Ollama chat backend."""

    def __init__(self, model: str, host: str = "http://localhost:11434") -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.name = f"ollama:{model}"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.host}/api/chat"
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return (data.get("message") or {}).get("content", "").strip()


class ExtractiveFallbackLLM:
    """Deterministic offline fallback when no LLM API key is configured."""

    name = "extractive-offline"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        excerpts = re.findall(r"\[Source \d+: ([^\]]+)\]\n(.*?)(?=\n\[Source |\Z)", user_prompt, re.S)
        if not excerpts:
            return "Insufficient evidence in the corpus to answer this question."
        lines = [
            "[Offline extractive mode — set GEMINI_API_KEY, OPENAI_API_KEY, or OLLAMA_MODEL for synthesized answers]"
        ]
        for header, body in excerpts[:3]:
            snippet = " ".join(body.strip().split())[:350]
            lines.append(f"- ({header}): {snippet}...")
        return "\n".join(lines)


def get_llm(provider: str = "auto") -> LLMProvider:
    """Resolve an LLM backend ('auto', 'gemini', 'openai', 'ollama', 'offline')."""
    choice = provider.lower()
    if choice == "auto":
        if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            choice = "gemini"
        elif os.getenv("OPENAI_API_KEY"):
            choice = "openai"
        elif os.getenv("OLLAMA_MODEL"):
            choice = "ollama"
        else:
            choice = "offline"

    if choice == "gemini":
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is required.")
        return GeminiLLM(key)
    if choice == "openai":
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is required.")
        return OpenAILLM(key)
    if choice == "ollama":
        model = os.getenv("OLLAMA_MODEL", "llama3.1")
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        return OllamaLLM(model=model, host=host)
    if choice == "offline":
        return ExtractiveFallbackLLM()
    raise ValueError(f"Unknown LLM provider: {provider}")


@dataclass(frozen=True)
class AgentResponse:
    """Structured output returned by ``ComplianceAgent.answer``."""

    question: str
    answer: str
    refused: bool
    refusal_reason: str | None
    model: str
    include_superseded: bool
    citations: list[dict[str, Any]]


def _format_context(chunks: Sequence[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for i, c in enumerate(chunks, start=1):
        meta = c.metadata
        pages = f"p. {c.page_start}" if c.page_start == c.page_end else f"pp. {c.page_start}-{c.page_end}"
        section = " > ".join(c.section_path) if c.section_path else "N/A"
        header = (
            f"{c.doc_id} | {meta.get('title', c.doc_id)} | {meta.get('regulator', '')} | "
            f"status={meta.get('status', 'current')} | {pages} | section={section}"
        )
        blocks.append(f"[Source {i}: {header}]\n{c.text}")
    return "\n\n".join(blocks)


class ComplianceAgent:
    """End-to-end RAG agent with routing, multi-hop expansion, and refusal guardrails."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLMProvider,
        *,
        min_bm25_score: float = 1.5,
        min_dense_score: float = 0.25,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.min_bm25_score = min_bm25_score
        self.min_dense_score = min_dense_score

    def _expand_cross_refs(
        self,
        question: str,
        initial: list[RetrievedChunk],
        route: QueryRoute,
        max_extra: int = 3,
    ) -> list[RetrievedChunk]:
        seen_ids = {c.chunk_id for c in initial}
        extra: list[RetrievedChunk] = []

        # If a circular is queried and cites AML/CFT Guideline paragraphs, fetch those guideline chunks.
        if route.mentioned_circulars:
            cited_paras: list[str] = []
            for c in initial[:3]:
                cited_paras.extend(c.metadata.get("para_refs") or [])
            if cited_paras:
                hop_query = f"AML/CFT Guideline paragraph {' '.join(cited_paras[:6])} {question}"
                hop_hits = self.retriever.retrieve(
                    hop_query,
                    top_k=max_extra,
                    filters=RetrievalFilter(
                        statuses=route.filters.statuses,
                        doc_ids=("aml_guidelines_lc", "aml_guidelines_ae"),
                        exclude_toc=True,
                    ),
                )
                for h in hop_hits:
                    if h.chunk_id not in seen_ids:
                        seen_ids.add(h.chunk_id)
                        extra.append(h)

        # If AMLO / Cap. 615 is mentioned alongside a guideline paragraph, include Cap. 615 context.
        if "615" in route.mentioned_caps or any(
            "AMLO" in c.text or "Cap. 615" in (c.metadata.get("statute_refs") or [])
            for c in initial[:2]
        ):
            if not any(c.doc_id == "cap_615" for c in initial):
                hop_hits = self.retriever.retrieve(
                    question,
                    top_k=2,
                    filters=RetrievalFilter(
                        statuses=("current",),
                        doc_ids=("cap_615",),
                        exclude_toc=True,
                    ),
                )
                for h in hop_hits:
                    if h.chunk_id not in seen_ids and len(extra) < max_extra:
                        seen_ids.add(h.chunk_id)
                        extra.append(h)

        # When a historical/superseded version is queried, ensure superseded docs are represented
        # even if the query terms (e.g. new virtual asset rules) only appear in the current version.
        if route.include_superseded and not any(
            c.metadata.get("status") == "superseded" for c in initial
        ):
            sup_hits = self.retriever.retrieve(
                question,
                top_k=2,
                filters=RetrievalFilter(statuses=("superseded",), exclude_toc=True),
            )
            for h in sup_hits:
                if h.chunk_id not in seen_ids and len(extra) < max_extra:
                    seen_ids.add(h.chunk_id)
                    extra.append(h)

        return initial + extra

    def answer(self, question: str, *, top_k: int = 8) -> AgentResponse:
        route = route_query(question)
        if route.likely_out_of_scope:
            return AgentResponse(
                question=question,
                answer=(
                    "I cannot answer this question because it falls outside the scope of the "
                    f"ingested Hong Kong compliance corpus. {route.out_of_scope_reason}"
                ),
                refused=True,
                refusal_reason=route.out_of_scope_reason,
                model=self.llm.name,
                include_superseded=route.include_superseded,
                citations=[],
            )

        hits = self.retriever.retrieve(question, top_k=top_k, filters=route.filters)
        if not hits:
            return AgentResponse(
                question=question,
                answer="No relevant regulatory excerpts were found in the corpus for this question.",
                refused=True,
                refusal_reason="No matching chunks retrieved.",
                model=self.llm.name,
                include_superseded=route.include_superseded,
                citations=[],
            )

        max_bm25 = max(c.bm25_score for c in hits)
        max_dense = max(c.dense_score for c in hits)
        if max_bm25 < self.min_bm25_score and max_dense < self.min_dense_score:
            reason = (
                f"Low retrieval confidence (max_bm25={max_bm25:.2f}, max_dense={max_dense:.2f})."
            )
            return AgentResponse(
                question=question,
                answer=(
                    "I could not find sufficiently relevant evidence in the ingested Hong Kong "
                    "regulatory corpus to answer this reliably."
                ),
                refused=True,
                refusal_reason=reason,
                model=self.llm.name,
                include_superseded=route.include_superseded,
                citations=[],
            )

        enriched_hits = self._expand_cross_refs(question, hits, route)
        context = _format_context(enriched_hits)
        user_prompt = f"Question: {question}\n\nRegulatory Excerpts:\n{context}\n\nAnswer with inline citations:"
        answer_text = self.llm.generate(_SYSTEM_PROMPT, user_prompt)

        citations = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "page_start": c.page_start,
                "page_end": c.page_end,
                "status": c.metadata.get("status"),
                "section_path": c.section_path,
                "score": round(c.score, 5),
            }
            for c in enriched_hits
        ]
        return AgentResponse(
            question=question,
            answer=answer_text,
            refused=False,
            refusal_reason=None,
            model=self.llm.name,
            include_superseded=route.include_superseded,
            citations=citations,
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask the HK Financial Compliance RAG Agent.")
    parser.add_argument("question", help="Compliance question to answer.")
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--llm",
        choices=["auto", "gemini", "openai", "ollama", "offline"],
        default="auto",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = parse_args(argv)
    retriever = HybridRetriever(index_dir=args.index_dir)
    llm = get_llm(args.llm)
    agent = ComplianceAgent(retriever=retriever, llm=llm)
    resp = agent.answer(args.question, top_k=args.top_k)

    if args.as_json:
        print(json.dumps(asdict(resp), indent=2, ensure_ascii=False))
    else:
        print(resp.answer)
        if resp.citations:
            print("\nSources:")
            for c in resp.citations:
                print(
                    f"  - {c['doc_id']} (pp. {c['page_start']}-{c['page_end']}, "
                    f"status={c['status']}, score={c['score']})"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
