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
from src.retriever import (
    HybridRetriever,
    RetrievalFilter,
    RetrievedChunk,
    get_reranker,
    needs_neighbor_expansion,
)
from src.router import QueryRoute, route_query

load_dotenv()

logger = logging.getLogger(__name__)

VALID_STATUSES = ("answered", "partial", "refused", "false_premise_corrected")

_SYSTEM_PROMPT = """You are a Hong Kong financial and regulatory compliance assistant.
Answer the user's question using ONLY the provided regulatory excerpts, which are numbered [Source 1], [Source 2], etc.

You MUST respond with a single valid JSON object (no markdown fences, no extra text outside the JSON) with these exact keys:
{
  "status": "answered" | "partial" | "refused" | "false_premise_corrected",
  "answer": "Concise, legally precise answer with inline numeric source markers like [1] or [2] after every factual claim.",
  "claims": [
    {"text": "Atomic factual claim from your answer.", "source_ids": [1]}
  ],
  "missing_info": null or "Specific information not found in the provided excerpts (required when status is partial or refused).",
  "premise_correction": null or "Clear correction of any false premise in the user's question (required when status is false_premise_corrected)."
}

Rules:
1. Every factual claim in "answer" MUST include an inline numeric citation marker [1], [2], etc. matching the [Source N] numbers provided, and MUST appear in "claims" with its matching integer "source_ids".
2. Only cite source numbers that actually exist in the provided excerpts. Never fabricate a source number.
3. Set status to "refused" if the provided excerpts do not contain enough information to answer the question; explain what is missing in "missing_info" and do not speculate.
4. Set status to "partial" if the excerpts answer part of the question but omit other requested details; explain the gap in "missing_info".
5. Set status to "false_premise_corrected" if the question contains a false premise (e.g., claiming a jurisdiction is subject to countermeasures when the circular says it was removed or only subject to EDD); explicitly correct the premise in "premise_correction" and "answer" with citations.
6. Pay close attention to document status ("current" vs "superseded"), effective dates, footnotes, and entity scope (SFC Licensed Corporations / VASPs vs. HKMA Authorized Institutions)."""


class LLMProvider(Protocol):
    """Protocol for chat completion backends."""

    name: str

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


DEFAULT_GEMINI_FALLBACK_MODELS = ("gemini-3.8-flash", "gemini-3.8-flash-lite")


class GeminiLLM:
    """Google Gemini REST API chat backend with automatic model fallback."""

    def __init__(
        self,
        api_key: str,
        model: str | None = None,
        *,
        fallback_models: Sequence[str] | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        self.api_key = api_key
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        if fallback_models is not None:
            fallbacks = list(fallback_models)
        else:
            raw_fb = os.getenv("GEMINI_FALLBACK_MODELS")
            if raw_fb is not None:
                fallbacks = [m.strip() for m in raw_fb.split(",") if m.strip()]
            else:
                fallbacks = list(DEFAULT_GEMINI_FALLBACK_MODELS)
        # Preserve order and deduplicate so primary isn't retried as a fallback.
        self.models: list[str] = list(dict.fromkeys([self.model, *fallbacks]))
        self.timeout = timeout
        self.max_retries = max_retries
        self.name = f"gemini:{self.model}"

    def _call_model(
        self,
        client: httpx.Client,
        model_name: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        retryable_statuses = {429, 500, 502, 503, 504}
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = client.post(url, json=payload)
                if resp.status_code in retryable_statuses:
                    if attempt < self.max_retries:
                        wait = 2.0 * (2**attempt)
                        logger.warning(
                            "Gemini API returned %d (%s); retrying in %.1fs (attempt %d/%d)...",
                            resp.status_code,
                            model_name,
                            wait,
                            attempt + 1,
                            self.max_retries,
                        )
                        time.sleep(wait)
                        continue
                    resp.raise_for_status()
                resp.raise_for_status()
                return resp.json()
            except (httpx.ReadTimeout, httpx.ConnectTimeout) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    wait = 2.0 * (2**attempt)
                    logger.warning(
                        "Gemini API timed out (%s); retrying in %.1fs (attempt %d/%d)...",
                        model_name,
                        wait,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(wait)
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Gemini API request failed for model '{model_name}'.")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        headers = {"x-goog-api-key": self.api_key}
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }
        last_exc: Exception | None = None
        data: dict[str, Any] | None = None
        with httpx.Client(timeout=self.timeout, headers=headers) as client:
            for idx, model_name in enumerate(self.models):
                try:
                    data = self._call_model(client, model_name, payload)
                    self.name = f"gemini:{model_name}"
                    break
                except (httpx.HTTPStatusError, httpx.ReadTimeout, httpx.ConnectTimeout) as exc:
                    last_exc = exc
                    is_retryable_http = (
                        isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.status_code in {404, 429, 500, 502, 503, 504}
                    )
                    is_timeout = isinstance(exc, (httpx.ReadTimeout, httpx.ConnectTimeout))
                    if (is_retryable_http or is_timeout) and idx + 1 < len(self.models):
                        logger.warning(
                            "Gemini model '%s' failed (%s); falling back to '%s'...",
                            model_name,
                            exc.__class__.__name__,
                            self.models[idx + 1],
                        )
                        continue
                    raise

        if data is None:
            if last_exc is not None:
                raise last_exc
            return ""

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
        for idx, (header, body) in enumerate(excerpts[:3], start=1):
            snippet = " ".join(body.strip().split())[:350]
            lines.append(f"- [{idx}] ({header}): {snippet}...")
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
    status: str
    answer: str
    refused: bool
    refusal_reason: str | None
    missing_info: str | None
    premise_correction: str | None
    model: str
    include_superseded: bool
    confidence: dict[str, Any]
    citation_verification: dict[str, Any]
    citations: list[dict[str, Any]]


_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.S | re.I)
_INLINE_CITATION_RE = re.compile(r"\[(\d+)\]")


def _strip_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _parse_structured_output(raw_text: str) -> dict[str, Any]:
    """Parse JSON LLM output robustly, falling back gracefully on plain text."""
    text = raw_text.strip()
    if not text:
        return {
            "status": "refused",
            "answer": "Insufficient evidence in the corpus to answer this question.",
            "claims": [],
            "missing_info": "Empty response from language model.",
            "premise_correction": None,
            "_structured": False,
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

    if not isinstance(parsed, dict) or ("answer" not in parsed and "status" not in parsed):
        return {
            "status": "answered",
            "answer": text,
            "claims": [],
            "missing_info": None,
            "premise_correction": None,
            "_structured": False,
        }

    raw_status = str(parsed.get("status") or "answered").strip().lower()
    status = raw_status if raw_status in VALID_STATUSES else "answered"
    answer = str(parsed.get("answer") or "").strip()
    if not answer and status != "refused":
        status = "refused"
        answer = "Insufficient evidence in the corpus to answer this question."

    raw_claims = parsed.get("claims")
    claims: list[dict[str, Any]] = []
    if isinstance(raw_claims, list):
        for item in raw_claims:
            if not isinstance(item, dict):
                continue
            claim_text = str(item.get("text") or "").strip()
            if not claim_text:
                continue
            raw_sids = item.get("source_ids")
            source_ids: list[int] = []
            if isinstance(raw_sids, list):
                for sid in raw_sids:
                    if isinstance(sid, bool):
                        continue
                    try:
                        source_ids.append(int(sid))
                    except (TypeError, ValueError):
                        continue
            claims.append({"text": claim_text, "source_ids": source_ids})

    return {
        "status": status,
        "answer": answer,
        "claims": claims,
        "missing_info": _strip_optional_str(parsed.get("missing_info")),
        "premise_correction": _strip_optional_str(parsed.get("premise_correction")),
        "_structured": True,
    }


def _verify_citations(
    answer: str,
    claims: Sequence[dict[str, Any]],
    num_sources: int,
) -> tuple[str, dict[str, Any]]:
    """Verify inline [N] markers and claim source_ids against 1..num_sources.

    Returns ``(cleaned_answer, citation_verification)``. Invalid inline ``[N]``
    markers are stripped from the answer.
    """
    valid_ids = set(range(1, num_sources + 1))
    cited_valid: set[int] = set()
    invalid_ids: set[int] = set()

    def _replace_marker(match: re.Match[str]) -> str:
        sid = int(match.group(1))
        if sid in valid_ids:
            cited_valid.add(sid)
            return match.group(0)
        invalid_ids.add(sid)
        return ""

    cleaned_answer = _INLINE_CITATION_RE.sub(_replace_marker, answer)
    if invalid_ids:
        # Clean up double spaces or space-before-punctuation left by stripped markers.
        cleaned_answer = re.sub(r"[ \t]{2,}", " ", cleaned_answer)
        cleaned_answer = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned_answer)
        cleaned_answer = "\n".join(line.strip() for line in cleaned_answer.splitlines()).strip()

    verified_claims = 0
    uncited_claims = 0
    for claim in claims:
        sids = claim.get("source_ids") or []
        valid_for_claim = [sid for sid in sids if sid in valid_ids]
        invalid_for_claim = [sid for sid in sids if sid not in valid_ids]
        cited_valid.update(valid_for_claim)
        invalid_ids.update(invalid_for_claim)
        if valid_for_claim:
            verified_claims += 1
        else:
            uncited_claims += 1

    verification = {
        "verified_claims": verified_claims,
        "uncited_claims": uncited_claims,
        "invalid_citations": sorted(invalid_ids),
        "cited_source_ids": sorted(cited_valid),
    }
    return cleaned_answer, verification


def _default_use_reranker() -> bool:
    """Return True unless USE_RERANKER is explicitly disabled in the environment."""
    return os.getenv("USE_RERANKER", "1").strip().lower() not in {"0", "false", "no", "off"}


def _compute_confidence(
    *,
    status: str,
    max_bm25: float,
    max_dense: float,
    citation_verification: dict[str, Any],
    refusal_reason: str | None = None,
    rerank_scores: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute a deterministic 0-100 composite confidence score and breakdown."""
    used_rerank = bool(rerank_scores)
    if rerank_scores:
        sorted_rr = sorted((min(1.0, max(0.0, float(s))) for s in rerank_scores), reverse=True)
        top1 = sorted_rr[0]
        top1_cal = min(1.0, max(0.0, top1 / 0.85))
        ref_idx = min(len(sorted_rr), 3) - 1
        spread = max(0.0, top1 - sorted_rr[ref_idx]) if len(sorted_rr) >= 2 else 0.0
        retrieval_score = round(min(1.0, 0.85 * top1_cal + 0.15 * min(1.0, top1_cal + spread)), 4)
    else:
        bm25_norm = min(1.0, max(0.0, max_bm25 / 6.0))
        dense_norm = min(1.0, max(0.0, max_dense / 0.70))
        retrieval_score = round(0.5 * bm25_norm + 0.5 * dense_norm, 4)
        top1 = 0.0
        spread = 0.0

    status_factors = {
        "answered": 1.0,
        "false_premise_corrected": 0.95,
        "partial": 0.65,
        "refused": 0.0,
    }
    status_factor = status_factors.get(status, 0.0)

    verified = int(citation_verification.get("verified_claims", 0))
    uncited = int(citation_verification.get("uncited_claims", 0))
    invalid_list = list(citation_verification.get("invalid_citations") or [])
    cited_list = list(citation_verification.get("cited_source_ids") or [])

    if status == "refused":
        return {
            "score": 0,
            "band": "low",
            "breakdown": {
                "retrieval_score": retrieval_score,
                "citation_coverage": 0.0,
                "status_factor": 0.0,
                "reason": refusal_reason or "Refused due to insufficient evidence in the corpus.",
            },
        }

    total_claims = verified + uncited
    if total_claims > 0:
        citation_coverage = round(verified / total_claims, 4)
    elif cited_list:
        citation_coverage = 0.85
    else:
        citation_coverage = 0.5

    raw_score = (0.45 * retrieval_score + 0.55 * citation_coverage) * status_factor
    invalid_penalty = min(35, 15 * len(invalid_list))
    score = max(0, min(100, int(round(raw_score * 100)) - invalid_penalty))

    if score >= 75:
        band = "high"
    elif score >= 45:
        band = "medium"
    else:
        band = "low"

    reasons: list[str] = []
    if retrieval_score >= 0.75:
        match_label = "Strong retrieval match"
    elif retrieval_score >= 0.45:
        match_label = "Moderate retrieval match"
    else:
        match_label = "Weak retrieval match"

    if used_rerank:
        reasons.append(f"{match_label} (rerank top1={top1:.2f}, spread={spread:.2f})")
    else:
        reasons.append(match_label)

    if total_claims > 0:
        reasons.append(f"{verified}/{total_claims} claims verified")
    elif cited_list:
        reasons.append(f"{len(cited_list)} inline source(s) cited")
    else:
        reasons.append("no structured claims or inline [N] markers")

    if status == "partial":
        reasons.append("partial answer penalty applied")
    elif status == "false_premise_corrected":
        reasons.append("false premise corrected with sources")

    if invalid_list:
        reasons.append(f"{len(invalid_list)} invalid citation(s) stripped (-{invalid_penalty} pts)")

    return {
        "score": score,
        "band": band,
        "breakdown": {
            "retrieval_score": retrieval_score,
            "citation_coverage": citation_coverage,
            "status_factor": status_factor,
            "reason": "; ".join(reasons) + ".",
        },
    }


def _empty_verification() -> dict[str, Any]:
    return {
        "verified_claims": 0,
        "uncited_claims": 0,
        "invalid_citations": [],
        "cited_source_ids": [],
    }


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
        use_reranker: bool | None = None,
        min_rerank_score: float = 0.15,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.min_bm25_score = min_bm25_score
        self.min_dense_score = min_dense_score
        if use_reranker is None:
            self.use_reranker = getattr(retriever, "reranker", None) is not None
        else:
            self.use_reranker = bool(use_reranker)
        self.min_rerank_score = min_rerank_score

    def _expand_neighbors(
        self,
        hits: list[RetrievedChunk],
        max_neighbors: int = 3,
        *,
        allowed_statuses: tuple[str, ...] | None = None,
    ) -> list[RetrievedChunk]:
        """Fetch adjacent chunks (chunk_index ± 1) when top hits look truncated or reference footnotes."""
        if not hits or max_neighbors <= 0:
            return list(hits)

        seen_ids = {c.chunk_id for c in hits}
        extra: list[RetrievedChunk] = []

        for chunk in hits[:3]:
            if len(extra) >= max_neighbors:
                break
            if not needs_neighbor_expansion(chunk):
                continue
            neighbors = self.retriever.get_neighbors(chunk.doc_id, chunk.chunk_index, window=1)
            for nb in neighbors:
                if len(extra) >= max_neighbors:
                    break
                if nb.chunk_id in seen_ids:
                    continue
                meta = nb.metadata or {}
                if meta.get("is_toc", False):
                    continue
                if allowed_statuses is not None:
                    nb_status = str(meta.get("status") or "current").lower()
                    if nb_status not in allowed_statuses:
                        continue
                seen_ids.add(nb.chunk_id)
                extra.append(nb)

        return list(hits) + extra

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
            verification = _empty_verification()
            confidence = _compute_confidence(
                status="refused",
                max_bm25=0.0,
                max_dense=0.0,
                citation_verification=verification,
                refusal_reason=route.out_of_scope_reason,
            )
            return AgentResponse(
                question=question,
                status="refused",
                answer=(
                    "I cannot answer this question because it falls outside the scope of the "
                    f"ingested Hong Kong compliance corpus. {route.out_of_scope_reason}"
                ),
                refused=True,
                refusal_reason=route.out_of_scope_reason,
                missing_info=route.out_of_scope_reason,
                premise_correction=None,
                model=self.llm.name,
                include_superseded=route.include_superseded,
                confidence=confidence,
                citation_verification=verification,
                citations=[],
            )

        hits = self.retriever.retrieve(
            question,
            top_k=top_k,
            filters=route.filters,
            rerank=self.use_reranker,
        )
        if not hits:
            reason = "No matching chunks retrieved."
            verification = _empty_verification()
            confidence = _compute_confidence(
                status="refused",
                max_bm25=0.0,
                max_dense=0.0,
                citation_verification=verification,
                refusal_reason=reason,
            )
            return AgentResponse(
                question=question,
                status="refused",
                answer="No relevant regulatory excerpts were found in the corpus for this question.",
                refused=True,
                refusal_reason=reason,
                missing_info=reason,
                premise_correction=None,
                model=self.llm.name,
                include_superseded=route.include_superseded,
                confidence=confidence,
                citation_verification=verification,
                citations=[],
            )

        max_bm25 = max(c.bm25_score for c in hits)
        max_dense = max(c.dense_score for c in hits)
        rerank_scores = [c.rerank_score for c in hits if c.rerank_score is not None]
        if rerank_scores:
            max_rerank = max(rerank_scores)
            if max_rerank < self.min_rerank_score:
                reason = (
                    f"Low reranker relevance confidence "
                    f"(max_rerank_score={max_rerank:.3f} < {self.min_rerank_score:.2f})."
                )
                verification = _empty_verification()
                confidence = _compute_confidence(
                    status="refused",
                    max_bm25=max_bm25,
                    max_dense=max_dense,
                    citation_verification=verification,
                    refusal_reason=reason,
                    rerank_scores=rerank_scores,
                )
                return AgentResponse(
                    question=question,
                    status="refused",
                    answer=(
                        "I could not find sufficiently relevant evidence in the ingested Hong Kong "
                        "regulatory corpus to answer this reliably."
                    ),
                    refused=True,
                    refusal_reason=reason,
                    missing_info=reason,
                    premise_correction=None,
                    model=self.llm.name,
                    include_superseded=route.include_superseded,
                    confidence=confidence,
                    citation_verification=verification,
                    citations=[],
                )
        elif max_bm25 < self.min_bm25_score and max_dense < self.min_dense_score:
            reason = (
                f"Low retrieval confidence (max_bm25={max_bm25:.2f}, max_dense={max_dense:.2f})."
            )
            verification = _empty_verification()
            confidence = _compute_confidence(
                status="refused",
                max_bm25=max_bm25,
                max_dense=max_dense,
                citation_verification=verification,
                refusal_reason=reason,
            )
            return AgentResponse(
                question=question,
                status="refused",
                answer=(
                    "I could not find sufficiently relevant evidence in the ingested Hong Kong "
                    "regulatory corpus to answer this reliably."
                ),
                refused=True,
                refusal_reason=reason,
                missing_info=reason,
                premise_correction=None,
                model=self.llm.name,
                include_superseded=route.include_superseded,
                confidence=confidence,
                citation_verification=verification,
                citations=[],
            )

        enriched_hits = self._expand_cross_refs(question, hits, route)
        enriched_hits = self._expand_neighbors(
            enriched_hits,
            max_neighbors=3,
            allowed_statuses=route.filters.statuses,
        )
        context = _format_context(enriched_hits)
        user_prompt = (
            f"Question: {question}\n\n"
            f"Regulatory Excerpts:\n{context}\n\n"
            "Respond with a single JSON object following the required schema:"
        )
        raw_output = self.llm.generate(_SYSTEM_PROMPT, user_prompt)
        parsed = _parse_structured_output(raw_output)

        citations = [
            {
                "source_id": idx,
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "title": c.metadata.get("title", c.doc_id),
                "regulator": c.metadata.get("regulator"),
                "page_start": c.page_start,
                "page_end": c.page_end,
                "status": c.metadata.get("status"),
                "section_path": c.section_path,
                "score": round(c.score, 5),
                "rerank_score": round(c.rerank_score, 4) if c.rerank_score is not None else None,
                "snippet": c.text[:450],
            }
            for idx, c in enumerate(enriched_hits, start=1)
        ]

        status = parsed["status"]
        cleaned_answer, citation_verification = _verify_citations(
            parsed["answer"],
            parsed["claims"],
            len(citations),
        )
        refused = status == "refused"
        refusal_reason = (
            parsed["missing_info"] or "Insufficient evidence in retrieved regulatory excerpts."
            if refused
            else None
        )
        confidence = _compute_confidence(
            status=status,
            max_bm25=max_bm25,
            max_dense=max_dense,
            citation_verification=citation_verification,
            refusal_reason=refusal_reason,
            rerank_scores=rerank_scores or None,
        )

        return AgentResponse(
            question=question,
            status=status,
            answer=cleaned_answer,
            refused=refused,
            refusal_reason=refusal_reason,
            missing_info=parsed["missing_info"],
            premise_correction=parsed["premise_correction"],
            model=self.llm.name,
            include_superseded=route.include_superseded,
            confidence=confidence,
            citation_verification=citation_verification,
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
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=_default_use_reranker(),
        help="Enable cross-encoder reranking (default: USE_RERANKER != '0').",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = parse_args(argv)
    reranker = get_reranker(enabled=args.rerank)
    retriever = HybridRetriever(index_dir=args.index_dir, reranker=reranker)
    llm = get_llm(args.llm)
    agent = ComplianceAgent(retriever=retriever, llm=llm)
    resp = agent.answer(args.question, top_k=args.top_k)

    if args.as_json:
        print(json.dumps(asdict(resp), indent=2, ensure_ascii=False))
    else:
        conf = resp.confidence
        print(f"[Status: {resp.status} | Confidence: {conf['score']}% ({conf['band']})]")
        if resp.premise_correction:
            print(f"Premise Correction: {resp.premise_correction}")
        if resp.missing_info and not resp.refused:
            print(f"Missing Info: {resp.missing_info}")
        print(resp.answer)
        if resp.citations:
            print("\nSources:")
            for c in resp.citations:
                rerank_part = (
                    f", rerank={c['rerank_score']}" if c.get("rerank_score") is not None else ""
                )
                print(
                    f"  [{c['source_id']}] {c['doc_id']} (pp. {c['page_start']}-{c['page_end']}, "
                    f"status={c['status']}, score={c['score']}{rerank_part})"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
