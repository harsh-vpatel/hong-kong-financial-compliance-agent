"""Hybrid BM25 + dense retriever with metadata filtering, RRF fusion, and cross-encoder reranking."""

from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from src.index import (
    DEFAULT_INDEX_DIR,
    EmbeddingProvider,
    HuggingFaceEmbedder,
    LocalHashedEmbedder,
    get_embedder,
    tokenize_legal,
)

logger = logging.getLogger(__name__)

DEFAULT_HF_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_QUERY_CIRCULAR_RE = re.compile(r"\b(\d{2}ec\d+)\b", re.IGNORECASE)
_QUERY_PARA_RE = re.compile(r"(?<![\d.$])(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)(?![\d.%])")
_QUERY_CAP_RE = re.compile(r"\bcap\.?\s*(\d+)\b", re.IGNORECASE)
_NEIGHBOR_CUE_RE = re.compile(
    r"\b(?:footnote\b|fn\.|see\s+also\b|appendix\b|ch\.)",
    re.IGNORECASE,
)


def _sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid mapping raw logits to [0.0, 1.0]."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class Reranker(Protocol):
    """Protocol for query-passage rerankers returning calibrated scores in [0.0, 1.0]."""

    name: str

    def score_pairs(self, query: str, texts: Sequence[str]) -> list[float]:
        ...


class CrossEncoderReranker:
    """Lazy-loading Hugging Face ``sentence-transformers`` CrossEncoder reranker."""

    def __init__(
        self,
        model: str | None = None,
        *,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model or os.getenv("HF_RERANK_MODEL") or DEFAULT_HF_RERANK_MODEL
        self.batch_size = batch_size
        self.name = f"hf-rerank:{self.model_name}"
        self._model: Any = None
        self._unavailable: bool = False

    def _load_model(self) -> Any:
        if self._unavailable:
            return None
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]
        except Exception as exc:
            logger.warning(
                "CrossEncoderReranker unavailable (failed to import sentence_transformers): %s",
                exc,
            )
            self._unavailable = True
            return None

        try:
            self._model = CrossEncoder(self.model_name, local_files_only=True)
            return self._model
        except Exception:
            try:
                self._model = CrossEncoder(self.model_name)
                return self._model
            except Exception as exc:
                logger.warning(
                    "CrossEncoderReranker unavailable (failed to load '%s'): %s",
                    self.model_name,
                    exc,
                )
                self._unavailable = True
                return None

    def score_pairs(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts or self._unavailable:
            return []
        model = self._load_model()
        if model is None:
            return []
        pairs = [(query, text) for text in texts]
        try:
            raw = model.predict(pairs)
        except Exception as exc:
            logger.warning("CrossEncoderReranker prediction failed: %s", exc)
            return []
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        return [_sigmoid(float(val)) for val in arr]


def get_reranker(enabled: bool = True, model: str | None = None) -> Reranker | None:
    """Return a configured CrossEncoderReranker when enabled, else ``None``."""
    if not enabled:
        return None
    return CrossEncoderReranker(model=model)


@dataclass(frozen=True)
class RetrievalFilter:
    """Metadata constraints applied before/during retrieval."""

    statuses: tuple[str, ...] | None = ("current",)
    regulators: tuple[str, ...] | None = None
    doc_ids: tuple[str, ...] | None = None
    doc_types: tuple[str, ...] | None = None
    exclude_toc: bool = True


@dataclass(frozen=True)
class RetrievedChunk:
    """Single retrieved chunk with component and fused scores."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    page_start: int
    page_end: int
    section_path: list[str]
    text: str
    metadata: dict[str, Any]
    score: float
    bm25_score: float
    dense_score: float
    ref_boost: float
    rerank_score: float | None = None


def needs_neighbor_expansion(chunk: RetrievedChunk) -> bool:
    """Return True when a chunk has footnote or continuation cues warranting neighbor fetch."""
    stripped = (chunk.text or "").strip()
    if not stripped:
        return False
    if _NEIGHBOR_CUE_RE.search(stripped):
        return True
    if stripped[0].islower():
        return True
    if stripped[-1] not in ".!?:)":
        return True
    return False


class HybridRetriever:
    """Loads ``data/index/`` and runs filtered hybrid BM25 + dense retrieval."""

    def __init__(
        self,
        index_dir: Path = DEFAULT_INDEX_DIR,
        embedder: EmbeddingProvider | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.index_dir = index_dir
        self.reranker: Reranker | None = reranker
        meta_path = index_dir / "index_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Index not found in {index_dir}. Run 'python -m src.index' first."
            )
        self.index_meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))

        self.chunks: list[dict[str, Any]] = []
        self._chunk_lookup: dict[tuple[str, int], int] = {}
        with (index_dir / "chunks.jsonl").open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if line.strip():
                    rec = json.loads(line)
                    self.chunks.append(rec)
                    self._chunk_lookup[(rec["doc_id"], int(rec["chunk_index"]))] = idx

        self.bm25: dict[str, Any] = json.loads(
            (index_dir / "bm25_index.json").read_text(encoding="utf-8")
        )
        self.vectors: np.ndarray = np.load(index_dir / "dense_vectors.npy")

        if embedder is not None:
            self.embedder = embedder
        else:
            embedder_name = str(self.index_meta.get("embedder", "local"))
            if embedder_name.startswith("hf:"):
                self.embedder = HuggingFaceEmbedder(model=embedder_name.removeprefix("hf:"))
            elif embedder_name.startswith("gemini:"):
                self.embedder = get_embedder("gemini")
            elif embedder_name.startswith("openai:"):
                self.embedder = get_embedder("openai")
            else:
                self.embedder = LocalHashedEmbedder(
                    dim=int(self.index_meta.get("embedding_dim") or 512)
                )

    def _matches_filter(self, chunk: dict[str, Any], flt: RetrievalFilter) -> bool:
        meta = chunk.get("metadata") or {}
        if flt.exclude_toc and meta.get("is_toc", False):
            return False
        if flt.statuses is not None:
            status = str(meta.get("status") or "current").lower()
            if status not in flt.statuses:
                return False
        if flt.regulators is not None:
            regulator = str(meta.get("regulator") or "")
            if regulator not in flt.regulators:
                return False
        if flt.doc_ids is not None:
            if chunk.get("doc_id") not in flt.doc_ids:
                return False
        if flt.doc_types is not None:
            if str(meta.get("doc_type") or "") not in flt.doc_types:
                return False
        return True

    def _bm25_scores(self, query_tokens: Sequence[str], allowed_mask: np.ndarray) -> np.ndarray:
        num_docs = int(self.bm25["num_docs"])
        scores = np.zeros(num_docs, dtype=np.float32)
        if not query_tokens or num_docs == 0:
            return scores

        k1 = float(self.bm25["k1"])
        b = float(self.bm25["b"])
        avg_dl = float(self.bm25["avg_dl"]) or 1.0
        doc_lens = self.bm25["doc_lens"]
        idf_map = self.bm25["idf"]
        postings = self.bm25["postings"]

        for term in set(query_tokens):
            idf = idf_map.get(term)
            if idf is None:
                continue
            for doc_idx, tf in postings.get(term, ()):
                if not allowed_mask[doc_idx]:
                    continue
                dl = doc_lens[doc_idx]
                denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
                scores[doc_idx] += idf * ((tf * (k1 + 1.0)) / denom)
        return scores

    def _ref_boosts(self, query: str, allowed_indices: Sequence[int]) -> dict[int, float]:
        circulars = {m.upper() for m in _QUERY_CIRCULAR_RE.findall(query)}
        paras = set(_QUERY_PARA_RE.findall(query))
        caps = set(_QUERY_CAP_RE.findall(query))

        if not (circulars or paras or caps):
            return {}

        boosts: dict[int, float] = {}
        for idx in allowed_indices:
            chunk = self.chunks[idx]
            meta = chunk.get("metadata") or {}
            doc_id_upper = str(chunk.get("doc_id", "")).upper()
            boost = 0.0
            for circ in circulars:
                if circ in doc_id_upper:
                    boost += 0.03
            for cap in caps:
                if f"CAP_{cap}" in doc_id_upper or f"Cap. {cap}" in (meta.get("statute_refs") or []):
                    boost += 0.025
            chunk_paras = set(meta.get("para_refs") or [])
            if paras & chunk_paras:
                boost += 0.02 * len(paras & chunk_paras)
            if boost > 0:
                boosts[idx] = boost
        return boosts

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 8,
        filters: RetrievalFilter | None = None,
        rrf_k: int = 60,
        candidate_pool: int = 40,
        rerank: bool = False,
        rerank_candidates: int = 25,
    ) -> list[RetrievedChunk]:
        """Run hybrid BM25 + dense retrieval with RRF fusion, reference boosting, and optional reranking."""
        flt = filters or RetrievalFilter()
        num_docs = len(self.chunks)
        if num_docs == 0:
            return []

        allowed_mask = np.array(
            [self._matches_filter(c, flt) for c in self.chunks], dtype=bool
        )
        allowed_indices = np.flatnonzero(allowed_mask)
        if len(allowed_indices) == 0:
            return []

        query_tokens = tokenize_legal(query)
        bm25_scores = self._bm25_scores(query_tokens, allowed_mask)

        q_vec = self.embedder.embed_texts([query])[0]
        dense_scores = np.zeros(num_docs, dtype=np.float32)
        dense_scores[allowed_indices] = self.vectors[allowed_indices] @ q_vec

        # Rank allowed candidates separately for BM25 and dense cosine similarity
        bm25_ranked = [
            int(i)
            for i in allowed_indices[np.argsort(-bm25_scores[allowed_indices])]
            if bm25_scores[i] > 0
        ][:candidate_pool]
        dense_ranked = [
            int(i)
            for i in allowed_indices[np.argsort(-dense_scores[allowed_indices])]
        ][:candidate_pool]

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
        for rank, idx in enumerate(dense_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        ref_boosts = self._ref_boosts(query, list(rrf_scores.keys()))
        for idx, boost in ref_boosts.items():
            rrf_scores[idx] += boost

        sorted_indices = sorted(
            rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True
        )

        rerank_map: dict[int, float] = {}
        final_scores: dict[int, float] = rrf_scores
        top_indices = sorted_indices[:top_k]

        if rerank and self.reranker is not None and sorted_indices:
            cand_indices = sorted_indices[: max(top_k, rerank_candidates)]
            cand_texts = [self.chunks[idx]["text"] for idx in cand_indices]
            raw_rerank = self.reranker.score_pairs(query, cand_texts)
            if raw_rerank and len(raw_rerank) == len(cand_indices):
                rerank_map = {
                    idx: float(score) for idx, score in zip(cand_indices, raw_rerank)
                }
                final_scores = {
                    idx: rerank_map[idx] + float(ref_boosts.get(idx, 0.0))
                    for idx in cand_indices
                }
                top_indices = sorted(
                    cand_indices,
                    key=lambda i: (final_scores[i], rerank_map[i], rrf_scores[i]),
                    reverse=True,
                )[:top_k]

        results: list[RetrievedChunk] = []
        for idx in top_indices:
            c = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    doc_id=c["doc_id"],
                    chunk_index=int(c["chunk_index"]),
                    page_start=int(c["page_start"]),
                    page_end=int(c["page_end"]),
                    section_path=list(c.get("section_path") or []),
                    text=c["text"],
                    metadata=dict(c.get("metadata") or {}),
                    score=float(final_scores[idx]),
                    bm25_score=float(bm25_scores[idx]),
                    dense_score=float(dense_scores[idx]),
                    ref_boost=float(ref_boosts.get(idx, 0.0)),
                    rerank_score=rerank_map.get(idx),
                )
            )
        return results

    def get_neighbors(self, doc_id: str, chunk_index: int, window: int = 1) -> list[RetrievedChunk]:
        """Return adjacent chunks from the same document (useful for footnotes/continuations)."""
        out: list[RetrievedChunk] = []
        for offset in range(-window, window + 1):
            if offset == 0:
                continue
            idx = self._chunk_lookup.get((doc_id, chunk_index + offset))
            if idx is None:
                continue
            c = self.chunks[idx]
            out.append(
                RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    doc_id=c["doc_id"],
                    chunk_index=int(c["chunk_index"]),
                    page_start=int(c["page_start"]),
                    page_end=int(c["page_end"]),
                    section_path=list(c.get("section_path") or []),
                    text=c["text"],
                    metadata=dict(c.get("metadata") or {}),
                    score=0.0,
                    bm25_score=0.0,
                    dense_score=0.0,
                    ref_boost=0.0,
                )
            )
        return out
