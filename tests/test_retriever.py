"""Unit tests for cross-encoder reranking, neighbor expansion cues, and HybridRetriever."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Sequence
from unittest.mock import patch

from src.index import build_index
from src.retriever import (
    DEFAULT_HF_RERANK_MODEL,
    CrossEncoderReranker,
    HybridRetriever,
    RetrievedChunk,
    get_reranker,
    needs_neighbor_expansion,
)


def _make_chunk(
    text: str,
    *,
    chunk_id: str = "doc::c0001",
    doc_id: str = "doc",
    chunk_index: int = 0,
    rerank_score: float | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        chunk_index=chunk_index,
        page_start=1,
        page_end=1,
        section_path=["Section 1"],
        text=text,
        metadata={"status": "current", "is_toc": False},
        score=0.5,
        bm25_score=1.0,
        dense_score=0.5,
        ref_boost=0.0,
        rerank_score=rerank_score,
    )


class _StubReranker:
    name = "stub-reranker"

    def __init__(self, scores_by_substring: dict[str, float]) -> None:
        self.scores_by_substring = scores_by_substring
        self.calls: list[tuple[str, list[str]]] = []

    def score_pairs(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        out: list[float] = []
        for text in texts:
            score = 0.1
            for substr, val in self.scores_by_substring.items():
                if substr in text:
                    score = val
                    break
            out.append(score)
        return out


class _EmptyReranker:
    name = "empty-reranker"

    def score_pairs(self, query: str, texts: Sequence[str]) -> list[float]:
        return []


class TestCrossEncoderReranker(unittest.TestCase):
    def test_sigmoid_calibration_and_local_first_loading(self) -> None:
        load_calls: list[tuple[str, dict]] = []

        class _FakeCrossEncoder:
            def __init__(self, model_name: str, **kwargs: object) -> None:
                load_calls.append((model_name, dict(kwargs)))
                if kwargs.get("local_files_only"):
                    raise OSError("not in local cache")

            def predict(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
                # Raw logits including negative, zero, positive, and extreme values
                return [-1000.0, -2.0, 0.0, 2.0, 1000.0][: len(pairs)]

        fake_mod = types.SimpleNamespace(CrossEncoder=_FakeCrossEncoder)
        with patch.dict(sys.modules, {"sentence_transformers": fake_mod}):
            reranker = CrossEncoderReranker(model="test/model")
            scores = reranker.score_pairs("query", ["a", "b", "c", "d", "e"])

        self.assertEqual(len(load_calls), 2)
        self.assertEqual(load_calls[0], ("test/model", {"local_files_only": True}))
        self.assertEqual(load_calls[1], ("test/model", {}))
        self.assertEqual(len(scores), 5)
        self.assertTrue(all(0.0 <= s <= 1.0 for s in scores))
        self.assertAlmostEqual(scores[0], 0.0, places=6)
        self.assertAlmostEqual(scores[1], 1.0 / (1.0 + math.exp(2.0)), places=6)
        self.assertAlmostEqual(scores[2], 0.5, places=6)
        self.assertAlmostEqual(scores[3], 1.0 / (1.0 + math.exp(-2.0)), places=6)
        self.assertAlmostEqual(scores[4], 1.0, places=6)

    def test_unavailable_model_graceful_fallback(self) -> None:
        load_attempts = 0

        class _FailingCrossEncoder:
            def __init__(self, model_name: str, **kwargs: object) -> None:
                nonlocal load_attempts
                load_attempts += 1
                raise OSError("offline and not cached")

        fake_mod = types.SimpleNamespace(CrossEncoder=_FailingCrossEncoder)
        with patch.dict(sys.modules, {"sentence_transformers": fake_mod}):
            reranker = CrossEncoderReranker(model="missing/model")
            with self.assertLogs("src.retriever", level="WARNING") as cm:
                first = reranker.score_pairs("query", ["passage 1", "passage 2"])
            # Subsequent calls should short-circuit without retrying load
            second = reranker.score_pairs("query", ["passage 1"])

        self.assertEqual(first, [])
        self.assertEqual(second, [])
        self.assertEqual(load_attempts, 2)  # local_files_only=True then fallback
        self.assertTrue(any("unavailable" in msg.lower() for msg in cm.output))

    def test_get_reranker_factory(self) -> None:
        self.assertIsNone(get_reranker(enabled=False))
        default_rr = get_reranker(enabled=True)
        self.assertIsInstance(default_rr, CrossEncoderReranker)
        assert isinstance(default_rr, CrossEncoderReranker)
        self.assertEqual(default_rr.model_name, DEFAULT_HF_RERANK_MODEL)

        custom_rr = get_reranker(enabled=True, model="custom/reranker")
        self.assertIsInstance(custom_rr, CrossEncoderReranker)
        assert isinstance(custom_rr, CrossEncoderReranker)
        self.assertEqual(custom_rr.model_name, "custom/reranker")


class TestHybridRetrieverRerankAndNeighbors(unittest.TestCase):
    def _build_fixture_index(self, root: Path) -> Path:
        chunks_path = root / "chunks.jsonl"
        index_dir = root / "index"
        records = [
            {
                "chunk_id": "doc_a::c0000",
                "doc_id": "doc_a",
                "chunk_index": 0,
                "page_start": 10,
                "page_end": 10,
                "section_path": ["Chapter 4"],
                "char_count": 90,
                "text": "CDD threshold applies to occasional transactions and wire transfers under Chapter 4.",
                "metadata": {
                    "title": "AML Guideline",
                    "regulator": "SFC",
                    "doc_type": "guideline",
                    "status": "current",
                },
            },
            {
                "chunk_id": "doc_a::c0001",
                "doc_id": "doc_a",
                "chunk_index": 1,
                "page_start": 11,
                "page_end": 11,
                "section_path": ["Chapter 4"],
                "char_count": 95,
                "text": "Footnote 12 clarifies that virtual asset transfers have a specific $8,000 CDD trigger.",
                "metadata": {
                    "title": "AML Guideline",
                    "regulator": "SFC",
                    "doc_type": "guideline",
                    "status": "current",
                },
            },
            {
                "chunk_id": "doc_a::c0002",
                "doc_id": "doc_a",
                "chunk_index": 2,
                "page_start": 12,
                "page_end": 12,
                "section_path": ["Chapter 4"],
                "char_count": 85,
                "text": "Record keeping must be maintained for at least five years after account closure.",
                "metadata": {
                    "title": "AML Guideline",
                    "regulator": "SFC",
                    "doc_type": "guideline",
                    "status": "current",
                },
            },
            {
                "chunk_id": "doc_b::c0000",
                "doc_id": "doc_b",
                "chunk_index": 0,
                "page_start": 1,
                "page_end": 1,
                "section_path": ["Intro"],
                "char_count": 70,
                "text": "Separate document discussing general licensing requirements for firms.",
                "metadata": {
                    "title": "Licensing Handbook",
                    "regulator": "SFC",
                    "doc_type": "handbook",
                    "status": "current",
                },
            },
        ]
        chunks_path.write_text(
            "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
        )
        build_index(chunks_path=chunks_path, index_dir=index_dir, embedder_backend="local")
        return index_dir

    def test_retrieve_rerank_reorders_and_populates_rerank_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = self._build_fixture_index(Path(tmp))
            stub = _StubReranker(
                {
                    "five years": 0.95,
                    "Footnote 12": 0.72,
                    "occasional transactions": 0.20,
                }
            )
            retriever = HybridRetriever(index_dir=index_dir, reranker=stub)

            # Without rerank=True, rerank_score stays None and reranker is not called
            base_hits = retriever.retrieve("occasional transactions CDD threshold", top_k=3, rerank=False)
            self.assertTrue(all(h.rerank_score is None for h in base_hits))
            self.assertEqual(len(stub.calls), 0)

            # With rerank=True, stub scores reorder the hits
            reranked = retriever.retrieve(
                "occasional transactions CDD threshold",
                top_k=3,
                rerank=True,
                rerank_candidates=10,
            )
            self.assertEqual(len(stub.calls), 1)
            self.assertEqual(reranked[0].chunk_id, "doc_a::c0002")
            self.assertAlmostEqual(reranked[0].rerank_score or 0.0, 0.95, places=6)
            self.assertEqual(reranked[1].chunk_id, "doc_a::c0001")
            self.assertAlmostEqual(reranked[1].rerank_score or 0.0, 0.72, places=6)
            self.assertTrue(all(h.rerank_score is not None for h in reranked))

    def test_retrieve_rerank_fallback_when_reranker_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = self._build_fixture_index(Path(tmp))
            base_retriever = HybridRetriever(index_dir=index_dir)
            fallback_retriever = HybridRetriever(index_dir=index_dir, reranker=_EmptyReranker())

            expected = base_retriever.retrieve("occasional transactions CDD", top_k=3)
            actual = fallback_retriever.retrieve("occasional transactions CDD", top_k=3, rerank=True)

            self.assertEqual([h.chunk_id for h in actual], [h.chunk_id for h in expected])
            self.assertTrue(all(h.rerank_score is None for h in actual))

    def test_get_neighbors_bounds_and_doc_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            index_dir = self._build_fixture_index(Path(tmp))
            retriever = HybridRetriever(index_dir=index_dir)

            # Middle chunk has both -1 and +1 neighbors in doc_a
            mid_neighbors = retriever.get_neighbors("doc_a", 1, window=1)
            self.assertEqual([n.chunk_id for n in mid_neighbors], ["doc_a::c0000", "doc_a::c0002"])
            self.assertTrue(all(n.rerank_score is None for n in mid_neighbors))

            # First chunk only has +1 neighbor
            start_neighbors = retriever.get_neighbors("doc_a", 0, window=1)
            self.assertEqual([n.chunk_id for n in start_neighbors], ["doc_a::c0001"])

            # Single-chunk doc_b has no neighbors and does not leak doc_a
            isolated = retriever.get_neighbors("doc_b", 0, window=1)
            self.assertEqual(isolated, [])


class TestNeedsNeighborExpansion(unittest.TestCase):
    def test_positive_cues(self) -> None:
        self.assertTrue(needs_neighbor_expansion(_make_chunk("Refer to footnote 4 for details.")))
        self.assertTrue(needs_neighbor_expansion(_make_chunk("Exemptions apply (see fn. 12).")))
        self.assertTrue(needs_neighbor_expansion(_make_chunk("See also paragraph 5.2.")))
        self.assertTrue(needs_neighbor_expansion(_make_chunk("Details are set out in Appendix B.")))
        self.assertTrue(needs_neighbor_expansion(_make_chunk("Requirements are listed in Ch. 12.")))
        self.assertTrue(needs_neighbor_expansion(_make_chunk("continued from previous paragraph.")))
        self.assertTrue(needs_neighbor_expansion(_make_chunk("Sentence that cuts off mid-clause")))

    def test_negative_cases(self) -> None:
        self.assertFalse(needs_neighbor_expansion(_make_chunk("Complete sentence ending cleanly.")))
        self.assertFalse(needs_neighbor_expansion(_make_chunk("Is this complete?")))
        self.assertFalse(needs_neighbor_expansion(_make_chunk("Requirements are as follows:")))
        self.assertFalse(needs_neighbor_expansion(_make_chunk("Each firm must comply (as noted).")))
        self.assertFalse(needs_neighbor_expansion(_make_chunk("   ")))


if __name__ == "__main__":
    unittest.main()
