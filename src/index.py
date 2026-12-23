"""Hybrid BM25 + dense vector indexer for compliance chunks.

Builds a persistent local index under ``data/index/`` from
``data/processed/chunks.jsonl`` using:
1. A domain-tuned BM25 lexical index (preserving section numbers like ``4.1.9``,
   circular IDs like ``25EC62``, ordinance caps like ``Cap. 615``, and dollar amounts).
2. A dense vector index with pluggable embedding backends:
   - ``hf``: local Hugging Face ``sentence-transformers`` (default: ``BAAI/bge-small-en-v1.5``)
   - ``local``: deterministic NumPy hashed char+word n-gram projection (zero extra deps)
   - ``gemini``: Google Gemini ``gemini-embedding-001`` via REST API
   - ``openai``: OpenAI ``text-embedding-3-small`` via REST API

Usage:
    python -m src.index
    python -m src.index --embedder hf --hf-model BAAI/bge-small-en-v1.5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, Sequence

import httpx
import numpy as np
from dotenv import load_dotenv

from src.ingest import extract_chunk_refs, is_toc_page

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "data" / "index"

_TOKEN_RE = re.compile(
    r"(?:\d{1,2}\.\d{1,2}(?:\.\d{1,2})?|\d{2}ec\d+|aml-\d+|cap\.?\s*\d+|s\.\s*\d+(?:\(\d+\))?|[a-z0-9]+(?:[-/][a-z0-9]+)*)",
    re.IGNORECASE,
)
_NUMBER_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


def tokenize_legal(text: str) -> list[str]:
    """Tokenize regulatory text while preserving section numbers, codes, and amounts."""
    normalized = _NUMBER_COMMA_RE.sub("", text.lower())
    raw_tokens = _TOKEN_RE.findall(normalized)
    tokens: list[str] = []
    for tok in raw_tokens:
        clean = re.sub(r"\s+", "", tok)
        if clean in _STOPWORDS or len(clean) <= 1 and not clean.isdigit():
            continue
        tokens.append(clean)
    return tokens


class EmbeddingProvider(Protocol):
    """Protocol for dense text embedding backends."""

    name: str
    dim: int

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        ...


@dataclass
class LocalHashedEmbedder:
    """Zero-dependency, deterministic dense embedder using signed random projections
    over word unigrams, word bigrams, and character 4-grams.
    """

    dim: int = 512
    name: str = "local-hashed-512"

    def _hash_idx_sign(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self.dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        return idx, sign

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = tokenize_legal(text)
            vec = mat[row_idx]
            # Word unigrams (weight 1.5)
            for tok in tokens:
                idx, sign = self._hash_idx_sign(f"w:{tok}")
                vec[idx] += 1.5 * sign
            # Word bigrams (weight 1.2)
            for i in range(len(tokens) - 1):
                idx, sign = self._hash_idx_sign(f"b:{tokens[i]}_{tokens[i + 1]}")
                vec[idx] += 1.2 * sign
            # Compact char 4-grams for morphological/typo resilience (weight 0.5)
            compact = " ".join(tokens)
            for i in range(max(0, len(compact) - 3)):
                gram = compact[i : i + 4]
                idx, sign = self._hash_idx_sign(f"c:{gram}")
                vec[idx] += 0.5 * sign

        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        return (mat / norms).astype(np.float32)


def _post_with_retry(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    *,
    max_retries: int = 6,
    label: str = "API",
) -> dict[str, Any]:
    """POST JSON with Retry-After and exponential backoff on 429/5xx/timeouts."""
    retryable = {429, 500, 502, 503, 504}
    for attempt in range(max_retries + 1):
        try:
            resp = client.post(url, json=payload)
            if resp.status_code in retryable and attempt < max_retries:
                retry_after = resp.headers.get("retry-after")
                if retry_after:
                    try:
                        wait = float(retry_after)
                    except ValueError:
                        wait = min(65.0, 5.0 * (2**attempt))
                else:
                    wait = min(65.0, 5.0 * (2**attempt))
                logger.warning(
                    "%s returned %d; waiting %.1fs before retry (%d/%d)...",
                    label,
                    resp.status_code,
                    wait,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except (httpx.ReadTimeout, httpx.ConnectTimeout):
            if attempt < max_retries:
                wait = min(65.0, 5.0 * (2**attempt))
                logger.warning(
                    "%s timed out; waiting %.1fs before retry (%d/%d)...",
                    label,
                    wait,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"{label} request failed after {max_retries} retries.")


class GeminiEmbedder:
    """Google Gemini REST API embedder (``gemini-embedding-001``)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        batch_size: int = 32,
        delay_seconds: float = 1.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.batch_size = batch_size
        self.delay_seconds = delay_seconds
        self.name = f"gemini:{model}"
        self.dim = 0

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim or 768), dtype=np.float32)
        vectors: list[list[float]] = []
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:batchEmbedContents"
        headers = {"x-goog-api-key": self.api_key}
        total_batches = math.ceil(len(texts) / self.batch_size)
        with httpx.Client(timeout=120.0, headers=headers) as client:
            for batch_num, start in enumerate(range(0, len(texts), self.batch_size), start=1):
                batch = texts[start : start + self.batch_size]
                payload = {
                    "requests": [
                        {
                            "model": f"models/{self.model}",
                            "content": {"parts": [{"text": t}]},
                        }
                        for t in batch
                    ]
                }
                data = _post_with_retry(
                    client, url, payload, label=f"Gemini embed batch {batch_num}/{total_batches}"
                )
                for item in data["embeddings"]:
                    vectors.append(item["values"])
                if batch_num == 1 or batch_num % 10 == 0 or batch_num == total_batches:
                    logger.info(
                        "Embedded batch %d/%d (%d/%d chunks)",
                        batch_num,
                        total_batches,
                        len(vectors),
                        len(texts),
                    )
                if self.delay_seconds > 0 and batch_num < total_batches:
                    time.sleep(self.delay_seconds)
        arr = np.asarray(vectors, dtype=np.float32)
        self.dim = arr.shape[1]
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        return arr / norms


class OpenAIEmbedder:
    """OpenAI REST API embedder (``text-embedding-3-small``)."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small", batch_size: int = 64) -> None:
        self.api_key = api_key
        self.model = model
        self.batch_size = batch_size
        self.name = f"openai:{model}"
        self.dim = 0

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim or 1536), dtype=np.float32)
        vectors: list[list[float]] = []
        url = "https://api.openai.com/v1/embeddings"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        with httpx.Client(timeout=60.0, headers=headers) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                resp = client.post(url, json={"model": self.model, "input": batch})
                resp.raise_for_status()
                data = resp.json()
                for item in sorted(data["data"], key=lambda x: x["index"]):
                    vectors.append(item["embedding"])
        arr = np.asarray(vectors, dtype=np.float32)
        self.dim = arr.shape[1]
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        return arr / norms


DEFAULT_HF_EMBED_MODEL = "BAAI/bge-small-en-v1.5"


class HuggingFaceEmbedder:
    """Local Hugging Face ``sentence-transformers`` embedder (no API rate limits)."""

    def __init__(
        self,
        model: str | None = None,
        *,
        batch_size: int = 64,
    ) -> None:
        self.model_name = model or os.getenv("HF_EMBED_MODEL", DEFAULT_HF_EMBED_MODEL)
        self.batch_size = batch_size
        self.name = f"hf:{self.model_name}"
        self.dim = 0
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is required for '--embedder hf'. "
                    "Install it with: pip install sentence-transformers"
                ) from exc
            logger.info("Loading Hugging Face embedding model '%s'...", self.model_name)
            try:
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(self.model_name)
            dim_fn = getattr(
                self._model, "get_embedding_dimension", None
            ) or getattr(self._model, "get_sentence_embedding_dimension", None)
            dim = dim_fn() if dim_fn else None
            if dim:
                self.dim = int(dim)
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim or 384), dtype=np.float32)
        model = self._load_model()
        arr = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > self.batch_size,
            convert_to_numpy=True,
        )
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        self.dim = int(arr.shape[1])
        return arr


def _has_sentence_transformers() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("sentence_transformers") is not None
    except Exception:
        return False


def get_embedder(backend: str = "auto", *, hf_model: str | None = None) -> EmbeddingProvider:
    """Resolve an embedding backend ('auto', 'hf', 'local', 'gemini', 'openai')."""
    choice = backend.lower()
    if choice == "auto":
        if _has_sentence_transformers():
            choice = "hf"
        elif os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            choice = "gemini"
        elif os.getenv("OPENAI_API_KEY"):
            choice = "openai"
        else:
            choice = "local"

    if choice == "hf":
        return HuggingFaceEmbedder(model=hf_model)
    if choice == "gemini":
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is required for gemini embedder.")
        return GeminiEmbedder(key)
    if choice == "openai":
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is required for openai embedder.")
        return OpenAIEmbedder(key)
    if choice == "local":
        return LocalHashedEmbedder()
    raise ValueError(f"Unknown embedder backend: {backend}")


def _enrich_chunk_record(chunk: dict[str, Any]) -> dict[str, Any]:
    """Ensure chunk metadata has ``is_toc``, ``para_refs``, and ``statute_refs``."""
    meta = dict(chunk.get("metadata") or {})
    if "is_toc" not in meta:
        meta["is_toc"] = is_toc_page(chunk.get("text", ""), chunk.get("section_path", []))
    if "para_refs" not in meta or "statute_refs" not in meta:
        para_refs, statute_refs = extract_chunk_refs(chunk.get("text", ""))
        meta.setdefault("para_refs", para_refs)
        meta.setdefault("statute_refs", statute_refs)
    enriched = dict(chunk)
    enriched["metadata"] = meta
    return enriched


def _build_chunk_search_text(chunk: dict[str, Any]) -> str:
    """Create text enriched with title, doc_id, and section_path for indexing."""
    meta = chunk.get("metadata") or {}
    header_parts = [
        chunk.get("doc_id", ""),
        meta.get("title", ""),
        meta.get("regulator", ""),
        " > ".join(chunk.get("section_path") or []),
    ]
    header = " | ".join(p for p in header_parts if p)
    return f"{header}\n{chunk.get('text', '')}"


def build_bm25_index(chunks: Sequence[dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> dict[str, Any]:
    """Build a serializable BM25 inverted index over tokenized chunks."""
    num_docs = len(chunks)
    doc_lens: list[int] = []
    df: Counter[str] = Counter()
    postings: dict[str, list[list[int]]] = {}

    for doc_idx, chunk in enumerate(chunks):
        tokens = tokenize_legal(_build_chunk_search_text(chunk))
        doc_lens.append(len(tokens))
        tf = Counter(tokens)
        for term, freq in tf.items():
            df[term] += 1
            postings.setdefault(term, []).append([doc_idx, freq])

    avg_dl = sum(doc_lens) / num_docs if num_docs else 0.0
    idf = {
        term: math.log(1.0 + (num_docs - freq + 0.5) / (freq + 0.5))
        for term, freq in df.items()
    }
    return {
        "k1": k1,
        "b": b,
        "num_docs": num_docs,
        "avg_dl": avg_dl,
        "doc_lens": doc_lens,
        "idf": idf,
        "postings": postings,
    }


def build_index(
    *,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    index_dir: Path = DEFAULT_INDEX_DIR,
    embedder_backend: str = "auto",
    hf_model: str | None = None,
    embedder: EmbeddingProvider | None = None,
) -> dict[str, Any]:
    """Build and persist BM25 + dense vector indices from ``chunks.jsonl``."""
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {chunks_path}. Run 'python -m src.ingest' first."
        )

    chunks: list[dict[str, Any]] = []
    with chunks_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                chunks.append(_enrich_chunk_record(json.loads(line)))

    logger.info("Loaded %d chunks from %s", len(chunks), chunks_path)

    bm25_data = build_bm25_index(chunks)

    resolved_embedder = embedder or get_embedder(embedder_backend, hf_model=hf_model)
    search_texts = [_build_chunk_search_text(c) for c in chunks]
    logger.info("Computing dense embeddings using '%s'...", resolved_embedder.name)
    vectors = resolved_embedder.embed_texts(search_texts)

    index_dir.mkdir(parents=True, exist_ok=True)
    with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    with (index_dir / "bm25_index.json").open("w", encoding="utf-8") as fh:
        json.dump(bm25_data, fh, ensure_ascii=False)

    np.save(index_dir / "dense_vectors.npy", vectors)

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "chunks_path": str(chunks_path),
        "num_chunks": len(chunks),
        "embedder": resolved_embedder.name,
        "embedding_dim": int(vectors.shape[1]) if vectors.ndim == 2 else 0,
        "vocab_size": len(bm25_data["idf"]),
    }
    (index_dir / "index_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return meta


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build hybrid BM25 + dense vector index.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument(
        "--embedder",
        choices=["auto", "hf", "local", "gemini", "openai"],
        default="auto",
        help="Dense embedding backend (default: auto, prefers local HF if installed).",
    )
    parser.add_argument(
        "--hf-model",
        default=None,
        help=f"Hugging Face model name for --embedder hf (default: {DEFAULT_HF_EMBED_MODEL}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = parse_args(argv)
    meta = build_index(
        chunks_path=args.chunks,
        index_dir=args.index_dir,
        embedder_backend=args.embedder,
        hf_model=args.hf_model,
    )
    logger.info(
        "Built index in %s (%d chunks, vocab=%d, embedder=%s, dim=%d)",
        args.index_dir,
        meta["num_chunks"],
        meta["vocab_size"],
        meta["embedder"],
        meta["embedding_dim"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
