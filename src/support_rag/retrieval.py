"""Bilingual (Persian/English) Hybrid Retrieval: BM25 + Dense Vector + RRF."""

from __future__ import annotations

import hashlib
import math
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Protocol

import chromadb
import numpy as np

from support_rag.config import Settings
from support_rag.models import DocumentChunk, RetrievedDoc

_DIGIT_TRANS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_ARABIC_TRANS = str.maketrans(
    {"ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "أ": "ا", "إ": "ا", "آ": "ا"}
)
_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u0600-\u06FF]+")


def normalize_bilingual(text: str) -> str:
    """Normalize Persian, Arabic-script, and English text for consistent matching."""
    if not text:
        return ""
    cleaned = text.translate(_DIGIT_TRANS).translate(_ARABIC_TRANS)
    cleaned = cleaned.replace("\u200c", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize normalized bilingual text into word tokens."""
    norm = normalize_bilingual(text)
    return _TOKEN_RE.findall(norm)


class Embedder(Protocol):
    """Protocol for dense text embedders."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class LocalTfidfEmbedder:
    """Deterministic offline hashed n-gram + word embedder using NumPy.

    Provides fast, zero-download bilingual embeddings for CI, unit tests,
    and lightweight local deployments.
    """

    def __init__(self, dim: int = 256) -> None:
        self._dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self._dim, dtype=np.float32)
        norm = normalize_bilingual(text)
        if not norm:
            return vec.tolist()

        # Word unigrams (higher weight) + character 3/4-grams (morphology/typos)
        features: list[tuple[str, float]] = []
        for tok in tokenize_bilingual(norm):
            features.append((f"w:{tok}", 2.0))
        compact = norm.replace(" ", "_")
        for n in (3, 4):
            if len(compact) >= n:
                for i in range(len(compact) - n + 1):
                    features.append((f"c{n}:{compact[i : i + n]}", 1.0))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            idx = h % self._dim
            sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm_val = float(np.linalg.norm(vec))
        if norm_val > 0.0:
            vec /= norm_val
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class SentenceTransformerEmbedder:
    """Lazy-loaded SentenceTransformers embedder (e.g. paraphrase-multilingual-mpnet-base-v2)."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = self._model.encode(texts, normalize_embeddings=True)
        return [row.tolist() for row in embeddings]

    def embed_query(self, text: str) -> list[float]:
        embedding = self._model.encode([text], normalize_embeddings=True)[0]
        return [float(x) for x in embedding.tolist()]


class GeminiEmbedder:
    """Google Gemini embedding client (e.g. gemini-embedding-001)."""

    def __init__(self, api_key: str, model_name: str = "gemini-embedding-001") -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model_name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._client.models.embed_content(model=self._model, contents=texts)
        return [list(e.values or []) for e in (resp.embeddings or [])]

    def embed_query(self, text: str) -> list[float]:
        resp = self._client.models.embed_content(model=self._model, contents=[text])
        if not resp.embeddings:
            return []
        return list(resp.embeddings[0].values or [])


class OpenAICompatibleEmbedder:
    """OpenAI-compatible embedding client."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model_name: str = "text-embedding-3-small",
    ) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model_name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._client.embeddings.create(model=self._model, input=texts)
        return [item.embedding for item in resp.data]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_embedder(settings: Settings) -> Embedder:
    """Create the configured dense embedder."""
    backend = settings.embedding_backend
    if backend == "local_tfidf":
        return LocalTfidfEmbedder(dim=settings.embedding_dim)
    if backend == "sentence_transformers":
        return SentenceTransformerEmbedder(settings.embedding_model)
    if backend == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required for gemini embeddings.")
        return GeminiEmbedder(
            api_key=settings.gemini_api_key,
            model_name="gemini-embedding-001",
        )
    if backend == "openai_compatible":
        if not settings.openai_api_key:
            raise ValueError(
                "GITHUB_TOKEN or OPENAI_API_KEY is required for openai_compatible embeddings."
            )
        return OpenAICompatibleEmbedder(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model_name=settings.embedding_model,
        )
    raise ValueError(f"Unsupported embedding backend: {backend}")


class BM25Index:
    """Lightweight in-memory Okapi BM25 index for bilingual documents."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._doc_ids: list[str] = []
        self._doc_tokens: list[list[str]] = []
        self._tf: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 0.0

    def __len__(self) -> int:
        return len(self._doc_ids)

    def clear(self) -> None:
        self._doc_ids.clear()
        self._doc_tokens.clear()
        self._tf.clear()
        self._df.clear()
        self._avgdl = 0.0

    def add_documents(self, docs: list[tuple[str, str]]) -> None:
        """Index `(doc_id, text)` pairs."""
        self.clear()
        total_len = 0
        for doc_id, text in docs:
            tokens = tokenize_bilingual(text)
            self._doc_ids.append(doc_id)
            self._doc_tokens.append(tokens)
            counts = Counter(tokens)
            self._tf.append(counts)
            for term in counts:
                self._df[term] += 1
            total_len += len(tokens)
        self._avgdl = (total_len / len(docs)) if docs else 0.0

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Return top `(doc_id, bm25_score)` results sorted descending."""
        if not self._doc_ids:
            return []
        q_tokens = tokenize_bilingual(query)
        if not q_tokens:
            return []

        n_docs = len(self._doc_ids)
        scores: list[tuple[str, float]] = []
        for idx, doc_id in enumerate(self._doc_ids):
            dl = len(self._doc_tokens[idx])
            if dl == 0:
                continue
            tf_map = self._tf[idx]
            score = 0.0
            for term in q_tokens:
                freq = tf_map.get(term, 0)
                if freq == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + self._k1 * (1.0 - self._b + self._b * (dl / max(self._avgdl, 1e-9)))
                score += idf * ((freq * (self._k1 + 1.0)) / denom)
            if score > 0.0:
                scores.append((doc_id, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_k]


class HybridRetriever:
    """Hybrid BM25 + ChromaDB dense vector retriever fused via Reciprocal Rank Fusion (RRF)."""

    def __init__(self, settings: Settings, embedder: Embedder | None = None) -> None:
        self._lock = threading.RLock()
        self._settings = settings
        self._embedder = embedder or build_embedder(settings)
        self._bm25 = BM25Index()
        self._docs_by_id: dict[str, dict[str, Any]] = {}

        if str(settings.chroma_path) == ":memory:":
            self._client: Any = chromadb.EphemeralClient()
        else:
            Path(settings.chroma_path).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(settings.chroma_path))

        self._collection = self._client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine", "embedding_backend": settings.embedding_backend},
        )
        self.sync_bm25_from_store()

    @property
    def collection_count(self) -> int:
        with self._lock:
            return int(self._collection.count())

    @property
    def bm25_count(self) -> int:
        with self._lock:
            return len(self._bm25)

    def sync_bm25_from_store(self) -> int:
        """Hydrate in-memory BM25 index from persisted ChromaDB collection."""
        with self._lock:
            count = self.collection_count
            if count == 0:
                self._bm25.clear()
                self._docs_by_id.clear()
                return 0

            data = self._collection.get(include=["documents", "metadatas"])
            ids: list[str] = data.get("ids") or []
            docs: list[str] = data.get("documents") or []
            metas: list[dict[str, Any]] = data.get("metadatas") or [{} for _ in ids]

            self._docs_by_id.clear()
            bm25_input: list[tuple[str, str]] = []
            for doc_id, content, meta in zip(ids, docs, metas, strict=False):
                meta_dict = dict(meta or {})
                self._docs_by_id[doc_id] = {
                    "content": content,
                    "category": str(meta_dict.get("category", "general")),
                    "source": str(meta_dict.get("source", "kb")),
                }
                bm25_input.append((doc_id, content))

            self._bm25.add_documents(bm25_input)
            return len(bm25_input)

    def list_chunks(self, limit: int = 100, offset: int = 0) -> list[RetrievedDoc]:
        """Return indexed chunks for browsing without a search query."""
        with self._lock:
            items = list(self._docs_by_id.items())[offset : offset + limit]
            return [
                RetrievedDoc(
                    doc_id=doc_id,
                    content=info["content"],
                    category=info["category"],
                    source=info["source"],
                )
                for doc_id, info in items
            ]

    def index_chunks(self, chunks: list[DocumentChunk], reset: bool = False) -> int:
        """Upsert DocumentChunks into ChromaDB and rebuild BM25 index."""
        with self._lock:
            if reset:
                self._client.delete_collection(name=self._settings.collection_name)
                self._collection = self._client.get_or_create_collection(
                    name=self._settings.collection_name,
                    metadata={
                        "hnsw:space": "cosine",
                        "embedding_backend": self._settings.embedding_backend,
                    },
                )
                self._docs_by_id.clear()

            if not chunks:
                return 0

            batch_size = 500
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                ids = [c.doc_id for c in batch]
                texts = [c.content for c in batch]
                embeddings = self._embedder.embed_documents(texts)
                metadatas: list[dict[str, str | int | float]] = [
                    {
                        "category": c.category,
                        "language": c.language,
                        "source": c.source,
                        **c.metadata,
                    }
                    for c in batch
                ]
                self._collection.upsert(
                    ids=ids,
                    documents=texts,
                    embeddings=embeddings,
                    metadatas=metadatas,
                )

            return self.sync_bm25_from_store()

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedDoc]:
        """Run BM25 + Dense Chroma retrieval and fuse with Reciprocal Rank Fusion (RRF)."""
        with self._lock:
            k = top_k or self._settings.top_k
            if self.collection_count == 0:
                return []

            candidate_k = min(max(k * 3, 10), self.collection_count)
            bm25_hits = self._bm25.search(query, top_k=candidate_k)

            query_embedding = self._embedder.embed_query(query)
            chroma_res = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=candidate_k,
                include=["documents", "metadatas", "distances"],
            )

            dense_ids: list[str] = (chroma_res.get("ids") or [[]])[0]
            dense_docs: list[str] = (chroma_res.get("documents") or [[]])[0]
            dense_metas: list[dict[str, Any]] = (chroma_res.get("metadatas") or [[]])[0]
            dense_dists: list[float] = (chroma_res.get("distances") or [[]])[0]

            dense_scores: dict[str, float] = {}
            for doc_id, doc_text, meta, dist in zip(
                dense_ids, dense_docs, dense_metas, dense_dists, strict=False
            ):
                # Convert cosine distance [0..2] into similarity [0..1]
                sim = max(0.0, 1.0 - float(dist))
                dense_scores[doc_id] = sim
                if doc_id not in self._docs_by_id:
                    self._docs_by_id[doc_id] = {
                        "content": doc_text,
                        "category": str((meta or {}).get("category", "general")),
                        "source": str((meta or {}).get("source", "kb")),
                    }

            bm25_scores = dict(bm25_hits)
            rrf_k = self._settings.rrf_k
            rrf_scores: dict[str, float] = {}

            for rank, (doc_id, _) in enumerate(bm25_hits, start=1):
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

            for rank, doc_id in enumerate(dense_ids, start=1):
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

            ranked = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:k]
            results: list[RetrievedDoc] = []
            for doc_id, rrf_score in ranked:
                info = self._docs_by_id.get(doc_id)
                if not info:
                    continue
                results.append(
                    RetrievedDoc(
                        doc_id=doc_id,
                        content=info["content"],
                        category=info["category"],
                        source=info["source"],
                        bm25_score=round(bm25_scores.get(doc_id, 0.0), 4),
                        dense_score=round(dense_scores.get(doc_id, 0.0), 4),
                        rrf_score=round(rrf_score, 6),
                    )
                )
            return results
