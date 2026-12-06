"""Industrial Hybrid RAG Retriever: BM25 (jieba) + Dense Vector (Qdrant) + RRF + BGE-Reranker."""

from __future__ import annotations

import logging
import re
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Literal

import jieba
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from app.core.config import Settings, get_settings
from app.ingest.rss_collector import NewsDocument

logger = logging.getLogger(__name__)

RetrievalMode = Literal["vector_only", "bm25_only", "hybrid_rrf", "hybrid_rerank"]

_TOKEN_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")


def tokenize_zh(text: str) -> list[str]:
    tokens: list[str] = []
    for tok in jieba.cut_for_search(text):
        t = tok.strip().lower()
        if len(t) >= 2 or (len(t) == 1 and t.isdigit()):
            if _TOKEN_RE.match(t):
                tokens.append(t)
    return tokens or [text.strip().lower()]


@dataclass
class RetrievedChunk:
    doc_id: str
    title: str
    content: str
    source_name: str
    source_type: str
    url: str
    published_at: str
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Standard Reciprocal Rank Fusion (RRF): sum_i 1 / (k + rank_i)."""
    scores: dict[str, float] = {}
    for rlist in ranked_lists:
        for rank, doc_id in enumerate(rlist, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridRetriever:
    """Combines jieba BM25 + text2vec-base-chinese (Qdrant) + RRF + BGE-Reranker."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.cfg = settings or get_settings()
        self._docs: dict[str, NewsDocument] = {}
        self._doc_order: list[str] = []
        self._bm25: BM25Okapi | None = None
        self._embedder = None
        self._reranker = None
        self._qdrant: QdrantClient | None = None
        self._qdrant_backend: str = "uninitialized"
        self._vector_dim: int = 768

    def _get_embedder(self):
        if self._embedder is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info("Loading embedding model: %s (device=%s)", self.cfg.embedding_model, device)
            try:
                self._embedder = SentenceTransformer(
                    self.cfg.embedding_model, device=device, local_files_only=True
                )
            except Exception:
                self._embedder = SentenceTransformer(self.cfg.embedding_model, device=device)
            self._vector_dim = int(self._embedder.get_sentence_embedding_dimension())
        return self._embedder

    def _get_reranker(self):
        if not self.cfg.enable_reranker:
            return None
        if self._reranker is None:
            try:
                import torch
                from sentence_transformers import CrossEncoder

                device = "cuda" if torch.cuda.is_available() else "cpu"
                logger.info("Loading reranker model: %s (device=%s)", self.cfg.reranker_model, device)
                try:
                    self._reranker = CrossEncoder(
                        self.cfg.reranker_model, device=device, max_length=384, local_files_only=True
                    )
                except Exception:
                    self._reranker = CrossEncoder(self.cfg.reranker_model, device=device, max_length=384)
            except Exception as exc:
                logger.warning("Reranker unavailable (%s); degrading to RRF order.", exc)
                self._reranker = False
        return None if self._reranker is False else self._reranker

    def _get_qdrant(self) -> QdrantClient:
        if self._qdrant is not None:
            return self._qdrant
        try:
            client = QdrantClient(url=self.cfg.qdrant_url, timeout=3.0, check_compatibility=False)
            client.get_collections()
            self._qdrant = client
            self._qdrant_backend = f"qdrant-http({self.cfg.qdrant_url})"
        except Exception as exc:
            logger.warning("Qdrant server unavailable (%s); using local embedded Qdrant.", exc)
            self._qdrant = QdrantClient(path=self.cfg.qdrant_local_path)
            self._qdrant_backend = f"qdrant-local({self.cfg.qdrant_local_path})"
        return self._qdrant

    @property
    def doc_count(self) -> int:
        return len(self._docs)

    @property
    def qdrant_backend(self) -> str:
        return self._qdrant_backend

    def index_documents(
        self,
        docs: list[NewsDocument],
        *,
        recreate_vector: bool = True,
        build_vector: bool = True,
    ) -> dict:
        t0 = time.perf_counter()
        self._docs = {d.doc_id: d for d in docs}
        self._doc_order = [d.doc_id for d in docs]

        # 1. Build BM25 inverted index with jieba tokenization
        tokenized = [tokenize_zh(d.full_text) for d in docs]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

        # 2. Build dense vector index in Qdrant
        if docs and build_vector:
            embedder = self._get_embedder()
            texts = [d.full_text for d in docs]
            vectors = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            vectors = np.asarray(vectors, dtype=np.float32)

            client = self._get_qdrant()
            col = self.cfg.qdrant_collection
            existing_cols = {c.name for c in client.get_collections().collections}
            if recreate_vector and col in existing_cols:
                client.delete_collection(col)
                existing_cols.remove(col)
            if col not in existing_cols:
                client.create_collection(
                    collection_name=col,
                    vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE),
                )

            points = [
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, doc.doc_id)),
                    vector=vectors[i].tolist(),
                    payload={"doc_id": doc.doc_id, "source_name": doc.source_name, "title": doc.title},
                )
                for i, doc in enumerate(docs)
            ]
            client.upsert(collection_name=col, points=points, wait=True)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "indexed_docs": len(docs),
            "qdrant_backend": self._qdrant_backend,
            "elapsed_ms": elapsed_ms,
        }

    def _search_bm25(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if not self._bm25 or not self._doc_order:
            return []
        q_tokens = tokenize_zh(query)
        scores = self._bm25.get_scores(q_tokens)
        idxs = np.argsort(scores)[::-1][:top_k]
        return [(self._doc_order[int(i)], float(scores[int(i)])) for i in idxs if scores[int(i)] > 0]

    def _search_vector(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if not self._docs:
            return []
        embedder = self._get_embedder()
        q_vec = embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
        client = self._get_qdrant()
        resp = client.query_points(
            collection_name=self.cfg.qdrant_collection,
            query=q_vec,
            limit=top_k,
            with_payload=True,
        )
        out: list[tuple[str, float]] = []
        for pt in resp.points:
            doc_id = (pt.payload or {}).get("doc_id")
            if doc_id and doc_id in self._docs:
                out.append((doc_id, float(pt.score)))
        return out

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid_rerank",
        candidate_k: int | None = None,
    ) -> list[RetrievedChunk]:
        if not self._docs:
            return []

        cand_k = candidate_k or max(self.cfg.retrieval_candidate_k, top_k * 3)
        bm25_hits = self._search_bm25(query, cand_k) if mode in ("bm25_only", "hybrid_rrf", "hybrid_rerank") else []
        vec_hits = self._search_vector(query, cand_k) if mode in ("vector_only", "hybrid_rrf", "hybrid_rerank") else []

        bm25_rank_map = {doc_id: rank for rank, (doc_id, _) in enumerate(bm25_hits, start=1)}
        vec_rank_map = {doc_id: rank for rank, (doc_id, _) in enumerate(vec_hits, start=1)}

        if mode == "vector_only":
            merged = vec_hits[:top_k]
        elif mode == "bm25_only":
            merged = bm25_hits[:top_k]
        else:
            fused = reciprocal_rank_fusion(
                [[d for d, _ in bm25_hits], [d for d, _ in vec_hits]],
                k=self.cfg.rrf_k,
            )
            merged = fused[:cand_k] if mode == "hybrid_rerank" else fused[:top_k]

        rerank_scores: dict[str, float] = {}
        if mode == "hybrid_rerank" and merged:
            reranker = self._get_reranker()
            if reranker is not None:
                rerank_pool = merged[: max(top_k * 2, 10)]
                pairs = [(query, self._docs[doc_id].full_text[:380]) for doc_id, _ in rerank_pool]
                raw_scores = reranker.predict(pairs, batch_size=32, show_progress_bar=False)
                scored = [(rerank_pool[i][0], float(raw_scores[i])) for i in range(len(rerank_pool))]
                scored.sort(key=lambda x: x[1], reverse=True)
                rerank_scores = dict(scored)
                merged = scored[:top_k]
            else:
                merged = merged[:top_k]

        results: list[RetrievedChunk] = []
        for doc_id, score in merged[:top_k]:
            doc = self._docs[doc_id]
            results.append(
                RetrievedChunk(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    content=doc.content,
                    source_name=doc.source_name,
                    source_type=doc.source_type,
                    url=doc.url,
                    published_at=doc.published_at,
                    score=round(score, 6),
                    bm25_rank=bm25_rank_map.get(doc_id),
                    vector_rank=vec_rank_map.get(doc_id),
                    rerank_score=round(rerank_scores[doc_id], 6) if doc_id in rerank_scores else None,
                )
            )
        return results
