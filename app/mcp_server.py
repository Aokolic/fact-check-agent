"""Model Context Protocol (MCP) Server exposing Hybrid RAG, 3D Credibility, and Fact-Check Agent tools.

Supports both ``stdio`` (for Claude Desktop / Cursor / Antigravity) and ``streamable-http`` transports:

    uv run python -m app.mcp_server
    uv run python -m app.mcp_server --transport streamable-http --port 8001
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from app.agent.graph import FactCheckAgent
from app.agent.tools import search_local_rag_cached
from app.core.cache import CacheService
from app.core.config import Settings, get_settings
from app.credibility.scorer import EvidenceSource, evaluate_credibility
from app.ingest.rss_collector import load_corpus
from app.rag.hybrid_retriever import HybridRetriever, RetrievalMode

logger = logging.getLogger(__name__)


def create_mcp_server(
    *,
    retriever: HybridRetriever | None = None,
    cache: CacheService | None = None,
    settings: Settings | None = None,
    preload_corpus: bool = True,
) -> MCPServer:
    """Build a configured MCPServer instance bound to shared RAG, Cache, and Agent components."""
    cfg = settings or get_settings()
    rag = retriever or HybridRetriever(cfg)
    cache_svc = cache or CacheService(cfg.redis_url, cfg.redis_cache_ttl_seconds)
    corpus_loaded = rag.doc_count > 0

    async def _ensure_ready() -> None:
        nonlocal corpus_loaded
        await cache_svc.connect()
        if preload_corpus and not corpus_loaded and rag.doc_count == 0:
            docs = load_corpus(cfg.corpus_file)
            if docs:
                rag.index_documents(docs, recreate_vector=True)
            corpus_loaded = True

    server = MCPServer(
        "fact-check-agent",
        instructions=(
            "Multi-source Chinese fact-checking MCP server providing Hybrid RAG evidence search "
            "(BM25 + Qdrant + RRF + BGE-Reranker with Redis cache), 3D source credibility scoring "
            "with high-authority conflict detection, and full LangGraph claim verification."
        ),
    )

    @server.tool(
        name="search_news_evidence",
        description=(
            "Search the local multi-source news corpus using Hybrid RAG "
            "(jieba BM25 + Qdrant dense vectors + RRF + BGE-Reranker) with Redis caching."
        ),
    )
    async def search_news_evidence(
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid_rerank",
        use_cache: bool = True,
    ) -> dict[str, Any]:
        await _ensure_ready()
        if rag.doc_count == 0:
            return {
                "query": query,
                "mode": mode,
                "cache_hit": False,
                "latency_ms": 0.0,
                "results": [],
                "warning": "Corpus is empty. Run RSS ingestion or seed corpus first.",
            }
        k = max(1, min(int(top_k), 20))
        t0 = time.perf_counter()
        if use_cache:
            items, hit = await search_local_rag_cached(rag, cache_svc, query, top_k=k, mode=mode)
        else:
            chunks = rag.search(query, top_k=k, mode=mode)
            items = [c.to_dict() for c in chunks]
            hit = False
        return {
            "query": query,
            "mode": mode,
            "cache_hit": hit,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "results": items,
        }

    @server.tool(
        name="score_evidence_credibility",
        description=(
            "Evaluate 3D news credibility (Authority 40% + Timeliness 20% + Cross-Verification 40%) "
            "and detect high-authority stance conflicts from a list of evidence source dicts."
        ),
    )
    async def score_evidence_credibility(sources: list[dict[str, Any]]) -> dict[str, Any]:
        parsed: list[EvidenceSource] = []
        for item in sources:
            pub_raw = item.get("published_at")
            pub_dt: datetime | None = None
            if isinstance(pub_raw, str) and pub_raw.strip():
                try:
                    pub_dt = datetime.fromisoformat(pub_raw.replace("Z", "+00:00"))
                except ValueError:
                    pub_dt = None
            parsed.append(
                EvidenceSource(
                    source_name=str(item.get("source_name", "unknown")),
                    url=str(item.get("url", "")),
                    source_type=item.get("source_type"),
                    published_at=pub_dt,
                    has_false_history=bool(item.get("has_false_history", False)),
                    stance=str(item.get("stance", "support")),
                )
            )
        return evaluate_credibility(parsed).to_dict()

    @server.tool(
        name="verify_claim",
        description=(
            "Run the full 4-node LangGraph Fact-Check Agent (decompose claims -> gather evidence -> "
            "verify & score credibility -> synthesize strictly cited report) on a Chinese claim."
        ),
    )
    async def verify_claim(
        claim: str,
        strict_citation: bool = True,
        use_web_search: bool = False,
        provider: str | None = None,
    ) -> dict[str, Any]:
        await _ensure_ready()
        agent = FactCheckAgent(rag, cache_svc, cfg, provider=provider)
        return await agent.run(
            claim,
            strict_citation=strict_citation,
            use_web_search=use_web_search,
        )

    @server.resource("corpus://stats")
    async def corpus_stats() -> dict[str, Any]:
        await _ensure_ready()
        return {
            "corpus_docs": rag.doc_count,
            "qdrant_backend": rag.qdrant_backend,
            "llm_provider": cfg.llm_provider,
            "cache": cache_svc.stats(),
        }

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Fact-Check Agent MCP Server")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for streamable-http")
    parser.add_argument("--port", type=int, default=8001, help="Bind port for streamable-http")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    server = create_mcp_server(preload_corpus=True)
    transport: Literal["stdio", "streamable-http"] = args.transport
    if transport == "streamable-http":
        server.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        server.run(transport="stdio")


if __name__ == "__main__":
    main()
