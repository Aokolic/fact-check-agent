"""Agent Tool Calling definitions: Local Hybrid RAG (Redis-cached) + Web Search."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.core.cache import CacheService
from app.core.config import Settings, get_settings
from app.credibility.scorer import detect_source_type
from app.rag.hybrid_retriever import HybridRetriever, RetrievalMode

logger = logging.getLogger(__name__)


class LocalRAGInput(BaseModel):
    query: str = Field(description="要核查的中文事实主张或关键词查询语句")
    top_k: int = Field(default=5, ge=1, le=10, description="返回最相关证据条数")


class WebSearchInput(BaseModel):
    query: str = Field(description="需要联网补充检索的新闻事件或权威来源查询语句")
    max_results: int = Field(default=4, ge=1, le=8, description="返回网页结果条数")


async def search_local_rag_cached(
    retriever: HybridRetriever,
    cache: CacheService,
    query: str,
    *,
    top_k: int = 5,
    mode: RetrievalMode = "hybrid_rerank",
) -> tuple[list[dict[str, Any]], bool]:
    """Run Hybrid RAG with Redis caching; returns (evidence_list, cache_hit)."""
    cache_key = cache.make_key("rag", {"q": query.strip(), "k": top_k, "m": mode})
    cached = await cache.get_json(cache_key)
    if cached is not None:
        return cached, True

    chunks = retriever.search(query, top_k=top_k, mode=mode)
    items = [
        {
            "doc_id": c.doc_id,
            "title": c.title,
            "content": c.content[:500],
            "source_name": c.source_name,
            "source_type": c.source_type,
            "url": c.url,
            "published_at": c.published_at,
            "score": c.score,
            "origin": "local_hybrid_rag",
        }
        for c in chunks
    ]
    await cache.set_json(cache_key, items)
    return items, False


async def web_search_live(
    query: str,
    *,
    max_results: int = 4,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Live web search via Tavily API (if configured), with DuckDuckGo HTML fallback."""
    cfg = settings or get_settings()

    if cfg.tavily_api_key and not cfg.tavily_api_key.startswith("your_"):
        try:
            async with httpx.AsyncClient(timeout=12.0) as client:
                resp = await client.post(
                    "https://api.tavily.com/search",
                    json={
                        "api_key": cfg.tavily_api_key,
                        "query": query,
                        "max_results": max_results,
                        "search_depth": "basic",
                    },
                )
                resp.raise_for_status()
                data = resp.json()
            out = []
            for idx, r in enumerate(data.get("results", [])[:max_results]):
                url = r.get("url", "")
                title = r.get("title", "")
                domain = re.sub(r"^https?://(www\.)?", "", url).split("/")[0] or "web"
                out.append(
                    {
                        "doc_id": f"web_{idx}_{abs(hash(url)) % 100000}",
                        "title": title,
                        "content": (r.get("content") or "")[:500],
                        "source_name": domain,
                        "source_type": detect_source_type(f"{title} {domain}", url),
                        "url": url,
                        "published_at": r.get("published_date") or "",
                        "score": round(float(r.get("score", 0.5)), 4),
                        "origin": "web_tavily",
                    }
                )
            return out
        except Exception as exc:
            logger.warning("Tavily search failed (%s), falling back to DuckDuckGo Lite.", exc)

    # Lightweight DuckDuckGo HTML fallback (no API key required)
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            resp = await client.post(
                "https://lite.duckduckgo.com/lite/",
                data={"q": query},
                headers={"User-Agent": "Mozilla/5.0"},
            )
            resp.raise_for_status()
            html = resp.text
        links = re.findall(r'<a[^>]+class="result-link"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', html)
        snippets = re.findall(r'<td[^>]+class="result-snippet"[^>]*>(.*?)</td>', html, flags=re.S)
        out = []
        for idx, (url, raw_title) in enumerate(links[:max_results]):
            title = re.sub(r"<[^>]+>", "", raw_title).strip()
            snippet = re.sub(r"<[^>]+>", "", snippets[idx]).strip() if idx < len(snippets) else ""
            domain = re.sub(r"^https?://(www\.)?", "", url).split("/")[0] or "web"
            out.append(
                {
                    "doc_id": f"ddg_{idx}_{abs(hash(url)) % 100000}",
                    "title": title,
                    "content": snippet[:400],
                    "source_name": domain,
                    "source_type": detect_source_type(f"{title} {domain}", url),
                    "url": url,
                    "published_at": "",
                    "score": 0.5,
                    "origin": "web_ddg",
                }
            )
        return out
    except Exception as exc:
        logger.warning("DuckDuckGo fallback failed (%s); returning empty web results.", exc)
        return []


def build_agent_tools(
    retriever: HybridRetriever,
    cache: CacheService,
    settings: Settings | None = None,
) -> list[StructuredTool]:
    """Create LangChain StructuredTools bound to the shared HybridRetriever & CacheService."""

    async def _local_rag(query: str, top_k: int = 5) -> list[dict[str, Any]]:
        items, _ = await search_local_rag_cached(retriever, cache, query, top_k=top_k)
        return items

    async def _web_search(query: str, max_results: int = 4) -> list[dict[str, Any]]:
        return await web_search_live(query, max_results=max_results, settings=settings)

    return [
        StructuredTool.from_function(
            coroutine=_local_rag,
            name="search_local_news_rag",
            description="检索本地多源新闻知识库（BM25 + Qdrant 语义向量 + RRF + BGE-Reranker 混合检索），优先用于核查新闻事件与历史时间线。",
            args_schema=LocalRAGInput,
        ),
        StructuredTool.from_function(
            coroutine=_web_search,
            name="web_search",
            description="当本地知识库证据不足或需要最新官方辟谣/进展时，联网检索公开新闻与权威信息。",
            args_schema=WebSearchInput,
        ),
    ]
