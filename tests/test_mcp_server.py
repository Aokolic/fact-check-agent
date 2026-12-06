"""Contract tests for the Model Context Protocol (MCP) Server tools and resources."""

from __future__ import annotations

import json

import pytest

from app.core.cache import CacheService
from app.core.config import Settings
from app.ingest.rss_collector import NewsDocument
from app.mcp_server import create_mcp_server
from app.rag.hybrid_retriever import HybridRetriever


def _extract_json_payload(result) -> dict:
    if isinstance(result, dict):
        return result
    if getattr(result, "structured_content", None) is not None:
        return result.structured_content
    text_blocks = [getattr(item, "text", "") for item in getattr(result, "content", [])]
    joined = "".join(text_blocks).strip()
    return json.loads(joined)


@pytest.mark.asyncio
async def test_mcp_server_registers_all_tools():
    cfg = Settings(redis_url="redis://127.0.0.1:1/0")
    retriever = HybridRetriever(cfg)
    cache = CacheService(cfg.redis_url, ttl_seconds=60)
    server = create_mcp_server(retriever=retriever, cache=cache, settings=cfg, preload_corpus=False)

    tools = await server.list_tools()
    tool_names = {t.name for t in tools}
    assert {"search_news_evidence", "score_evidence_credibility", "verify_claim"} <= tool_names


@pytest.mark.asyncio
async def test_mcp_score_evidence_credibility_conflict_detection():
    cfg = Settings(redis_url="redis://127.0.0.1:1/0")
    retriever = HybridRetriever(cfg)
    cache = CacheService(cfg.redis_url, ttl_seconds=60)
    server = create_mcp_server(retriever=retriever, cache=cache, settings=cfg, preload_corpus=False)

    raw = await server.call_tool(
        "score_evidence_credibility",
        {
            "sources": [
                {"source_name": "新华社", "url": "https://www.gov.cn/a", "stance": "support"},
                {"source_name": "BBC中文", "url": "https://feeds.bbci.co.uk/b", "stance": "contradict"},
            ]
        },
    )
    data = _extract_json_payload(raw)
    assert data["has_conflict"] is True
    assert data["total_score"] <= 65.0
    assert data["source_count"] == 2


@pytest.mark.asyncio
async def test_mcp_search_news_evidence_and_cache_hit():
    cfg = Settings(redis_url="redis://127.0.0.1:1/0")
    retriever = HybridRetriever(cfg)
    retriever.index_documents(
        [
            NewsDocument(
                doc_id="doc_1",
                title="央行宣布下调存款准备金率0.5个百分点",
                content="中国人民银行今日宣布下调金融机构存款准备金率0.5个百分点以支持实体经济。",
                source_name="新华社",
                source_type="government",
                url="https://www.gov.cn/news/1",
                published_at="2026-12-06T08:00:00+00:00",
            ),
            NewsDocument(
                doc_id="doc_2",
                title="北京冬季供暖保障运行平稳",
                content="北京市城管委表示当前全市供热系统运行平稳，室温达标。",
                source_name="澎湃新闻",
                source_type="mainstream_media",
                url="https://www.thepaper.cn/news/2",
                published_at="2026-12-06T09:00:00+00:00",
            ),
            NewsDocument(
                doc_id="doc_3",
                title="上海国际航运中心吞吐量创新高",
                content="今年前十一月上海港集装箱吞吐量持续增长，航运物流效率提升。",
                source_name="第一财经",
                source_type="mainstream_media",
                url="https://www.yicai.com/news/3",
                published_at="2026-12-06T09:30:00+00:00",
            ),
            NewsDocument(
                doc_id="doc_4",
                title="高校人工智能联合实验室启动算力开放计划",
                content="多家科研院所开放大模型评测基准与开源语料以推动学术复现。",
                source_name="清华大学研究院",
                source_type="academic",
                url="https://www.tsinghua.edu.cn/news/4",
                published_at="2026-12-06T10:00:00+00:00",
            ),
        ],
        recreate_vector=False,
        build_vector=False,
    )
    cache = CacheService(cfg.redis_url, ttl_seconds=60)
    server = create_mcp_server(retriever=retriever, cache=cache, settings=cfg, preload_corpus=False)

    first_raw = await server.call_tool(
        "search_news_evidence",
        {"query": "央行下调存款准备金率", "top_k": 2, "mode": "bm25_only", "use_cache": True},
    )
    first = _extract_json_payload(first_raw)
    assert first["cache_hit"] is False
    assert len(first["results"]) >= 1
    assert first["results"][0]["doc_id"] == "doc_1"

    second_raw = await server.call_tool(
        "search_news_evidence",
        {"query": "央行下调存款准备金率", "top_k": 2, "mode": "bm25_only", "use_cache": True},
    )
    second = _extract_json_payload(second_raw)
    assert second["cache_hit"] is True
    assert second["results"][0]["doc_id"] == "doc_1"
