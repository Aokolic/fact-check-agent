"""FastAPI entrypoint exposing Hybrid RAG Search, RSS Ingestion, and SSE Fact-Check Agent."""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agent.graph import FactCheckAgent
from app.agent.tools import search_local_rag_cached
from app.core.cache import CacheService
from app.core.config import get_settings
from app.ingest.rss_collector import collect_rss_corpus, load_corpus, save_corpus
from app.rag.hybrid_retriever import HybridRetriever, RetrievalMode

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

settings = get_settings()
retriever = HybridRetriever(settings)
cache = CacheService(settings.redis_url, settings.redis_cache_ttl_seconds)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await cache.connect()
    docs = load_corpus(settings.corpus_file)
    if docs:
        info = retriever.index_documents(docs, recreate_vector=True)
        logger.info("Loaded corpus on startup: %s", info)
    else:
        logger.info("No corpus found yet at %s; call POST /api/v1/ingest/rss or run eval/seed_corpus.py.", settings.corpus_file)
    yield
    await cache.close()


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
_STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR), html=True), name="static")


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: RetrievalMode = Field(default="hybrid_rerank")
    use_cache: bool = Field(default=True)


class FactCheckRequest(BaseModel):
    query: str = Field(min_length=4, max_length=1000)
    strict_citation: bool = Field(default=True)
    use_web_search: bool = Field(default=True)
    provider: str | None = Field(default=None, description="可选覆盖 LLM provider: deepseek | gemini")


@app.get("/", include_in_schema=False)
def index_page() -> FileResponse:
    return FileResponse(str(_STATIC_DIR / "index.html"))


@app.get("/health")
async def health() -> dict:
    await cache.connect()
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "corpus_docs": retriever.doc_count,
        "qdrant_backend": retriever.qdrant_backend,
        "cache": cache.stats(),
    }


@app.post("/api/v1/ingest/rss")
async def ingest_rss(limit_per_feed: int = 15) -> dict:
    docs = await collect_rss_corpus(limit_per_feed=limit_per_feed)
    total = save_corpus(docs, settings.corpus_file)
    all_docs = load_corpus(settings.corpus_file)
    idx_info = retriever.index_documents(all_docs, recreate_vector=True)
    await cache.clear_namespace("rag")
    return {
        "fetched_new": len(docs),
        "total_corpus_docs": total,
        "index_info": idx_info,
    }


@app.post("/api/v1/search")
async def hybrid_search(req: SearchRequest) -> dict:
    if retriever.doc_count == 0:
        raise HTTPException(status_code=400, detail="知识库为空，请先执行 POST /api/v1/ingest/rss 或导入语料。")
    t0 = time.perf_counter()
    if req.use_cache:
        items, hit = await search_local_rag_cached(
            retriever, cache, req.query, top_k=req.top_k, mode=req.mode
        )
    else:
        chunks = retriever.search(req.query, top_k=req.top_k, mode=req.mode)
        items = [c.to_dict() for c in chunks]
        hit = False
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "query": req.query,
        "mode": req.mode,
        "cache_hit": hit,
        "latency_ms": latency_ms,
        "results": items,
    }


@app.post("/api/v1/fact-check")
async def fact_check_json(req: FactCheckRequest) -> dict:
    agent = FactCheckAgent(retriever, cache, settings, provider=req.provider)
    try:
        return await agent.run(
            req.query,
            strict_citation=req.strict_citation,
            use_web_search=req.use_web_search,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/fact-check/stream")
async def fact_check_stream(req: FactCheckRequest) -> StreamingResponse:
    agent = FactCheckAgent(retriever, cache, settings, provider=req.provider)

    async def event_generator():
        try:
            async for ev in agent.stream(
                req.query,
                strict_citation=req.strict_citation,
                use_web_search=req.use_web_search,
            ):
                yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'], ensure_ascii=False)}\n\n"
        except Exception as exc:
            logger.exception("SSE fact-check failed")
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
