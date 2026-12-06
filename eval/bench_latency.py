"""Latency benchmark: Redis cold vs warm retrieval + SSE Agent TTFT & End-to-End latency."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

from app.agent.graph import FactCheckAgent
from app.agent.tools import search_local_rag_cached
from app.core.cache import CacheService
from app.core.config import get_settings
from app.ingest.rss_collector import load_corpus
from app.rag.hybrid_retriever import HybridRetriever


def _p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(0.95 * (len(s) - 1)))], 2)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Redis cache speedup & SSE TTFT")
    parser.add_argument("--dataset", type=str, default="eval/dataset.jsonl")
    parser.add_argument("--search-queries", type=int, default=30)
    parser.add_argument("--agent-queries", type=int, default=5)
    parser.add_argument("--provider", type=str, default=None)
    parser.add_argument("--out", type=str, default="eval/results/latency_bench.json")
    args = parser.parse_args()

    cfg = get_settings()
    docs = load_corpus(cfg.corpus_file)
    dataset = [json.loads(l) for l in Path(args.dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    queries = [r["query"] for r in dataset[: args.search_queries]]

    retriever = HybridRetriever(cfg)
    retriever.index_documents(docs, recreate_vector=True)
    cache = CacheService(cfg.redis_url, cfg.redis_cache_ttl_seconds)
    backend = await cache.connect()
    await cache.clear_namespace("rag")

    # 1. Cold retrieval (Redis MISS)
    print(f">>> Benchmarking {len(queries)} cold retrieval queries (cache={backend})...", flush=True)
    cold_ms: list[float] = []
    for q in queries:
        t0 = time.perf_counter()
        _, hit = await search_local_rag_cached(retriever, cache, q, top_k=5, mode="hybrid_rerank")
        assert not hit
        cold_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Warm retrieval (Redis HIT)
    print(f">>> Benchmarking {len(queries)} warm retrieval queries (cache={backend})...", flush=True)
    warm_ms: list[float] = []
    for q in queries:
        t0 = time.perf_counter()
        _, hit = await search_local_rag_cached(retriever, cache, q, top_k=5, mode="hybrid_rerank")
        assert hit
        warm_ms.append((time.perf_counter() - t0) * 1000.0)

    # 3. Agent SSE TTFT & E2E
    print(f">>> Benchmarking {args.agent_queries} SSE Agent queries (TTFT & E2E)...", flush=True)
    agent = FactCheckAgent(retriever, cache, cfg, provider=args.provider)
    ttfts: list[float] = []
    totals: list[float] = []
    for idx, q in enumerate(queries[: args.agent_queries], start=1):
        async for ev in agent.stream(q, strict_citation=True, use_web_search=False):
            if ev["event"] == "done":
                ttfts.append(float(ev["data"]["ttft_ms"]))
                totals.append(float(ev["data"]["total_ms"]))
                print(f"    [agent_sse] {idx}/{args.agent_queries} ttft={ev['data']['ttft_ms']}ms total={ev['data']['total_ms']}ms", flush=True)

    await cache.close()

    report = {
        "cache_backend": backend,
        "retrieval_cold_miss": {
            "count": len(cold_ms),
            "p50_ms": round(statistics.median(cold_ms), 2),
            "p95_ms": _p95(cold_ms),
        },
        "retrieval_warm_hit": {
            "count": len(warm_ms),
            "p50_ms": round(statistics.median(warm_ms), 2),
            "p95_ms": _p95(warm_ms),
        },
        "agent_sse": {
            "count": len(ttfts),
            "ttft_p50_ms": round(statistics.median(ttfts), 2) if ttfts else 0.0,
            "ttft_p95_ms": _p95(ttfts),
            "e2e_p50_ms": round(statistics.median(totals), 2) if totals else 0.0,
            "e2e_p95_ms": _p95(totals),
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
