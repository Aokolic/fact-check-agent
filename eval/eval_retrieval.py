"""Retrieval ablation benchmark: Vector-Only vs BM25-Only vs Hybrid RRF vs Hybrid + BGE-Reranker."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from app.core.config import get_settings
from app.ingest.rss_collector import load_corpus
from app.rag.hybrid_retriever import HybridRetriever, RetrievalMode

MODES: list[RetrievalMode] = ["bm25_only", "vector_only", "hybrid_rrf", "hybrid_rerank"]


def load_dataset(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def evaluate_mode(retriever: HybridRetriever, dataset: list[dict], mode: RetrievalMode, top_k: int = 5) -> dict:
    hits_at_1 = 0
    hits_at_k = 0
    mrr_sum = 0.0
    latencies: list[float] = []
    total = len(dataset)

    print(f"\n>>> Running mode: {mode} ({total} queries)...", flush=True)
    for idx, row in enumerate(dataset, start=1):
        gold = set(row["gold_doc_ids"])
        t0 = time.perf_counter()
        results = retriever.search(row["query"], top_k=top_k, mode=mode)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        ids = [r.doc_id for r in results]
        if ids and ids[0] in gold:
            hits_at_1 += 1
        found_rank = None
        for rank, doc_id in enumerate(ids, start=1):
            if doc_id in gold:
                found_rank = rank
                break
        if found_rank is not None:
            hits_at_k += 1
            mrr_sum += 1.0 / found_rank

        if idx % 20 == 0 or idx == total:
            print(f"    [{mode}] {idx}/{total} done (avg {statistics.mean(latencies):.1f} ms/query)", flush=True)

    n = total or 1
    return {
        "mode": mode,
        "queries": total,
        "recall_at_1": round(hits_at_1 / n, 4),
        f"recall_at_{top_k}": round(hits_at_k / n, 4),
        f"mrr_at_{top_k}": round(mrr_sum / n, 4),
        "avg_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "p95_latency_ms": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2) if latencies else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Hybrid RAG retrieval ablations")
    parser.add_argument("--dataset", type=str, default="eval/dataset.jsonl")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", type=str, default="eval/results/retrieval_ablation.json")
    args = parser.parse_args()

    cfg = get_settings()
    ds_path = Path(args.dataset)
    if not ds_path.exists():
        raise SystemExit(
            f"未找到评测集 {ds_path}，请先运行：\n"
            "  uv run python -m eval.build_dataset --fetch-rss --num-docs 40"
        )
    docs = load_corpus(cfg.corpus_file)
    dataset = load_dataset(ds_path)
    if not docs or not dataset:
        raise SystemExit("Corpus or dataset is empty. Run eval/build_dataset.py first.")

    retriever = HybridRetriever(cfg)
    idx_info = retriever.index_documents(docs, recreate_vector=True)
    print(f"Indexed {idx_info}")

    # Warmup embedding & reranker models once before timing
    retriever.search(dataset[0]["query"], top_k=args.top_k, mode="hybrid_rerank")

    rows = [evaluate_mode(retriever, dataset, mode, top_k=args.top_k) for mode in MODES]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n| Retrieval Mode | Recall@1 | Recall@5 | MRR@5 | Avg Latency (ms) | P95 Latency (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        print(
            f"| `{r['mode']}` | {r['recall_at_1']*100:.1f}% | {r[f'recall_at_{args.top_k}']*100:.1f}% | "
            f"{r[f'mrr_at_{args.top_k}']:.4f} | {r['avg_latency_ms']} | {r['p95_latency_ms']} |"
        )


if __name__ == "__main__":
    main()
