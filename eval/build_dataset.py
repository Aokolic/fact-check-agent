"""Build a 60-100 item Chinese fact-checking evaluation set from the collected RSS corpus."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path

from langchain_core.messages import HumanMessage

from app.agent.graph import _extract_json_block
from app.core.config import get_settings
from app.core.llm import build_chat_model
from app.ingest.rss_collector import collect_rss_corpus, load_corpus, save_corpus


async def generate_eval_pair(llm, doc) -> list[dict]:
    """Generate 1 true claim + 1 subtle entity/number-perturbed false claim grounded in the doc."""
    prompt = (
        "请根据下方真实中文新闻，生成 2 条用于事实验证与检索评测的中文主张：\n"
        "1. 一条与原文完全一致的真实主张（label='TRUE'），改写句式但保留核心实体或数字；\n"
        "2. 一条篡改了关键数字、机构名、地点或结论的虚假/误导主张（label='FALSE'）。\n"
        '仅返回 JSON 数组：[{"query": "...", "label": "TRUE"}, {"query": "...", "label": "FALSE"}]\n\n'
        f"来源：{doc.source_name}\n标题：{doc.title}\n正文摘要：{doc.content[:500]}"
    )
    resp = await llm.ainvoke([HumanMessage(content=prompt)])
    parsed = _extract_json_block(str(resp.content))
    out = []
    if isinstance(parsed, list):
        for item in parsed[:2]:
            q = str(item.get("query", "")).strip()
            lbl = str(item.get("label", "TRUE")).upper()
            if q and lbl in {"TRUE", "FALSE"}:
                out.append(
                    {
                        "query": q,
                        "expected_verdict": lbl,
                        "gold_doc_ids": [doc.doc_id],
                        "source_name": doc.source_name,
                        "source_title": doc.title,
                    }
                )
    return out


async def main() -> None:
    parser = argparse.ArgumentParser(description="Build Chinese fact-check evaluation dataset")
    parser.add_argument("--fetch-rss", action="store_true", help="Fetch fresh RSS feeds first")
    parser.add_argument("--num-docs", type=int, default=40, help="Number of docs to sample (2 queries/doc = 80 items)")
    parser.add_argument("--out", type=str, default="eval/dataset.jsonl")
    parser.add_argument("--provider", type=str, default=None, help="Override LLM provider: deepseek | gemini")
    args = parser.parse_args()

    cfg = get_settings()
    if args.fetch_rss or not cfg.corpus_file.exists():
        print("Collecting RSS corpus from built-in feeds...", flush=True)
        fetched = await collect_rss_corpus(limit_per_feed=20)
        if not fetched:
            raise SystemExit("All RSS feeds returned 0 entries. Check network/proxy settings and retry.")
        total = save_corpus(fetched, cfg.corpus_file)
        print(f"Saved corpus: {total} total docs (fetched {len(fetched)} new)", flush=True)

    docs = load_corpus(cfg.corpus_file)
    if not docs:
        raise SystemExit("Corpus is empty. Check network access or populate data/corpus.jsonl first.")

    rng = random.Random(42)
    sampled = rng.sample(docs, min(args.num_docs, len(docs)))
    llm = build_chat_model(settings=cfg, provider=args.provider, temperature=0.2, streaming=False)

    dataset: list[dict] = []
    sem = asyncio.Semaphore(5)

    async def _worker(doc):
        async with sem:
            try:
                return await generate_eval_pair(llm, doc)
            except Exception as exc:
                print(f"[warn] doc {doc.doc_id} skipped: {exc}")
                return []

    batches = await asyncio.gather(*(_worker(d) for d in sampled))
    for batch in batches:
        dataset.extend(batch)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(dataset, start=1):
            row["id"] = f"eval_{idx:03d}"
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(dataset)} evaluation items to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
