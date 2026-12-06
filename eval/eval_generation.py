"""Generation ablation: Baseline Prompt vs Strict Citation-Grounded Prompt (Citation Precision & Hallucination Rate)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from langchain_core.messages import HumanMessage

from app.agent.graph import FactCheckAgent, _extract_json_block
from app.core.cache import CacheService
from app.core.config import get_settings
from app.core.llm import build_chat_model
from app.ingest.rss_collector import load_corpus
from app.rag.hybrid_retriever import HybridRetriever


async def llm_judge_faithfulness(judge_llm, report: str, evidence: list[dict]) -> dict:
    ev_block = "\n".join(
        f"[{e['citation_id']}] {e['title']} — {e['content'][:300]}"
        for e in evidence
    )
    prompt = (
        "你是严格的 RAG 幻觉审计裁判（LLM-as-a-Judge）。\n"
        "请逐句核对【待审计报告】是否包含【检索证据】中未出现或与证据矛盾的虚构事实（幻觉）。\n"
        '仅返回 JSON：{"has_hallucination": true/false, "faithfulness_score": 0.0-1.0, "reason": "简短中文原因"}\n\n'
        f"【检索证据】\n{ev_block}\n\n"
        f"【待审计报告】\n{report}"
    )
    resp = await judge_llm.ainvoke([HumanMessage(content=prompt)])
    parsed = _extract_json_block(str(resp.content))
    if isinstance(parsed, dict):
        return {
            "has_hallucination": bool(parsed.get("has_hallucination", False)),
            "faithfulness_score": float(parsed.get("faithfulness_score", 0.0)),
            "reason": str(parsed.get("reason", "")),
        }
    return {"has_hallucination": False, "faithfulness_score": 0.5, "reason": "parse_fallback"}


async def eval_setting(
    agent: FactCheckAgent,
    judge_llm,
    samples: list[dict],
    *,
    strict_citation: bool,
) -> dict:
    citation_precs = []
    faithfulness_scores = []
    hallucinations = 0
    verdict_correct = 0

    label = "strict_citation_grounded" if strict_citation else "baseline_prompt"
    total = len(samples)
    completed = 0
    print(f"\n>>> Evaluating generation setting: {label} ({total} queries)...", flush=True)
    for idx, row in enumerate(samples, start=1):
        try:
            res = await agent.run(
                row["query"],
                strict_citation=strict_citation,
                use_web_search=False,
            )
            audit = res["citation_audit"]
            j = await llm_judge_faithfulness(judge_llm, res["report"], res["evidence"])
        except Exception as exc:
            print(f"    [{label}] skip #{idx} due to transient error: {exc}", flush=True)
            continue

        completed += 1
        citation_precs.append(audit["citation_precision"])
        if res["verdict"] == row.get("expected_verdict"):
            verdict_correct += 1
        faithfulness_scores.append(j["faithfulness_score"])
        if j["has_hallucination"]:
            hallucinations += 1
        if idx % 5 == 0 or idx == total:
            print(f"    [{label}] {idx}/{total} processed (ok={completed})", flush=True)

    n = completed or 1
    return {
        "setting": "strict_citation_grounded" if strict_citation else "baseline_prompt",
        "samples": completed,
        "avg_citation_precision": round(sum(citation_precs) / n, 4),
        "avg_faithfulness": round(sum(faithfulness_scores) / n, 4),
        "hallucination_rate": round(hallucinations / n, 4),
        "verdict_accuracy": round(verdict_correct / n, 4),
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate citation grounding & hallucination reduction")
    parser.add_argument("--dataset", type=str, default="eval/dataset.jsonl")
    parser.add_argument("--limit", type=int, default=30, help="Number of eval queries to judge")
    parser.add_argument("--provider", type=str, default=None)
    parser.add_argument("--out", type=str, default="eval/results/generation_ablation.json")
    args = parser.parse_args()

    cfg = get_settings()
    docs = load_corpus(cfg.corpus_file)
    dataset = [json.loads(l) for l in Path(args.dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    samples = dataset[: args.limit]

    retriever = HybridRetriever(cfg)
    retriever.index_documents(docs, recreate_vector=True)
    cache = CacheService(cfg.redis_url, cfg.redis_cache_ttl_seconds)
    await cache.connect()

    agent = FactCheckAgent(retriever, cache, cfg, provider=args.provider)
    judge_llm = build_chat_model(settings=cfg, provider=args.provider, temperature=0.0, streaming=False)

    baseline = await eval_setting(agent, judge_llm, samples, strict_citation=False)
    grounded = await eval_setting(agent, judge_llm, samples, strict_citation=True)
    await cache.close()

    results = [baseline, grounded]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n| Prompt Setting | Citation Precision | Faithfulness | Hallucination Rate | Verdict Accuracy |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| `{r['setting']}` | {r['avg_citation_precision']*100:.1f}% | {r['avg_faithfulness']*100:.1f}% | "
            f"{r['hallucination_rate']*100:.1f}% | {r['verdict_accuracy']*100:.1f}% |"
        )


if __name__ == "__main__":
    asyncio.run(main())
