"""LangGraph Multi-Step Fact-Checking Agent with Tool Calling, 3D Credibility & SSE Streaming."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from app.agent.tools import build_agent_tools, search_local_rag_cached
from app.core.cache import CacheService
from app.core.config import Settings, get_settings
from app.core.llm import build_chat_model
from app.credibility.scorer import EvidenceSource, evaluate_credibility
from app.rag.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[(\d+)\]")


def validate_citations(report: str, evidence_count: int) -> dict[str, Any]:
    """Deterministic citation audit: checks that every [n] reference points to a valid retrieved doc."""
    cited_raw = [int(m) for m in _CITATION_RE.findall(report)]
    unique_cited = sorted(set(cited_raw))
    valid_cited = [c for c in unique_cited if 1 <= c <= evidence_count]
    invalid_cited = [c for c in unique_cited if c < 1 or c > evidence_count]
    precision = (len(valid_cited) / len(unique_cited)) if unique_cited else (1.0 if evidence_count == 0 else 0.0)
    return {
        "total_citations": len(cited_raw),
        "unique_cited": unique_cited,
        "valid_cited": valid_cited,
        "invalid_cited": invalid_cited,
        "citation_precision": round(precision, 4),
    }


def _extract_json_block(text: str) -> Any:
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.S)
    if m:
        cleaned = m.group(1).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        m2 = re.search(r"(\{.*\}|\[.*\])", cleaned, flags=re.S)
        if m2:
            try:
                return json.loads(m2.group(1))
            except Exception:
                return None
    return None


def _parse_iso_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except Exception:
        return None


class FactCheckState(TypedDict, total=False):
    query: str
    strict_citation: bool
    use_web_search: bool
    claims: list[str]
    evidence: list[dict[str, Any]]
    tool_trace: list[dict[str, Any]]
    credibility: dict[str, Any]
    verdict: str
    report: str
    cache_hit: bool


class FactCheckAgent:
    """Orchestrates claim decomposition -> tool-calling evidence retrieval -> 3D verification -> cited report."""

    def __init__(
        self,
        retriever: HybridRetriever,
        cache: CacheService,
        settings: Settings | None = None,
        provider: str | None = None,
    ) -> None:
        self.cfg = settings or get_settings()
        self.retriever = retriever
        self.cache = cache
        self.provider = provider
        self.tools = build_agent_tools(retriever, cache, self.cfg)
        self._tool_map = {t.name: t for t in self.tools}
        self._graph = self._compile_graph()

    def _model(self, *, streaming: bool = False):
        return build_chat_model(
            settings=self.cfg,
            provider=self.provider,
            temperature=0.0,
            streaming=streaming,
        )

    async def _node_decompose_claims(self, state: FactCheckState) -> dict[str, Any]:
        query = state["query"]
        llm = self._model(streaming=False)
        prompt = (
            "你是一个严谨的新闻事实核查规划器。请将用户输入拆解为 1 到 3 条独立、可核查的中文原子主张。\n"
            '仅返回 JSON 对象：{"claims": ["主张1", "主张2"]}。\n'
            f"用户输入：{query}"
        )
        try:
            resp = await llm.ainvoke([HumanMessage(content=prompt)])
            parsed = _extract_json_block(str(resp.content))
            if isinstance(parsed, dict) and isinstance(parsed.get("claims"), list):
                claims = [str(c).strip() for c in parsed["claims"] if str(c).strip()][:3]
                if claims:
                    return {"claims": claims}
        except Exception as exc:
            logger.warning("Claim decomposition fallback due to error: %s", exc)
        return {"claims": [query.strip()]}

    async def _node_gather_evidence(self, state: FactCheckState) -> dict[str, Any]:
        claims = state.get("claims") or [state["query"]]
        use_web = state.get("use_web_search", True)
        active_tools = self.tools if use_web else [self._tool_map["search_local_news_rag"]]

        llm_with_tools = self._model(streaming=False).bind_tools(active_tools)
        sys_msg = SystemMessage(
            content=(
                "你是事实核查取证 Agent。请先调用 search_local_news_rag 检索本地多源知识库；"
                + ("若本地证据不足或存在时间缺口，再调用 web_search 补充权威信息。" if use_web else "本次仅使用本地知识库工具。")
                + "收集足够证据后停止调用工具并简述已收集到的关键线索。"
            )
        )
        messages: list[Any] = [
            sys_msg,
            HumanMessage(content="待核查主张：\n" + "\n".join(f"- {c}" for c in claims)),
        ]

        evidence_by_key: dict[str, dict[str, Any]] = {}
        tool_trace: list[dict[str, Any]] = []
        any_cache_hit = False

        for step in range(self.cfg.max_agent_steps):
            ai_msg: AIMessage = await llm_with_tools.ainvoke(messages)
            messages.append(ai_msg)
            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                break

            for tc in tool_calls:
                name = tc["name"]
                args = tc.get("args") or {}
                t0 = time.perf_counter()
                if name == "search_local_news_rag":
                    items, hit = await search_local_rag_cached(
                        self.retriever,
                        self.cache,
                        str(args.get("query") or claims[0]),
                        top_k=int(args.get("top_k") or 5),
                    )
                    any_cache_hit = any_cache_hit or hit
                elif name in self._tool_map:
                    items = await self._tool_map[name].ainvoke(args)
                    hit = False
                else:
                    items, hit = [], False
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            key = item.get("doc_id") or item.get("url") or item.get("title")
                            if key and key not in evidence_by_key:
                                evidence_by_key[key] = item

                tool_trace.append(
                    {
                        "step": step + 1,
                        "tool": name,
                        "args": args,
                        "result_count": len(items) if isinstance(items, list) else 0,
                        "cache_hit": hit,
                        "latency_ms": dt_ms,
                    }
                )
                messages.append(
                    ToolMessage(
                        tool_call_id=tc["id"],
                        content=json.dumps(items[:5] if isinstance(items, list) else items, ensure_ascii=False),
                    )
                )

        # Guarantee at least one local RAG pass if the LLM skipped tool calls
        if not evidence_by_key and self.retriever.doc_count > 0:
            t0 = time.perf_counter()
            items, hit = await search_local_rag_cached(self.retriever, self.cache, claims[0], top_k=5)
            any_cache_hit = any_cache_hit or hit
            for item in items:
                evidence_by_key[item["doc_id"]] = item
            tool_trace.append(
                {
                    "step": len(tool_trace) + 1,
                    "tool": "search_local_news_rag(fallback)",
                    "args": {"query": claims[0], "top_k": 5},
                    "result_count": len(items),
                    "cache_hit": hit,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            )

        numbered_evidence = []
        for idx, item in enumerate(list(evidence_by_key.values())[:8], start=1):
            enriched = dict(item)
            enriched["citation_id"] = idx
            numbered_evidence.append(enriched)

        return {
            "evidence": numbered_evidence,
            "tool_trace": tool_trace,
            "cache_hit": any_cache_hit,
        }

    async def _node_verify_and_score(self, state: FactCheckState) -> dict[str, Any]:
        evidence = state.get("evidence") or []
        claims = state.get("claims") or [state["query"]]

        stances_map: dict[int, str] = {}
        verdict = "UNVERIFIED"
        if evidence:
            ev_lines = [
                f"[{e['citation_id']}] 来源={e['source_name']} | 标题={e['title']} | 摘要={e['content'][:220]}"
                for e in evidence
            ]
            prompt = (
                "你是事实核查交叉验证器。请判断每条证据对待核查主张的立场（support / contradict / neutral），"
                "并给出总体判定（TRUE / FALSE / MISLEADING / DISPUTED / UNVERIFIED）。\n"
                '仅返回 JSON：{"verdict": "...", "stances": {"1": "support", "2": "contradict"}}\n\n'
                f"待核查主张：{'；'.join(claims)}\n\n证据列表：\n" + "\n".join(ev_lines)
            )
            try:
                resp = await self._model(streaming=False).ainvoke([HumanMessage(content=prompt)])
                parsed = _extract_json_block(str(resp.content))
                if isinstance(parsed, dict):
                    v = str(parsed.get("verdict", "UNVERIFIED")).upper()
                    if v in {"TRUE", "FALSE", "MISLEADING", "DISPUTED", "UNVERIFIED"}:
                        verdict = v
                    raw_stances = parsed.get("stances") or {}
                    if isinstance(raw_stances, dict):
                        for k, val in raw_stances.items():
                            try:
                                s = str(val).lower()
                                stances_map[int(k)] = s if s in {"support", "contradict", "neutral"} else "neutral"
                            except ValueError:
                                pass
            except Exception as exc:
                logger.warning("Stance verification fallback due to error: %s", exc)

        ev_sources: list[EvidenceSource] = []
        updated_evidence: list[dict[str, Any]] = []
        for e in evidence:
            stance = stances_map.get(e["citation_id"], "support")
            item = dict(e)
            item["stance"] = stance
            updated_evidence.append(item)
            ev_sources.append(
                EvidenceSource(
                    source_name=e.get("source_name", "未知来源"),
                    url=e.get("url", ""),
                    source_type=e.get("source_type"),
                    published_at=_parse_iso_dt(e.get("published_at")),
                    stance=stance,
                )
            )

        cred = evaluate_credibility(ev_sources).to_dict()
        if cred["has_conflict"] and verdict in {"TRUE", "FALSE"}:
            verdict = "DISPUTED"

        return {
            "evidence": updated_evidence,
            "credibility": cred,
            "verdict": verdict,
        }

    def _build_synthesis_prompt(self, state: FactCheckState) -> str:
        strict = state.get("strict_citation", True)
        claims = state.get("claims") or [state["query"]]
        evidence = state.get("evidence") or []
        cred = state.get("credibility") or {}
        verdict = state.get("verdict", "UNVERIFIED")

        ev_text = (
            "\n".join(
                f"[{e['citation_id']}] ({e.get('source_name', '未知')} | 立场:{e.get('stance', 'neutral')} | {e.get('published_at', '')}) "
                f"{e.get('title', '')} — {e.get('content', '')[:300]}"
                for e in evidence
            )
            if evidence
            else "（无可用检索证据）"
        )

        if strict:
            rules = (
                "【严格溯源约束（必须遵守）】\n"
                "1. 只能依据下方【已检索证据】中的事实作答，严禁编造证据中未出现的数字、日期、人物言论或机构名称。\n"
                "2. 每一个关键事实陈述句末尾都必须标注对应的证据编号，例如 [1] 或 [1][2]；禁止引用不存在的编号。\n"
                "3. 若证据不足以证实或证伪某主张，必须明确写“当前证据不足，无法核实”，不得自行猜测。\n"
                "4. 若高权威来源存在冲突，必须在报告中并列呈现各方说法及对应引用编号。\n"
            )
        else:
            rules = "请根据你的知识和下方参考资料，写一份简明的中文新闻核查分析报告。\n"

        return (
            f"{rules}\n"
            f"【待核查主张】\n" + "\n".join(f"- {c}" for c in claims) + "\n\n"
            f"【交叉验证初步判定】{verdict}\n"
            f"【三维可信度评估】{cred.get('scoring_explanation', '')}\n\n"
            f"【已检索证据】\n{ev_text}\n\n"
            "请按以下结构输出中文核查报告：\n"
            "### 核查结论\n"
            "### 逐条证据比对与引用溯源\n"
            "### 可信度与分歧提示\n"
        )

    async def _node_synthesize_report(self, state: FactCheckState) -> dict[str, Any]:
        prompt = self._build_synthesis_prompt(state)
        resp = await self._model(streaming=False).ainvoke([HumanMessage(content=prompt)])
        return {"report": str(resp.content)}

    def _compile_graph(self):
        builder = StateGraph(FactCheckState)
        builder.add_node("decompose_claims", self._node_decompose_claims)
        builder.add_node("gather_evidence", self._node_gather_evidence)
        builder.add_node("verify_and_score", self._node_verify_and_score)
        builder.add_node("synthesize_report", self._node_synthesize_report)

        builder.add_edge(START, "decompose_claims")
        builder.add_edge("decompose_claims", "gather_evidence")
        builder.add_edge("gather_evidence", "verify_and_score")
        builder.add_edge("verify_and_score", "synthesize_report")
        builder.add_edge("synthesize_report", END)
        return builder.compile()

    async def run(
        self,
        query: str,
        *,
        strict_citation: bool = True,
        use_web_search: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        result: FactCheckState = await self._graph.ainvoke(
            {
                "query": query,
                "strict_citation": strict_citation,
                "use_web_search": use_web_search,
            }
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        evidence = result.get("evidence") or []
        report = result.get("report") or ""
        return {
            "query": query,
            "claims": result.get("claims") or [],
            "verdict": result.get("verdict", "UNVERIFIED"),
            "credibility": result.get("credibility") or {},
            "evidence": evidence,
            "tool_trace": result.get("tool_trace") or [],
            "report": report,
            "citation_audit": validate_citations(report, len(evidence)),
            "cache_hit": bool(result.get("cache_hit", False)),
            "total_ms": total_ms,
        }

    async def stream(
        self,
        query: str,
        *,
        strict_citation: bool = True,
        use_web_search: bool = True,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yields structured SSE events in real time with true token streaming & TTFT tracking."""
        t0 = time.perf_counter()
        state: FactCheckState = {
            "query": query,
            "strict_citation": strict_citation,
            "use_web_search": use_web_search,
        }

        yield {"event": "stage", "data": {"stage": "decompose_claims", "message": "正在拆解待核查主张..."}}
        state.update(await self._node_decompose_claims(state))
        yield {"event": "claims", "data": {"claims": state["claims"]}}

        yield {"event": "stage", "data": {"stage": "gather_evidence", "message": "正在通过 Hybrid RAG 与工具检索证据..."}}
        state.update(await self._node_gather_evidence(state))
        yield {
            "event": "evidence",
            "data": {
                "tool_trace": state.get("tool_trace", []),
                "evidence": state.get("evidence", []),
                "cache_hit": state.get("cache_hit", False),
            },
        }

        yield {"event": "stage", "data": {"stage": "verify_and_score", "message": "正在交叉比对证据并计算三维可信度..."}}
        state.update(await self._node_verify_and_score(state))
        yield {
            "event": "credibility",
            "data": {
                "verdict": state.get("verdict", "UNVERIFIED"),
                "credibility": state.get("credibility", {}),
                "evidence": state.get("evidence", []),
            },
        }

        yield {"event": "stage", "data": {"stage": "synthesize_report", "message": "正在流式生成带引用溯源的核查报告..."}}
        prompt = self._build_synthesis_prompt(state)
        llm_stream = self._model(streaming=True)
        chunks: list[str] = []
        ttft_ms: float | None = None

        async for chunk in llm_stream.astream([HumanMessage(content=prompt)]):
            text = chunk.content if isinstance(chunk.content, str) else ""
            if text:
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                chunks.append(text)
                yield {"event": "token", "data": {"text": text}}

        full_report = "".join(chunks)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        audit = validate_citations(full_report, len(state.get("evidence", [])))
        yield {
            "event": "done",
            "data": {
                "verdict": state.get("verdict", "UNVERIFIED"),
                "ttft_ms": ttft_ms or total_ms,
                "total_ms": total_ms,
                "cache_hit": bool(state.get("cache_hit", False)),
                "citation_audit": audit,
            },
        }
