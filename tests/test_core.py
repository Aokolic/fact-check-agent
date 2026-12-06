"""Unit & contract tests for credibility scoring, RRF fusion, tokenization, and citation audit."""

from datetime import datetime, timedelta, timezone

from app.agent.graph import validate_citations
from app.credibility.scorer import EvidenceSource, detect_source_type, evaluate_credibility
from app.rag.hybrid_retriever import reciprocal_rank_fusion, tokenize_zh


def test_source_type_detection():
    assert detect_source_type("国务院官网", "https://www.gov.cn/zhengce") == "government"
    assert detect_source_type("BBC中文", "https://feeds.bbci.co.uk/zhongwen") == "mainstream_media"
    assert detect_source_type("微博热搜", "https://weibo.com/u/123") == "social_media"


def test_credibility_unverified_and_false_history_penalty():
    empty = evaluate_credibility([])
    assert empty.level == "unverified"
    assert empty.total_score == 0.0

    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    clean = evaluate_credibility([EvidenceSource("BBC中文", published_at=now)], now=now)
    penalized = evaluate_credibility([EvidenceSource("BBC中文", published_at=now, has_false_history=True)], now=now)
    assert penalized.authority_score == clean.authority_score * 0.5
    assert penalized.total_score < clean.total_score


def test_credibility_timeliness_decay_and_conflict_warning():
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    old = evaluate_credibility(
        [EvidenceSource("新华社", published_at=now - timedelta(days=25))],
        now=now,
    )
    assert old.timeliness_score == 0.0

    conflict = evaluate_credibility(
        [
            EvidenceSource("BBC中文", published_at=now, stance="support"),
            EvidenceSource("纽约时报中文", published_at=now, stance="contradict"),
        ],
        now=now,
    )
    assert conflict.has_conflict is True
    assert len(conflict.conflict_sources) == 2
    assert conflict.total_score <= 65.0


def test_rrf_fusion_prefers_consensus_doc():
    bm25 = ["doc_a", "doc_b", "doc_c"]
    vec = ["doc_b", "doc_d", "doc_a"]
    fused = reciprocal_rank_fusion([bm25, vec], k=60)
    top_ids = [doc_id for doc_id, _ in fused[:2]]
    assert set(top_ids) == {"doc_a", "doc_b"}
    assert fused[0][0] == "doc_b" or fused[0][0] == "doc_a"


def test_tokenize_zh_extracts_entities():
    tokens = tokenize_zh("北京林业大学发布人工智能学院新政策2026")
    assert len(tokens) >= 3
    assert any("人工智能" in t or "北京" in t for t in tokens)


def test_citation_audit_precision():
    good = validate_citations("根据官方通报 [1]，该数据与主流媒体报道一致 [2]。", evidence_count=3)
    assert good["citation_precision"] == 1.0
    assert good["invalid_cited"] == []

    bad = validate_citations("根据报道 [1] 与 [9] 均证实了该消息。", evidence_count=3)
    assert bad["citation_precision"] == 0.5
    assert bad["invalid_cited"] == [9]
