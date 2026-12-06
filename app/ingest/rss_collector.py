"""Async multi-source RSS news collector with jieba entity extraction & corpus persistence."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import feedparser
import httpx
import jieba.posseg as pseg

from app.core.config import get_settings
from app.credibility.scorer import detect_source_type

logger = logging.getLogger(__name__)

BUILTIN_FEEDS: list[dict[str, str]] = [
    {"name": "中国新闻网", "url": "https://www.chinanews.com.cn/rss/scroll-news.xml", "source_type": "mainstream_media"},
    {"name": "36氪快讯", "url": "https://36kr.com/feed", "source_type": "mainstream_media"},
    {"name": "虎嗅网", "url": "https://www.huxiu.com/rss/0.xml", "source_type": "mainstream_media"},
    {"name": "IT之家", "url": "https://www.ithome.com/rss/", "source_type": "mainstream_media"},
    {"name": "少数派", "url": "https://sspai.com/feed", "source_type": "local_media"},
    {"name": "联合早报", "url": "https://www.zaobao.com/rss/realtime/china", "source_type": "mainstream_media"},
    {"name": "BBC中文", "url": "https://feeds.bbci.co.uk/zhongwen/simp/rss.xml", "source_type": "mainstream_media"},
    {"name": "德国之声中文", "url": "https://rss.dw.com/xml/rss-chi-all", "source_type": "mainstream_media"},
    {"name": "法广RFI中文", "url": "https://www.rfi.fr/cn/rss", "source_type": "mainstream_media"},
    {"name": "纽约时报中文", "url": "https://cn.nytimes.com/rss/", "source_type": "mainstream_media"},
    {"name": "韩联社中文", "url": "https://cn.yna.co.kr/RSS/news.xml", "source_type": "mainstream_media"},
]

_ENTITY_FLAGS = {"nr", "ns", "nt", "nz", "n", "eng"}
_STOPWORDS = {"表示", "报道", "消息", "新闻", "记者", "时间", "今天", "昨日", "发布", "进行", "相关", "问题"}


def extract_entities(text: str) -> list[str]:
    entities: set[str] = set()
    for word, flag in pseg.cut(text):
        w = word.strip()
        if len(w) >= 2 and flag in _ENTITY_FLAGS and w not in _STOPWORDS:
            entities.add(w)
    return sorted(entities)


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class NewsDocument:
    doc_id: str
    title: str
    content: str
    source_name: str
    source_type: str
    url: str
    published_at: str
    entities: list[str] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return f"{self.title}\n{self.content}".strip()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> NewsDocument:
        return cls(**data)


def _parse_published(entry: dict) -> str:
    raw = entry.get("published") or entry.get("updated")
    if raw:
        try:
            dt = parsedate_to_datetime(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat()
        except Exception:
            pass
    return datetime.now(timezone.utc).isoformat()


def _make_doc_id(url: str, title: str) -> str:
    key = (url or title).strip().encode("utf-8")
    return hashlib.sha256(key).hexdigest()[:16]


async def fetch_single_feed(
    client: httpx.AsyncClient,
    feed_cfg: dict[str, str],
    limit: int = 20,
) -> list[NewsDocument]:
    name = feed_cfg["name"]
    url = feed_cfg["url"]
    stype = feed_cfg.get("source_type") or detect_source_type(name, url)
    try:
        resp = await client.get(url, headers={"User-Agent": "PostTruthFactCheckAgent/0.2"})
        resp.raise_for_status()
        parsed = feedparser.parse(resp.text)
        docs: list[NewsDocument] = []
        for entry in parsed.entries[:limit]:
            title = (entry.get("title") or "").strip()
            summary = (entry.get("summary") or entry.get("description") or "").strip()
            link = (entry.get("link") or "").strip()
            if not title:
                continue
            doc = NewsDocument(
                doc_id=_make_doc_id(link, title),
                title=title,
                content=summary[:1200],
                source_name=name,
                source_type=stype,
                url=link,
                published_at=_parse_published(entry),
                entities=extract_entities(f"{title} {summary[:400]}"),
            )
            docs.append(doc)
        logger.info("Fetched %d entries from %s", len(docs), name)
        return docs
    except Exception as exc:
        logger.warning("Feed %s (%s) failed: %s", name, url, exc)
        return []


async def collect_rss_corpus(
    feeds: list[dict[str, str]] | None = None,
    limit_per_feed: int = 20,
) -> list[NewsDocument]:
    target_feeds = feeds or BUILTIN_FEEDS
    async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
        results = await asyncio.gather(
            *(fetch_single_feed(client, f, limit=limit_per_feed) for f in target_feeds)
        )
    dedup: dict[str, NewsDocument] = {}
    for batch in results:
        for doc in batch:
            dedup[doc.doc_id] = doc
    return list(dedup.values())


def save_corpus(docs: list[NewsDocument], path: Path | None = None) -> int:
    target = path or get_settings().corpus_file
    target.parent.mkdir(parents=True, exist_ok=True)
    existing = {d.doc_id: d for d in load_corpus(target)}
    for d in docs:
        existing[d.doc_id] = d
    with target.open("w", encoding="utf-8") as f:
        for doc in existing.values():
            f.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")
    return len(existing)


def load_corpus(path: Path | None = None) -> list[NewsDocument]:
    target = path or get_settings().corpus_file
    if not target.exists():
        return []
    docs: list[NewsDocument] = []
    with target.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(NewsDocument.from_dict(json.loads(line)))
    return docs
