"""Three-dimensional news credibility model (Authority 40% + Timeliness 20% + Cross-Verification 40%)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

SOURCE_TYPE_BASE_SCORE: dict[str, float] = {
    "government": 90.0,
    "academic": 85.0,
    "mainstream_media": 80.0,
    "local_media": 60.0,
    "social_media": 30.0,
    "unknown": 10.0,
}

_SOURCE_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("government", ("gov.cn", "gov", "国务院", "外交部", "白宫", "新华社", "央行", "美联储", "官方公告", "教育部")),
    ("academic", ("edu", "arxiv", "nature", "science", "ieee", "acm", "大学", "研究院", "论文", "研究所")),
    (
        "mainstream_media",
        (
            "bbc", "nytimes", "dw.com", "rfi.fr", "reuters", "apnews", "nhk", "yna.co.kr",
            "ft.com", "wsj", "caixin", "thepaper", "德国之声", "法广", "纽约时报", "韩联社",
            "澎湃", "财新", "第一财经", "路透", "美联社", "央视", "人民日报",
        ),
    ),
    ("local_media", ("日报", "晚报", "都市报", "晨报", "电视台", "local")),
    ("social_media", ("weibo", "twitter", "x.com", "xiaohongshu", "zhihu", "douyin", "微博", "知乎", "贴吧", "小红书")),
]


def detect_source_type(source_name: str, url: str = "") -> str:
    haystack = f"{source_name} {url}".lower()
    for stype, keywords in _SOURCE_KEYWORDS:
        if any(kw in haystack for kw in keywords):
            return stype
    return "unknown"


@dataclass
class EvidenceSource:
    source_name: str
    url: str = ""
    source_type: str | None = None
    published_at: datetime | None = None
    has_false_history: bool = False
    stance: str = "support"  # support | contradict | neutral

    @property
    def resolved_type(self) -> str:
        return self.source_type or detect_source_type(self.source_name, self.url)

    @property
    def authority_score(self) -> float:
        base = SOURCE_TYPE_BASE_SCORE.get(self.resolved_type, 10.0)
        return base * 0.5 if self.has_false_history else base


@dataclass
class CredibilityResult:
    level: str  # high | medium | low | unverified
    total_score: float
    authority_score: float
    timeliness_score: float
    cross_verify_score: float
    source_count: int
    has_conflict: bool
    conflict_sources: list[str]
    scoring_explanation: str

    def to_dict(self) -> dict:
        return asdict(self)


def _cross_verify_score(sources: list[EvidenceSource]) -> float:
    unique_names = {s.source_name.strip().lower() for s in sources if s.source_name.strip()}
    unique_types = {s.resolved_type for s in sources}
    n = len(unique_names)
    if n <= 0:
        return 0.0
    if n == 1:
        return 20.0
    if n == 2:
        return 50.0
    if n == 3:
        return 75.0
    if n == 4:
        return 90.0
    return 100.0 if len(unique_types) >= 2 else 95.0


def evaluate_credibility(
    sources: list[EvidenceSource],
    *,
    now: datetime | None = None,
) -> CredibilityResult:
    """Compute weighted credibility (0-100) with conflict warning for >=2 high-authority disagreeing sources."""
    if not sources:
        return CredibilityResult(
            level="unverified",
            total_score=0.0,
            authority_score=0.0,
            timeliness_score=0.0,
            cross_verify_score=0.0,
            source_count=0,
            has_conflict=False,
            conflict_sources=[],
            scoring_explanation="当前未检索到有效独立证据来源，结论处于待验证状态。",
        )

    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)

    authority = sum(s.authority_score for s in sources) / len(sources)

    # Timeliness: linear decay 5 pts/day (0 after 20 days), using freshest evidence timestamp
    fresh_hours: list[float] = []
    for s in sources:
        if s.published_at is not None:
            pub = s.published_at if s.published_at.tzinfo else s.published_at.replace(tzinfo=timezone.utc)
            hours = max(0.0, (ref_now - pub).total_seconds() / 3600.0)
            fresh_hours.append(hours)
    if fresh_hours:
        min_hours = min(fresh_hours)
        timeliness = max(0.0, 100.0 - (min_hours / 24.0) * 5.0)
    else:
        timeliness = 60.0

    cross_verify = _cross_verify_score(sources)

    # High-authority conflict check: >=2 sources with authority >= 75 holding opposing stances
    high_auth_support = [s.source_name for s in sources if s.authority_score >= 75.0 and s.stance == "support"]
    high_auth_contra = [s.source_name for s in sources if s.authority_score >= 75.0 and s.stance == "contradict"]
    has_conflict = bool(high_auth_support and high_auth_contra)
    conflict_sources = list(dict.fromkeys(high_auth_support + high_auth_contra)) if has_conflict else []

    total = authority * 0.4 + timeliness * 0.2 + cross_verify * 0.4
    if has_conflict:
        total = min(total, 65.0)
    total = round(max(0.0, min(100.0, total)), 1)

    if total >= 75.0:
        level = "high"
    elif total >= 50.0:
        level = "medium"
    else:
        level = "low"

    unique_n = len({s.source_name.strip().lower() for s in sources if s.source_name.strip()})
    explanation = (
        f"综合 {unique_n} 个独立来源评估：来源权威性 {authority:.1f}（权重40%）、"
        f"时效性 {timeliness:.1f}（权重20%）、交叉验证 {cross_verify:.1f}（权重40%），"
        f"总分 {total:.1f}/100（等级：{level}）。"
    )
    if has_conflict:
        explanation += f"【高权威来源分歧预警】{', '.join(conflict_sources)} 存在立场冲突，请谨慎核对原文。"

    return CredibilityResult(
        level=level,
        total_score=total,
        authority_score=round(authority, 1),
        timeliness_score=round(timeliness, 1),
        cross_verify_score=round(cross_verify, 1),
        source_count=unique_n,
        has_conflict=has_conflict,
        conflict_sources=conflict_sources,
        scoring_explanation=explanation,
    )
