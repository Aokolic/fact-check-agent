"""Application configuration powered by Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Post-Truth Fact-Check Agent"
    app_version: str = "0.2.0"

    # LLM configuration
    llm_provider: Literal["deepseek", "gemini"] = "deepseek"
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # Optional web search
    tavily_api_key: str = ""

    # Retrieval & Reranker
    embedding_model: str = "shibing624/text2vec-base-chinese"
    reranker_model: str = "BAAI/bge-reranker-base"
    enable_reranker: bool = True
    rrf_k: int = 60
    retrieval_candidate_k: int = 20
    retrieval_final_k: int = 5

    # Qdrant & Redis
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "news_events"
    qdrant_local_path: str = "./data/qdrant_local"
    redis_url: str = "redis://127.0.0.1:6379/0"
    redis_cache_ttl_seconds: int = 600

    # Local corpus & agent limits
    corpus_path: str = "./data/corpus.jsonl"
    max_agent_steps: int = 4

    @property
    def corpus_file(self) -> Path:
        p = Path(self.corpus_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
