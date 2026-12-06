"""Unified LLM factory supporting DeepSeek (OpenAI-compatible) and Google AI Studio (Gemini)."""

from __future__ import annotations

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from app.core.config import Settings, get_settings


def build_chat_model(
    *,
    settings: Settings | None = None,
    provider: str | None = None,
    temperature: float = 0.0,
    streaming: bool = True,
) -> BaseChatModel:
    cfg = settings or get_settings()
    chosen = (provider or cfg.llm_provider).lower()

    if chosen == "deepseek":
        if not cfg.deepseek_api_key or cfg.deepseek_api_key.startswith("your_"):
            raise ValueError("DEEPSEEK_API_KEY is not configured in .env")
        # Bypass broken Windows system proxy when calling domestic api.deepseek.com directly
        bypass_proxy = "api.deepseek.com" in cfg.deepseek_base_url
        http_client = httpx.Client(timeout=90.0, trust_env=not bypass_proxy)
        http_async_client = httpx.AsyncClient(timeout=90.0, trust_env=not bypass_proxy)
        return ChatOpenAI(
            model=cfg.deepseek_model,
            api_key=cfg.deepseek_api_key,
            base_url=cfg.deepseek_base_url,
            temperature=temperature,
            streaming=streaming,
            timeout=90,
            max_retries=5,
            http_client=http_client,
            http_async_client=http_async_client,
        )

    if chosen == "gemini":
        if not cfg.gemini_api_key or cfg.gemini_api_key.startswith("your_"):
            raise ValueError("GEMINI_API_KEY is not configured in .env")
        return ChatGoogleGenerativeAI(
            model=cfg.gemini_model,
            google_api_key=cfg.gemini_api_key,
            temperature=temperature,
            streaming=streaming,
            max_retries=5,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {chosen!r}. Expected 'deepseek' or 'gemini'.")
