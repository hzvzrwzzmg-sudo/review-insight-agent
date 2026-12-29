"""OpenAI 兼容的大模型调用。默认指向 DashScope 兼容模式，便于使用 Qwen。"""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from review_insight.config import Settings, get_settings
from review_insight.exceptions import LLMCallError


def build_chat_model(settings: Settings | None = None) -> ChatOpenAI:
    settings = settings or get_settings()
    if not settings.has_api_key:
        raise LLMCallError("未配置 API Key，无法进入在线模式")
    return ChatOpenAI(
        model=settings.model,
        api_key=settings.api_key,
        base_url=settings.base_url,
        temperature=0,
        timeout=60,
        max_retries=0,
    )
