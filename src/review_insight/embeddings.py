"""向量化。

演示模式使用本地哈希向量，不下载模型、不访问外网。
在线模式优先调用 OpenAI 兼容 Embedding；失败时回退本地向量。
生产环境可替换为 BGE（sentence-transformers）或独立向量服务。
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable

import numpy as np

from review_insight.config import Settings, get_settings

TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    chars = TOKEN_RE.findall(text.lower())
    grams = chars[:]
    grams.extend(a + b for a, b in zip(chars, chars[1:]))
    return grams or ["_empty_"]


class HashingEmbedder:
    """把文本映射到固定维度向量。效果弱于 BGE，但零依赖、可复现，适合演示。"""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = "local-hashing"

    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            idx = int(digest[:8], 16) % self.dim
            sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.astype(float).tolist()


class OpenAICompatEmbedder:
    def __init__(self, settings: Settings) -> None:
        from openai import OpenAI

        self.settings = settings
        self.client = OpenAI(api_key=settings.api_key, base_url=settings.base_url)
        self.name = settings.embedding_model or "text-embedding-v3"
        self._fallback = HashingEmbedder()

    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        payload = list(texts)
        if not payload:
            return []
        try:
            response = self.client.embeddings.create(model=self.name, input=payload)
            data = sorted(response.data, key=lambda item: item.index)
            return [list(item.embedding) for item in data]
        except Exception:
            return self._fallback.embed(payload)


def get_embedder(settings: Settings | None = None):
    settings = settings or get_settings()
    if settings.demo_mode or not settings.embedding_model:
        return HashingEmbedder()
    return OpenAICompatEmbedder(settings)


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
