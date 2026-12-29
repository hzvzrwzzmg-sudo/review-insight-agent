"""Pydantic 模型：既做运行时校验，也能导出 JSON Schema 给大模型。"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class SentimentLabel(str, Enum):
    POSITIVE = "正面"
    NEGATIVE = "负面"
    NEUTRAL = "中性"


class AspectName(str, Enum):
    PRODUCT = "商品"
    LOGISTICS = "物流"
    PRICE = "价格"
    AFTER_SALES = "售后"
    SERVICE = "服务"


class ReviewItem(BaseModel):
    review_id: str
    product: str = "未标注商品"
    content: str
    rating: int | None = Field(default=None, ge=1, le=5)

    @field_validator("content")
    @classmethod
    def content_not_blank(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("评论内容不能为空")
        return text


class SentimentResult(BaseModel):
    review_id: str
    label: SentimentLabel
    score: float = Field(ge=0.0, le=1.0, description="对该标签的把握，0~1")
    reason: str = Field(min_length=1, max_length=200)


class SentimentBatch(BaseModel):
    items: list[SentimentResult]


class OpinionExtraction(BaseModel):
    core_opinions: list[str] = Field(min_length=1, max_length=8)
    pros: list[str] = Field(default_factory=list, max_length=8)
    cons: list[str] = Field(default_factory=list, max_length=8)


class AspectSentiment(BaseModel):
    aspect: AspectName
    mentioned: int = Field(ge=0)
    positive: int = Field(ge=0)
    negative: int = Field(ge=0)
    neutral: int = Field(ge=0)
    summary: str = Field(min_length=1, max_length=300)
    evidence: list[str] = Field(default_factory=list, max_length=5)


class AspectBatch(BaseModel):
    items: list[AspectSentiment]


class AnalysisReport(BaseModel):
    title: str
    overview: str
    sentiment_distribution: dict[str, int]
    key_findings: list[str] = Field(min_length=1, max_length=8)
    recommendations: list[str] = Field(min_length=1, max_length=8)
    markdown: str


class NodeEvent(BaseModel):
    node: str
    title: str
    status: Literal["running", "success", "retry", "failed"]
    message: str
    duration_ms: int = 0
    attempt: int = 1


class RetrievedChunk(BaseModel):
    chunk_id: str
    source: str
    text: str
    score: float


class QAAnswer(BaseModel):
    question: str
    answer: str
    citations: list[RetrievedChunk] = Field(default_factory=list)
    used_demo_mode: bool = True


class PipelineResult(BaseModel):
    mode: str
    raw_count: int
    clean_count: int
    duplicate_removed: int
    empty_removed: int
    reviews: list[ReviewItem]
    sentiments: list[SentimentResult]
    opinions: OpinionExtraction
    aspects: list[AspectSentiment]
    report: AnalysisReport
    events: list[NodeEvent]
    kb_chunk_count: int = 0

    def sentiment_counts(self) -> dict[str, int]:
        counts = {label.value: 0 for label in SentimentLabel}
        for item in self.sentiments:
            counts[item.label.value] += 1
        return counts


def json_schema_of(model: type[BaseModel]) -> dict[str, Any]:
    """导出 JSON Schema，写入 Prompt，约束模型按字段返回。"""
    return model.model_json_schema()
