"""对外入口：跑完整分析图，以及基于知识库的问答。"""

from __future__ import annotations

from review_insight.config import get_settings
from review_insight.demo_engine import answer_from_chunks
from review_insight.graph import get_graph
from review_insight.knowledge import get_knowledge_base
from review_insight.models import (
    AnalysisReport,
    AspectSentiment,
    NodeEvent,
    OpinionExtraction,
    PipelineResult,
    QAAnswer,
    RetrievedChunk,
    ReviewItem,
    SentimentResult,
)
from review_insight.prompts import QA_SYSTEM
from review_insight.structured import invoke_structured
from pydantic import BaseModel, Field


class QAModel(BaseModel):
    answer: str = Field(min_length=1)


def run_pipeline(
    *,
    raw_text: str = "",
    use_sample: bool = False,
    default_product: str = "未标注商品",
) -> PipelineResult:
    graph = get_graph()
    state = graph.invoke(
        {
            "raw_text": raw_text,
            "use_sample": use_sample,
            "default_product": default_product,
            "events": [],
        }
    )
    stats = state.get("clean_stats") or {}
    return PipelineResult(
        mode=state.get("mode") or get_settings().mode_label,
        raw_count=stats.get("raw_count", 0),
        clean_count=stats.get("clean_count", 0),
        duplicate_removed=stats.get("duplicate_removed", 0),
        empty_removed=stats.get("empty_removed", 0),
        reviews=[ReviewItem.model_validate(item) for item in state.get("reviews") or []],
        sentiments=[SentimentResult.model_validate(item) for item in state.get("sentiments") or []],
        opinions=OpinionExtraction.model_validate(state.get("opinions") or {}),
        aspects=[AspectSentiment.model_validate(item) for item in state.get("aspects") or []],
        report=AnalysisReport.model_validate(state.get("report") or {}),
        events=[NodeEvent.model_validate(item) for item in state.get("events") or []],
        kb_chunk_count=int(state.get("kb_chunk_count") or 0),
    )


def ask_knowledge_base(question: str, k: int = 5) -> QAAnswer:
    settings = get_settings()
    kb = get_knowledge_base()
    chunks = kb.search(question, k=k)
    if settings.demo_mode:
        answer = answer_from_chunks(
            question,
            [(item.source, item.text, item.score) for item in chunks],
        )
        return QAAnswer(question=question, answer=answer, citations=chunks, used_demo_mode=True)

    context = [
        {"source": item.source, "text": item.text, "score": item.score}
        for item in chunks
    ]
    result = invoke_structured(
        system_prompt=QA_SYSTEM,
        task=f"用户问题：{question}\n请根据检索资料作答。",
        payload={"retrieved": context},
        model=QAModel,
    )
    return QAAnswer(
        question=question,
        answer=result.answer,
        citations=chunks,
        used_demo_mode=False,
    )
