"""LangGraph 编排：每个分析步骤是一个节点，状态在节点之间传递。"""

from __future__ import annotations

import time
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from review_insight.cleaning import clean_and_dedupe, load_sample_reviews, parse_reviews_payload
from review_insight.config import get_settings
from review_insight.demo_engine import (
    analyze_aspects,
    build_report,
    classify_batch,
    extract_opinions,
)
from review_insight.exceptions import RetryableNodeError
from review_insight.knowledge import build_documents, get_knowledge_base
from review_insight.models import (
    AnalysisReport,
    AspectBatch,
    AspectSentiment,
    NodeEvent,
    OpinionExtraction,
    ReviewItem,
    SentimentBatch,
    SentimentResult,
)
from review_insight.prompts import ASPECT_SYSTEM, OPINION_SYSTEM, REPORT_SYSTEM, SENTIMENT_SYSTEM
from review_insight.structured import invoke_structured


class ReviewInsightState(TypedDict, total=False):
    raw_text: str
    use_sample: bool
    default_product: str
    raw_rows: list[dict[str, Any]]
    reviews: list[dict[str, Any]]
    sentiments: list[dict[str, Any]]
    opinions: dict[str, Any]
    aspects: list[dict[str, Any]]
    report: dict[str, Any]
    clean_stats: dict[str, int]
    events: list[dict[str, Any]]
    kb_chunk_count: int
    mode: str
    error: str


def _append_event(state: ReviewInsightState, event: NodeEvent) -> list[dict[str, Any]]:
    events = list(state.get("events") or [])
    events.append(event.model_dump())
    return events


def _run_node(
    state: ReviewInsightState,
    *,
    node: str,
    title: str,
    fn: Callable[[ReviewInsightState], dict[str, Any]],
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        updates = fn(state)
        duration_ms = int((time.perf_counter() - started) * 1000)
        event = NodeEvent(
            node=node,
            title=title,
            status="success",
            message=updates.pop("_message", f"{title}完成"),
            duration_ms=duration_ms,
        )
        updates["events"] = _append_event(state, event)
        return updates
    except Exception as exc:
        duration_ms = int((time.perf_counter() - started) * 1000)
        event = NodeEvent(
            node=node,
            title=title,
            status="failed",
            message=str(exc),
            duration_ms=duration_ms,
        )
        # 失败事件写入状态后再抛出，便于 UI 展示；重试成功后会再追加 success。
        state_events = _append_event(state, event)
        state["events"] = state_events
        raise


def ingest_node(state: ReviewInsightState) -> dict[str, Any]:
    def _inner(current: ReviewInsightState) -> dict[str, Any]:
        settings = get_settings()
        if current.get("use_sample"):
            rows = load_sample_reviews(settings.sample_reviews_path)
            message = f"已加载内置示例数据 {len(rows)} 条"
        else:
            rows = parse_reviews_payload(
                current.get("raw_text") or "",
                default_product=current.get("default_product") or "未标注商品",
            )
            message = f"已解析输入 {len(rows)} 条"
        if not rows:
            raise ValueError("没有读到任何评论，请粘贴文本、上传文件或使用示例数据")
        return {"raw_rows": rows, "_message": message, "mode": settings.mode_label}

    return _run_node(state, node="ingest", title="读取评论", fn=_inner)


def clean_node(state: ReviewInsightState) -> dict[str, Any]:
    def _inner(current: ReviewInsightState) -> dict[str, Any]:
        reviews, stats = clean_and_dedupe(current.get("raw_rows") or [])
        if not reviews:
            raise ValueError("清洗后没有有效评论")
        return {
            "reviews": [item.model_dump() for item in reviews],
            "clean_stats": stats,
            "_message": (
                f"有效 {stats['clean_count']} 条，"
                f"去空 {stats['empty_removed']} 条，去重 {stats['duplicate_removed']} 条"
            ),
        }

    return _run_node(state, node="clean_dedupe", title="清洗去重", fn=_inner)


def _reviews(state: ReviewInsightState) -> list[ReviewItem]:
    return [ReviewItem.model_validate(item) for item in state.get("reviews") or []]


def sentiment_node(state: ReviewInsightState) -> dict[str, Any]:
    def _inner(current: ReviewInsightState) -> dict[str, Any]:
        settings = get_settings()
        reviews = _reviews(current)
        if settings.demo_mode:
            items = classify_batch(reviews)
        else:
            payload = [item.model_dump() for item in reviews]
            batch = invoke_structured(
                system_prompt=SENTIMENT_SYSTEM,
                task="请为每条评论给出情感分类，review_id 必须与输入一致。",
                payload=payload,
                model=SentimentBatch,
            )
            items = batch.items
            known = {item.review_id for item in reviews}
            if {item.review_id for item in items} != known:
                raise RetryableNodeError("情感分类结果的 review_id 与输入不一致")
        return {
            "sentiments": [item.model_dump() for item in items],
            "_message": f"完成 {len(items)} 条情感分类",
        }

    return _run_node(state, node="sentiment_classify", title="情感分类", fn=_inner)


def opinion_node(state: ReviewInsightState) -> dict[str, Any]:
    def _inner(current: ReviewInsightState) -> dict[str, Any]:
        settings = get_settings()
        reviews = _reviews(current)
        sentiments = [SentimentResult.model_validate(item) for item in current.get("sentiments") or []]
        if settings.demo_mode:
            opinions = extract_opinions(reviews, sentiments)
        else:
            opinions = invoke_structured(
                system_prompt=OPINION_SYSTEM,
                task="请提取核心观点、产品优点和产品缺点。",
                payload={
                    "reviews": [item.model_dump() for item in reviews],
                    "sentiments": [item.model_dump() for item in sentiments],
                },
                model=OpinionExtraction,
            )
        return {
            "opinions": opinions.model_dump(),
            "_message": f"抽出观点 {len(opinions.core_opinions)} 条",
        }

    return _run_node(state, node="extract_opinions", title="观点与优缺点提取", fn=_inner)


def aspect_node(state: ReviewInsightState) -> dict[str, Any]:
    def _inner(current: ReviewInsightState) -> dict[str, Any]:
        settings = get_settings()
        reviews = _reviews(current)
        if settings.demo_mode:
            items = analyze_aspects(reviews)
        else:
            batch = invoke_structured(
                system_prompt=ASPECT_SYSTEM,
                task="请按商品、物流、价格、售后、服务五个方面做方面级情感分析。",
                payload={"reviews": [item.model_dump() for item in reviews]},
                model=AspectBatch,
            )
            items = batch.items
        return {
            "aspects": [item.model_dump() for item in items],
            "_message": f"完成 {len(items)} 个方面的情感分析",
        }

    return _run_node(state, node="aspect_sentiment", title="方面级情感分析", fn=_inner)


def report_node(state: ReviewInsightState) -> dict[str, Any]:
    def _inner(current: ReviewInsightState) -> dict[str, Any]:
        settings = get_settings()
        reviews = _reviews(current)
        sentiments = [SentimentResult.model_validate(item) for item in current.get("sentiments") or []]
        opinions = OpinionExtraction.model_validate(current.get("opinions") or {})
        aspects = [AspectSentiment.model_validate(item) for item in current.get("aspects") or []]
        if settings.demo_mode:
            report = build_report(reviews, sentiments, opinions, aspects)
        else:
            report = invoke_structured(
                system_prompt=REPORT_SYSTEM,
                task="请生成评论洞察报告。sentiment_distribution 必须与统计一致。",
                payload={
                    "reviews": [item.model_dump() for item in reviews],
                    "sentiments": [item.model_dump() for item in sentiments],
                    "opinions": opinions.model_dump(),
                    "aspects": [item.model_dump() for item in aspects],
                },
                model=AnalysisReport,
            )
        return {"report": report.model_dump(), "_message": "分析报告已生成"}

    return _run_node(state, node="generate_report", title="生成分析报告", fn=_inner)


def knowledge_node(state: ReviewInsightState) -> dict[str, Any]:
    def _inner(current: ReviewInsightState) -> dict[str, Any]:
        from review_insight.models import PipelineResult

        settings = get_settings()
        stats = current.get("clean_stats") or {}
        result = PipelineResult(
            mode=current.get("mode") or settings.mode_label,
            raw_count=stats.get("raw_count", 0),
            clean_count=stats.get("clean_count", 0),
            duplicate_removed=stats.get("duplicate_removed", 0),
            empty_removed=stats.get("empty_removed", 0),
            reviews=_reviews(current),
            sentiments=[SentimentResult.model_validate(item) for item in current.get("sentiments") or []],
            opinions=OpinionExtraction.model_validate(current.get("opinions") or {}),
            aspects=[AspectSentiment.model_validate(item) for item in current.get("aspects") or []],
            report=AnalysisReport.model_validate(current.get("report") or {}),
            events=[],
        )
        docs = build_documents(result, settings.business_knowledge_path)
        kb = get_knowledge_base()
        count = kb.rebuild(docs)
        return {
            "kb_chunk_count": count,
            "_message": f"知识库已写入 {count} 条片段（后端：{kb.backend}）",
        }

    return _run_node(state, node="build_knowledge", title="构建知识库", fn=_inner)


def _retry_on(exc: Exception) -> bool:
    if isinstance(exc, (RetryableNodeError, TimeoutError, ConnectionError)):
        return True
    name = type(exc).__name__.lower()
    return any(token in name for token in ("timeout", "rate", "api", "connect"))


RETRY = RetryPolicy(
    max_attempts=3,
    initial_interval=0.2,
    backoff_factor=2.0,
    jitter=False,
    retry_on=_retry_on,
)


def build_graph():
    builder = StateGraph(ReviewInsightState)
    builder.add_node("ingest", ingest_node)
    builder.add_node("clean_dedupe", clean_node)
    builder.add_node("sentiment_classify", sentiment_node, retry_policy=RETRY)
    builder.add_node("extract_opinions", opinion_node, retry_policy=RETRY)
    builder.add_node("aspect_sentiment", aspect_node, retry_policy=RETRY)
    builder.add_node("generate_report", report_node, retry_policy=RETRY)
    builder.add_node("build_knowledge", knowledge_node, retry_policy=RETRY)

    builder.add_edge(START, "ingest")
    builder.add_edge("ingest", "clean_dedupe")
    builder.add_edge("clean_dedupe", "sentiment_classify")
    builder.add_edge("sentiment_classify", "extract_opinions")
    builder.add_edge("extract_opinions", "aspect_sentiment")
    builder.add_edge("aspect_sentiment", "generate_report")
    builder.add_edge("generate_report", "build_knowledge")
    builder.add_edge("build_knowledge", END)
    return builder.compile()


GRAPH = None


def get_graph():
    global GRAPH
    if GRAPH is None:
        GRAPH = build_graph()
    return GRAPH
