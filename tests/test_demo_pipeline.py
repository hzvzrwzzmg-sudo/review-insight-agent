import os

import pytest

from review_insight.config import reload_settings
from review_insight.demo_engine import classify_sentiment
from review_insight.knowledge import reset_knowledge_base
from review_insight.models import ReviewItem, SentimentLabel
from review_insight.pipeline import ask_knowledge_base, run_pipeline


@pytest.fixture(autouse=True)
def _demo_env(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    reload_settings()
    reset_knowledge_base()
    yield
    reset_knowledge_base()
    reload_settings()


def test_rule_sentiment_positive_and_negative():
    pos = classify_sentiment(ReviewItem(review_id="1", content="降噪效果很好，值得推荐。", rating=5))
    neg = classify_sentiment(ReviewItem(review_id="2", content="左耳坏了，售后敷衍，很失望。", rating=1))
    assert pos.label == SentimentLabel.POSITIVE
    assert neg.label == SentimentLabel.NEGATIVE


def test_sample_pipeline_runs_all_nodes():
    result = run_pipeline(use_sample=True)
    node_names = [event.node for event in result.events if event.status == "success"]
    assert node_names == [
        "ingest",
        "clean_dedupe",
        "sentiment_classify",
        "extract_opinions",
        "aspect_sentiment",
        "generate_report",
        "build_knowledge",
    ]
    assert result.clean_count >= 40
    assert result.duplicate_removed >= 2
    assert result.empty_removed >= 1
    assert result.report.markdown
    assert result.kb_chunk_count > 0
    assert {item.aspect.value for item in result.aspects} == {"商品", "物流", "价格", "售后", "服务"}


def test_custom_paste_and_qa():
    text = "\n".join(
        [
            "物流很快，第二天就到了，包装完整。",
            "杯子漏水，质量差，准备退货。",
            "客服态度好，补发配件很快。",
            "价格有点贵，希望多做活动。",
        ]
    )
    result = run_pipeline(raw_text=text, default_product="轻氧保温杯 ThermoLite")
    assert result.clean_count == 4
    answer = ask_knowledge_base("保温杯漏水应该怎么处理？")
    assert answer.used_demo_mode is True
    assert answer.citations
    assert "漏水" in answer.answer or "售后" in answer.answer or "质量" in answer.answer
