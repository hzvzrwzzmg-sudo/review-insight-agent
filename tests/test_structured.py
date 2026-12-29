import pytest

from review_insight.exceptions import StructuredOutputError
from review_insight.models import SentimentBatch, SentimentLabel, SentimentResult
from review_insight.structured import parse_and_validate


def test_parse_valid_json():
    raw = """
    {"items":[{"review_id":"R001","label":"正面","score":0.9,"reason":"用户明确表示满意"}]}
    """
    batch = parse_and_validate(raw, SentimentBatch)
    assert batch.items[0].label == SentimentLabel.POSITIVE


def test_parse_markdown_fenced_json():
    raw = """```json
    {"items":[{"review_id":"R001","label":"负面","score":0.8,"reason":"出现质量问题"}]}
    ```"""
    batch = parse_and_validate(raw, SentimentBatch)
    assert batch.items[0].review_id == "R001"


def test_invalid_schema_raises():
    raw = '{"items":[{"review_id":"R001","label":"很好","score":1.2,"reason":""}]}'
    with pytest.raises(StructuredOutputError):
        parse_and_validate(raw, SentimentBatch)


def test_retry_then_success(monkeypatch):
    from review_insight import structured

    calls = {"n": 0}

    class FakeResp:
        def __init__(self, content: str) -> None:
            self.content = content

    class FakeLLM:
        def with_structured_output(self, *args, **kwargs):
            raise RuntimeError("function calling not supported")

        def invoke(self, _messages):
            calls["n"] += 1
            if calls["n"] == 1:
                return FakeResp("这不是 JSON")
            return FakeResp(
                '{"items":[{"review_id":"R001","label":"正面","score":0.88,"reason":"降噪好"}]}'
            )

    monkeypatch.setattr(structured, "build_chat_model", lambda settings=None: FakeLLM())
    result = structured.invoke_structured(
        system_prompt="sys",
        task="分类",
        payload=[{"review_id": "R001", "content": "降噪好"}],
        model=SentimentBatch,
        max_retries=3,
    )
    assert calls["n"] == 2
    assert isinstance(result.items[0], SentimentResult)
