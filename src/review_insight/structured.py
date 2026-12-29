"""结构化输出：JSON Schema 约束 + Pydantic 校验 + 失败重试。

在线模式优先尝试 Function Calling / json_schema 结构化输出；
如果服务端不支持，再退回“把 Schema 写进 Prompt，本地解析 JSON”。
无论哪条路径，最终都要经过 Pydantic，不合格就带着错误原因重试。
"""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from review_insight.config import get_settings
from review_insight.exceptions import LLMCallError, StructuredOutputError
from review_insight.llm import build_chat_model
from review_insight.prompts import build_user_prompt

T = TypeVar("T", bound=BaseModel)
JSON_BLOCK_RE = re.compile(r"\{.*\}|\[.*\]", re.DOTALL)


def extract_json_text(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        match = JSON_BLOCK_RE.search(text)
        if not match:
            raise StructuredOutputError("模型输出中没有找到 JSON")
        return match.group(0)


def parse_and_validate(raw: str, model: type[T]) -> T:
    try:
        payload = json.loads(extract_json_text(raw))
        return model.model_validate(payload)
    except (json.JSONDecodeError, ValidationError, StructuredOutputError) as exc:
        raise StructuredOutputError(str(exc)) from exc


def invoke_structured(
    *,
    system_prompt: str,
    task: str,
    payload: Any,
    model: type[T],
    max_retries: int | None = None,
) -> T:
    settings = get_settings()
    retries = max_retries or settings.structured_max_retries
    llm = build_chat_model(settings)
    last_error = ""

    # 先尝试模型原生结构化能力（通常走 Function Calling / JSON Schema）。
    try:
        structured_llm = llm.with_structured_output(model, method="function_calling")
        result = structured_llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=build_user_prompt(task, payload, model)),
            ]
        )
        if isinstance(result, model):
            return result
        return model.model_validate(result)
    except Exception as exc:  # noqa: BLE001 - 兼容不同厂商对 function calling 的支持差异
        last_error = f"function_calling 不可用或校验失败：{exc}"

    for attempt in range(1, retries + 1):
        try:
            response = llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(
                        content=build_user_prompt(task, payload, model, repair_hint=last_error)
                    ),
                ]
            )
            content = response.content if isinstance(response.content, str) else str(response.content)
            return parse_and_validate(content, model)
        except StructuredOutputError as exc:
            last_error = str(exc)
            if attempt >= retries:
                raise
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            if attempt >= retries:
                raise LLMCallError(last_error) from exc
    raise StructuredOutputError(last_error or "结构化输出失败")
