"""Prompt 模板。把 JSON Schema 一并交给模型，减少自由发挥。"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from review_insight.models import json_schema_of


def schema_instruction(model: type[BaseModel]) -> str:
    schema = json.dumps(json_schema_of(model), ensure_ascii=False, indent=2)
    return (
        "请只输出一个 JSON 对象，不要 Markdown 代码块，不要解释。\n"
        "输出必须能通过下面的 JSON Schema 校验：\n"
        f"{schema}"
    )


SENTIMENT_SYSTEM = """你是电商评论分析助手。请判断每条评论的整体情感：正面、负面或中性。
评分只能作为参考，最终以评论内容为准。reason 用一句中文说明依据。"""

OPINION_SYSTEM = """你是电商评论分析助手。请从这批评论中提取：
1. 核心观点（用户反复提到的事实或态度）
2. 产品优点
3. 产品缺点
条目要具体，避免空话，不要编造评论里没有的信息。"""

ASPECT_SYSTEM = """你是电商评论分析助手。请按以下方面做方面级情感统计：
商品、物流、价格、售后、服务。
mentioned/positive/negative/neutral 必须是整数，且 positive+negative+neutral = mentioned。
evidence 摘录原评论短句。没有提及的方面 mentioned 填 0，summary 说明未提及。"""

REPORT_SYSTEM = """你是电商运营分析助手。请基于已给出的统计和抽取结果写一份中文报告。
不要编造未出现的销量、转化率或公司内部指标。建议要可执行。"""

QA_SYSTEM = """你是评论洞察知识库助手。只能根据检索到的资料回答。
如果资料不足，明确说不知道，不要编造。回答用中文，并点明依据来自哪类资料。"""


def build_user_prompt(task: str, payload: Any, model: type[BaseModel], repair_hint: str = "") -> str:
    body = json.dumps(payload, ensure_ascii=False, indent=2)
    extra = f"\n上次输出未通过校验，原因：{repair_hint}\n请按 Schema 重新输出完整 JSON。\n" if repair_hint else ""
    return f"{task}\n{extra}\n输入数据：\n{body}\n\n{schema_instruction(model)}"
