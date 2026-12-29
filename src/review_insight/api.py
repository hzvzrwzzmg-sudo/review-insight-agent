"""FastAPI 接口，方便用脚本或 Swagger 演示同一套能力。"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from review_insight import __version__
from review_insight.config import get_settings
from review_insight.pipeline import ask_knowledge_base, run_pipeline

app = FastAPI(
    title="商品评论洞察与知识库 Agent",
    description="个人展示项目：评论分析流水线 + RAG 问答。",
    version=__version__,
)


class AnalyzeRequest(BaseModel):
    text: str = ""
    use_sample: bool = False
    default_product: str = "未标注商品"


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    return {
        "status": "ok",
        "demo_mode": settings.demo_mode,
        "mode": settings.mode_label,
        "model": settings.model,
    }


@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> dict:
    try:
        result = run_pipeline(
            raw_text=req.text,
            use_sample=req.use_sample,
            default_product=req.default_product,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result.model_dump()


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    try:
        result = ask_knowledge_base(req.question)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result.model_dump()
