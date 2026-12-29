"""运行配置。全部来自环境变量，仓库中不保存任何密钥。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _first_non_empty(*values: str | None) -> str:
    for value in values:
        if value and value.strip():
            return value.strip()
    return ""


@dataclass(frozen=True)
class Settings:
    demo_mode_flag: bool
    api_key: str
    base_url: str
    model: str
    embedding_model: str
    structured_max_retries: int
    chroma_dir: Path
    data_dir: Path
    sample_reviews_path: Path
    business_knowledge_path: Path

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    @property
    def demo_mode(self) -> bool:
        """显式打开演示模式，或没有可用 Key 时，自动走本地演示链路。"""
        return self.demo_mode_flag or not self.has_api_key

    @property
    def mode_label(self) -> str:
        return "演示模式（本地规则，无需 API Key）" if self.demo_mode else f"在线模式（{self.model}）"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    data_dir = ROOT_DIR / "data"
    chroma_dir = Path(os.getenv("CHROMA_DIR", str(ROOT_DIR / ".chroma")))
    if not chroma_dir.is_absolute():
        chroma_dir = ROOT_DIR / chroma_dir

    retries = int(os.getenv("STRUCTURED_MAX_RETRIES", "3"))
    return Settings(
        demo_mode_flag=_as_bool(os.getenv("DEMO_MODE"), default=False),
        api_key=_first_non_empty(
            os.getenv("OPENAI_API_KEY"),
            os.getenv("DASHSCOPE_API_KEY"),
        ),
        base_url=os.getenv(
            "OPENAI_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ).strip(),
        model=os.getenv("OPENAI_MODEL", "qwen-plus").strip() or "qwen-plus",
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-v3").strip(),
        structured_max_retries=max(1, retries),
        chroma_dir=chroma_dir,
        data_dir=data_dir,
        sample_reviews_path=data_dir / "sample_reviews.csv",
        business_knowledge_path=data_dir / "business_knowledge.md",
    )


def reload_settings() -> Settings:
    get_settings.cache_clear()
    return get_settings()
