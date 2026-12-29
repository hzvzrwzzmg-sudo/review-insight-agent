"""命令行冒烟：演示模式跑通分析 + 问答。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("DEMO_MODE", "true")

from review_insight.config import reload_settings
from review_insight.pipeline import ask_knowledge_base, run_pipeline


def main() -> None:
    reload_settings()
    result = run_pipeline(use_sample=True)
    print(f"mode={result.mode}")
    print(f"clean={result.clean_count} dup={result.duplicate_removed} empty={result.empty_removed}")
    print(f"nodes={[event.node for event in result.events]}")
    print(f"kb={result.kb_chunk_count}")
    qa = ask_knowledge_base("耳机出现质量问题应该怎么走售后？")
    print(qa.answer[:300])
    assert result.clean_count > 0
    assert len(result.events) >= 7
    assert result.kb_chunk_count > 0
    print("SMOKE_OK")


if __name__ == "__main__":
    main()
