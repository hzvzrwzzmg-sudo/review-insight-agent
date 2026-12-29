"""Capture README screenshots from the running Streamlit demo."""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("/workspace/docs/screenshots")
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://127.0.0.1:8501"


def shot(page, name: str) -> None:
    page.wait_for_timeout(800)
    page.screenshot(path=str(OUT / name), full_page=True)


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1100})
        page.goto(URL, wait_until="networkidle", timeout=60000)
        page.get_by_text("商品评论洞察与知识库 Agent").first.wait_for(timeout=30000)
        shot(page, "01_input.png")

        page.get_by_role("button", name="开始分析").click()
        page.get_by_text("分析完成").wait_for(timeout=60000)

        page.get_by_role("tab", name="2. 节点过程").click()
        page.get_by_text("构建知识库").wait_for(timeout=15000)
        shot(page, "02_pipeline.png")

        page.get_by_role("tab", name="3. 统计图表").click()
        page.get_by_text("整体情感分布").wait_for(timeout=15000)
        shot(page, "03_stats.png")

        page.get_by_role("tab", name="4. 分析报告").click()
        page.get_by_text("商品评论洞察报告").first.wait_for(timeout=15000)
        shot(page, "04_report.png")

        page.get_by_role("tab", name="5. 知识库问答").click()
        box = page.get_by_placeholder("例如：用户对物流最不满意的点是什么？耳机质量问题怎么走售后？")
        box.fill("耳机出现质量问题应该怎么走售后？")
        page.get_by_role("button", name="提问").click()
        page.get_by_text("问：耳机出现质量问题应该怎么走售后？").wait_for(timeout=20000)
        shot(page, "05_qa.png")

        browser.close()
        print("screenshots saved to", OUT)


if __name__ == "__main__":
    main()
