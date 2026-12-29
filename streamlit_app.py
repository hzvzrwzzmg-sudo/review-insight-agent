"""Streamlit 演示界面：输入评论、查看节点过程、统计图表、报告和知识库问答。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from review_insight.config import get_settings
from review_insight.pipeline import ask_knowledge_base, run_pipeline

st.set_page_config(
    page_title="商品评论洞察与知识库 Agent",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.4rem; max-width: 1200px;}
      .hero {
        background: linear-gradient(135deg, #1D4ED8 0%, #0F766E 100%);
        color: white; padding: 1.3rem 1.5rem; border-radius: 16px; margin-bottom: 1rem;
      }
      .hero h1 {margin: 0 0 .4rem 0; font-size: 1.7rem;}
      .hero p {margin: 0; opacity: .92;}
      .node-ok {border-left: 4px solid #059669; padding: .4rem .8rem; background: #ECFDF5; margin-bottom: .4rem;}
      .node-fail {border-left: 4px solid #DC2626; padding: .4rem .8rem; background: #FEF2F2; margin-bottom: .4rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

settings = get_settings()

st.markdown(
    """
    <div class="hero">
      <h1>商品评论洞察与知识库 Agent</h1>
      <p>个人展示项目 · 清洗去重 · 情感与方面分析 · LangGraph 编排 · RAG 问答。示例评论均为模拟数据。</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("运行设置")
    st.info(settings.mode_label)
    st.caption("未配置 API Key 时自动进入演示模式，面试官无需密钥即可看完整流程。")
    st.markdown("**当前模型配置**")
    st.write(f"- Base URL：`{settings.base_url}`")
    st.write(f"- Model：`{settings.model}`")
    st.write(f"- 演示模式：`{settings.demo_mode}`")
    st.divider()
    st.markdown("**建议体验路径**")
    st.write("1. 选择「内置示例数据」")
    st.write("2. 点击「开始分析」")
    st.write("3. 查看节点过程、图表和报告")
    st.write("4. 在问答页提问，例如：耳机售后怎么处理？")

if "result" not in st.session_state:
    st.session_state.result = None
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []

tab_input, tab_flow, tab_stats, tab_report, tab_qa = st.tabs(
    ["1. 输入评论", "2. 节点过程", "3. 统计图表", "4. 分析报告", "5. 知识库问答"]
)

with tab_input:
    source = st.radio("评论来源", ["内置示例数据", "粘贴文本", "上传文件"], horizontal=True)
    default_product = st.text_input("粘贴文本时的默认商品名", value="未标注商品")
    raw_text = ""
    use_sample = source == "内置示例数据"

    if source == "内置示例数据":
        sample_df = pd.read_csv(settings.sample_reviews_path)
        st.caption("示例数据为项目内自编模拟评论，含少量重复和空行，用来展示清洗去重。")
        st.dataframe(sample_df, use_container_width=True, height=320)
    elif source == "粘贴文本":
        raw_text = st.text_area(
            "一行一条评论，或粘贴 CSV / JSON",
            height=240,
            placeholder="物流很快，包装完整。\n左耳没声音，售后一直不处理。",
        )
    else:
        uploaded = st.file_uploader("上传 CSV / TXT / JSON", type=["csv", "txt", "json"])
        if uploaded is not None:
            raw_text = uploaded.getvalue().decode("utf-8", errors="ignore")
            st.text_area("文件预览", raw_text[:2000], height=200)

    if st.button("开始分析", type="primary"):
        with st.spinner("LangGraph 正在按节点执行..."):
            try:
                st.session_state.result = run_pipeline(
                    raw_text=raw_text,
                    use_sample=use_sample,
                    default_product=default_product,
                )
                st.session_state.qa_history = []
                st.success("分析完成。请切换到后续页签查看节点过程、图表、报告和问答。")
            except Exception as exc:  # noqa: BLE001
                st.session_state.result = None
                st.error(f"分析失败：{exc}")

result = st.session_state.result

with tab_flow:
    if result is None:
        st.info("请先在「输入评论」页完成一次分析。")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("原始条数", result.raw_count)
        c2.metric("有效条数", result.clean_count)
        c3.metric("去重", result.duplicate_removed)
        c4.metric("知识库片段", result.kb_chunk_count)
        st.caption(result.mode)
        for event in result.events:
            css = "node-ok" if event.status == "success" else "node-fail"
            st.markdown(
                f"<div class='{css}'><b>{event.title}</b> · {event.status} · "
                f"{event.duration_ms} ms<br/>{event.message}</div>",
                unsafe_allow_html=True,
            )

with tab_stats:
    if result is None:
        st.info("请先完成分析。")
    else:
        left, right = st.columns(2)
        sent_df = pd.DataFrame(
            [{"情感": k, "数量": v} for k, v in result.sentiment_counts().items()]
        )
        fig_pie = px.pie(sent_df, names="情感", values="数量", title="整体情感分布", hole=0.45)
        left.plotly_chart(fig_pie, use_container_width=True)

        aspect_rows = []
        for item in result.aspects:
            aspect_rows.extend(
                [
                    {"方面": item.aspect.value, "情感": "正面", "数量": item.positive},
                    {"方面": item.aspect.value, "情感": "中性", "数量": item.neutral},
                    {"方面": item.aspect.value, "情感": "负面", "数量": item.negative},
                ]
            )
        aspect_df = pd.DataFrame(aspect_rows)
        fig_bar = px.bar(
            aspect_df,
            x="方面",
            y="数量",
            color="情感",
            barmode="group",
            title="方面级情感",
        )
        right.plotly_chart(fig_bar, use_container_width=True)

        st.subheader("评论明细")
        detail = pd.DataFrame(
            [
                {
                    "评论ID": review.review_id,
                    "商品": review.product,
                    "评分": review.rating,
                    "情感": sentiment.label.value,
                    "把握": sentiment.score,
                    "内容": review.content,
                }
                for review, sentiment in zip(result.reviews, result.sentiments)
            ]
        )
        st.dataframe(detail, use_container_width=True, height=360)

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("优点")
            for item in result.opinions.pros:
                st.write(f"- {item}")
        with col_b:
            st.subheader("缺点")
            for item in result.opinions.cons:
                st.write(f"- {item}")

with tab_report:
    if result is None:
        st.info("请先完成分析。")
    else:
        st.subheader(result.report.title)
        st.write(result.report.overview)
        st.markdown("**关键发现**")
        for item in result.report.key_findings:
            st.write(f"- {item}")
        st.markdown("**建议**")
        for item in result.report.recommendations:
            st.write(f"- {item}")
        with st.expander("完整 Markdown 报告", expanded=True):
            st.markdown(result.report.markdown)
        st.download_button(
            "下载报告 Markdown",
            data=result.report.markdown.encode("utf-8"),
            file_name="review_insight_report.md",
            mime="text/markdown",
        )

with tab_qa:
    if result is None:
        st.info("请先完成分析，系统会把报告、评论和业务知识写入知识库。")
    else:
        st.caption(f"当前知识库片段数：{result.kb_chunk_count}。可询问评论结论，也可询问演示用售后/物流规则。")
        question = st.text_input("针对这批评论提问", placeholder="例如：用户对物流最不满意的点是什么？耳机质量问题怎么走售后？")
        if st.button("提问") and question.strip():
            with st.spinner("正在检索知识库..."):
                try:
                    answer = ask_knowledge_base(question.strip())
                    st.session_state.qa_history.insert(0, answer)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"问答失败：{exc}")
        for item in st.session_state.qa_history:
            st.markdown(f"**问：{item.question}**")
            st.write(item.answer)
            with st.expander("检索依据"):
                for chunk in item.citations:
                    st.write(f"- `{chunk.source}` ({chunk.score}) {chunk.text}")
            st.divider()
