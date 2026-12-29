"""演示模式：不调用大模型，用词典规则完成同样的分析步骤。

目的不是替代线上模型效果，而是让面试官在没有 API Key 时也能看到：
清洗 -> 情感 -> 观点 -> 方面级分析 -> 报告 -> 知识库问答 的完整链路。
"""

from __future__ import annotations

import re
from collections import Counter

from review_insight.models import (
    AnalysisReport,
    AspectName,
    AspectSentiment,
    OpinionExtraction,
    ReviewItem,
    SentimentLabel,
    SentimentResult,
)

POSITIVE_WORDS = [
    "好", "满意", "推荐", "喜欢", "不错", "惊喜", "值得", "很快", "迅速", "清晰",
    "舒服", "舒适", "稳定", "精致", "划算", "便宜", "给力", "耐心", "专业", "完美",
    "超出预期", "回购", "五星", "好评", "安静", "降噪好", "保温好", "物流快",
]
NEGATIVE_WORDS = [
    "差", "失望", "糟糕", "坏", "破", "慢", "贵", "吵", "漏", "异味", "退货",
    "投诉", "敷衍", "不理", "虚假", "不值", "后悔", "难用", "卡顿", "掉漆",
    "破损", "延迟", "态度差", "不推荐", "垃圾", "坑", "一般般", "无语",
]
NEGATIONS = ["不", "没", "无", "非", "别"]

ASPECT_KEYWORDS: dict[AspectName, list[str]] = {
    AspectName.PRODUCT: [
        "质量", "做工", "音质", "降噪", "续航", "佩戴", "外观", "材质", "保温",
        "密封", "手感", "功能", "耳机", "杯子", "商品", "产品", "效果", "味道",
    ],
    AspectName.LOGISTICS: [
        "物流", "快递", "发货", "配送", "包装", "到货", "运输", "派送", "签收", "次日达",
    ],
    AspectName.PRICE: [
        "价格", "贵", "便宜", "划算", "优惠", "折扣", "性价比", "活动", "降价", "价钱", "值",
    ],
    AspectName.AFTER_SALES: [
        "售后", "退货", "换货", "退款", "保修", "维修", "发票", "七天", "无理由",
    ],
    AspectName.SERVICE: [
        "客服", "服务", "态度", "回复", "解答", "耐心", "店家", "商家",
    ],
}


def _count_hits(text: str, words: list[str]) -> int:
    hits = 0
    for word in words:
        start = 0
        while True:
            idx = text.find(word, start)
            if idx < 0:
                break
            prefix = text[max(0, idx - 1) : idx]
            if prefix in NEGATIONS and word in POSITIVE_WORDS:
                hits -= 1
            else:
                hits += 1
            start = idx + len(word)
    return hits


def classify_sentiment(review: ReviewItem) -> SentimentResult:
    text = review.content
    pos = _count_hits(text, POSITIVE_WORDS)
    neg = _count_hits(text, NEGATIVE_WORDS)
    if review.rating is not None:
        if review.rating >= 4:
            pos += 1
        elif review.rating <= 2:
            neg += 1

    if pos - neg >= 1:
        label = SentimentLabel.POSITIVE
        score = min(0.95, 0.55 + 0.1 * (pos - neg))
        reason = "评论中正面表述更明显"
    elif neg - pos >= 1:
        label = SentimentLabel.NEGATIVE
        score = min(0.95, 0.55 + 0.1 * (neg - pos))
        reason = "评论中负面表述更明显"
    else:
        label = SentimentLabel.NEUTRAL
        score = 0.55
        reason = "正负线索接近，或缺少明确态度词"
    return SentimentResult(review_id=review.review_id, label=label, score=round(score, 2), reason=reason)


def classify_batch(reviews: list[ReviewItem]) -> list[SentimentResult]:
    return [classify_sentiment(review) for review in reviews]


def _split_clauses(text: str) -> list[str]:
    parts = re.split(r"[。！？!?；;\n]", text)
    return [part.strip(" ，,") for part in parts if len(part.strip()) >= 4]


def extract_opinions(reviews: list[ReviewItem], sentiments: list[SentimentResult]) -> OpinionExtraction:
    label_map = {item.review_id: item.label for item in sentiments}
    pros: list[str] = []
    cons: list[str] = []
    opinion_counter: Counter[str] = Counter()

    for review in reviews:
        label = label_map.get(review.review_id, SentimentLabel.NEUTRAL)
        for clause in _split_clauses(review.content):
            opinion_counter[clause] += 1
            if label == SentimentLabel.POSITIVE and clause not in pros:
                pros.append(clause)
            elif label == SentimentLabel.NEGATIVE and clause not in cons:
                cons.append(clause)

    core = [text for text, _ in opinion_counter.most_common(6)]
    if not core:
        core = ["本批评论较短，暂未抽出稳定观点"]
    if not pros:
        pros = ["暂未抽出明确优点，可补充更多正面评论后再看"]
    if not cons:
        cons = ["暂未抽出明确缺点，可补充更多负面评论后再看"]
    return OpinionExtraction(core_opinions=core[:6], pros=pros[:6], cons=cons[:6])


def _aspect_label(text: str) -> SentimentLabel:
    pos = _count_hits(text, POSITIVE_WORDS)
    neg = _count_hits(text, NEGATIVE_WORDS)
    if pos > neg:
        return SentimentLabel.POSITIVE
    if neg > pos:
        return SentimentLabel.NEGATIVE
    return SentimentLabel.NEUTRAL


def analyze_aspects(reviews: list[ReviewItem]) -> list[AspectSentiment]:
    buckets: dict[AspectName, dict[str, list[str]]] = {
        aspect: {"正面": [], "负面": [], "中性": []} for aspect in AspectName
    }
    for review in reviews:
        for aspect, keywords in ASPECT_KEYWORDS.items():
            if any(keyword in review.content for keyword in keywords):
                label = _aspect_label(review.content)
                buckets[aspect][label.value].append(f"{review.product}｜{review.content}")

    results: list[AspectSentiment] = []
    for aspect in AspectName:
        pos = buckets[aspect]["正面"]
        neg = buckets[aspect]["负面"]
        neu = buckets[aspect]["中性"]
        mentioned = len(pos) + len(neg) + len(neu)
        if mentioned == 0:
            summary = f"本批评论几乎没有直接谈到{aspect.value}。"
        elif len(neg) > len(pos):
            summary = f"{aspect.value}相关反馈偏负面，建议优先排查高频抱怨。"
        elif len(pos) > len(neg):
            summary = f"{aspect.value}相关反馈偏正面，可作为对外沟通的支撑点。"
        else:
            summary = f"{aspect.value}评价分化，需要结合具体商品再看。"
        evidence = (neg + pos + neu)[:3]
        results.append(
            AspectSentiment(
                aspect=aspect,
                mentioned=mentioned,
                positive=len(pos),
                negative=len(neg),
                neutral=len(neu),
                summary=summary,
                evidence=evidence,
            )
        )
    return results


def build_report(
    reviews: list[ReviewItem],
    sentiments: list[SentimentResult],
    opinions: OpinionExtraction,
    aspects: list[AspectSentiment],
) -> AnalysisReport:
    counts = Counter(item.label.value for item in sentiments)
    total = max(len(sentiments), 1)
    dist = {label.value: counts.get(label.value, 0) for label in SentimentLabel}
    pos_ratio = dist["正面"] / total
    neg_ratio = dist["负面"] / total
    products = sorted({review.product for review in reviews})

    if pos_ratio >= 0.6:
        overview = f"本批共 {len(reviews)} 条有效评论，整体偏正面（正面 {dist['正面']} 条）。"
    elif neg_ratio >= 0.4:
        overview = f"本批共 {len(reviews)} 条有效评论，负面声音需要重视（负面 {dist['负面']} 条）。"
    else:
        overview = f"本批共 {len(reviews)} 条有效评论，评价较为分化，建议按方面拆开看。"

    weak_aspects = [
        item.aspect.value
        for item in aspects
        if item.mentioned > 0 and item.negative > item.positive
    ]
    findings = [
        f"覆盖商品：{'、'.join(products)}。",
        f"情感分布：正面 {dist['正面']} / 中性 {dist['中性']} / 负面 {dist['负面']}。",
        f"核心观点示例：{opinions.core_opinions[0]}",
    ]
    if weak_aspects:
        findings.append("相对薄弱的方面：" + "、".join(weak_aspects) + "。")
    else:
        findings.append("各业务方面暂未出现明显一边倒的负面。")

    recommendations = [
        "把高频缺点同步给商品或售后同事，先处理可复现的问题。",
        "把稳定优点写进详情页和客服话术，避免只堆砌好评截图。",
        "对物流、价格、售后分开看，避免用整体好评率掩盖局部问题。",
    ]
    if weak_aspects:
        recommendations.insert(0, f"优先跟进：{'、'.join(weak_aspects)}。")

    lines = [
        f"# 商品评论洞察报告",
        "",
        overview,
        "",
        "## 情感分布",
        f"- 正面：{dist['正面']}",
        f"- 中性：{dist['中性']}",
        f"- 负面：{dist['负面']}",
        "",
        "## 核心观点",
        *[f"- {item}" for item in opinions.core_opinions],
        "",
        "## 产品优点",
        *[f"- {item}" for item in opinions.pros],
        "",
        "## 产品缺点",
        *[f"- {item}" for item in opinions.cons],
        "",
        "## 方面级情感",
    ]
    for item in aspects:
        lines.append(
            f"- {item.aspect.value}：提及 {item.mentioned}，"
            f"正 {item.positive} / 中 {item.neutral} / 负 {item.negative}。{item.summary}"
        )
    lines.extend(["", "## 建议", *[f"- {item}" for item in recommendations]])

    return AnalysisReport(
        title="商品评论洞察报告",
        overview=overview,
        sentiment_distribution=dist,
        key_findings=findings,
        recommendations=recommendations[:6],
        markdown="\n".join(lines),
    )


def answer_from_chunks(question: str, chunks: list[tuple[str, str, float]]) -> str:
    if not chunks:
        return "知识库里暂时没有检索到相关内容。可以先跑一遍评论分析，或换一种问法。"
    bullets = []
    for source, text, _score in chunks[:4]:
        snippet = text.replace("\n", " ")
        if len(snippet) > 120:
            snippet = snippet[:120] + "…"
        bullets.append(f"- [{source}] {snippet}")
    return (
        f"根据当前知识库检索结果，关于「{question}」可以参考：\n"
        + "\n".join(bullets)
        + "\n\n以上为演示模式的检索摘要，未调用大模型改写。"
    )
