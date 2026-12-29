"""评论清洗与去重。用 Pandas 做表格化处理，方便面试时对照讲解。"""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any

import pandas as pd

from review_insight.models import ReviewItem

WHITESPACE_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"[，。！？、；：,.!?;:\"'“”‘’（）()【】\[\]<>《》]+")


def normalize_text(text: str) -> str:
    text = text.replace("\u3000", " ").strip()
    text = WHITESPACE_RE.sub(" ", text)
    return text


def fingerprint(text: str) -> str:
    """去重指纹：忽略空白和常见标点，避免同一句话换个标点又进一次。"""
    compact = PUNCT_RE.sub("", normalize_text(text)).lower()
    return compact


def parse_reviews_payload(raw: str, default_product: str = "未标注商品") -> list[dict[str, Any]]:
    """支持三种输入：JSON 数组、CSV 文本、一行一条评论。"""
    text = raw.strip()
    if not text:
        return []

    if text.startswith("[") or text.startswith("{"):
        data = json.loads(text)
        if isinstance(data, dict):
            data = data.get("reviews") or data.get("items") or [data]
        rows: list[dict[str, Any]] = []
        for idx, item in enumerate(data, start=1):
            if isinstance(item, str):
                rows.append({"review_id": f"R{idx:03d}", "product": default_product, "content": item})
            elif isinstance(item, dict):
                rows.append(item)
        return rows

    sample = text.splitlines()[0]
    if "," in sample and any(key in sample.lower() for key in ("content", "评论", "review", "text")):
        reader = csv.DictReader(io.StringIO(text))
        return [dict(row) for row in reader]

    rows = []
    for idx, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if line:
            rows.append({"review_id": f"R{idx:03d}", "product": default_product, "content": line})
    return rows


def _pick(row: dict[str, Any], *keys: str, default: Any = "") -> Any:
    lowered = {str(k).strip().lower(): v for k, v in row.items()}
    for key in keys:
        if key.lower() in lowered and lowered[key.lower()] not in (None, ""):
            return lowered[key.lower()]
        if key in row and row[key] not in (None, ""):
            return row[key]
    return default


def load_sample_reviews(path) -> list[dict[str, Any]]:
    df = pd.read_csv(path)
    return df.to_dict(orient="records")


def clean_and_dedupe(rows: list[dict[str, Any]]) -> tuple[list[ReviewItem], dict[str, int]]:
    """清洗空评论、过短文本，并按内容指纹去重。"""
    stats = {"raw_count": len(rows), "empty_removed": 0, "duplicate_removed": 0, "invalid_removed": 0}
    if not rows:
        return [], stats

    records = []
    for idx, row in enumerate(rows, start=1):
        content = normalize_text(str(_pick(row, "content", "评论", "review", "text", "comment", default="")))
        product = normalize_text(str(_pick(row, "product", "商品", "sku", "item", default="未标注商品"))) or "未标注商品"
        review_id = str(_pick(row, "review_id", "id", "评论id", default=f"R{idx:03d}")).strip() or f"R{idx:03d}"
        rating_raw = _pick(row, "rating", "评分", "score", default=None)
        rating = None
        if rating_raw not in (None, ""):
            try:
                rating = int(float(rating_raw))
            except (TypeError, ValueError):
                rating = None
        records.append(
            {
                "review_id": review_id,
                "product": product,
                "content": content,
                "rating": rating,
            }
        )

    df = pd.DataFrame.from_records(records)
    before = len(df)
    df = df[df["content"].str.len() >= 4]
    stats["empty_removed"] = before - len(df)

    df["fingerprint"] = df["content"].map(fingerprint)
    before = len(df)
    df = df.drop_duplicates(subset=["fingerprint"], keep="first")
    stats["duplicate_removed"] = before - len(df)
    df = df.drop(columns=["fingerprint"]).reset_index(drop=True)

    reviews: list[ReviewItem] = []
    for record in df.to_dict(orient="records"):
        rating = record.get("rating")
        if rating is not None and not (1 <= int(rating) <= 5):
            rating = None
        try:
            reviews.append(
                ReviewItem(
                    review_id=str(record["review_id"]),
                    product=str(record["product"]),
                    content=str(record["content"]),
                    rating=int(rating) if rating is not None else None,
                )
            )
        except Exception:
            stats["invalid_removed"] += 1
    stats["clean_count"] = len(reviews)
    return reviews, stats
