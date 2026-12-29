"""知识库：把分析结果和业务说明写入本地向量库，供问答检索。

当前默认 Chroma（本地文件，零运维）。
README 中说明了如何替换为 Milvus；关键词检索后续也可换成 Elasticsearch。
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from review_insight.config import Settings, get_settings
from review_insight.embeddings import cosine, get_embedder
from review_insight.models import PipelineResult, RetrievedChunk


def _chunk_id(source: str, text: str) -> str:
    digest = hashlib.md5(f"{source}|{text}".encode("utf-8")).hexdigest()[:12]
    return f"{source}-{digest}"


def split_markdown(text: str, source: str) -> list[dict[str, str]]:
    blocks: list[dict[str, str]] = []
    current_title = source
    buf: list[str] = []
    for line in text.splitlines():
        if line.startswith("#"):
            if buf:
                body = "\n".join(buf).strip()
                if body:
                    blocks.append({"source": current_title, "text": body})
            current_title = f"{source} / {line.lstrip('#').strip()}"
            buf = []
        else:
            buf.append(line)
    if buf:
        body = "\n".join(buf).strip()
        if body:
            blocks.append({"source": current_title, "text": body})
    return blocks or [{"source": source, "text": text.strip()}]


def build_documents(result: PipelineResult, knowledge_path: Path) -> list[dict[str, str]]:
    docs: list[dict[str, str]] = []
    for review, sentiment in zip(result.reviews, result.sentiments):
        docs.append(
            {
                "source": f"评论/{review.product}",
                "text": (
                    f"评论 {review.review_id}，商品 {review.product}，"
                    f"情感 {sentiment.label.value}。原文：{review.content}"
                ),
            }
        )
    docs.append({"source": "分析/核心观点", "text": "；".join(result.opinions.core_opinions)})
    docs.append({"source": "分析/优点", "text": "；".join(result.opinions.pros)})
    docs.append({"source": "分析/缺点", "text": "；".join(result.opinions.cons)})
    for aspect in result.aspects:
        docs.append(
            {
                "source": f"分析/方面/{aspect.aspect.value}",
                "text": (
                    f"{aspect.aspect.value}：提及{aspect.mentioned}，"
                    f"正面{aspect.positive}，中性{aspect.neutral}，负面{aspect.negative}。"
                    f"{aspect.summary} 证据：{' | '.join(aspect.evidence)}"
                ),
            }
        )
    docs.append({"source": "分析/报告", "text": result.report.markdown})
    if knowledge_path.exists():
        docs.extend(split_markdown(knowledge_path.read_text(encoding="utf-8"), "业务知识"))
    return docs


class InMemoryIndex:
    """Chroma 不可用时的兜底检索，保证演示链路不中断。"""

    def __init__(self) -> None:
        self.embedder = get_embedder()
        self.rows: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.rows = []

    def add(self, docs: list[dict[str, str]]) -> int:
        self.reset()
        vectors = self.embedder.embed([doc["text"] for doc in docs])
        for doc, vector in zip(docs, vectors):
            self.rows.append({**doc, "id": _chunk_id(doc["source"], doc["text"]), "vector": vector})
        return len(self.rows)

    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        if not self.rows:
            return []
        qv = self.embedder.embed([query])[0]
        scored = []
        for row in self.rows:
            vector_score = cosine(qv, row["vector"])
            keyword_score = _keyword_overlap(query, row["text"] + row["source"])
            scored.append((0.45 * vector_score + 0.55 * keyword_score, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedChunk(chunk_id=row["id"], source=row["source"], text=row["text"], score=round(score, 4))
            for score, row in scored[:k]
        ]


def _keyword_overlap(query: str, text: str) -> float:
    chars = [ch for ch in query if "\u4e00" <= ch <= "\u9fff"]
    grams = set(chars)
    grams.update(a + b for a, b in zip(chars, chars[1:]))
    if not grams:
        return 0.0
    hit = sum(1 for gram in grams if gram in text)
    return hit / len(grams)


class KnowledgeBase:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.embedder = get_embedder(self.settings)
        self._memory = InMemoryIndex()
        self._collection = None
        self._backend = "memory"
        self._init_chroma()

    def _init_chroma(self) -> None:
        try:
            import chromadb

            self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.settings.chroma_dir))
            self._collection = client.get_or_create_collection(
                name="review_insight",
                metadata={"hnsw:space": "cosine"},
            )
            self._backend = "chroma"
        except Exception:
            self._collection = None
            self._backend = "memory"

    @property
    def backend(self) -> str:
        return self._backend

    def rebuild(self, docs: list[dict[str, str]]) -> int:
        if not docs:
            return 0
        if self._collection is None:
            return self._memory.add(docs)

        try:
            existing = self._collection.get()
            ids = existing.get("ids") or []
            if ids:
                self._collection.delete(ids=ids)
            embeddings = self.embedder.embed([doc["text"] for doc in docs])
            self._collection.add(
                ids=[_chunk_id(doc["source"], doc["text"]) for doc in docs],
                documents=[doc["text"] for doc in docs],
                metadatas=[{"source": doc["source"]} for doc in docs],
                embeddings=embeddings,
            )
            # 同步一份内存索引，便于测试和无 Chroma 查询时对照
            self._memory.add(docs)
            return len(docs)
        except Exception:
            self._backend = "memory"
            self._collection = None
            return self._memory.add(docs)

    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        if self._collection is not None:
            try:
                query_vec = self.embedder.embed([query])[0]
                result = self._collection.query(query_embeddings=[query_vec], n_results=k)
                chunks: list[RetrievedChunk] = []
                ids = (result.get("ids") or [[]])[0]
                docs = (result.get("documents") or [[]])[0]
                metas = (result.get("metadatas") or [[]])[0]
                distances = (result.get("distances") or [[]])[0]
                for idx, chunk_id in enumerate(ids):
                    distance = distances[idx] if idx < len(distances) else 1.0
                    score = 1.0 - float(distance)
                    source = (metas[idx] or {}).get("source", "知识库") if idx < len(metas) else "知识库"
                    text = docs[idx] if idx < len(docs) else ""
                    # 关键词重合做轻量重排，弥补哈希向量语义能力有限的问题
                    score = 0.4 * score + 0.6 * _keyword_overlap(query, text + source)
                    chunks.append(
                        RetrievedChunk(
                            chunk_id=chunk_id,
                            source=source,
                            text=text,
                            score=round(score, 4),
                        )
                    )
                chunks.sort(key=lambda item: item.score, reverse=True)
                return chunks
            except Exception:
                pass
        return self._memory.search(query, k=k)


_KB: KnowledgeBase | None = None


def get_knowledge_base() -> KnowledgeBase:
    global _KB
    if _KB is None:
        _KB = KnowledgeBase()
    return _KB


def reset_knowledge_base() -> None:
    global _KB
    _KB = None
