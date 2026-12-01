"""
B04: RAG 检索增强生成
知识库: 电池安全国标 + 充电安全指南
切片 → 检索 Top-K → 返回 citation
"""
import os
import re
import math
from datetime import datetime, timezone, timedelta

KNOWLEDGE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge")
CST = timezone(timedelta(hours=8))


def _load_chunks():
    """加载知识库并切片"""
    chunks = []
    files = [
        ("gb43854.md", "GB 43854-2024 锂离子蓄电池安全技术规范"),
        ("gb17761.md", "GB 17761-2024 电动自行车安全技术规范"),
        ("charging_safety.md", "电动自行车充电安全实用指南"),
        ("battery_specs.md", "48V 13S5P 锂离子电池技术参数"),
    ]
    for fname, source_title in files:
        fpath = os.path.join(KNOWLEDGE_DIR, fname)
        if not os.path.exists(fpath):
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            content = f.read()
        # 按段落切片
        paragraphs = re.split(r"\n\s*\n", content)
        for i, para in enumerate(paragraphs):
            para = para.strip()
            if len(para) < 20:
                continue
            chunks.append({
                "chunk_id": f"{fname[:6]}-{i:03d}",
                "source": source_title,
                "source_file": fname,
                "section": _extract_section(para),
                "content": para,
            })
    return chunks


def _extract_section(text):
    """提取段落标题"""
    for line in text.split("\n"):
        line = line.strip()
        if line.startswith("#") and len(line) > 2:
            return line.lstrip("# ").strip()
    return "正文"


def _simple_embed(text):
    """简易文本向量化 (词频 + 字符 n-gram)"""
    text = text.lower()
    # 中文 bigram + 英文词
    features = {}
    for i in range(len(text) - 1):
        bg = text[i:i+2]
        features[bg] = features.get(bg, 0) + 1
    words = re.findall(r"[a-z]+", text)
    for w in words:
        features[w] = features.get(w, 0) + 1
    return features


def _cosine_sim(a, b):
    """余弦相似度"""
    keys = set(a.keys()) | set(b.keys())
    dot = sum(a.get(k, 0) * b.get(k, 0) for k in keys)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0
    return dot / (na * nb)


def search_knowledge(query: str, top_k: int = 5):
    """
    检索知识库, 返回 Top-K 片段 + citation
    """
    chunks = _load_chunks()
    query_vec = _simple_embed(query)

    scored = []
    for chunk in chunks:
        chunk_vec = _simple_embed(chunk["content"])
        sim = _cosine_sim(query_vec, chunk_vec)
        scored.append((sim, chunk))

    scored.sort(key=lambda x: -x[0])
    top = scored[:top_k]

    results = []
    for sim, chunk in top:
        if sim < 0.01:
            continue
        results.append({
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "source_file": chunk["source_file"],
            "section": chunk["section"],
            "content": chunk["content"][:300],
            "similarity": round(sim, 4),
            "citation": f"[{chunk['source']}] {chunk['section']}",
        })

    return {
        "status": "ok" if results else "no_source",
        "query": query,
        "top_k": len(results),
        "results": results,
        "retrieved_at": datetime.now(CST).isoformat(),
    }
