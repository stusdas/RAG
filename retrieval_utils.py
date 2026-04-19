#!/usr/bin/env python
# -*- coding: utf-8 -*-

import re
from typing import Dict, List, Tuple
import jieba
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> List[str]:
    if not text:
        return []
    text = text.lower()
    zh_tokens = [tok.strip() for tok in jieba.lcut(text) if tok.strip()]
    en_tokens = re.findall(r"[a-zA-Z0-9_]+", text)
    return zh_tokens + en_tokens


class BM25Retriever:
    def __init__(self, docs: List[Dict]):
        self.docs = docs
        self.corpus = [tokenize(doc.get("page_content", "")) for doc in docs]
        self.bm25 = BM25Okapi(self.corpus) if self.corpus else None

    def search(self, query: str, top_k: int = 8, source_filter: str = "") -> List[Tuple[Dict, float]]:
        if not self.bm25:
            return []

        tokenized_query = tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        scored_docs = []
        for i, score in enumerate(scores):
            doc = self.docs[i]
            if source_filter:
                source_name = str(doc.get("metadata", {}).get("source_file", ""))
                if source_filter.lower() not in source_name.lower():
                    continue
            scored_docs.append((doc, float(score)))

        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return scored_docs[:top_k]


def reciprocal_rank_fusion(rank_lists: List[List[str]], k: int = 60) -> List[str]:
    scores: Dict[str, float] = {}
    for rank_list in rank_lists:
        for rank, doc_id in enumerate(rank_list):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)

    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [doc_id for doc_id, _ in sorted_items]


def simple_rerank(query: str, docs: List[Dict], top_k: int = 5) -> List[Dict]:
    query_tokens = set(tokenize(query))
    scored = []

    for doc in docs:
        text = doc.get("page_content", "")
        doc_tokens = set(tokenize(text))
        overlap = len(query_tokens & doc_tokens)

        source_file = str(doc.get("metadata", {}).get("source_file", ""))
        source_bonus = 0
        if any(tok in source_file.lower() for tok in query_tokens):
            source_bonus += 2

        exact_bonus = 1 if query.lower() in text.lower() else 0
        score = overlap * 2 + source_bonus + exact_bonus

        scored.append((doc, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in scored[:top_k]]


def format_citation(doc: Dict, index: int) -> str:
    metadata = doc.get("metadata", {})
    source_file = metadata.get("source_file", "unknown")
    page_number = metadata.get("page_number", None)

    if page_number is None:
        return f"[{index}] {source_file}"
    return f"[{index}] {source_file} - 第 {page_number + 1} 页"


def parse_source_filter_from_query(query: str) -> str:
    patterns = [
        r"来源[:：]\s*([^\s]+)",
        r"文件[:：]\s*([^\s]+)",
        r"只查([^\s]+)",
    ]
    for pattern in patterns:
        m = re.search(pattern, query)
        if m:
            return m.group(1).strip()
    return ""
