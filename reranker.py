#!/usr/bin/env python
# -*- coding: utf-8 -*-

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple
from sentence_transformers import CrossEncoder
from config import settings
from retrieval_utils import tokenize


class BaseReranker(ABC):
    @abstractmethod
    def rerank(self, query: str, docs: List[Dict], top_k: int = 5) -> List[Dict]:
        raise NotImplementedError


class LocalCrossEncoderReranker(BaseReranker):
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, docs: List[Dict], top_k: int = 5) -> List[Dict]:
        if not docs:
            return []
        pairs = [(query, doc.get("page_content", "")[:1500]) for doc in docs]
        scores = self.model.predict(pairs)

        scored_docs = []
        for doc, score in zip(docs, scores):
            doc = dict(doc)
            doc["_rerank_score"] = float(score)
            scored_docs.append(doc)

        scored_docs.sort(key=lambda x: x["_rerank_score"], reverse=True)
        return scored_docs[:top_k]


class SimpleRuleReranker(BaseReranker):
    def rerank(self, query: str, docs: List[Dict], top_k: int = 5) -> List[Dict]:
        query_tokens = set(tokenize(query))
        scored_docs: List[Tuple[Dict, float]] = []

        for doc in docs:
            text = doc.get("page_content", "")
            doc_tokens = set(tokenize(text))

            overlap = len(query_tokens & doc_tokens)
            exact_bonus = 1 if query.lower() in text.lower() else 0
            source_file = str(doc.get("metadata", {}).get("source_file", ""))
            source_bonus = 2 if any(tok in source_file.lower() for tok in query_tokens) else 0

            score = overlap * 2 + exact_bonus + source_bonus
            new_doc = dict(doc)
            new_doc["_rerank_score"] = float(score)
            scored_docs.append((new_doc, score))

        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in scored_docs[:top_k]]


def get_reranker() -> BaseReranker:
    provider = settings.rerank_provider.lower().strip()
    if provider == "local_cross_encoder":
        try:
            return LocalCrossEncoderReranker(settings.rerank_model_name)
        except Exception as e:
            print(f"[WARN] cross-encoder reranker load failed, fallback to simple reranker: {e}")
            return SimpleRuleReranker()
    return SimpleRuleReranker()
