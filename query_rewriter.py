#!/usr/bin/env python
# -*- coding: utf-8 -*-

from typing import Dict, List
from config import settings
from llm_provider import get_llm_provider


class QueryRewriter:
    def __init__(self):
        self.llm = get_llm_provider()

    def rewrite(self, query: str) -> Dict:
        if not settings.enable_query_rewrite:
            return self._fallback(query)

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个RAG检索改写助手。"
                    "你的任务是把用户问题改写成更适合检索的形式。"
                    "请返回严格 JSON，对应字段包括："
                    "intent, rewritten_queries, keywords, source_filter。"
                    "rewritten_queries 最多 3 个，必须简洁直接。"
                    "如果看不出来特定文件来源，source_filter 置空字符串。"
                )
            },
            {
                "role": "user",
                "content": f"用户问题：{query}"
            }
        ]

        try:
            result = self.llm.structured_chat(messages, temperature=0.1, max_tokens=300)
            return self._normalize(query, result)
        except Exception as e:
            print(f"[WARN] query rewrite failed: {e}")
            return self._fallback(query)

    def _normalize(self, original_query: str, result: Dict) -> Dict:
        rewritten_queries = result.get("rewritten_queries", [])
        keywords = result.get("keywords", [])
        source_filter = result.get("source_filter", "")
        intent = result.get("intent", "general_qa")

        if not isinstance(rewritten_queries, list):
            rewritten_queries = []
        if not isinstance(keywords, list):
            keywords = []
        if not isinstance(source_filter, str):
            source_filter = ""
        if not isinstance(intent, str):
            intent = "general_qa"

        rewritten_queries = [q.strip() for q in rewritten_queries if isinstance(q, str) and q.strip()]
        keywords = [k.strip() for k in keywords if isinstance(k, str) and k.strip()]

        if original_query not in rewritten_queries:
            rewritten_queries.insert(0, original_query)

        rewritten_queries = rewritten_queries[:settings.query_rewrite_num]

        return {
            "intent": intent,
            "rewritten_queries": rewritten_queries,
            "keywords": keywords,
            "source_filter": source_filter,
        }

    def _fallback(self, query: str) -> Dict:
        return {
            "intent": "general_qa",
            "rewritten_queries": [query],
            "keywords": [],
            "source_filter": "",
        }
