#!/usr/bin/env python
# -*- coding: utf-8 -*-

from typing import Dict, List
from config import settings
from llm_provider import get_llm_provider


class QueryRewriter:
    def __init__(self):
        self.llm = get_llm_provider()

    def rewrite(self, query: str, current_topic: str = "") -> Dict:
        if not settings.enable_query_rewrite:
            return self._fallback(query, current_topic=current_topic)

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个名为“校知答”的高校校务 RAG 查询理解助手。"
                    "请把用户问题理解后，输出严格 JSON。"
                    "JSON字段必须包含："
                    "intent, topic, rewritten_queries, keywords, filters, out_of_scope。"
                    "rewritten_queries 最多 3 条，尽量改写成更适合检索的书面化问法。"
                    "filters 必须是对象，至少包含 doc_type 和 time_scope。"
                    "out_of_scope 必须是布尔值。"
                    "如果用户问题过于模糊，也要尽量猜出最可能的高校场景。"
                )
            },
            {
                "role": "user",
                "content": (
                    f"当前对话主题：{current_topic or '无'}\n"
                    f"用户问题：{query}"
                )
            }
        ]

        try:
            result = self.llm.structured_chat(messages, temperature=0.1, max_tokens=400)
            return self._normalize(query, result, current_topic=current_topic)
        except Exception as e:
            print(f"[WARN] query rewrite failed: {e}")
            return self._fallback(query, current_topic=current_topic)

    def _normalize(self, original_query: str, result: Dict, current_topic: str = "") -> Dict:
        intent = result.get("intent", "general_qa")
        topic = result.get("topic", current_topic or "一般校务问题")
        rewritten_queries = result.get("rewritten_queries", [])
        keywords = result.get("keywords", [])
        filters = result.get("filters", {})
        out_of_scope = result.get("out_of_scope", False)

        if not isinstance(rewritten_queries, list):
            rewritten_queries = []
        if not isinstance(keywords, list):
            keywords = []
        if not isinstance(filters, dict):
            filters = {"doc_type": "", "time_scope": ""}
        if not isinstance(out_of_scope, bool):
            out_of_scope = False
        if not isinstance(intent, str):
            intent = "general_qa"
        if not isinstance(topic, str):
            topic = current_topic or "一般校务问题"

        rewritten_queries = [q.strip() for q in rewritten_queries if isinstance(q, str) and q.strip()]
        keywords = [k.strip() for k in keywords if isinstance(k, str) and k.strip()]

        if original_query not in rewritten_queries:
            rewritten_queries.insert(0, original_query)

        rewritten_queries = rewritten_queries[:settings.query_rewrite_num]

        return {
            "intent": intent,
            "topic": topic,
            "rewritten_queries": rewritten_queries,
            "keywords": keywords,
            "filters": {
                "doc_type": str(filters.get("doc_type", "") or ""),
                "time_scope": str(filters.get("time_scope", "") or ""),
            },
            "out_of_scope": out_of_scope,
        }

    def _fallback(self, query: str, current_topic: str = "") -> Dict:
        return {
            "intent": "general_qa",
            "topic": current_topic or "一般校务问题",
            "rewritten_queries": [query],
            "keywords": [],
            "filters": {
                "doc_type": "",
                "time_scope": "",
            },
            "out_of_scope": False,
        }
