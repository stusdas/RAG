#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import json
import numpy as np
from typing import Any, Dict, List

if sys.platform == "win32":
    os.environ["PYTHONIOENCODING"] = "utf-8"

from langchain.schema import Document

from config import settings
from llm_provider import get_llm_provider
from embedding_provider import get_embedding_provider
from query_rewriter import QueryRewriter
from reranker import get_reranker
from retrieval_utils import (
    BM25Retriever,
    reciprocal_rank_fusion,
    format_citation,
    parse_source_filter_from_query,
)
from confidence import score_confidence, should_refuse
from conversation_memory import ConversationMemory


class SimpleVectorStore:
    def __init__(self, embedding_model, collection_name: str):
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self.vectors = []
        self.documents = []
        self.save_path = os.path.join(settings.cache_dir, f"{collection_name}.npz")

    def similarity_search_with_score(self, query: str, k: int = 5):
        if not self.vectors:
            return []
        query_vector = self.embedding_model.embed_query(query)
        vectors_np = np.array(self.vectors)
        query_np = np.array(query_vector)
        sims = np.dot(vectors_np, query_np)
        top_k_indices = np.argsort(sims)[-k:][::-1]

        results = []
        for i in top_k_indices:
            results.append((self.documents[i], float(sims[i])))
        return results

    def load(self):
        if not os.path.exists(self.save_path):
            return False

        data = np.load(self.save_path)
        self.vectors = data["vectors"].tolist()

        docs_path = self.save_path.replace(".npz", ".json")
        if os.path.exists(docs_path):
            with open(docs_path, "r", encoding="utf-8") as f:
                docs_data = json.load(f)
                self.documents = [
                    Document(page_content=d["page_content"], metadata=d["metadata"])
                    for d in docs_data
                ]
            print(f"[OK] Loaded {len(self.documents)} from {self.collection_name}")
            return True
        return False


def load_parent_cache() -> List[Dict]:
    cache_path = os.path.join(settings.cache_dir, "parent_docs.jsonl")
    if not os.path.exists(cache_path):
        return []

    docs = []
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


class AdvancedRAGPipeline:
    def __init__(self):
        self.embedding_model = get_embedding_provider()
        self.llm = get_llm_provider()
        self.query_rewriter = QueryRewriter()
        self.reranker = get_reranker()

        self.parent_cache = load_parent_cache()
        self.bm25_retriever = BM25Retriever(self.parent_cache) if self.parent_cache else None

        self.child_store = SimpleVectorStore(self.embedding_model, settings.child_collection)
        self.child_store.load()

        self.summary_store = SimpleVectorStore(self.embedding_model, settings.summary_collection)
        self.summary_store.load()

        self.memory = ConversationMemory()

    def vector_search(self, store: SimpleVectorStore, query: str, top_k: int = 5) -> List[Dict]:
        results = store.similarity_search_with_score(query, k=top_k)
        formatted = []
        for doc, score in results:
            formatted.append({
                "doc_id": doc.metadata.get("doc_id"),
                "page_content": doc.page_content,
                "metadata": doc.metadata,
                "_vector_score": float(score),
            })
        return formatted

    def bm25_search(self, query: str, top_k: int = 8, source_filter: str = "") -> List[Dict]:
        if not self.bm25_retriever:
            return []

        results = self.bm25_retriever.search(query, top_k=top_k, source_filter=source_filter)
        formatted = []
        for doc, score in results:
            item = dict(doc)
            item["_bm25_score"] = float(score)
            formatted.append(item)
        return formatted

    def get_parent_documents_by_ids(self, doc_ids: List[str]) -> List[Dict]:
        if not doc_ids:
            return []

        doc_map = {doc.get("doc_id"): doc for doc in self.parent_cache}
        return [doc_map[doc_id] for doc_id in doc_ids if doc_id in doc_map]

    def _multi_query_retrieve_stream(self, query_bundle: Dict):
        rewritten_queries = query_bundle.get("rewritten_queries", []) or []
        source_filter = parse_source_filter_from_query(rewritten_queries[0] if rewritten_queries else "")
        rank_lists = []
        retrieve_debug = []

        yield {"event": "retrieval_start", "message": f"开始多路检索，共 {len(rewritten_queries)} 条改写查询..."}

        for q in rewritten_queries:
            yield {"event": "retrieval_step", "message": f"正在召回：{q[:20]}..."}
            child_docs = self.vector_search(self.child_store, q, top_k=settings.retrieval_top_k)
            summary_docs = self.vector_search(self.summary_store, q, top_k=max(3, settings.retrieval_top_k // 2))
            sparse_docs = self.bm25_search(q, top_k=settings.retrieval_top_k, source_filter=source_filter)

            child_ids = [d["doc_id"] for d in child_docs if d.get("doc_id")]
            summary_ids = [d["doc_id"] for d in summary_docs if d.get("doc_id")]
            sparse_ids = [d["doc_id"] for d in sparse_docs if d.get("doc_id")]

            if child_ids:
                rank_lists.append(child_ids)
            if summary_ids:
                rank_lists.append(summary_ids)
            if sparse_ids:
                rank_lists.append(sparse_ids)

            retrieve_debug.append({
                "query": q,
                "child_hits": child_ids[:5],
                "summary_hits": summary_ids[:5],
                "bm25_hits": sparse_ids[:5],
            })

        if not rank_lists:
            yield {"event": "retrieval_done", "docs": [], "debug": retrieve_debug}
            return

        yield {"event": "rrf_start", "message": "正在进行 RRF 算法融合多路结果..."}
        fused_ids = reciprocal_rank_fusion(rank_lists, k=60)
        fused_ids = fused_ids[:settings.fused_top_k]

        parent_docs = self.get_parent_documents_by_ids(fused_ids)
        
        yield {"event": "rerank_start", "message": f"正在对 {len(parent_docs)} 条候选证据进行 Cross-Encoder 重排..."}
        reranked_docs = self.reranker.rerank(
            query=rewritten_queries[0] if rewritten_queries else "",
            docs=parent_docs,
            top_k=settings.rerank_top_k,
        )

        yield {"event": "retrieval_done", "docs": reranked_docs, "debug": retrieve_debug}

    def _multi_query_retrieve(self, query_bundle: Dict) -> Dict[str, Any]:
        # 为了兼容性，保留原同步方法，内部调用生成器
        gen = self._multi_query_retrieve_stream(query_bundle)
        last_res = {"docs": [], "debug": []}
        for step in gen:
            if step["event"] == "retrieval_done":
                last_res = {"docs": step["docs"], "debug": step["debug"]}
        return last_res

    def build_prompt(self, original_query: str, docs: List[Dict], confidence: Dict) -> List[Dict[str, str]]:
        context_parts = []
        for i, doc in enumerate(docs, start=1):
            citation = format_citation(doc, i)
            context_parts.append(f"{citation}\n{doc.get('page_content', '')}")

        context = "\n\n---\n\n".join(context_parts)
        memory_context = self.memory.summary_text()

        system_prompt = """你是一个名为“校知答”的高校校务专家助手。
你只能根据提供的证据回答问题，不能自由脑补。
如果证据不足，不要强行编造。
如果多个文件可能有版本差异，要提醒用户以最新正式文件为准。
回答要：
1. 专业、严谨、简洁；
2. 必须在关键结论后标注引用编号，例如 [1][2]；
3. 严格基于证据约束回答，若无证据则说明无法回答。"""

        user_prompt = f"""最近对话上下文：
{memory_context or '无'}

可信度参考：
{confidence}

参考证据：
{context}

用户问题：
{original_query}

请根据证据回答。"""

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def format_sources(self, docs: List[Dict]) -> str:
        lines = ["证据来源："]
        for i, doc in enumerate(docs, start=1):
            lines.append(format_citation(doc, i))
        return "\n".join(lines)

    def ask_stream(self, query: str):
        # 1. 查询改写
        yield {"event": "rewrite_start", "message": "正在通过 LLM 理解并改写查询意图..."}
        query_bundle = self.query_rewriter.rewrite(query, current_topic=self.memory.current_topic)
        yield {"event": "rewrite_done", "data": query_bundle}

        # 2. 多路检索与重排 (流式)
        retrieval_docs = []
        retrieval_debug = []
        for step in self._multi_query_retrieve_stream(query_bundle):
            if step["event"] == "retrieval_done":
                retrieval_docs = step["docs"]
                retrieval_debug = step["debug"]
            yield step

        # 3. 证据约束与可信度
        yield {"event": "confidence_start", "message": "正在对检索证据进行约束校验与可信度评分..."}
        confidence = score_confidence(retrieval_docs)
        refusal = should_refuse(query_bundle, retrieval_docs, confidence)
        yield {"event": "confidence_done", "confidence": confidence, "refusal": refusal}

        if refusal["refuse"]:
            answer = refusal["message"]
            self.memory.add_turn(
                user_query=query,
                answer=answer,
                topic=query_bundle.get("topic", ""),
                intent=query_bundle.get("intent", ""),
            )
            yield {
                "event": "final_result",
                "data": {
                    "answer": answer,
                    "docs": retrieval_docs,
                    "confidence": confidence,
                    "query_bundle": query_bundle,
                    "retrieval_debug": retrieval_debug,
                    "refused": True,
                }
            }
            return

        # 4. 回答生成
        yield {"event": "answer_start", "message": "证据约束通过，正在组织语言生成最终回答..."}
        messages = self.build_prompt(query, retrieval_docs, confidence)
        answer = self.llm.chat(messages, temperature=0.1, max_tokens=1200)

        if confidence.get("conflict", False):
            answer += "\n\n提示：当前检索到的文件可能存在版本差异，请以最新正式文件为准。"

        self.memory.add_turn(
            user_query=query,
            answer=answer,
            topic=query_bundle.get("topic", ""),
            intent=query_bundle.get("intent", ""),
        )

        yield {
            "event": "final_result",
            "data": {
                "answer": answer,
                "docs": retrieval_docs,
                "confidence": confidence,
                "query_bundle": query_bundle,
                "retrieval_debug": retrieval_debug,
                "refused": False,
            }
        }

    def ask(self, query: str) -> Dict[str, Any]:
        # 兼容旧代码
        gen = self.ask_stream(query)
        for step in gen:
            if step["event"] == "final_result":
                return step["data"]
        return {}


def main():
    print("=" * 60)
    print("Advanced Document QA RAG System")
    print("=" * 60)
    print("输入 exit 退出")

    rag = AdvancedRAGPipeline()

    while True:
        try:
            query = input("\n请输入问题: ").strip()
            if not query:
                continue
            if query.lower() == "exit":
                print("程序退出。")
                break

            result = rag.ask(query)
            print("\n回答：")
            print(result["answer"])
            print(f"\n可信度：{result['confidence']['level']}（score={result['confidence']['score']}）")
            print("\n" + rag.format_sources(result["docs"]))

        except KeyboardInterrupt:
            print("\n程序退出。")
            break
        except Exception as e:
            print(f"\n[ERROR] {e}")


if __name__ == "__main__":
    main()
