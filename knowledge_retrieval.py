#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import json
import numpy as np
from typing import List, Dict, Generator, Any

if sys.platform == "win32":
    os.environ["PYTHONIOENCODING"] = "utf-8"

from langchain_core.documents import Document

from config import settings
from llm_provider import get_llm_provider
from embedding_provider import get_embedding_provider
from retrieval_utils import (
    BM25Retriever,
    reciprocal_rank_fusion,
    format_citation,
    parse_source_filter_from_query,
    estimate_confidence,
)
from reranker import get_reranker
from query_rewriter import QueryRewriter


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
        similarities = np.dot(vectors_np, query_np)
        top_k_indices = np.argsort(similarities)[-k:][::-1]

        results = []
        for i in top_k_indices:
            results.append((self.documents[i], float(similarities[i])))
        return results

    def load(self):
        if os.path.exists(self.save_path):
            data = np.load(self.save_path)
            self.vectors = data["vectors"].tolist()
            docs_path = self.save_path.replace(".npz", ".json")
            if os.path.exists(docs_path):
                with open(docs_path, "r", encoding="utf-8") as f:
                    docs_data = json.load(f)
                    self.documents = [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in docs_data]
                print(f"[OK] Loaded {len(self.documents)} documents from {self.collection_name}")
                return True
        return False


def load_parent_cache() -> List[Dict]:
    cache_path = os.path.join(settings.cache_dir, "parent_docs.jsonl")
    if not os.path.exists(cache_path):
        print(f"[WARN] Parent cache not found: {cache_path}")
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
        self.reranker = get_reranker()
        self.query_rewriter = QueryRewriter()

        self.parent_cache = load_parent_cache()
        self.bm25_retriever = BM25Retriever(self.parent_cache) if self.parent_cache else None

        self.child_store = SimpleVectorStore(self.embedding_model, settings.child_collection)
        self.child_store.load()

        self.summary_store = SimpleVectorStore(self.embedding_model, settings.summary_collection)
        self.summary_store.load()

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
            new_doc = dict(doc)
            new_doc["_bm25_score"] = float(score)
            formatted.append(new_doc)
        return formatted

    def get_parent_documents_by_ids(self, doc_ids: List[str]) -> List[Dict]:
        if not doc_ids:
            return []
        doc_id_to_doc = {doc.get("doc_id"): doc for doc in self.parent_cache}
        return [doc_id_to_doc[doc_id] for doc_id in doc_ids if doc_id in doc_id_to_doc]

    def _multi_query_retrieve(self, query_bundle: Dict) -> List[Dict]:
        rewritten_queries = query_bundle.get("rewritten_queries", []) or []
        source_filter = query_bundle.get("source_filter", "") or ""
        if not source_filter:
            source_filter = parse_source_filter_from_query(rewritten_queries[0] if rewritten_queries else "")

        all_rank_lists = []
        all_seen_ids = set()

        for q in rewritten_queries:
            child_docs = self.vector_search(self.child_store, q, top_k=settings.retrieval_top_k)
            summary_docs = self.vector_search(self.summary_store, q, top_k=max(3, settings.retrieval_top_k // 2))
            sparse_docs = self.bm25_search(q, top_k=settings.retrieval_top_k, source_filter=source_filter)

            child_ids = [doc["doc_id"] for doc in child_docs if doc.get("doc_id")]
            summary_ids = [doc["doc_id"] for doc in summary_docs if doc.get("doc_id")]
            sparse_ids = [doc["doc_id"] for doc in sparse_docs if doc.get("doc_id")]

            if child_ids:
                all_rank_lists.append(child_ids)
            if summary_ids:
                all_rank_lists.append(summary_ids)
            if sparse_ids:
                all_rank_lists.append(sparse_ids)

            all_seen_ids.update(child_ids)
            all_seen_ids.update(summary_ids)
            all_seen_ids.update(sparse_ids)

        if not all_rank_lists:
            return []

        fused_ids = reciprocal_rank_fusion(all_rank_lists, k=60)
        fused_ids = fused_ids[:settings.fused_top_k]

        parent_docs = self.get_parent_documents_by_ids(fused_ids)
        reranked_docs = self.reranker.rerank(
            query=rewritten_queries[0] if rewritten_queries else "",
            docs=parent_docs,
            top_k=settings.rerank_top_k,
        )
        return reranked_docs

    def retrieve(self, query: str) -> Dict[str, Any]:
        query_bundle = self.query_rewriter.rewrite(query)
        docs = self._multi_query_retrieve(query_bundle)
        confidence = estimate_confidence(docs)

        return {
            "query_bundle": query_bundle,
            "docs": docs,
            "confidence": confidence,
        }

    def build_prompt(self, original_query: str, docs: List[Dict]) -> List[Dict[str, str]]:
        context_parts = []
        for i, doc in enumerate(docs):
            citation = format_citation(doc, i + 1)
            context_parts.append(f"{citation}\n{doc.get('page_content', '')}")

        context = "\n\n---\n\n".join(context_parts)

        system_prompt = """你是一个文档问答助手。
你只能根据提供的证据回答问题，不能自由脑补。
如果证据不够，请明确说：
“抱歉，当前知识库中没有足够证据回答这个问题。”
回答风格要求：
1. 用直接、易懂、少废话的中文；
2. 给出结论时，尽量在句末标上引用编号，例如 [1][2]；
3. 不要伪造政策、时间、流程、数字。"""

        user_prompt = f"""参考文档：
{context}

问题：
{original_query}

请根据上面的文档回答，并标注引用来源。"""

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def format_sources(self, docs: List[Dict]) -> str:
        lines = ["\n\n---\n证据来源："]
        for i, doc in enumerate(docs):
            lines.append(format_citation(doc, i + 1))
        return "\n".join(lines)

    def answer(self, query: str, stream: bool = True):
        retrieval_result = self.retrieve(query)
        docs = retrieval_result["docs"]
        confidence = retrieval_result["confidence"]

        if not docs:
            if stream:
                def empty_stream():
                    yield "抱歉，当前知识库中没有足够证据回答这个问题。"
                return empty_stream()
            else:
                return {
                    "answer": "抱歉，当前知识库中没有足够证据回答这个问题。",
                    "docs": [],
                    "confidence": {"score": 0.0, "level": "low", "reason": "没有检索到证据"},
                    "query_bundle": retrieval_result["query_bundle"],
                }

        messages = self.build_prompt(query, docs)

        if stream:
            def gen_stream():
                try:
                    for chunk in self.llm.stream_chat(messages, temperature=0.1, max_tokens=1200):
                        yield chunk
                except Exception as e:
                    yield f"\n[提示] LLM 调用失败: {e}\n"
                yield f"\n\n可信度：{confidence['level']}（score={confidence['score']}）"
                yield self.format_sources(docs)
            return gen_stream()
        else:
            answer = self.llm.chat(messages, temperature=0.1, max_tokens=1200)
            return {
                "answer": answer,
                "docs": docs,
                "confidence": confidence,
                "query_bundle": retrieval_result["query_bundle"],
            }


def main():
    print("=" * 60)
    print("Advanced Document QA RAG System")
    print("=" * 60)
    print("输入 'exit' 退出程序")

    rag = AdvancedRAGPipeline()

    while True:
        try:
            query = input("\n请输入问题: ").strip()
            if not query:
                continue
            if query.lower() == "exit":
                print("程序退出。")
                break

            print("\n回答: ", end="", flush=True)
            for chunk in rag.answer(query, stream=True):
                print(chunk, end="", flush=True)
            print()

        except KeyboardInterrupt:
            print("\n程序退出。")
            break
        except Exception as e:
            print(f"\n[ERROR] {e}")


if __name__ == "__main__":
    main()
