#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import json
import numpy as np
from typing import List, Dict, Generator

# 确保 Windows 下使用 UTF-8 编码
if sys.platform == 'win32':
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    import io
    # 设置控制台代码页为 UTF-8
    os.system('chcp 65001 > nul 2>&1')
    # 重新包装 stdout/stderr
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace', line_buffering=True)

from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings

from config import settings
from llm_provider import get_llm_provider
from retrieval_utils import (
    BM25Retriever,
    reciprocal_rank_fusion,
    simple_rerank,
    format_citation,
    parse_source_filter_from_query,
)


def get_embedding_model():
    provider = settings.embedding_provider.lower().strip()

    if provider == "local_bge":
        return HuggingFaceEmbeddings(
            model_name=settings.embedding_model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


class SimpleVectorStore:
    def __init__(self, embedding_model, collection_name: str):
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self.vectors = []
        self.documents = []
        self.save_path = os.path.join(settings.cache_dir, f"{collection_name}.npz")

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        if not self.vectors:
            return []
        query_vector = self.embedding_model.embed_query(query)
        vectors_np = np.array(self.vectors)
        query_np = np.array(query_vector)
        similarities = np.dot(vectors_np, query_np)
        top_k_indices = np.argsort(similarities)[-k:][::-1]
        return [self.documents[i] for i in top_k_indices]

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


class RAGPipeline:
    def __init__(self):
        self.embedding_model = get_embedding_model()
        self.llm = get_llm_provider()
        self.parent_cache = load_parent_cache()
        self.bm25_retriever = BM25Retriever(self.parent_cache) if self.parent_cache else None

        self.child_store = SimpleVectorStore(self.embedding_model, settings.child_collection)
        self.child_store.load()

        self.summary_store = SimpleVectorStore(self.embedding_model, settings.summary_collection)
        self.summary_store.load()

    def vector_search(self, store: SimpleVectorStore, query: str, top_k: int = 5) -> List[str]:
        results = store.similarity_search(query, k=top_k)
        return [doc.metadata.get("doc_id") for doc in results if doc.metadata.get("doc_id")]

    def bm25_search(self, query: str, top_k: int = 8, source_filter: str = "") -> List[str]:
        if not self.bm25_retriever:
            return []

        results = self.bm25_retriever.search(query, top_k=top_k, source_filter=source_filter)
        return [doc.get("doc_id") for doc, _ in results if doc.get("doc_id")]

    def get_parent_documents_by_ids(self, doc_ids: List[str]) -> List[Dict]:
        if not doc_ids:
            return []

        doc_id_to_doc = {doc.get("doc_id"): doc for doc in self.parent_cache}
        return [doc_id_to_doc[doc_id] for doc_id in doc_ids if doc_id in doc_id_to_doc]

    def hybrid_retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        source_filter = parse_source_filter_from_query(query)

        child_ids = self.vector_search(self.child_store, query, top_k=top_k * 2)
        summary_ids = self.vector_search(self.summary_store, query, top_k=top_k * 2)
        bm25_ids = self.bm25_search(query, top_k=top_k * 2, source_filter=source_filter)

        all_rank_lists = []
        if child_ids:
            all_rank_lists.append(child_ids)
        if summary_ids:
            all_rank_lists.append(summary_ids)
        if bm25_ids:
            all_rank_lists.append(bm25_ids)

        if not all_rank_lists:
            return []

        fused_ids = reciprocal_rank_fusion(all_rank_lists, k=60)

        docs = self.get_parent_documents_by_ids(fused_ids[:top_k * 3])

        reranked_docs = simple_rerank(query, docs, top_k=top_k)

        return reranked_docs

    def build_prompt(self, query: str, docs: List[Dict]) -> List[Dict[str, str]]:
        context_parts = []
        for i, doc in enumerate(docs):
            citation = format_citation(doc, i + 1)
            context_parts.append(f"{citation}\n{doc.get('page_content', '')}")

        context = "\n\n---\n\n".join(context_parts)

        system_prompt = """你是一个文档问答助手，请仅根据提供的文档内容回答问题。
如果文档中没有相关信息，请回答"抱歉，本地知识库中暂无该问题相关的信息。"
回答时请标注引用来源，格式如：根据[1]所述..."""

        user_prompt = f"""参考文档：
{context}

问题：{query}

请根据以上文档回答问题，并在回答中标注引用来源。"""

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def format_sources(self, docs: List[Dict]) -> str:
        lines = ["\n\n---\n证据来源："]
        for i, doc in enumerate(docs):
            citation = format_citation(doc, i + 1)
            lines.append(citation)
        return "\n".join(lines)

    def chat(self, query: str, stream: bool = True) -> str:
        docs = self.hybrid_retrieve(query)

        if not docs:
            return "抱歉，本地知识库中暂无该问题相关的信息。"

        messages = self.build_prompt(query, docs)

        if stream:
            return self._stream_response(messages, docs)
        else:
            return self._sync_response(messages, docs)

    def _stream_response(self, messages: List[Dict], docs: List[Dict]) -> Generator[str, None, None]:
        try:
            for chunk in self.llm.stream_chat(messages, temperature=0.1, max_tokens=1024):
                yield chunk
        except Exception as e:
            yield f"\n[提示] LLM 调用失败: {e}\n\n以下是检索到的相关文档内容：\n\n"
            for i, doc in enumerate(docs):
                yield f"[{i+1}] {doc.get('page_content', '')[:300]}...\n\n"

        yield self.format_sources(docs)

    def _sync_response(self, messages: List[Dict], docs: List[Dict]) -> str:
        answer = self.llm.chat(messages, temperature=0.1, max_tokens=1024)
        return answer + self.format_sources(docs)


def main():
    print("=" * 50)
    print("Document QA RAG System")
    print("=" * 50)
    print("输入 'exit' 退出程序")
    print()

    rag = RAGPipeline()

    while True:
        try:
            query = input("\n请输入问题: ").strip()
            if not query:
                continue
            if query.lower() == "exit":
                print("程序退出。")
                break

            print("\n回答: ", end="", flush=True)
            for chunk in rag.chat(query, stream=True):
                print(chunk, end="", flush=True)
            print()

        except KeyboardInterrupt:
            print("\n程序退出。")
            break
        except Exception as e:
            print(f"\n[ERROR] {e}")


if __name__ == "__main__":
    main()
