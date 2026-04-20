#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import json
import uuid
import argparse
import numpy as np
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings
from document_loader import load_documents_from_folder
from llm_provider import get_llm_provider
from embedding_provider import get_embedding_provider


class SimpleVectorStore:
    def __init__(self, embedding_model, collection_name: str):
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self.vectors = []
        self.documents = []
        self.save_path = os.path.join(settings.cache_dir, f"{collection_name}.npz")

    def add_documents(self, docs: List[Document]):
        texts = [doc.page_content for doc in docs]
        vectors = self.embedding_model.embed_documents(texts)
        self.vectors.extend(vectors)
        self.documents.extend(docs)
        print(f"[OK] Added {len(docs)} documents to {self.collection_name}")

    def save(self):
        os.makedirs(settings.cache_dir, exist_ok=True)
        vectors_np = np.array(self.vectors)
        np.savez(self.save_path, vectors=vectors_np)

        docs_path = self.save_path.replace(".npz", ".json")
        with open(docs_path, "w", encoding="utf-8") as f:
            json.dump(
                [{"page_content": doc.page_content, "metadata": doc.metadata} for doc in self.documents],
                f,
                ensure_ascii=False,
                indent=2
            )
        print(f"[OK] Saved {self.collection_name} to {self.save_path}")


class KnowledgeBuilder:
    def __init__(self, document_folder: str):
        self.document_folder = document_folder
        self.embedding_model = get_embedding_provider()
        self.llm = get_llm_provider()

        os.makedirs(settings.cache_dir, exist_ok=True)
        self.parent_cache_path = os.path.join(settings.cache_dir, "parent_docs.jsonl")

    def load_and_split_documents(
        self,
        parent_chunk_size: int = 500,
        parent_chunk_overlap: int = 80
    ) -> List[Document]:
        docs = load_documents_from_folder(self.document_folder)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=parent_chunk_overlap,
            separators=["\n\n", "\n", "。", "；", "！", "？", "，", " ", ""],
        )
        split_docs = splitter.split_documents(docs)

        final_docs = []
        for doc in split_docs:
            doc_id = str(uuid.uuid4())
            metadata = doc.metadata or {}
            metadata["doc_id"] = doc_id
            doc.metadata = metadata
            final_docs.append(doc)

        return final_docs

    def write_parent_cache(self, docs: List[Document]):
        with open(self.parent_cache_path, "w", encoding="utf-8") as f:
            for doc in docs:
                record = {
                    "doc_id": doc.metadata.get("doc_id"),
                    "page_content": doc.page_content,
                    "metadata": doc.metadata,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def build_parent_collection(self, docs: List[Document]):
        store = SimpleVectorStore(self.embedding_model, settings.parent_collection)
        store.add_documents(docs)
        store.save()

    def build_child_collection(
        self,
        docs: List[Document],
        child_chunk_size: int = 220,
        child_chunk_overlap: int = 50
    ):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=child_chunk_overlap,
            separators=["\n\n", "\n", "。", "；", "！", "？", "，", " ", ""],
        )

        child_docs = []
        for doc in docs:
            sub_docs = splitter.split_documents([doc])
            for sub_doc in sub_docs:
                sub_doc.metadata = dict(doc.metadata)
            child_docs.extend(sub_docs)

        store = SimpleVectorStore(self.embedding_model, settings.child_collection)
        store.add_documents(child_docs)
        store.save()

    def summarize_one_doc(self, text: str) -> str:
        messages = [
            {
                "role": "system",
                "content": "你是一个文档摘要助手，请把输入内容压缩成不超过100字的摘要，保留关键信息。",
            },
            {
                "role": "user",
                "content": text[:3000],
            },
        ]
        try:
            return self.llm.chat(messages, temperature=0.1, max_tokens=200).strip()
        except Exception as e:
            print(f"[WARN] summary failed: {e}")
            return text[:100]

    def build_summary_collection(self, docs: List[Document]):
        summary_docs = []
        for doc in docs:
            summary_text = self.summarize_one_doc(doc.page_content)
            summary_docs.append(
                Document(
                    page_content=summary_text,
                    metadata=dict(doc.metadata),
                )
            )

        store = SimpleVectorStore(self.embedding_model, settings.summary_collection)
        store.add_documents(summary_docs)
        store.save()

    def build_all(self, with_summary: bool = True):
        print(f"[INFO] Loading documents from: {self.document_folder}")
        docs = self.load_and_split_documents()
        print(f"[INFO] Total parent chunks: {len(docs)}")

        print(f"[INFO] Writing parent cache to: {self.parent_cache_path}")
        self.write_parent_cache(docs)

        print(f"[INFO] Building parent collection...")
        self.build_parent_collection(docs)

        print(f"[INFO] Building child collection...")
        self.build_child_collection(docs)

        if with_summary:
            print(f"[INFO] Building summary collection...")
            self.build_summary_collection(docs)

        print("[DONE] All collections built successfully!")


def main():
    parser = argparse.ArgumentParser(description="Build knowledge base from documents.")
    parser.add_argument("--doc_folder", type=str, required=True, help="Path to document folder.")
    parser.add_argument("--with_summary", action="store_true", help="Whether to build summary collection.")
    args = parser.parse_args()

    builder = KnowledgeBuilder(document_folder=args.doc_folder)
    builder.build_all(with_summary=args.with_summary)


if __name__ == "__main__":
    main()
