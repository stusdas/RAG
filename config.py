#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv(".env")


@dataclass
class Settings:
    chat_provider: str = os.getenv("CHAT_PROVIDER", "deepseek")
    chat_api_key: str = os.getenv("CHAT_API_KEY", "")
    chat_base_url: str = os.getenv("CHAT_BASE_URL", "https://api.deepseek.com")
    chat_model: str = os.getenv("CHAT_MODEL", "deepseek-chat")

    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "local_bge")
    embedding_model_name: str = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-zh-v1.5")
    embedding_api_key: str = os.getenv("EMBEDDING_API_KEY", "")
    embedding_base_url: str = os.getenv("EMBEDDING_BASE_URL", "")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    rerank_provider: str = os.getenv("RERANK_PROVIDER", "local_cross_encoder")
    rerank_model_name: str = os.getenv("RERANK_MODEL_NAME", "BAAI/bge-reranker-base")
    rerank_top_k: int = int(os.getenv("RERANK_TOP_K", "5"))

    enable_query_rewrite: bool = os.getenv("ENABLE_QUERY_REWRITE", "true").lower() == "true"
    query_rewrite_num: int = int(os.getenv("QUERY_REWRITE_NUM", "3"))

    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "8"))
    fused_top_k: int = int(os.getenv("FUSED_TOP_K", "12"))

    official_source_keywords: list[str] = tuple(
        s.strip() for s in os.getenv(
            "OFFICIAL_SOURCE_KEYWORDS",
            "学生手册,培养方案,教务,奖学金,管理办法"
        ).split(",") if s.strip()
    )

    max_turns_memory: int = int(os.getenv("MAX_TURNS_MEMORY", "6"))

    cache_dir: str = os.getenv("CACHE_DIR", "cache")
    parent_collection: str = os.getenv("PARENT_COLLECTION", "parent_chunk")
    child_collection: str = os.getenv("CHILD_COLLECTION", "child_chunk")
    summary_collection: str = os.getenv("SUMMARY_COLLECTION", "summary")


settings = Settings()
