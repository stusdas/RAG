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

    milvus_host: str = os.getenv("MILVUS_HOST", "127.0.0.1")
    milvus_port: str = os.getenv("MILVUS_PORT", "19530")

    cache_dir: str = os.getenv("CACHE_DIR", "cache")
    parent_collection: str = os.getenv("PARENT_COLLECTION", "parent_chunk")
    child_collection: str = os.getenv("CHILD_COLLECTION", "child_chunk")
    summary_collection: str = os.getenv("SUMMARY_COLLECTION", "summary")


settings = Settings()


def get_milvus_connection_args():
    return {
        "host": settings.milvus_host,
        "port": settings.milvus_port,
    }
