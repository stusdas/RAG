#!/usr/bin/env python
# -*- coding: utf-8 -*-

from abc import ABC, abstractmethod
from typing import List
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from config import settings


class BaseEmbeddingProvider(ABC):
    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        raise NotImplementedError


class LocalSentenceTransformerEmbedding(BaseEmbeddingProvider):
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> List[float]:
        vector = self.model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vector.tolist()


class OpenAICompatibleEmbeddingProvider(BaseEmbeddingProvider):
    def __init__(self, api_key: str, base_url: str, model: str):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def embed_query(self, text: str) -> List[float]:
        response = self.client.embeddings.create(
            model=self.model,
            input=[text],
        )
        return response.data[0].embedding


def get_embedding_provider() -> BaseEmbeddingProvider:
    provider = settings.embedding_provider.lower().strip()

    if provider == "local_bge":
        return LocalSentenceTransformerEmbedding(settings.embedding_model_name)

    if provider == "openai_compatible":
        if not settings.embedding_api_key or not settings.embedding_base_url:
            raise ValueError("使用 openai_compatible embedding 时，必须配置 EMBEDDING_API_KEY 和 EMBEDDING_BASE_URL")
        return OpenAICompatibleEmbeddingProvider(
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
            model=settings.embedding_model,
        )

    return LocalSentenceTransformerEmbedding(settings.embedding_model_name)
