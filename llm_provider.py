#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
import sys
import os
from abc import ABC, abstractmethod
from typing import Dict, List, Generator, Optional
from openai import OpenAI
from config import settings

# 确保 Windows 下使用 UTF-8 编码
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')


class LLMProvider(ABC):
    @abstractmethod
    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.1, max_tokens: int = 1024) -> str:
        raise NotImplementedError

    @abstractmethod
    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1024
    ) -> Generator[str, None, None]:
        raise NotImplementedError

    @abstractmethod
    def structured_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1024
    ) -> Dict:
        raise NotImplementedError


class OpenAICompatibleProvider(LLMProvider):
    def __init__(self, api_key: str, base_url: str, model: str):
        # 防止含有中文的默认 api_key 导致 httpx 发送请求前发生 ascii 编码崩溃
        safe_api_key = api_key.strip()
        if not safe_api_key:
            safe_api_key = "sk-dummy"
        else:
            safe_api_key = safe_api_key.encode('ascii', errors='ignore').decode('ascii').strip()
            if not safe_api_key:
                safe_api_key = "sk-dummy"
        self.client = OpenAI(api_key=safe_api_key, base_url=base_url)
        self.model = model

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.1, max_tokens: int = 1024) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            return f"[提示] LLM 调用失败（请检查 .env 中的 API_KEY 是否已配置正确）：{e}"

    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1024
    ) -> Generator[str, None, None]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta and getattr(delta, "content", None):
                content = delta.content
                if isinstance(content, str):
                    yield content.encode('utf-8', errors='replace').decode('utf-8')

    def structured_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1024
    ) -> Dict:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        try:
            return json.loads(content)
        except Exception:
            return {"raw": content}


class DeepSeekProvider(OpenAICompatibleProvider):
    pass


class OpenAIProvider(OpenAICompatibleProvider):
    pass


def get_llm_provider() -> LLMProvider:
    provider_name = settings.chat_provider.lower().strip()

    if provider_name == "deepseek":
        return DeepSeekProvider(
            api_key=settings.chat_api_key,
            base_url=settings.chat_base_url,
            model=settings.chat_model,
        )

    if provider_name == "openai":
        return OpenAIProvider(
            api_key=settings.chat_api_key,
            base_url=settings.chat_base_url,
            model=settings.chat_model,
        )

    return OpenAICompatibleProvider(
        api_key=settings.chat_api_key,
        base_url=settings.chat_base_url,
        model=settings.chat_model,
    )
