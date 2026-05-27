from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

from rag_system.config import LLMSettings


@dataclass(frozen=True)
class LLMResponse:
    content: str
    provider: str
    model: str
    latency_ms: float
    usage: dict[str, Any]
    request_id: str | None = None
    error: str | None = None


class LLMClient(Protocol):
    def generate(self, messages: list[dict[str, str]]) -> LLMResponse:
        ...


class MiMoClient:
    def __init__(self, settings: LLMSettings):
        self.settings = settings

    def generate(self, messages: list[dict[str, str]]) -> LLMResponse:
        started = time.perf_counter()
        if not self.settings.api_key:
            return LLMResponse(
                content="",
                provider=self.settings.provider,
                model=self.settings.model,
                latency_ms=0,
                usage={},
                error=f"Missing API key. Please set {self.settings.api_key_env} in .env",
            )

        try:
            import httpx
        except ImportError as exc:
            return LLMResponse(
                content="",
                provider=self.settings.provider,
                model=self.settings.model,
                latency_ms=0,
                usage={},
                error=f"Missing dependency httpx: {exc}",
            )

        url = self.settings.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.api_key}",
            "Content-Type": "application/json",
        }
        if self.settings.provider == "mimo":
            headers["api-key"] = self.settings.api_key
        payload = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature,
            self.settings.max_tokens_param: self.settings.max_tokens,
        }
        try:
            with httpx.Client(timeout=self.settings.timeout) as client:
                response = client.post(url, headers=headers, json=payload)
            latency_ms = (time.perf_counter() - started) * 1000
            request_id = response.headers.get("x-request-id") or response.headers.get("X-Request-Id")
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"].get("content") or ""
            return LLMResponse(
                content=content,
                provider=self.settings.provider,
                model=self.settings.model,
                latency_ms=latency_ms,
                usage=data.get("usage", {}),
                request_id=request_id,
            )
        except Exception as exc:
            return LLMResponse(
                content="",
                provider=self.settings.provider,
                model=self.settings.model,
                latency_ms=(time.perf_counter() - started) * 1000,
                usage={},
                error=str(exc),
            )


class FakeLLMClient:
    def __init__(self, model: str = "fake-rag-llm"):
        self.model = model

    def generate(self, messages: list[dict[str, str]]) -> LLMResponse:
        started = time.perf_counter()
        user_text = messages[-1]["content"] if messages else ""
        question = _extract_between(user_text, "问题：", "\n\n检索资料：") or "未识别问题"
        first_source = _extract_between(user_text, "[来源1]", "\n\n[来源2]") or _extract_between(user_text, "[来源1]", "\n\n回答要求：")
        answer = f"这是 fake LLM 的测试回答。问题：{question.strip()}。依据来源1中的资料作答。"
        if first_source:
            answer += "\n\n引用：[来源1]"
        return LLMResponse(
            content=answer,
            provider="fake",
            model=self.model,
            latency_ms=(time.perf_counter() - started) * 1000,
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            request_id="fake",
        )


def build_llm(settings: LLMSettings, fake: bool = False) -> LLMClient:
    if fake:
        return FakeLLMClient()
    if settings.provider == "mimo":
        return MiMoClient(settings)
    raise ValueError(f"Unsupported LLM provider: {settings.provider}")


def _extract_between(text: str, start_marker: str, end_marker: str) -> str:
    start = text.find(start_marker)
    if start == -1:
        return ""
    start += len(start_marker)
    end = text.find(end_marker, start)
    if end == -1:
        return text[start:]
    return text[start:end]

