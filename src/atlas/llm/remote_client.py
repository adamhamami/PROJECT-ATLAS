"""Opt-in OpenAI-compatible remote chat backend with explicit egress controls."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

from atlas.core.models import ChatMessage, LLMResult, ToolCall
from atlas.core.security import redact_secret_like_text

logger = logging.getLogger(__name__)


class RemoteLLMError(RuntimeError):
    pass


class RemoteLLMUnavailable(RemoteLLMError):
    pass


class RemoteLLMClient:
    def __init__(
        self,
        base_url: str,
        api_token: str,
        model: str,
        *,
        allow_remote_inference: bool,
        timeout_seconds: float = 120.0,
    ) -> None:
        if not allow_remote_inference:
            raise ValueError("Remote inference is disabled; set the explicit egress flag")
        if not isinstance(api_token, str) or len(api_token) < 32:
            raise ValueError("Remote LLM token must contain at least 32 characters")
        if not model.strip():
            raise ValueError("Remote LLM model is required")
        if timeout_seconds <= 0:
            raise ValueError("Remote LLM timeout must be positive")
        parsed = urlparse(base_url)
        if parsed.scheme != "https" or not parsed.hostname:
            raise ValueError("Remote LLM base URL must be an absolute HTTPS URL")
        self.base_url = base_url.rstrip("/")
        self.api_token = api_token
        self.model = model.strip()
        self.timeout_seconds = timeout_seconds
        self.endpoint_sha256 = hashlib.sha256(self.base_url.encode("utf-8")).hexdigest()

    def _request(self, endpoint: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload else None
        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        request = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=data,
            headers=headers,
            method="POST" if data else "GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raise RemoteLLMError(f"Remote LLM HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            raise RemoteLLMUnavailable(
                f"Remote LLM unreachable: {type(exc.reason).__name__}"
            ) from exc
        try:
            result = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RemoteLLMError("Remote LLM returned invalid JSON") from exc
        if not isinstance(result, dict):
            raise RemoteLLMError("Remote LLM response must be a JSON object")
        return result

    @staticmethod
    def _serialize(messages: list[ChatMessage]) -> list[dict[str, Any]]:
        serialized: list[dict[str, Any]] = []
        for message in messages:
            # User text can contain secrets too; the RAG boundary already redacts
            # retrieved data, so this closes the remaining egress gap.
            item: dict[str, Any] = {
                "role": message.role,
                "content": redact_secret_like_text(message.content),
            }
            if message.tool_calls:
                item["tool_calls"] = list(message.tool_calls)
            if message.tool_name:
                item["name"] = message.tool_name
            serialized.append(item)
        return serialized

    def chat(
        self,
        messages: list[ChatMessage],
        model: str,
        *,
        temperature: float,
        num_predict: int,
        num_ctx: int,
        tools: list[dict[str, Any]] | None = None,
        think: bool = False,
    ) -> LLMResult:
        if not messages:
            raise ValueError("At least one message is required")
        if temperature < 0 or num_predict < 1 or num_ctx < 256:
            raise ValueError("Invalid generation limits")
        payload: dict[str, Any] = {
            "model": self.model or model,
            "messages": self._serialize(messages),
            "temperature": temperature,
            "max_tokens": num_predict,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        started = time.perf_counter()
        result = self._request("/chat/completions", payload)
        elapsed_ns = round((time.perf_counter() - started) * 1_000_000_000)
        choices = result.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RemoteLLMError("Remote LLM returned no choices")
        choice = choices[0]
        if not isinstance(choice, dict):
            raise RemoteLLMError("Remote LLM returned an invalid choice")
        message = choice.get("message") or {}
        if not isinstance(message, dict):
            raise RemoteLLMError("Remote LLM returned an invalid message")
        content = message.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise RemoteLLMError("Remote LLM message.content must be a string")
        raw_tool_calls = message.get("tool_calls") or []
        if not isinstance(raw_tool_calls, list):
            raise RemoteLLMError("Remote LLM tool_calls must be a list")
        tool_calls: list[ToolCall] = []
        for raw_call in raw_tool_calls:
            function = raw_call.get("function", {}) if isinstance(raw_call, dict) else {}
            name = function.get("name") if isinstance(function, dict) else None
            arguments = function.get("arguments", {}) if isinstance(function, dict) else None
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    raise RemoteLLMError("Remote tool arguments are not valid JSON") from exc
            if not isinstance(name, str) or not name:
                raise RemoteLLMError("Remote tool call has no function name")
            if not isinstance(arguments, dict):
                raise RemoteLLMError("Remote tool arguments must be a JSON object")
            tool_calls.append(ToolCall(name=name, arguments=arguments))
        if tools and not content.strip() and not tool_calls:
            raise RemoteLLMError(
                "Remote model returned empty content without structured tool calls"
            )
        usage = result.get("usage") or {}
        usage = usage if isinstance(usage, dict) else {}
        logger.info(
            "remote_llm_chat",
            extra={
                "event": "remote_llm_chat",
                "status": "ok",
                "provider": "remote",
                "model": self.model,
                "endpoint_sha256": self.endpoint_sha256,
                "prompt_chars": sum(len(item["content"]) for item in payload["messages"]),
                "completion_chars": len(content),
            },
        )
        return LLMResult(
            content=content,
            model=str(result.get("model") or self.model),
            done_reason=choice.get("finish_reason"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_duration_ns=elapsed_ns,
            tool_calls=tuple(tool_calls),
            raw=result,
        )

    def health(self) -> dict[str, Any]:
        result = self._request("/models")
        models = result.get("data")
        return {
            "status": "ok" if isinstance(models, list) else "unknown",
            "provider": "remote",
            "model": self.model,
            "endpoint_sha256": self.endpoint_sha256,
        }
