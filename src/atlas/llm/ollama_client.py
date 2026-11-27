"""Small, dependency-free Ollama HTTP client with explicit timeouts."""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any

from atlas.core.models import ChatMessage, LLMResult, ToolCall

logger = logging.getLogger(__name__)


class OllamaError(RuntimeError):
    pass


class OllamaUnavailable(OllamaError):
    pass


class OllamaClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 180.0,
        embedding_timeout_seconds: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.embedding_timeout_seconds = embedding_timeout_seconds

    def _post(self, endpoint: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                decoded = response.read().decode("utf-8")
                result = json.loads(decoded)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OllamaUnavailable(f"Ollama request failed at {endpoint}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Ollama returned invalid JSON at {endpoint}") from exc
        if not isinstance(result, dict):
            raise OllamaError(f"Ollama returned an unexpected response at {endpoint}")
        if "error" in result:
            raise OllamaError(str(result["error"]))
        return result

    def health(self) -> dict[str, Any]:
        request = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
        try:
            with urllib.request.urlopen(
                request, timeout=min(self.timeout_seconds, 5.0)
            ) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OllamaUnavailable(f"Ollama is not reachable: {exc}") from exc
        if not isinstance(result, dict):
            raise OllamaError("Ollama returned an unexpected tags response")
        return result

    def chat(
        self,
        messages: list[ChatMessage],
        model: str,
        *,
        temperature: float = 0.2,
        num_predict: int = 1024,
        num_ctx: int = 8192,
        keep_alive: str | int = "5m",
        tools: list[dict[str, Any]] | None = None,
        think: bool = False,
    ) -> LLMResult:
        if not messages:
            raise ValueError("At least one message is required")
        if num_predict < 1 or num_ctx < 256:
            raise ValueError("Invalid generation limits")
        serialized_messages: list[dict[str, Any]] = []
        for message in messages:
            item: dict[str, Any] = {"role": message.role, "content": message.content}
            if message.tool_calls:
                item["tool_calls"] = list(message.tool_calls)
            if message.tool_name:
                item["tool_name"] = message.tool_name
            serialized_messages.append(item)
        payload: dict[str, Any] = {
            "model": model,
            "messages": serialized_messages,
            "stream": False,
            "keep_alive": keep_alive,
            "think": think,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
                "num_ctx": num_ctx,
            },
        }
        if tools:
            payload["tools"] = tools
        result = self._post("/api/chat", payload, self.timeout_seconds)
        response_message = result.get("message") or {}
        content = response_message.get("content")
        if not isinstance(content, str):
            raise OllamaError("Ollama chat response has no message.content string")
        raw_tool_calls = response_message.get("tool_calls") or []
        if not isinstance(raw_tool_calls, list):
            raise OllamaError("Ollama tool_calls field must be a list")
        tool_calls: list[ToolCall] = []
        for raw_call in raw_tool_calls:
            function = raw_call.get("function", {}) if isinstance(raw_call, dict) else {}
            name = function.get("name") if isinstance(function, dict) else None
            arguments = function.get("arguments", {}) if isinstance(function, dict) else None
            if not isinstance(name, str) or not name:
                raise OllamaError("Ollama returned a tool call without a function name")
            if not isinstance(arguments, dict):
                raise OllamaError(f"Ollama tool call arguments for {name} must be a JSON object")
            tool_calls.append(ToolCall(name=name, arguments=arguments))
        if tools and not content.strip() and not tool_calls:
            raise OllamaError(
                "The model returned empty content without structured tool_calls. "
                "Check the Qwen3/Ollama tool-call template and "
                "test tool calling on the target machine."
            )
        return LLMResult(
            content=content,
            model=str(result.get("model", model)),
            done_reason=result.get("done_reason"),
            prompt_tokens=result.get("prompt_eval_count"),
            completion_tokens=result.get("eval_count"),
            total_duration_ns=result.get("total_duration"),
            tool_calls=tuple(tool_calls),
            raw=result,
        )

    def embed(self, text: str, model: str) -> list[float]:
        vectors = self.embed_many([text], model)
        return vectors[0]

    def embed_many(self, texts: list[str], model: str) -> list[list[float]]:
        """Embed a batch through Ollama's /api/embed endpoint.

        The response count and vector dimensions are validated before data is
        returned; callers can therefore persist a batch atomically.
        """
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding inputs must be a non-empty list of non-empty strings")
        result = self._post(
            "/api/embed", {"model": model, "input": texts}, self.embedding_timeout_seconds
        )
        embeddings = result.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise OllamaError("Ollama embedding response count does not match the input batch")
        vectors: list[list[float]] = []
        expected_dimension: int | None = None
        for vector in embeddings:
            if not isinstance(vector, list) or not vector:
                raise OllamaError("Ollama embedding response contains an invalid vector")
            if not all(isinstance(value, (int, float)) for value in vector):
                raise OllamaError("Ollama embedding contains non-numeric values")
            if expected_dimension is None:
                expected_dimension = len(vector)
            elif len(vector) != expected_dimension:
                raise OllamaError("Ollama embedding batch contains inconsistent dimensions")
            vectors.append([float(value) for value in vector])
        return vectors
