import json

import pytest

from atlas.config import Settings
from atlas.core.models import ChatMessage
from atlas.llm import remote_client
from atlas.llm.factory import create_llm
from atlas.llm.ollama_client import OllamaClient
from atlas.llm.remote_client import RemoteLLMClient


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def test_remote_client_requires_explicit_egress() -> None:
    with pytest.raises(ValueError, match="Remote inference is disabled"):
        RemoteLLMClient(
            "https://api.example.com/v1",
            "r" * 40,
            "remote-model",
            allow_remote_inference=False,
        )


def test_remote_client_requires_https() -> None:
    with pytest.raises(ValueError, match="absolute HTTPS URL"):
        RemoteLLMClient(
            "http://api.example.com/v1",
            "r" * 40,
            "remote-model",
            allow_remote_inference=True,
        )


def test_remote_chat_redacts_and_maps_result(monkeypatch) -> None:
    captured: dict = {}

    def fake_urlopen(request, timeout=None):
        captured["payload"] = json.loads(request.data)
        return _FakeResponse(
            {
                "model": "remote-model",
                "choices": [
                    {
                        "message": {
                            "content": "ok",
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path":"note.txt"}',
                                    }
                                }
                            ],
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            }
        )

    monkeypatch.setattr(remote_client.urllib.request, "urlopen", fake_urlopen)
    client = RemoteLLMClient(
        "https://api.example.com/v1",
        "r" * 40,
        "remote-model",
        allow_remote_inference=True,
    )
    result = client.chat(
        [ChatMessage("user", "sk-abcdefghijklmnopqrstuvwxyz noop")],
        "ignored",
        temperature=0.2,
        num_predict=100,
        num_ctx=2048,
        tools=[{"type": "function"}],
    )
    sent = captured["payload"]["messages"][0]["content"]
    assert "[REDACTED_SECRET_LIKE_VALUE]" in sent
    assert "abcdefghijklmnopqrstuvwxyz" not in sent
    assert result.content == "ok"
    assert result.done_reason == "stop"
    assert result.prompt_tokens == 3
    assert result.completion_tokens == 1
    assert result.tool_calls[0].name == "read_file"
    assert result.tool_calls[0].arguments == {"path": "note.txt"}


def test_default_provider_is_ollama() -> None:
    assert isinstance(create_llm(Settings()), OllamaClient)


def test_remote_provider_requires_explicit_flag() -> None:
    environ = {
        "ATLAS_LLM_PROVIDER": "remote",
        "ATLAS_REMOTE_LLM_BASE_URL": "https://api.example.com/v1",
        "ATLAS_REMOTE_LLM_TOKEN": "r" * 40,
        "ATLAS_REMOTE_LLM_MODEL": "remote-model",
    }
    with pytest.raises(ValueError, match="ATLAS_ALLOW_REMOTE_INFERENCE"):
        Settings.from_env(environ)
