from atlas.core.models import ChatMessage
from atlas.llm.ollama_client import OllamaClient


def test_chat_maps_ollama_response(monkeypatch) -> None:
    client = OllamaClient()
    captured = {}

    def fake_post(endpoint, payload, timeout):
        captured["endpoint"] = endpoint
        captured["payload"] = payload
        captured["timeout"] = timeout
        return {
            "model": "qwen3-rag:8b",
            "message": {"role": "assistant", "content": "Réponse"},
            "done_reason": "stop",
            "prompt_eval_count": 10,
            "eval_count": 5,
            "total_duration": 1000,
        }

    monkeypatch.setattr(client, "_post", fake_post)
    result = client.chat([ChatMessage("user", "Bonjour")], "qwen3-rag:8b")
    assert result.content == "Réponse"
    assert result.done_reason == "stop"
    assert captured["endpoint"] == "/api/chat"
    assert captured["payload"]["stream"] is False


def test_embed_validates_vector(monkeypatch) -> None:
    client = OllamaClient()
    monkeypatch.setattr(client, "_post", lambda *args: {"embeddings": [[0.1, 0.2, 0.3]]})
    assert client.embed("hello", "nomic-embed-text") == [0.1, 0.2, 0.3]


def test_chat_parses_native_tool_calls_and_serializes_tool_history(monkeypatch) -> None:
    client = OllamaClient()
    captured = {}

    def fake_post(endpoint, payload, timeout):
        captured.update(payload)
        return {
            "model": "qwen3-rag:8b",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "read_workspace_file",
                            "arguments": {"path": "README.md"},
                        }
                    }
                ],
            },
        }

    monkeypatch.setattr(client, "_post", fake_post)
    tools = [
        {
            "type": "function",
            "function": {"name": "read_workspace_file", "parameters": {"type": "object"}},
        }
    ]
    result = client.chat(
        [
            ChatMessage("user", "Read README"),
            ChatMessage(
                "assistant",
                "",
                tool_calls=(
                    {
                        "function": {
                            "name": "read_workspace_file",
                            "arguments": {"path": "README.md"},
                        }
                    },
                ),
            ),
            ChatMessage("tool", "file contents", tool_name="read_workspace_file"),
        ],
        "qwen3-rag:8b",
        tools=tools,
    )
    assert result.content == ""
    assert result.tool_calls[0].name == "read_workspace_file"
    assert result.tool_calls[0].arguments == {"path": "README.md"}
    assert captured["tools"] == tools
    assert captured["messages"][1]["tool_calls"][0]["function"]["name"] == "read_workspace_file"
    assert captured["messages"][2]["tool_name"] == "read_workspace_file"


def test_chat_rejects_empty_unstructured_tool_call_response(monkeypatch) -> None:
    import pytest

    from atlas.llm.ollama_client import OllamaError

    client = OllamaClient()
    monkeypatch.setattr(
        client,
        "_post",
        lambda *args: {"model": "qwen3-rag:8b", "message": {"role": "assistant", "content": ""}},
    )
    with pytest.raises(OllamaError, match="empty content without structured tool_calls"):
        client.chat(
            [ChatMessage("user", "Read a file")],
            "qwen3-rag:8b",
            tools=[
                {"type": "function", "function": {"name": "read_workspace_file", "parameters": {}}}
            ],
        )


def test_embed_many_batches_and_validates_dimensions(monkeypatch):
    client = OllamaClient()
    captured = {}

    def fake_post(endpoint, payload, timeout):
        captured["endpoint"] = endpoint
        captured["payload"] = payload
        return {"embeddings": [[0.1, 0.2], [0.3, 0.4]]}

    monkeypatch.setattr(client, "_post", fake_post)
    vectors = client.embed_many(["one", "two"], "nomic-embed-text")
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert captured["endpoint"] == "/api/embed"
    assert captured["payload"]["input"] == ["one", "two"]


def test_embed_many_rejects_inconsistent_dimensions(monkeypatch):
    import pytest

    from atlas.llm.ollama_client import OllamaError

    client = OllamaClient()
    monkeypatch.setattr(client, "_post", lambda *args: {"embeddings": [[0.1], [0.2, 0.3]]})
    with pytest.raises(OllamaError, match="inconsistent dimensions"):
        client.embed_many(["one", "two"], "nomic-embed-text")
