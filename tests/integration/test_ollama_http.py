from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from atlas.core.models import ChatMessage
from atlas.llm.ollama_client import OllamaClient


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        payload = {"models": [{"name": "qwen3-rag:8b"}]}
        self._send(payload)

    def do_POST(self):
        size = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(size))
        if self.path == "/api/chat":
            if body.get("tools"):
                payload = {
                    "model": body["model"],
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
            else:
                payload = {
                    "model": body["model"],
                    "message": {"role": "assistant", "content": "Local mock response"},
                    "done_reason": "stop",
                    "prompt_eval_count": 12,
                    "eval_count": 4,
                    "total_duration": 1234,
                }
        elif self.path == "/api/embed":
            payload = {"embeddings": [[0.1, 0.2, 0.3]]}
        else:
            self.send_error(404)
            return
        self._send(payload)

    def _send(self, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_args):
        return


def test_ollama_http_contract_end_to_end():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = OllamaClient(f"http://127.0.0.1:{server.server_port}")
        assert client.health()["models"][0]["name"] == "qwen3-rag:8b"
        result = client.chat([ChatMessage("user", "hello")], "qwen3-rag:8b")
        assert result.content == "Local mock response"
        assert result.done_reason == "stop"
        assert client.embed("hello", "nomic-embed-text") == [0.1, 0.2, 0.3]
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_ollama_http_native_tool_call_round_trip():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = OllamaClient(f"http://127.0.0.1:{server.server_port}")
        result = client.chat(
            [ChatMessage("user", "Read README")],
            "qwen3-rag:8b",
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "read_workspace_file",
                        "description": "Read a file",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    },
                }
            ],
        )
        assert result.tool_calls[0].name == "read_workspace_file"
        assert result.tool_calls[0].arguments == {"path": "README.md"}
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()
