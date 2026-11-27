from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from atlas.api.app import app, build_engine, get_settings  # noqa: E402


def _client():
    token = get_settings().api_token
    return TestClient(app, headers={"Authorization": f"Bearer {token}"})


def test_health_and_approval_gated_memory_api(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ATLAS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ATLAS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ATLAS_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("ATLAS_RAG_ENABLED", "false")
    get_settings.cache_clear()
    build_engine.cache_clear()
    try:
        with _client() as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"
            knowledge_health = client.get("/health/knowledge")
            assert knowledge_health.status_code == 200
            assert knowledge_health.json()["status"] == "disabled"
            assert client.get("/runs").status_code == 200
            assert client.get("/runs/missing-run").status_code == 404
            assert health.headers["x-content-type-options"] == "nosniff"
            assert health.headers["x-frame-options"] == "DENY"
            assert health.headers["cache-control"] == "no-store"

            proposal = client.post(
                "/memory/proposals",
                json={
                    "category": "preference",
                    "content": "Réponses en français",
                    "source": "user feedback",
                },
            )
            assert proposal.status_code == 200
            proposal_id = proposal.json()["proposal_id"]
            assert proposal.json()["status"] == "pending"
            assert client.get("/memory").json() == []

            decision = client.post(
                f"/memory/proposals/{proposal_id}/decision", json={"approve": True}
            )
            assert decision.status_code == 200
            memory_id = decision.json()["memory_id"]
            assert client.get("/memory").json()[0]["content"] == "Réponses en français"

            deleted = client.delete(f"/memory/{memory_id}")
            assert deleted.status_code == 200
            assert client.get("/memory").json() == []
    finally:
        build_engine.cache_clear()
        get_settings.cache_clear()


def test_api_host_rejects_non_loopback(monkeypatch) -> None:
    from atlas.config import Settings

    with pytest.raises(ValueError, match="loopback-only"):
        Settings.from_env({"ATLAS_API_HOST": "0.0.0.0"})


def test_root_html_uses_cookie_session_and_nonce_csp(monkeypatch) -> None:
    from starlette.requests import Request

    from atlas.api import app as api_module
    from atlas.config import Settings

    malicious_token = 'token"><script>alert(1)</script>'
    monkeypatch.setattr(api_module, "get_settings", lambda: Settings(api_token=malicious_token))
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": [],
            "query_string": b"",
            "client": ("testclient", 123),
            "server": ("testserver", 80),
            "scheme": "http",
        }
    )
    response = api_module.index(request)
    body = response.body.decode("utf-8")
    assert 'name="atlas-api-token"' not in body
    assert malicious_token not in body
    import re

    assert re.search(r'nonce="[^"]+"', body) is not None
    cookie = response.headers["set-cookie"]
    assert cookie.startswith("atlas_session=")
    assert "HttpOnly" in cookie
    assert "SameSite=strict" in cookie


def test_local_ui_projects_and_task_planning_api(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ATLAS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ATLAS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ATLAS_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("ATLAS_RAG_ENABLED", "false")
    get_settings.cache_clear()
    build_engine.cache_clear()
    from atlas.api.app import get_project_store

    get_project_store.cache_clear()
    try:
        with _client() as client:
            ui = client.get("/")
            assert ui.status_code == 200
            assert "PROJECT ATLAS" in ui.text

            created = client.post(
                "/projects", json={"name": "RAG", "description": "Knowledge engine"}
            )
            assert created.status_code == 200
            project_id = created.json()["project_id"]
            plan = client.post(
                f"/projects/{project_id}/plans",
                json={
                    "objective": "Build the RAG adapter",
                    "tasks": [
                        {"task_id": "audit", "title": "Audit"},
                        {
                            "task_id": "adapter",
                            "title": "Implement adapter",
                            "dependencies": ["audit"],
                        },
                    ],
                },
            )
            assert plan.status_code == 200
            assert len(plan.json()["tasks"]) == 2
            blocked = client.patch("/tasks/adapter/status", json={"status": "running"})
            assert blocked.status_code == 422
            client.patch("/tasks/audit/status", json={"status": "running"})
            client.patch("/tasks/audit/status", json={"status": "completed"})
            started = client.patch("/tasks/adapter/status", json={"status": "running"})
            assert started.status_code == 200
            messages = client.get("/sessions/does-not-exist/messages")
            assert messages.status_code == 404
    finally:
        get_project_store.cache_clear()
        build_engine.cache_clear()
        get_settings.cache_clear()


def test_project_scoped_memory_requires_existing_active_project(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ATLAS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ATLAS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ATLAS_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("ATLAS_RAG_ENABLED", "false")
    get_settings.cache_clear()
    build_engine.cache_clear()
    from atlas.api.app import get_project_store

    get_project_store.cache_clear()
    try:
        with _client() as client:
            missing = client.post(
                "/memory/proposals",
                json={
                    "category": "fact",
                    "content": "A",
                    "source": "test",
                    "scope": "project",
                    "project_id": "missing",
                },
            )
            assert missing.status_code == 404
            project = client.post("/projects", json={"name": "Active"}).json()
            accepted = client.post(
                "/memory/proposals",
                json={
                    "category": "decision",
                    "content": "Use SQLite",
                    "source": "meeting",
                    "scope": "project",
                    "project_id": project["project_id"],
                },
            )
            assert accepted.status_code == 200
            client.post(f"/projects/{project['project_id']}/archive")
            archived = client.post(
                "/memory/proposals",
                json={
                    "category": "decision",
                    "content": "Another fact",
                    "source": "meeting",
                    "scope": "project",
                    "project_id": project["project_id"],
                },
            )
            assert archived.status_code == 422
    finally:
        get_project_store.cache_clear()
        build_engine.cache_clear()
        get_settings.cache_clear()


def test_workspace_tool_api_is_confined_and_code_execution_is_disabled(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("ATLAS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ATLAS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ATLAS_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("ATLAS_RAG_ENABLED", "false")
    get_settings.cache_clear()
    build_engine.cache_clear()
    from atlas.api.app import get_project_store

    get_project_store.cache_clear()
    try:
        with _client() as client:
            tools = client.get("/tools").json()
            names = {tool["name"] for tool in tools}
            assert "read_workspace_file" in names
            assert "create_workspace_file" in names
            assert "run_python_file" not in names

            created = client.post(
                "/tools/create_workspace_file/execute",
                json={"arguments": {"path": "notes.txt", "content": "safe"}},
            )
            assert created.status_code == 200
            assert created.json()["status"] == "success"

            read = client.post(
                "/tools/read_workspace_file/execute", json={"arguments": {"path": "notes.txt"}}
            )
            assert read.json()["output"] == "safe"

            escaped = client.post(
                "/tools/read_workspace_file/execute", json={"arguments": {"path": "../outside.txt"}}
            )
            assert escaped.json()["status"] == "error"

            execution = client.post(
                "/tools/run_python_file/execute",
                json={"arguments": {"path": "script.py"}, "approved": True},
            )
            assert execution.status_code == 404
    finally:
        get_project_store.cache_clear()
        build_engine.cache_clear()
        get_settings.cache_clear()


def test_chat_failure_is_recorded_as_a_durable_run(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ATLAS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ATLAS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ATLAS_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("ATLAS_RAG_ENABLED", "true")
    get_settings.cache_clear()
    build_engine.cache_clear()
    from atlas.api.app import get_project_store

    get_project_store.cache_clear()
    from atlas.knowledge.hybrid_rag_adapter import (
        HybridRAGAdapter,
        KnowledgeEngineUnavailable,
    )

    def simulate_knowledge_failure(self, *args, **kwargs):
        raise KnowledgeEngineUnavailable("Simulated knowledge engine failure for test")

    monkeypatch.setattr(
        HybridRAGAdapter,
        "retrieve",
        simulate_knowledge_failure,
    )
    try:
        with _client() as client:
            response = client.post("/chat", json={"message": "Bonjour"})
            assert response.status_code == 503
            detail = response.json()["detail"]
            assert detail["session_id"]
            assert detail["run_id"]
            run = client.get(f"/runs/{detail['run_id']}")
            assert run.status_code == 200
            assert run.json()["state"] == "failed"
            assert run.json()["error_type"] == "KnowledgeEngineUnavailable"
    finally:
        get_project_store.cache_clear()
        build_engine.cache_clear()
        get_settings.cache_clear()


def test_web_search_tool_is_opt_in_in_api_registry(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ATLAS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ATLAS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ATLAS_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("ATLAS_RAG_ENABLED", "false")
    monkeypatch.setenv("ATLAS_RESEARCH_ENABLED", "true")
    get_settings.cache_clear()
    build_engine.cache_clear()
    try:
        with _client() as client:
            names = {tool["name"] for tool in client.get("/tools").json()}
            assert "web_search" in names
    finally:
        build_engine.cache_clear()
        get_settings.cache_clear()


def test_feedback_model_registry_and_preflight_api(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ATLAS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ATLAS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ATLAS_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("ATLAS_RAG_ENABLED", "false")
    monkeypatch.setenv("ATLAS_RESEARCH_ENABLED", "false")
    get_settings.cache_clear()
    build_engine.cache_clear()
    from atlas.api.app import get_feedback_store, get_model_registry, get_project_store

    get_project_store.cache_clear()
    get_feedback_store.cache_clear()
    get_model_registry.cache_clear()
    try:
        with _client() as client:
            session = client.post("/sessions").json()["session_id"]
            from atlas.core.models import ChatMessage

            build_engine().memory.append_message(session, ChatMessage("user", "Explain hybrid RAG"))
            feedback = client.post(
                "/feedback",
                json={
                    "session_id": session,
                    "rating": 2,
                    "category": "accuracy",
                    "comment": "Improve this",
                    "corrected_answer": "Validated answer",
                },
            )
            assert feedback.status_code == 200
            feedback_id = feedback.json()["feedback_id"]
            assert client.get("/learning/training-candidates").json() == []
            reviewed = client.patch(f"/feedback/{feedback_id}/decision", json={"accept": True})
            assert reviewed.status_code == 200
            candidates = client.get("/learning/training-candidates").json()
            assert candidates[0]["instruction"] == "Explain hybrid RAG"
            assert candidates[0]["output"] == "Validated answer"

            candidate = client.post(
                "/models/candidates",
                json={
                    "family": "qwen3-8b",
                    "name": "candidate-1",
                    "base_model": "Qwen3 8B",
                    "quantization": "Q4_K_M",
                },
            )
            assert candidate.status_code == 200
            model_id = candidate.json()["model_id"]
            denied = client.post(f"/models/{model_id}/promote", json={"user_approved": False})
            assert denied.status_code == 403
            evaluated = client.post(
                f"/models/{model_id}/evaluation", json={"passed": True, "metrics": {"mrr": 0.8}}
            )
            assert evaluated.status_code == 200
            promoted = client.post(f"/models/{model_id}/promote", json={"user_approved": True})
            assert promoted.status_code == 200
            assert client.get("/models/stable/qwen3-8b").json()["model_id"] == model_id
            preflight = client.get("/learning/preflight")
            assert preflight.status_code == 200
            assert "status" in preflight.json()
    finally:
        get_project_store.cache_clear()
        get_feedback_store.cache_clear()
        get_model_registry.cache_clear()
        build_engine.cache_clear()
        get_settings.cache_clear()


def test_api_accepts_bearer_or_cookie_except_public_health_and_home(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ATLAS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ATLAS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ATLAS_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.delenv("ATLAS_API_TOKEN", raising=False)
    get_settings.cache_clear()
    try:
        with TestClient(app) as anonymous:
            assert anonymous.get("/health").status_code == 200
            page = anonymous.get("/")
            assert page.status_code == 200
            cookie = page.headers["set-cookie"]
            assert cookie.startswith("atlas_session=")
            assert "HttpOnly" in cookie
            assert "'unsafe-inline'" not in page.headers["content-security-policy"]
            anonymous.cookies.clear()
            assert anonymous.get("/projects").status_code == 401
        token = get_settings().api_token
        assert token
        with TestClient(app, headers={"Authorization": f"Bearer {token}"}) as client:
            assert client.get("/projects").status_code == 200
        with TestClient(app) as cookie_client:
            cookie_client.cookies.set("atlas_session", token)
            assert cookie_client.get("/projects").status_code == 200
    finally:
        get_settings.cache_clear()


def test_docker_sandbox_tool_is_opt_in_and_requires_explicit_approval(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("ATLAS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ATLAS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ATLAS_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("ATLAS_RAG_ENABLED", "false")
    monkeypatch.setenv("ATLAS_CODE_EXECUTION_ENABLED", "true")
    get_settings.cache_clear()
    build_engine.cache_clear()
    from atlas.api.app import get_feedback_store, get_model_registry, get_project_store
    from atlas.tools.docker_sandbox import DockerPythonSandbox

    get_project_store.cache_clear()
    get_feedback_store.cache_clear()
    get_model_registry.cache_clear()
    monkeypatch.setattr(DockerPythonSandbox, "available", lambda self: True)
    monkeypatch.setattr(
        DockerPythonSandbox,
        "run_python",
        lambda self, path, workspace, timeout: {
            "returncode": 0,
            "stdout": "sandbox ok",
            "stderr": "",
            "sandbox": "mocked",
        },
    )
    try:
        workspace = tmp_path / "workspace"
        workspace.mkdir(parents=True)
        (workspace / "hello.py").write_text("print('hello')", encoding="utf-8")
        with _client() as client:
            names = {tool["name"] for tool in client.get("/tools").json()}
            assert "run_python_file" in names
            denied = client.post(
                "/tools/run_python_file/execute", json={"arguments": {"path": "hello.py"}}
            )
            assert denied.json()["status"] == "approval_required"
            approved = client.post(
                "/tools/run_python_file/execute",
                json={"arguments": {"path": "hello.py"}, "approved": True},
            )
            assert approved.json()["status"] == "success"
            assert approved.json()["output"]["stdout"] == "sandbox ok"
    finally:
        get_project_store.cache_clear()
        get_feedback_store.cache_clear()
        get_model_registry.cache_clear()
        build_engine.cache_clear()
        get_settings.cache_clear()


def test_chat_cannot_rebind_session_to_another_project(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ATLAS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ATLAS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ATLAS_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("ATLAS_RAG_ENABLED", "false")
    get_settings.cache_clear()
    build_engine.cache_clear()
    from atlas.api.app import get_feedback_store, get_model_registry, get_project_store

    get_project_store.cache_clear()
    get_feedback_store.cache_clear()
    get_model_registry.cache_clear()
    try:
        with _client() as client:
            a = client.post("/projects", json={"name": "Project A"}).json()
            b = client.post("/projects", json={"name": "Project B"}).json()
            session = client.post(f"/sessions?project_id={a['project_id']}").json()["session_id"]
            response = client.post(
                "/chat",
                json={
                    "session_id": session,
                    "project_id": b["project_id"],
                    "message": "Do not cross project boundaries",
                },
            )
            assert response.status_code == 422
            assert "project scope" in response.json()["detail"]
    finally:
        get_project_store.cache_clear()
        get_feedback_store.cache_clear()
        get_model_registry.cache_clear()
        build_engine.cache_clear()
        get_settings.cache_clear()
