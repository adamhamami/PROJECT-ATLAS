"""Local FastAPI surface. Ollama connection is lazy and failures stay explicit."""

from __future__ import annotations

import hmac
import logging
import secrets
import sqlite3
import uuid
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from atlas.config import Settings
from atlas.core.engine import AtlasEngine
from atlas.knowledge.factory import create_knowledge_engine
from atlas.knowledge.hybrid_rag_adapter import KnowledgeEngineUnavailable, KnowledgeRetrievalError
from atlas.learning.feedback import FeedbackStore
from atlas.learning.model_registry import ModelRegistry
from atlas.learning.preflight import FineTunePreflight
from atlas.learning.qlora_runner import QLoRARunner
from atlas.llm.factory import create_llm
from atlas.llm.ollama_client import OllamaUnavailable
from atlas.llm.remote_client import RemoteLLMError
from atlas.memory.sqlite_store import MemoryStore
from atlas.observability.logging_config import configure_logging
from atlas.observability.resource_manager import ResourceBusyError
from atlas.planning.planner import PlannedTask, TaskPlan, TaskStatus
from atlas.planning.project_store import ProjectStore
from atlas.research.ddgs_provider import DDGSProvider
from atlas.research.engine import ResearchEngine
from atlas.tools.docker_sandbox import DockerPythonSandbox
from atlas.tools.registry import ToolContext, build_default_registry

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)
    session_id: str | None = None
    project_id: str | None = None


class MemoryProposalRequest(BaseModel):
    category: str = Field(min_length=1, max_length=80)
    content: str = Field(min_length=1, max_length=2000)
    source: str = Field(min_length=1, max_length=500)
    scope: str = Field(default="personal", pattern="^(personal|project)$")
    project_id: str | None = Field(default=None, max_length=120)


class MemoryDecisionRequest(BaseModel):
    approve: bool


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)
    root_path: str | None = Field(default=None, max_length=1000)


class ProjectUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)
    root_path: str | None = Field(default=None, max_length=1000)


class PlannedTaskInput(BaseModel):
    task_id: str | None = Field(default=None, max_length=80)
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    dependencies: list[str] = Field(default_factory=list)


class PlanCreateRequest(BaseModel):
    objective: str = Field(min_length=1, max_length=2000)
    tasks: list[PlannedTaskInput] = Field(min_length=1, max_length=100)


class TaskStatusRequest(BaseModel):
    status: str


class ToolExecutionRequest(BaseModel):
    arguments: dict[str, Any] = Field(default_factory=dict)
    approved: bool = False


class FeedbackRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=80)
    run_id: str | None = Field(default=None, max_length=80)
    rating: int = Field(ge=1, le=5)
    category: str = Field(default="general", max_length=80)
    comment: str = Field(default="", max_length=4000)
    corrected_answer: str = Field(default="", max_length=8000)


class FeedbackDecisionRequest(BaseModel):
    accept: bool


class ModelCandidateRequest(BaseModel):
    family: str = Field(min_length=1, max_length=100)
    name: str = Field(min_length=1, max_length=200)
    base_model: str = Field(min_length=1, max_length=200)
    quantization: str = Field(min_length=1, max_length=80)
    artifact_path: str | None = Field(default=None, max_length=1000)


class ModelEvaluationRequest(BaseModel):
    passed: bool
    metrics: dict[str, Any] = Field(default_factory=dict)


class ModelPromotionRequest(BaseModel):
    user_approved: bool = False


class QLoRARunRequest(BaseModel):
    dataset_path: str = Field(min_length=1, max_length=1000)
    base_model: str = Field(min_length=1, max_length=200)
    output_dir: str = Field(min_length=1, max_length=1000)
    minimum_examples: int = Field(default=100, ge=1, le=1_000_000)
    user_approved: bool = False


class ChatReply(BaseModel):
    session_id: str
    run_id: str
    answer: str
    model: str
    state: str
    sources: list[dict[str, Any]]
    diagnostics: dict[str, Any]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings.from_env()
    settings.prepare_directories()
    if not settings.api_token:
        token_path = settings.data_dir / "auth_token"
        if token_path.is_file():
            token = token_path.read_text(encoding="utf-8").strip()
            if not token:
                token = secrets.token_urlsafe(32)
                token_path.write_text(token, encoding="utf-8")
        else:
            token = secrets.token_urlsafe(32)
            token_path.write_text(token, encoding="utf-8")
        try:
            token_path.chmod(0o600)
        except OSError:
            pass
        settings = replace(settings, api_token=token)
    configure_logging(settings.log_level, settings.log_dir)
    return settings


@lru_cache(maxsize=1)
def build_engine() -> AtlasEngine:
    settings = get_settings()
    knowledge = create_knowledge_engine(settings)
    research_engine = ResearchEngine(DDGSProvider()) if settings.research_enabled else None
    sandbox_runner = None
    if settings.code_execution_enabled:
        candidate_sandbox = DockerPythonSandbox(settings.sandbox_image)
        if candidate_sandbox.available():
            sandbox_runner = candidate_sandbox
        else:
            logger.warning(
                "code_execution_not_registered",
                extra={"event": "code_execution_not_registered", "status": "sandbox_unavailable"},
            )
    return AtlasEngine(
        settings=settings,
        llm=create_llm(settings),
        memory=MemoryStore(settings.data_dir / "memory" / "atlas.sqlite3"),
        knowledge=knowledge,
        tool_registry=build_default_registry(
            require_approval=settings.require_tool_approval,
            research_engine=research_engine,
            sandbox_runner=sandbox_runner,
        ),
        workspace_dir=settings.workspace_dir,
        project_store=get_project_store(),
    )


@lru_cache(maxsize=1)
def get_project_store() -> ProjectStore:
    settings = get_settings()
    return ProjectStore(settings.data_dir / "memory" / "atlas.sqlite3")


@lru_cache(maxsize=1)
def get_feedback_store() -> FeedbackStore:
    settings = get_settings()
    return FeedbackStore(settings.data_dir / "memory" / "atlas.sqlite3")


@lru_cache(maxsize=1)
def get_model_registry() -> ModelRegistry:
    settings = get_settings()
    return ModelRegistry(settings.data_dir / "memory" / "atlas.sqlite3")


app = FastAPI(
    title="PROJECT ATLAS", version="0.1.1", docs_url=None, redoc_url=None, openapi_url=None
)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"],
)


@app.middleware("http")
async def api_authentication(request, call_next):
    if request.url.path in {"/", "/health"}:
        return await call_next(request)
    token = get_settings().api_token or ""
    bearer = f"Bearer {token}"
    supplied = request.headers.get("Authorization", "")
    cookie = request.cookies.get("atlas_session", "")
    bearer_ok = hmac.compare_digest(supplied, bearer)
    cookie_ok = hmac.compare_digest(cookie, token)
    if not (bearer_ok or cookie_ok):
        return JSONResponse(status_code=401, content={"detail": "Authentication required"})
    return await call_next(request)


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    nonce = getattr(request.state, "csp_nonce", "")
    script_policy = f"'self' 'nonce-{nonce}'" if nonce else "'self'"
    style_policy = f"'self' 'nonce-{nonce}'" if nonce else "'self'"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        f"script-src {script_policy}; style-src {style_policy}; "
        "style-src-attr 'none'; connect-src 'self'; form-action 'self'; "
        "object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
    )
    return response


@app.get("/", include_in_schema=False)
def index(request: Request) -> HTMLResponse:
    page = (Path(__file__).resolve().parents[1] / "ui" / "index.html").read_text(encoding="utf-8")
    nonce = secrets.token_urlsafe(18)
    request.state.csp_nonce = nonce
    body = page.replace("__ATLAS_CSP_NONCE__", nonce)
    response = HTMLResponse(body)
    # HttpOnly keeps the bearer out of same-origin JavaScript. Secure is omitted
    # because this API is deliberately loopback-only HTTP; SameSite=strict and
    # the absence of an expiry bound the session to the browser session.
    response.set_cookie(
        "atlas_session",
        get_settings().api_token or "",
        httponly=True,
        samesite="strict",
        secure=False,
        path="/",
    )
    return response


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "project-atlas"}


@app.get("/health/ollama")
def ollama_health() -> dict[str, Any]:
    try:
        return build_engine().llm.health()
    except (OllamaUnavailable, RemoteLLMError, KnowledgeEngineUnavailable) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/health/knowledge")
def knowledge_health() -> dict[str, Any]:
    knowledge = build_engine().knowledge
    loader = getattr(knowledge, "load", None)
    if callable(loader):
        try:
            loader()
        except KnowledgeEngineUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    health = getattr(knowledge, "health", None)
    return health() if callable(health) else {"status": "disabled"}


@app.post("/sessions")
def create_session(project_id: str | None = None) -> dict[str, str]:
    engine = build_engine()
    if project_id is not None:
        try:
            project = get_project_store().get_project(project_id)
            if project["is_archived"]:
                raise HTTPException(status_code=409, detail="Project is archived")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"session_id": engine.create_session(project_id=project_id)}


@app.get("/sessions/{session_id}/messages")
def session_messages(session_id: str, limit: int = 50) -> list[dict[str, str]]:
    try:
        messages = build_engine().memory.list_messages(session_id, limit=limit)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return [
        {"role": message.role, "content": message.content, "created_at": message.created_at}
        for message in messages
    ]


@app.get("/projects")
def list_projects(include_archived: bool = False) -> list[dict[str, Any]]:
    return get_project_store().list_projects(include_archived=include_archived)


@app.post("/projects")
def create_project(request: ProjectCreateRequest) -> dict[str, Any]:
    try:
        return get_project_store().create_project(
            request.name, request.description, request.root_path
        )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(
            status_code=409, detail="A project with this name already exists"
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/projects/{project_id}")
def get_project(project_id: str) -> dict[str, Any]:
    try:
        return get_project_store().get_project(project_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.patch("/projects/{project_id}")
def update_project(project_id: str, request: ProjectUpdateRequest) -> dict[str, Any]:
    try:
        return get_project_store().update_project(
            project_id,
            name=request.name,
            description=request.description,
            root_path=request.root_path,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except sqlite3.IntegrityError as exc:
        raise HTTPException(
            status_code=409, detail="A project with this name already exists"
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/projects/{project_id}/archive")
def archive_project(project_id: str) -> dict[str, str]:
    try:
        get_project_store().archive_project(project_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"status": "archived", "project_id": project_id}


@app.get("/projects/{project_id}/tasks")
def list_project_tasks(project_id: str, status: str | None = None) -> list[dict[str, Any]]:
    try:
        return get_project_store().list_tasks(project_id, status)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/projects/{project_id}/plans")
def create_task_plan(project_id: str, request: PlanCreateRequest) -> dict[str, Any]:
    tasks = [
        PlannedTask(
            title=item.title,
            description=item.description,
            dependencies=item.dependencies,
            task_id=item.task_id or str(uuid.uuid4()),
        )
        for item in request.tasks
    ]
    try:
        return get_project_store().create_plan(project_id, TaskPlan(request.objective, tasks))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/plans/{plan_id}")
def get_task_plan(plan_id: str) -> dict[str, Any]:
    try:
        return get_project_store().get_plan(plan_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.patch("/tasks/{task_id}/status")
def update_task_status(task_id: str, request: TaskStatusRequest) -> dict[str, Any]:
    try:
        status = TaskStatus(request.status)
        return get_project_store().update_task_status(task_id, status)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/runs")
def list_runs(session_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    try:
        return build_engine().executions.list_runs(session_id=session_id, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    try:
        return build_engine().executions.get_run(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/feedback")
def submit_feedback(request: FeedbackRequest) -> dict[str, str]:
    engine = build_engine()
    if not engine.memory.session_exists(request.session_id):
        raise HTTPException(status_code=404, detail="Unknown session")
    if request.run_id:
        try:
            run = engine.executions.get_run(request.run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if run["session_id"] != request.session_id:
            raise HTTPException(status_code=422, detail="run_id does not belong to session_id")
    try:
        recent_messages = engine.memory.list_messages(request.session_id, limit=100)
        original_prompt = next(
            (message.content for message in reversed(recent_messages) if message.role == "user"), ""
        )
        feedback_id = get_feedback_store().submit(
            request.session_id,
            request.rating,
            run_id=request.run_id,
            category=request.category,
            prompt=original_prompt,
            comment=request.comment,
            corrected_answer=request.corrected_answer,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"feedback_id": feedback_id, "status": "pending"}


@app.get("/feedback")
def list_feedback(status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    try:
        return get_feedback_store().list_feedback(status=status, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.patch("/feedback/{feedback_id}/decision")
def decide_feedback(feedback_id: str, request: FeedbackDecisionRequest) -> dict[str, str]:
    try:
        get_feedback_store().decide(feedback_id, request.accept)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"feedback_id": feedback_id, "status": "accepted" if request.accept else "rejected"}


@app.get("/learning/training-candidates")
def training_candidates() -> list[dict[str, str]]:
    return get_feedback_store().accepted_training_examples()


@app.get("/learning/preflight")
def fine_tuning_preflight() -> dict[str, Any]:
    return FineTunePreflight().run().to_dict()


@app.post("/learning/qlora/run")
def run_qlora(request: QLoRARunRequest) -> dict[str, Any]:
    if not request.user_approved:
        raise HTTPException(status_code=403, detail="Explicit user approval is required")
    data_root = (get_settings().data_dir / "training").resolve()
    dataset_path = (get_settings().data_dir / request.dataset_path).resolve()
    output_dir = (get_settings().data_dir / request.output_dir).resolve()
    if data_root not in dataset_path.parents or data_root not in output_dir.parents:
        raise HTTPException(status_code=422, detail="Paths must remain under ATLAS data/training")
    report = QLoRARunner().run(
        dataset_path,
        output_dir,
        base_model=request.base_model,
        minimum_examples=request.minimum_examples,
    )
    return asdict(report)


@app.get("/models")
def list_models(family: str | None = None) -> list[dict[str, Any]]:
    return get_model_registry().list_models(family=family)


@app.get("/models/stable/{family}")
def stable_model(family: str) -> dict[str, Any] | None:
    return get_model_registry().get_stable(family)


@app.post("/models/candidates")
def register_model_candidate(request: ModelCandidateRequest) -> dict[str, str]:
    artifact_path = None
    if request.artifact_path:
        root = (get_settings().data_dir / "models").resolve()
        artifact_path = Path(request.artifact_path).resolve()
        if root not in artifact_path.parents:
            raise HTTPException(
                status_code=422, detail="Model artifact must be inside ATLAS_DATA_DIR/models"
            )
    try:
        model_id = get_model_registry().register_candidate(
            request.family, request.name, request.base_model, request.quantization, artifact_path
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"model_id": model_id, "status": "candidate"}


@app.post("/models/{model_id}/evaluation")
def record_model_evaluation(model_id: str, request: ModelEvaluationRequest) -> dict[str, str]:
    try:
        get_model_registry().record_evaluation(model_id, request.passed, request.metrics)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"model_id": model_id, "evaluation": "passed" if request.passed else "failed"}


@app.post("/models/{model_id}/promote")
def promote_model(model_id: str, request: ModelPromotionRequest) -> dict[str, Any]:
    try:
        return get_model_registry().promote(model_id, user_approved=request.user_approved)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/models/{family}/rollback")
def rollback_model(family: str, request: ModelPromotionRequest) -> dict[str, Any]:
    try:
        return get_model_registry().rollback(family, user_approved=request.user_approved)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/tools")
def list_tools() -> list[dict[str, str]]:
    registry = build_engine().tool_registry
    return registry.describe() if registry is not None else []


@app.post("/tools/{tool_name}/execute")
def execute_tool(tool_name: str, request: ToolExecutionRequest) -> dict[str, Any]:
    settings = get_settings()
    registry = build_engine().tool_registry
    if registry is None:
        raise HTTPException(status_code=503, detail="Tool registry is unavailable")
    result = registry.execute(
        tool_name,
        request.arguments,
        ToolContext(workspace=settings.workspace_dir, approved=request.approved),
    )
    if result.status == "error" and result.error and result.error.startswith("Unknown tool"):
        raise HTTPException(status_code=404, detail=result.error)
    return {"status": result.status, "output": result.output, "error": result.error}


@app.get("/memory")
def list_memory(scope: str | None = None, project_id: str | None = None) -> list[dict[str, Any]]:
    return build_engine().memory.list_memories(scope=scope, project_id=project_id)


@app.get("/memory/search")
def search_memory(q: str, project_id: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
    try:
        return build_engine().memory.search_memories(q, project_id=project_id, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/memory/proposals")
def list_memory_proposals() -> list[dict[str, Any]]:
    return build_engine().memory.list_pending_proposals()


@app.post("/memory/proposals")
def propose_memory(request: MemoryProposalRequest) -> dict[str, str]:
    try:
        if request.scope == "project":
            if not request.project_id:
                raise ValueError("project_id is required for project-scoped memory")
            project = get_project_store().get_project(request.project_id)
            if project["is_archived"]:
                raise ValueError("Cannot add memory to an archived project")
        proposal_id = build_engine().memory.propose_memory(
            request.category,
            request.content,
            request.source,
            scope=request.scope,
            project_id=request.project_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"proposal_id": proposal_id, "status": "pending"}


@app.post("/memory/proposals/{proposal_id}/decision")
def decide_memory(proposal_id: str, request: MemoryDecisionRequest) -> dict[str, Any]:
    try:
        memory_id = build_engine().memory.decide_memory(proposal_id, request.approve)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"status": "approved" if request.approve else "rejected", "memory_id": memory_id}


@app.delete("/memory/{memory_id}")
def delete_memory(memory_id: str) -> dict[str, str]:
    try:
        build_engine().memory.delete_memory(memory_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"status": "deleted", "memory_id": memory_id}


@app.post("/chat", response_model=ChatReply)
def chat(request: ChatRequest) -> ChatReply:
    engine = build_engine()
    if request.project_id is not None:
        try:
            project = get_project_store().get_project(request.project_id)
            if project["is_archived"]:
                raise HTTPException(status_code=409, detail="Project is archived")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    session_id = request.session_id or engine.create_session(project_id=request.project_id)
    try:
        response = engine.chat(session_id, request.message, request.project_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (
        OllamaUnavailable,
        KnowledgeEngineUnavailable,
        KnowledgeRetrievalError,
        ResourceBusyError,
    ) as exc:
        recent_runs = engine.executions.list_runs(session_id=session_id, limit=1)
        run_id = recent_runs[0]["run_id"] if recent_runs else None
        raise HTTPException(
            status_code=503,
            detail={"message": str(exc), "session_id": session_id, "run_id": run_id},
        ) from exc
    return ChatReply(
        session_id=response.session_id,
        run_id=response.run_id,
        answer=response.answer,
        model=response.model,
        state=response.state.value,
        sources=[
            {
                "chunk_id": item.chunk_id,
                "citation_id": item.metadata.get("citation_id"),
                "source": item.source,
                "score": item.score,
                # Exact redacted excerpt that was supplied to the model, not the full corpus chunk.
                "content": item.content,
                "evidence_integrity": item.metadata.get("evidence_integrity"),
                "title": item.metadata.get("title"),
                "source_type": item.metadata.get("source_type", "knowledge_base"),
                "retrieval": item.metadata.get("atlas_retrieval"),
            }
            for item in response.sources
        ],
        diagnostics=response.diagnostics,
    )
