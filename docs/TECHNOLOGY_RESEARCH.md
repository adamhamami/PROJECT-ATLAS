# PROJECT ATLAS — Technology research notes

**Checked:** 2026-11-23. This is a selection memo, not a claim that any dependency has been installed or integrated.

## Preliminary decisions

| Technology | Relevant official evidence | Current decision |
|---|---|---|
| LangGraph | Current repository metadata shows LangGraph 1.2.20, Python `>=3.10`, MIT, and a graph/checkpoint/prebuilt dependency split. | Candidate for the single orchestrator. Do not install until the LLM adapter and checkpoint needs are tested. |
| Qwen-Agent | Official README offers optional RAG, GUI, code interpreter and MCP extras and supports serving Qwen models through a model service. | Evaluate as Qwen-specific tool-calling adapter; do not run beside LangGraph as a second orchestrator. |
| Unsloth | Official repository currently documents Windows, Linux/WSL and macOS installation, and its Qwen training guide covers Qwen3. | Candidate for a separate offline fine-tuning experiment. Never assume 8 GB VRAM guarantees stable 8B training. |
| LLaMA-Factory | Official README lists Python 3.11+, PyTorch/Transformers requirements and estimated VRAM. Its table estimates 7B QLoRA at 10 GB for 8-bit and 6 GB for 4-bit. | Alternative experiment only. 8 GB target is tight once runtime, context, optimizer state and Windows overhead are considered. |
| DeepEval | Official README states Python >=3.9 and offers LLM/agent test cases. | Optional evaluator; assess cloud account/telemetry implications before enabling. |
| RAGAS | Official pyproject states Python >=3.9 and depends on a substantial LangChain ecosystem plus judge-model components. | Optional RAG metric layer after Gold Set adjudication; not a replacement for deterministic Hit@K/MRR tests. |
| MLflow | Official changelog records MLflow 3.18.0 on 2026-11-02; official project metadata requires Python >=3.11. | Candidate for experiment tracking/evaluation. Defer server deployment until its local resource footprint is measured. |
| Langfuse | Official Python SDK release page lists v5.2.0; current SDK uses OpenTelemetry. Self-hosting docs describe Docker Compose and note that the simple Compose deployment is not HA and lacks backup functionality. | Defer. Useful UI, but extra services and storage are unnecessary for the first local MVP. |

## Consequences for this project

1. Use one orchestration framework only. LangGraph is the current candidate because state, checkpointing and human interruption match the intended workflows.
2. Do not add a vector database. The existing FAISS corpus remains the knowledge substrate.
3. Keep deterministic retrieval metrics separate from LLM-as-a-judge metrics.
4. Avoid self-hosting Langfuse or MLflow as a default background stack on a 16 GB laptop. Start with local structured logs and experiment artifacts.
5. Keep training dependencies outside the runtime environment. The fine-tuning stack should be isolated from the daily assistant.
6. Use Python 3.11.x for the target Windows runtime until a complete dependency wheel matrix is verified. The Work container's Python 3.13.5 does not establish target-machine compatibility.

## Official sources

- LangGraph package metadata: https://github.com/langchain-ai/langgraph/blob/main/libs/langgraph/pyproject.toml
- LangGraph releases: https://github.com/langchain-ai/langgraph/releases
- Qwen-Agent README: https://github.com/QwenLM/Qwen-Agent/blob/main/README.md
- Unsloth README: https://github.com/unslothai/unsloth
- Qwen3 Unsloth training guide: https://github.com/QwenLM/Qwen3/blob/main/docs/source/training/unsloth.md
- LLaMA-Factory requirements and VRAM table: https://github.com/hiyouga/LLaMA-Factory/blob/main/README.md
- DeepEval README: https://github.com/confident-ai/deepeval/blob/main/README.md
- RAGAS package metadata: https://github.com/vibrantlabsai/ragas/blob/main/pyproject.toml
- MLflow changelog: https://github.com/mlflow/mlflow/blob/master/CHANGELOG.md
- MLflow package metadata: https://github.com/mlflow/mlflow/blob/master/pyproject.toml
- Langfuse Python SDK: https://github.com/langfuse/langfuse-python
- Langfuse self-hosting: https://github.com/langfuse/langfuse

## Not yet verified

- Exact current PyPI versions and wheel availability for every dependency on Windows + Python 3.11.
- Ollama's exact Qwen3 function/tool-calling behavior with the user's installed model alias.
- FAISS Windows wheel compatibility and real index loading.
- CUDA/PyTorch/bitsandbytes/Unsloth matrix on the exact target GPU/driver (the latest user-reported GPU is RTX 3050 Laptop 4 GiB; historical benchmark material also mentions RTX 4060 8 GiB).
- Actual RAM/VRAM consumption for simultaneous chat, embeddings and reranking.
- Whether Qwen-Agent's current tool-calling implementation is more reliable than a direct Ollama adapter for the target model.


## Qwen3 native tool calling — implementation note

The official Ollama `/api/chat` schema supports a `tools` array, returns structured `message.tool_calls`, and accepts assistant tool-call messages followed by `role: tool` messages with `tool_name`. The official Qwen3 concepts guide describes Hermes-style function calling and recommends Qwen-Agent as a wrapper when tool-use support is incomplete.

A November 2026 Ollama issue reports a Windows/Qwen3 tool-call parsing failure on Ollama 0.40.13, including an empty assistant content field and missing `tool_calls`; a user reported `OLLAMA_GO_TEMPLATE=false` as a workaround for `qwen3:8b`. This is a version-specific community issue, not a universal fix. PROJECT ATLAS does **not** set that environment variable automatically. It detects empty/unstructured tool-call responses and returns an explicit error.

The current implementation sends only the read-only workspace-file tool to Qwen. Write tools are not exposed to the model, and code execution is not registered without a real sandbox. The tool-call loop is bounded to three rounds and four calls per user turn. Tests use mocked Ollama responses; the target Qwen3 model must still be tested directly.

Official references:
- Ollama tool calling: https://github.com/ollama/ollama/blob/main/docs/capabilities/tool-calling.mdx
- Ollama API schema: https://github.com/ollama/ollama/blob/main/docs/api.md
- Qwen3 tool calling concepts: https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/concepts.md
- Qwen-Agent parser guide: https://github.com/QwenLM/Qwen-Agent/blob/main/qwen-agent-docs/website/content/en/guide/get_started/quickstart.md
- Ollama issue report: https://github.com/ollama/ollama/issues/19524


## Web search provider

The local research tool is provider-agnostic. The first optional adapter is the `ddgs` Python package, imported lazily and enabled only with `ATLAS_RESEARCH_ENABLED=true`. It returns bounded snippets and URLs; it does not execute page scripts or automatically trust page content. Live search is not tested in the offline Work environment.

- DDGS project: https://github.com/deedy5/ddgs


## FAISS on Windows

The official FAISS installation guide continues to document Conda as the supported installation path and lists Windows x86-64 for CPU-only FAISS. PyPI currently publishes `faiss-cpu` wheels for CPython 3.11/3.12/3.13 on Windows x86-64, including release 1.16.0. The project constrains the dependency to `>=1.15.1,<1.17` so the resolver selects the current tested wheel line rather than an unbounded future release. The actual Windows import and compatibility with the supplied FAISS index remain a target-machine acceptance test.

References:
- FAISS official installation guide: https://github.com/facebookresearch/faiss/blob/main/INSTALL.md
- PyPI `faiss-cpu` release files: https://pypi.org/project/faiss-cpu/
