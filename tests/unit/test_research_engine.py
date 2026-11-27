from atlas.research.engine import ResearchEngine
from atlas.tools.registry import ToolContext, ToolRisk, build_default_registry


class FakeSearchProvider:
    def search(self, query, max_results):
        assert query == "Qwen3 local tool calling"
        return [
            {
                "title": "Official Docs",
                "href": "https://docs.example.org/qwen",
                "body": "Tool API docs",
            },
            {
                "title": "Duplicate",
                "href": "https://docs.example.org/qwen",
                "body": "Duplicate URL",
            },
            {"title": "Unsafe", "href": "file:///etc/passwd", "body": "Should be ignored"},
            {
                "title": "Second",
                "url": "https://research.example.net/post",
                "snippet": "Research details",
            },
        ][: max_results + 2]


def test_research_engine_normalizes_and_filters_results():
    engine = ResearchEngine(FakeSearchProvider())
    result = engine.search(" Qwen3 local tool calling ", max_results=5)
    assert result["query"] == "Qwen3 local tool calling"
    assert len(result["results"]) == 2
    assert result["results"][0]["domain"] == "docs.example.org"
    assert result["results"][1]["url"] == "https://research.example.net/post"


def test_web_search_is_registered_as_read_only_tool():
    registry = build_default_registry(research_engine=ResearchEngine(FakeSearchProvider()))
    tool = next(item for item in registry.describe() if item["name"] == "web_search")
    assert tool["risk"] == ToolRisk.READ.value
    result = registry.execute(
        "web_search",
        {"query": "Qwen3 local tool calling"},
        ToolContext(workspace=__import__("pathlib").Path("."), origin="agent"),
    )
    assert result.status == "success"
    assert len(result.output["results"]) == 2
