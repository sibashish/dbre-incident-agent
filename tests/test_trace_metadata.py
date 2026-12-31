"""Every graph run carries its tenant in the trace metadata and tags (build tracker A10)."""
from incident_agent_langgraph import invoke_graph
from tenancy import tenant_scope


class FakeGraph:
    checkpointer = None

    def __init__(self):
        self.configs = []

    def invoke(self, graph_input, config=None, control=None):
        self.configs.append(config)
        return {}


def test_run_is_tagged_with_its_tenant():
    graph = FakeGraph()
    with tenant_scope("acme"):
        invoke_graph(graph, {"symptom": "x"}, "t1")
    with tenant_scope("globex"):
        invoke_graph(graph, {"symptom": "x"}, "t2")
    first, second = graph.configs
    assert first["metadata"]["tenant_id"] == "acme" and first["tags"] == ["tenant:acme"]
    assert second["metadata"]["tenant_id"] == "globex" and second["tags"] == ["tenant:globex"]
    assert first["configurable"] == {"thread_id": "t1"}

