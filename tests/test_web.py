from fastapi.testclient import TestClient

from rag_system.rag import AnswerResult, AnswerSource, IngestStats
from rag_system.web.app import create_app


def test_web_health_and_ask_smoke():
    class FakeVectorStore:
        def count(self):
            return 1

    class FakePipeline:
        vector_store = FakeVectorStore()

        def ask(self, question, top_k=None):
            return AnswerResult(
                answer=f"回答: {question}",
                sources=[
                    AnswerSource(
                        citation_id="来源1",
                        filename="demo.md",
                        source="/tmp/demo.md",
                        chunk_id="demo::chunk-0",
                        score=0.9,
                        preview="demo",
                    )
                ],
                provider="fake",
                model="fake",
                latency_ms=1.0,
            )

        def ingest(self, source_dir=None, reset=True):
            return IngestStats(source_dir="/tmp/raw", document_count=1, chunk_count=1, collection_count=1)

    client = TestClient(create_app(lambda: FakePipeline()))

    root = client.get("/")
    health = client.get("/api/health")
    ask = client.post("/api/ask", json={"question": "什么是 RAG？", "top_k": 1})
    ingest = client.post("/api/ingest", json={"reset": True})

    assert root.status_code == 200
    assert "RAG System" in root.text
    assert health.status_code == 200
    assert ask.status_code == 200
    assert ask.json()["sources"][0]["citation_id"] == "来源1"
    assert ingest.json()["chunk_count"] == 1
