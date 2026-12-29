from fastapi.testclient import TestClient

from review_insight.api import app
from review_insight.config import reload_settings
from review_insight.knowledge import reset_knowledge_base


def test_health_and_analyze(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    reload_settings()
    reset_knowledge_base()
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["demo_mode"] is True

    resp = client.post("/analyze", json={"use_sample": True})
    assert resp.status_code == 200
    data = resp.json()
    assert data["clean_count"] >= 40
    ask = client.post("/ask", json={"question": "物流延迟怎么处理？"})
    assert ask.status_code == 200
    assert ask.json()["answer"]
