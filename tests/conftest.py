import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CHROMA_URL", raising=False)
    from app.main import app

    return TestClient(app)


@pytest.fixture()
def seeded_client(client):
    resp = client.post("/seed")
    assert resp.status_code == 200
    assert resp.json()["ingested"] == 8
    return client


def _ingest(client, title="Test doc", content="Cats sit on warm mats. Cats like warm mats and sunny windows."):
    resp = client.post("/documents", json={"title": title, "content": content})
    assert resp.status_code == 201, resp.text
    return resp.json()
