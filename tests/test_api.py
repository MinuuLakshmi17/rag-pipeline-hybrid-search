from tests.conftest import _ingest


def test_ingest_list_get_delete(client):
    doc = _ingest(client)
    assert doc["chunks"]
    assert doc["chunks"][0]["text"]

    listed = client.get("/documents").json()
    assert len(listed) == 1
    assert listed[0]["id"] == doc["id"]
    assert listed[0]["chunk_count"] == len(doc["chunks"])

    fetched = client.get(f"/documents/{doc['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["title"] == "Test doc"

    deleted = client.delete(f"/documents/{doc['id']}")
    assert deleted.status_code == 200
    assert client.get(f"/documents/{doc['id']}").status_code == 404
    assert client.get("/documents").json() == []


def test_get_missing_document_404(client):
    assert client.get("/documents/nope").status_code == 404


def test_delete_missing_document_404(client):
    assert client.delete("/documents/nope").status_code == 404


def test_ingest_with_custom_chunk_size(client):
    doc = _ingest(client, content="word " * 200)
    default = client.post(
        "/documents", json={"title": "big", "content": "word " * 200, "chunk_size": 50, "chunk_overlap": 5}
    ).json()
    assert len(default["chunks"]) > len(doc["chunks"])


def test_health_reports_default_backends(client):
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["embedding_provider"] == "hash"
    assert health["vector_backend"] == "memory"
    assert health["llm_provider"] == "local"
    assert health["reranker"] == "local"


def test_metrics_exposes_counters(client):
    _ingest(client)
    body = client.get("/metrics").text
    assert "rag_documents_ingested_total" in body
    assert "rag_queries_total" in body
    assert "rag_retrieval_latency_seconds" in body


def test_query_end_to_end_cites_right_chunk(seeded_client):
    resp = seeded_client.post(
        "/query", json={"question": "What does BM25 do with rare terms?", "top_k": 5}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["answer"]
    assert data["citations"]
    assert data["citations"][0] == data["chunks"][0]["id"]
    # The BM25 document should be among the retrieved chunks.
    texts = " ".join(c["text"] for c in data["chunks"])
    assert "BM25" in texts
    # Every citation in the answer text refers to a retrieved chunk.
    assert any(cid in data["answer"] for cid in data["citations"])


def test_query_history_records_queries(seeded_client):
    seeded_client.post("/query", json={"question": "What is hybrid search?"})
    history = seeded_client.get("/query/history").json()
    assert len(history) == 1
    assert history[0]["question"] == "What is hybrid search?"
    assert history[0]["chunk_ids"]


def test_query_on_empty_corpus_returns_no_passages(client):
    resp = client.post("/query", json={"question": "anything at all"})
    assert resp.status_code == 200
    assert resp.json()["chunks"] == []
    assert "No relevant passages" in resp.json()["answer"]


def test_evaluate_endpoint_measures_real_retrieval(seeded_client):
    resp = seeded_client.post("/evaluate", json={"top_k": 5})
    assert resp.status_code == 200
    data = resp.json()
    assert data["n_questions"] == 8
    assert data["corpus_documents"] == 8
    assert 0.0 <= data["recall_at_k"] <= 1.0
    assert 0.0 <= data["mrr"] <= 1.0
    assert len(data["results"]) == 8
    assert data["recall_at_k"] > 0.5


def test_seed_is_idempotent(seeded_client):
    second = seeded_client.post("/seed")
    assert second.json()["ingested"] == 0
    assert len(seeded_client.get("/documents").json()) == 8


def test_demo_page_returns_html(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Hybrid Search RAG Demo" in resp.text
    assert "fetch('/documents'" in resp.text
    assert "fetch('/query'" in resp.text
    assert "cdn" not in resp.text.lower()
