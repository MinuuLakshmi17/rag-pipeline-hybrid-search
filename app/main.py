"""FastAPI application for rag-pipeline-hybrid-search."""

import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from . import config
from .chunking import chunk_text
from .embeddings import embed_texts
from .llm import generate_answer
from .retrieval import retrieve
from .seed_data import run_evaluation, seed_corpus
from .store import get_store

app = FastAPI(
    title="rag-pipeline-hybrid-search",
    version="1.0.0",
    # FastAPI 0.165.1 ships native telemetry that crashes against the
    # opentelemetry 1.46.0 API it pulls in as a dependency, so it is
    # switched off here. Prometheus metrics are served separately.
    telemetry={"tracing": False, "metrics": False, "logs": False, "operation_spans": False},
)

QUERIES_TOTAL = Counter("rag_queries_total", "Total queries handled")
DOCUMENTS_TOTAL = Counter("rag_documents_ingested_total", "Total documents ingested")
RETRIEVAL_LATENCY = Histogram(
    "rag_retrieval_latency_seconds", "Retrieval latency in seconds"
)
QUERY_LATENCY = Histogram("rag_query_latency_seconds", "End to end query latency in seconds")


class DocumentIn(BaseModel):
    title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    metadata: dict = Field(default_factory=dict)
    chunk_size: int | None = None
    chunk_overlap: int | None = None


class QueryIn(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = 5


class EvaluateIn(BaseModel):
    top_k: int = 5


def _public_chunk(chunk: dict) -> dict:
    return {
        "id": chunk["id"],
        "doc_id": chunk["doc_id"],
        "chunk_index": chunk["chunk_index"],
        "text": chunk["text"],
        "metadata": chunk.get("metadata", {}),
        "dense_score": chunk.get("dense_score"),
        "bm25_score": chunk.get("bm25_score"),
        "fusion_score": chunk.get("fusion_score"),
        "rerank_score": chunk.get("rerank_score"),
    }


def _public_document(doc: dict) -> dict:
    public = dict(doc)
    public["chunks"] = [
        {k: v for k, v in chunk.items() if k != "embedding"}
        for chunk in doc.get("chunks", [])
    ]
    return public


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "embedding_provider": config.embedding_provider(),
        "vector_backend": config.vector_backend(),
        "llm_provider": config.llm_provider(),
        "reranker": config.reranker_provider(),
    }


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/documents", status_code=201)
def create_document(payload: DocumentIn) -> dict:
    store = get_store()
    doc = store.create_document(payload.title, payload.content, payload.metadata)
    size = payload.chunk_size or config.chunk_size()
    overlap = payload.chunk_overlap if payload.chunk_overlap is not None else config.chunk_overlap()
    chunks = chunk_text(payload.content, size, overlap)
    embeddings = embed_texts(chunks)
    for index, (text, emb) in enumerate(zip(chunks, embeddings)):
        store.add_chunk(doc["id"], index, text, emb, payload.metadata)
    DOCUMENTS_TOTAL.inc()
    doc = store.get_document(doc["id"])
    return _public_document(doc)  # type: ignore[arg-type]


@app.get("/documents")
def list_documents() -> list[dict]:
    return get_store().list_documents()


@app.get("/documents/{doc_id}")
def get_document(doc_id: str) -> dict:
    doc = get_store().get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="document not found")
    return _public_document(doc)


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> dict:
    if not get_store().delete_document(doc_id):
        raise HTTPException(status_code=404, detail="document not found")
    return {"deleted": doc_id}


@app.post("/query")
def query(payload: QueryIn) -> dict:
    started = time.perf_counter()
    chunks, retrieval_latency = retrieve(payload.question, top_k=payload.top_k)
    RETRIEVAL_LATENCY.observe(retrieval_latency)
    answer = generate_answer(payload.question, chunks)
    latency_ms = (time.perf_counter() - started) * 1000.0
    QUERY_LATENCY.observe(latency_ms / 1000.0)
    QUERIES_TOTAL.inc()
    chunk_ids = [c["id"] for c in chunks]
    get_store().record_query(payload.question, answer, chunk_ids, latency_ms)
    return {
        "question": payload.question,
        "answer": answer,
        "citations": chunk_ids,
        "chunks": [_public_chunk(c) for c in chunks],
        "retrieval_latency_seconds": retrieval_latency,
        "latency_ms": latency_ms,
    }


@app.get("/query/history")
def query_history(limit: int = 50) -> list[dict]:
    return get_store().list_query_history(limit=limit)


@app.post("/seed")
def seed() -> dict:
    ingested = seed_corpus()
    return {"ingested": len(ingested), "titles": [d["title"] for d in ingested]}


@app.post("/evaluate")
def evaluate(payload: EvaluateIn | None = None) -> dict:
    top_k = payload.top_k if payload else 5
    return run_evaluation(top_k=top_k)


DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Hybrid Search RAG Demo</title>
<style>
body { font-family: Georgia, serif; max-width: 760px; margin: 2em auto; padding: 0 1em; color: #222; }
h1 { font-size: 1.6em; }
textarea, input { width: 100%; box-sizing: border-box; padding: 0.5em; margin: 0.3em 0; font-size: 1em; }
button { padding: 0.6em 1.2em; font-size: 1em; cursor: pointer; }
.chunk { border: 1px solid #ccc; padding: 0.6em; margin: 0.5em 0; background: #fafafa; }
.scores { font-size: 0.85em; color: #555; }
#answer { white-space: pre-wrap; background: #f0f4f8; padding: 0.8em; margin-top: 0.5em; }
</style>
</head>
<body>
<h1>Hybrid Search RAG Demo</h1>
<p>Paste a document to ingest it, then ask a question. Retrieval combines dense embeddings with BM25 through reciprocal rank fusion, then reranks the candidates before the answer is generated with citations.</p>

<h2>1. Ingest a document</h2>
<input id="title" placeholder="Document title" value="Sample note">
<textarea id="content" rows="5" placeholder="Document text">Vector databases store embeddings and answer nearest neighbour queries quickly using an approximate nearest neighbour index such as HNSW.</textarea>
<button onclick="ingest()">Ingest document</button>
<p id="ingestStatus"></p>

<h2>2. Ask a question</h2>
<input id="question" placeholder="Your question" value="What does a vector database do?">
<button onclick="ask()">Ask</button>
<div id="answer"></div>
<div id="chunks"></div>

<h2>3. Seeded corpus</h2>
<button onclick="seed()">Load sample corpus</button>
<p id="seedStatus"></p>

<script>
async function ingest() {
  const res = await fetch('/documents', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      title: document.getElementById('title').value,
      content: document.getElementById('content').value
    })
  });
  const data = await res.json();
  document.getElementById('ingestStatus').textContent =
    res.ok ? 'Ingested document ' + data.id + ' with ' + data.chunks.length + ' chunk(s).'
           : 'Error: ' + JSON.stringify(data);
}
async function ask() {
  const res = await fetch('/query', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({question: document.getElementById('question').value, top_k: 5})
  });
  const data = await res.json();
  document.getElementById('answer').textContent = data.answer || JSON.stringify(data);
  const box = document.getElementById('chunks');
  box.innerHTML = '';
  (data.chunks || []).forEach(function (c) {
    const div = document.createElement('div');
    div.className = 'chunk';
    div.innerHTML = '<strong>' + c.id + '</strong><p>' + c.text + '</p>'
      + '<p class="scores">dense ' + (c.dense_score ?? 0).toFixed(3)
      + ' | bm25 ' + (c.bm25_score ?? 0).toFixed(3)
      + ' | fusion ' + (c.fusion_score ?? 0).toFixed(4)
      + ' | rerank ' + (c.rerank_score ?? 0).toFixed(3) + '</p>';
    box.appendChild(div);
  });
}
async function seed() {
  const res = await fetch('/seed', {method: 'POST'});
  const data = await res.json();
  document.getElementById('seedStatus').textContent =
    'Seeded ' + data.ingested + ' new document(s).';
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def demo_page() -> str:
    return DEMO_HTML
