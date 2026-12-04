# RAG Pipeline with Hybrid Search

> Dense vector search plus BM25, merged with reciprocal rank fusion, reranked, and answered with citations. It runs with no key and no external service, and hosted providers plug in through one environment variable each.

> **Try it live:** [Open the live demo](https://rag-pipeline-hybrid-search.onrender.com)
>
> Ingest a document and ask it a question right in your browser. No setup, no key, no install.

**Stack:** Python 3.12 · FastAPI · SQLite · Prometheus · Docker

## What it does

Ingest documents and ask questions about them. Every chunk is indexed twice, once as a dense vector and once as BM25 term statistics, so retrieval catches both meaning and exact wording. The two rankings merge with reciprocal rank fusion, a reranker orders the leading candidates, and the answer quotes the passages it came from with citations a reader can check.

The defaults are deliberately self contained: a deterministic hash embedding, a local reranker, and a local answer builder that quotes retrieved sentences. Set an OpenAI key to switch embeddings and generation to hosted models, or an Anthropic key to switch generation to Claude Sonnet. The health endpoint always reports which backend is active, so there is never any doubt about what is running.

## How it works

```mermaid
flowchart LR
    Doc[Document] --> Chunk[Chunking]
    Chunk --> Emb[Embeddings]
    Emb --> Store[(SQLite store)]
    Q[Question] --> Dense[Dense retrieval]
    Q --> BM25[BM25]
    Store --> Dense
    Store --> BM25
    Dense --> Fusion[Reciprocal rank fusion]
    BM25 --> Fusion
    Fusion --> Rerank[Reranker]
    Rerank --> Answer[Answer with citations]
```

## Retrieval in four steps

| Step | What happens | Default |
| --- | --- | --- |
| Dense retrieval | Each chunk is a 384 dimension vector; cosine similarity ranks chunks against the question | Deterministic hash embedding, or OpenAI embeddings with a key |
| Sparse retrieval | BM25 scores chunks by term frequency, length, and term rarity | k1 1.5, b 0.75 |
| Fusion | Reciprocal rank fusion merges the two rankings; a passage ranked highly by both outscores one ranked highly by only one | Fusion constant 60 |
| Reranking | The leading candidates are scored again by embedding similarity plus query term overlap | Local reranker, or cross encoder with the package installed |

## API reference

| Method | Endpoint | Description |
| --- | --- | --- |
| POST | `/documents` | Ingest a document, returns it with its chunks |
| GET | `/documents` | List all documents with chunk counts |
| GET | `/documents/{id}` | Return one document with its chunks |
| DELETE | `/documents/{id}` | Delete a document and all of its chunks |
| POST | `/query` | Ask a question, returns an answer with citations and all four scores |
| GET | `/query/history` | List past queries with answers and citations |
| POST | `/seed` | Load the sample corpus, skipping titles already present |
| POST | `/evaluate` | Run the evaluation set, report recall and MRR |
| GET | `/health` | Status and the active backends |
| GET | `/metrics` | Prometheus counters and histograms |
| GET | `/` | Demo page, plain HTML with no external assets |

Ingestion accepts a title, content, optional metadata, and optional per document chunk size and chunk overlap. The defaults are a chunk size of 800 characters and an overlap of 100 characters. A query accepts a question and a top value, defaulting to 5, and returns the answer, the cited chunk identifiers, the full retrieved chunks with all four scores, and the retrieval latency in seconds.

## Configuration

| Variable | Default | Effect |
| --- | --- | --- |
| `RAG_DATA_DIR` | `./data` | Data directory for the SQLite database |
| `RAG_CHUNK_SIZE` | `800` | Default chunk size in characters |
| `RAG_CHUNK_OVERLAP` | `100` | Default chunk overlap in characters |
| `RAG_EMBEDDING_DIM` | `384` | Hash embedding dimension |
| `RAG_RRF_K` | `60` | Reciprocal rank fusion constant |
| `RAG_TOP_K` | `5` | Default chunks returned per query |
| `RAG_RERANKER` | `local` | Reranker selection |
| `RAG_LLM_MODEL` | `gpt-4o` | OpenAI chat model name |
| `OPENAI_API_KEY` | unset | Enables OpenAI embeddings and GPT 4o generation |
| `ANTHROPIC_API_KEY` | unset | Enables Claude Sonnet generation, takes priority for generation |
| `CHROMA_URL` | unset | Enables ChromaDB as the vector store |

With no keys set the health endpoint reports hash embeddings, the memory vector store, the local language model, and the local reranker. Setting an OpenAI key changes the embedding provider to OpenAI and the language model to OpenAI; setting an Anthropic key as well changes generation to Anthropic while embeddings stay with OpenAI; setting a Chroma URL changes the vector backend to Chroma.

## Evaluation

| Metric | Measured value |
| --- | --- |
| Recall at 5 | 1.000 |
| Mean reciprocal rank | 0.823 |

Measured on the built in evaluation set: 8 questions, one per seeded document, over a corpus of 8 documents and 8 chunks, top 5, fusion constant 60, chunk size 800, overlap 100, default hash embeddings. All 8 questions recalled their expected document in the top 5; the ranks of the first correct chunk were 4, 1, 1, 1, 1, 3, 1, and 1. The same measurement is available live from `POST /evaluate`, which also reported recall at 5 of 1.000 and MRR of 0.823 on a 10 document corpus during a live smoke test.

These numbers describe retrieval on this small seeded corpus with hash embeddings, which measure token overlap rather than deep meaning. A larger or more paraphrased corpus would score differently, and OpenAI embeddings would change the results as well. The harness makes that comparison easy: change a setting, run the script again, read the new numbers.

## Run it locally

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python scripts/seed.py
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open http://localhost:8000 for the demo page, or call the API directly:

```bash
curl -X POST http://localhost:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"title": "Vector databases", "content": "A vector database stores embeddings and answers nearest neighbour queries using an approximate nearest neighbour index such as HNSW."}'

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What does a vector database do?", "top_k": 5}'
```

## Evaluation script

```bash
.venv/bin/python scripts/evaluate.py
curl -X POST http://localhost:8000/evaluate -H "Content-Type: application/json" -d '{"top_k": 5}'
```

The script seeds the corpus if needed, runs retrieval for all 8 questions through the same pipeline the query endpoint uses, and prints recall at 5, mean reciprocal rank, and the rank of the first correct chunk for each question. A question counts as recalled when a chunk from the expected document appears in the top 5, and its reciprocal rank is one over the rank of the first such chunk.

## Docker

```bash
docker compose up --build
```

The image installs the pinned requirements and starts uvicorn on port 8000 with the data directory mounted as a volume. Compose adds an optional ChromaDB service on port 8001; the application does not use it unless `CHROMA_URL` is set, so the stack runs fully with the defaults and no external service.

## Deploying on Render

The `render.yaml` at the repository root defines a Python web service that installs the requirements and starts uvicorn on the port Render provides. It sets `PYTHON_VERSION` to 3.12.0 and `RAG_DATA_DIR` to the project data directory. No external service is needed: with no keys set the service runs on hash embeddings, the memory vector store, the local model, and the local reranker, and the demo page works immediately. Optional keys can be added as environment variables in the Render dashboard to enable OpenAI or Anthropic generation.

## Demo page

The demo page at the root route is a single plain HTML page served by the FastAPI application, with no build step and no external assets. It offers three actions: ingest a pasted document, ask a question, and load the sample corpus. Answers appear with cited chunks, and each chunk shows its dense, BM25, fusion, and rerank scores as bars, so a visitor can see exactly how retrieval ranked the passages behind an answer. The page calls the same `/documents` and `/query` endpoints as any other client.

## Tests

22 tests, all passing. Coverage: chunking behaviour including overlap and edge cases, BM25 ranking, deterministic hash embeddings, reciprocal rank fusion, reranking order, ingestion with listing, retrieval, and deletion, custom chunk sizes, the health endpoint backend report, Prometheus metrics, the query endpoint from ingestion to cited answer, query history recording, the empty corpus case, the evaluation endpoint with a real retrieval run, seed idempotency, and the demo page returning HTML that calls the documents and query endpoints. Tests run against a temporary data directory, so they never touch a real corpus.

```bash
.venv/bin/python -m pytest -q
```

## Project layout

```
app/main.py             FastAPI application, endpoints, metrics, demo page
app/static/index.html   Demo page served at the root route
app/config.py           Environment based configuration
app/store.py            SQLite persistence for documents, chunks, query history
app/chunking.py         Word boundary chunking with configurable size and overlap
app/embeddings.py       Deterministic hash embeddings and OpenAI embeddings
app/vector_store.py     Memory vector store and ChromaDB vector store
app/bm25.py             BM25 sparse retrieval
app/fusion.py           Reciprocal rank fusion
app/reranker.py         Local reranker and optional cross encoder reranker
app/retrieval.py        Hybrid retrieval pipeline
app/llm.py              Local, OpenAI, and Anthropic answer generation
app/seed_data.py        Seeded corpus, evaluation set, evaluation runner
scripts/evaluate.py     Command line evaluation runner
scripts/seed.py         Command line corpus seeder
tests/                  Pytest suite, 22 tests
requirements.txt        Pinned dependencies
Dockerfile              Container image for the service
docker-compose.yml      Application service with an optional ChromaDB service
render.yaml             Render web service definition
```

## Design decisions

### Defaults work with no key and no network

A retrieval system that cannot run without a paid API key is hard to try, hard to test, and hard to deploy, so the hash embedding, the local reranker, and the local answer builder are full implementations, not placeholders. Hosted providers layer on top of the same interfaces, and the default path is exercised by every test and by the demo, so it cannot quietly rot.

### The corpus lives in SQLite

The memory vector store rebuilds from SQLite on each retrieval. That trades a small amount of repeated work for a simple guarantee: the vector store always matches the persisted corpus, including after a restart, with no separate index file to keep in sync. The ChromaDB backend exists for deployments where a dedicated vector store is wanted.

### Every retrieval score is exposed

A RAG answer is only trustworthy when its evidence can be inspected, so each returned chunk carries its dense, BM25, fusion, and rerank scores, and the demo page displays all four as bars. The service is a teaching tool for hybrid search as well as a working one.

### Native FastAPI telemetry is disabled

The bundled telemetry crashes against the OpenTelemetry 1.46.0 API that FastAPI pulls in as a dependency, so the application turns telemetry off in the FastAPI constructor and serves Prometheus metrics separately. No OpenTelemetry package appears in the requirements file.

## Limitations

The hash embedding is a deliberate trade off: deterministic and free, but it measures token overlap rather than meaning, so it will not match paraphrases the way a trained embedding model does. Setting an OpenAI key replaces it with a trained model and no other code changes. The memory vector store rebuilds from SQLite on each retrieval, which is simple and correct at this scale but would need a persistent index for a corpus of millions of chunks. The local answer builder quotes the best matching sentences rather than composing new prose, which is precise and fully grounded, while the hosted language models compose fluent answers from the same retrieved passages. The cross encoder reranker is available behind an environment flag and requires the sentence transformers package, which is intentionally left out of the requirements to keep the default install light. Natural next steps are streaming answers, richer metadata filtering, and a larger evaluation set with paraphrased questions.
