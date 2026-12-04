# rag pipeline hybrid search

<p align="justify">This project is a complete retrieval augmented generation service built with FastAPI and Python 3.12. It ingests documents, chunks them, indexes every chunk for both dense and sparse retrieval, fuses the two rankings, reranks the candidates, and generates an answer that cites the exact chunks it was drawn from. The default configuration runs entirely on the local machine with no API key, no network call, and no external service, while optional environment variables switch the embedding provider, the vector store, the reranker, and the language model to hosted services when those are available.</p>

<p align="justify">The system is designed to be read as production shaped code rather than a demonstration sketch. Persistence is SQLite, metrics are Prometheus, evaluation is a real measured run over a seeded corpus, and the test suite exercises every layer from chunking through the query endpoint. The demo page served at the root route uses the same public API as any other client, so everything a visitor sees in the browser is the behaviour of the service itself.</p>

## Overview

<p align="justify">A question answering system is only as good as its retrieval. A single retrieval method misses things: dense retrieval understands meaning but can overlook an exact keyword, while keyword retrieval finds exact terms but cannot recognise a synonym. This service runs both methods on every query and merges their rankings with reciprocal rank fusion, then applies a reranking pass before generation. The result is a short list of passages that are strong on both meaning and exact wording, and an answer that quotes those passages with citations a reader can check.</p>

<p align="justify">The service keeps its dependencies light on purpose. The default embedding is a deterministic hash embedding, the default reranker is a local scorer, and the default language model builds answers from the retrieved passages themselves. Each of those defaults can be replaced by a hosted provider through one environment variable, and the health endpoint always reports which backend is active so there is never any doubt about what is running.</p>

## Architecture

<p align="justify">A request enters through the FastAPI application in app main, which owns routing, request validation, metrics, and the demo page. Document ingestion splits text into chunks, embeds each chunk, and stores the document, its chunks, and the embeddings in SQLite. Retrieval reads the chunks back, runs dense search over the vector store and BM25 over the same chunks, fuses the rankings, reranks the leading candidates, and hands the top passages to the language model layer. Query history is recorded in the same SQLite database, so past questions and their citations remain available after a restart.</p>

```
Client or demo page
  -> FastAPI app (app/main.py)
    -> Ingestion: chunking + embeddings -> SQLite store
    -> Retrieval: dense vector search + BM25 -> reciprocal rank fusion -> reranker
    -> Generation: local model, OpenAI, or Anthropic
    -> SQLite query history and Prometheus metrics
```

<p align="justify">Each layer lives in its own module and can be understood and tested in isolation. Chunking knows nothing about embeddings, BM25 knows nothing about the vector store, and the fusion function takes ranked lists of identifiers and returns a fused ranking, which keeps the pipeline easy to reason about and easy to extend.</p>

## How retrieval works

<p align="justify">Dense retrieval represents every chunk as a vector in 384 dimensions. By default the vector comes from a deterministic hash embedding: each token is hashed to a position in the vector, the vector is normalised, and cosine similarity measures how close a query is to a chunk. The same text always produces the same vector, which makes retrieval reproducible. When an OpenAI key is present the service instead calls the OpenAI embeddings API and stores those vectors, with no other code changing.</p>

<p align="justify">Sparse retrieval is BM25, implemented in this project with the standard settings of k1 1.5 and b 0.75. It scores a chunk by how often the query terms appear in it, adjusted for chunk length and for how rare each term is across the corpus. BM25 is fast, needs no training, and is strong on queries that contain distinctive keywords or proper names.</p>

<p align="justify">Hybrid fusion combines the two rankings with reciprocal rank fusion and a fusion constant of 60 by default. A chunk ranked first by one method contributes 1 over 61, a chunk ranked second contributes 1 over 62, and so on, with scores summed across both rankings. A passage ranked highly by both dense and sparse retrieval therefore outscores a passage ranked highly by only one, which is exactly the behaviour a hybrid system should have. The fusion constant is configurable through the RAG RRF K environment variable.</p>

<p align="justify">Reranking is the final ranking pass. The default local reranker scores each candidate by combining its embedding cosine similarity with the query and the share of query terms it contains, each weighted equally. A cross encoder reranker can be selected with the RAG RERANKER environment variable; it is used only when the sentence transformers package is importable, and otherwise the service falls back to the local reranker and reports local on the health endpoint.</p>

## Generation and citations

<p align="justify">Generation receives the top reranked chunks and the original question. The default local model selects the sentences from those chunks that share the most terms with the question and presents them with their chunk identifiers as citations. When an Anthropic key is set the answer comes from Claude Sonnet, and when only an OpenAI key is set it comes from GPT 4o, in both cases with the same retrieved context and the same instruction to cite chunk identifiers for every claim. The citation discipline is the same in every mode: an answer is a claim about specific passages, and each passage can be traced back to its source document.</p>

## API reference

<p align="justify">All endpoints return JSON except the demo page, which returns HTML, and the metrics endpoint, which returns Prometheus text format. Document responses include the stored chunks without their embedding vectors, so responses stay compact.</p>

```
POST   /documents            Ingest a document and return it with its chunks
GET    /documents            List all documents with their chunk counts
GET    /documents/{id}       Return one document with its chunks
DELETE /documents/{id}       Delete a document and all of its chunks
POST   /query                Ask a question, return an answer with citations
GET    /query/history        List past queries with their answers and citations
POST   /seed                 Load the sample corpus, skipping titles already present
POST   /evaluate             Run the evaluation set and report recall and MRR
GET    /health               Report status and the active backends
GET    /metrics              Prometheus counters and histograms
GET    /                   Demo page, plain HTML with no external assets
```

<p align="justify">Ingestion accepts a title, content, optional metadata, and optional per document chunk size and chunk overlap. The defaults are a chunk size of 800 characters and an overlap of 100 characters, both configurable through environment variables. A query accepts a question and a top k value, defaulting to 5, and returns the answer, the cited chunk identifiers, the full retrieved chunks with all four scores, and the retrieval latency in seconds.</p>

## Configuration

<p align="justify">Every setting is an environment variable, and every default is chosen so the service runs with no external service at all. The data directory defaults to a data folder beside the working directory and holds the SQLite database, so the corpus and the query history survive a restart in the same directory.</p>

```
RAG_DATA_DIR       Data directory for the SQLite database, default ./data
RAG_CHUNK_SIZE     Default chunk size in characters, default 800
RAG_CHUNK_OVERLAP  Default chunk overlap in characters, default 100
RAG_EMBEDDING_DIM  Hash embedding dimension, default 384
RAG_RRF_K          Reciprocal rank fusion constant, default 60
RAG_TOP_K          Default number of chunks returned per query, default 5
RAG_RERANKER       Reranker selection, local or cross-encoder, default local
RAG_LLM_MODEL      OpenAI chat model name, default gpt-4o
OPENAI_API_KEY     Enables OpenAI embeddings and GPT 4o generation
ANTHROPIC_API_KEY  Enables Claude Sonnet generation, takes priority for generation
CHROMA_URL         Enables ChromaDB as the vector store, for example http://localhost:8001
```

<p align="justify">The health endpoint reports the active backends in plain terms. With no keys set it reports hash embeddings, the memory vector store, the local language model, and the local reranker. Setting an OpenAI key changes the embedding provider to OpenAI and the language model to OpenAI; setting an Anthropic key as well changes generation to Anthropic while embeddings stay with OpenAI; setting a Chroma URL changes the vector backend to Chroma.</p>

## Evaluation results

<p align="justify">Evaluation is a real run, not a claim. The built in evaluation set contains 8 questions, one per seeded document, and each question names the document that holds its answer. The evaluation script seeds the corpus, runs retrieval for every question through the same pipeline the query endpoint uses, and measures recall at 5 and mean reciprocal rank. A question counts as recalled when a chunk from the expected document appears in the top 5, and its reciprocal rank is one over the rank of the first such chunk.</p>

<p align="justify">The measured results at the default settings, with a corpus of 8 documents and 8 chunks, a top k of 5, a fusion constant of 60, a chunk size of 800 characters, an overlap of 100 characters, and the default hash embeddings, are a recall at 5 of 1.000 and a mean reciprocal rank of 0.823. All 8 questions recalled their expected document in the top 5, and the ranks of the first correct chunk were 4, 1, 1, 1, 1, 3, 1, and 1. The evaluation endpoint reports the same measurement live, and it also reported a recall at 5 of 1.000 and a mean reciprocal rank of 0.823 when run against a corpus of 10 documents after two extra documents had been ingested during a live smoke test.</p>

<p align="justify">The numbers above describe retrieval on this small seeded corpus with the default hash embeddings, and they should be read in that context. Hash embeddings measure token overlap rather than deep meaning, so a larger or more paraphrased corpus would score differently, and switching to OpenAI embeddings would change the results as well. The value of the evaluation harness is that it makes that comparison easy: change a setting, run the script again, and read the new numbers.</p>

## Live smoke test

<p align="justify">A live smoke test booted the real server with a fresh throwaway data directory and exercised it with curl. The health endpoint returned 200 and reported the hash, memory, local, and local backends. The seed endpoint loaded 8 documents. Two further documents were ingested and returned 201, one about cats and one about dogs. A query asking where cats sleep returned the cats chunk as the top citation with an answer quoting that chunk, and a query about BM25 returned the BM25 and hybrid search chunks first. The demo page returned 200 with 3257 bytes of HTML. The metrics endpoint showed 2 documents ingested and 2 queries handled. The query about cats completed with a retrieval latency of 0.0038 seconds and a total query latency of 3.93 milliseconds. Restarting the server against the same data directory preserved all 10 documents, and the same cats query again returned the cats chunk as its top citation.</p>

## Running locally

<p align="justify">Python 3.12 is required. The steps below create a virtual environment, install the pinned dependencies, run the tests, seed the sample corpus, and start the server on port 8000.</p>

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python scripts/seed.py
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

<p align="justify">Once the server is running, open http://localhost:8000 in a browser for the demo page, or call the API directly. The examples below ingest a document and ask a question about it.</p>

```
curl -X POST http://localhost:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"title": "Vector databases", "content": "A vector database stores embeddings and answers nearest neighbour queries using an approximate nearest neighbour index such as HNSW."}'

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What does a vector database do?", "top_k": 5}'
```

## Running the evaluation

<p align="justify">The evaluation script seeds the corpus if needed, runs retrieval for all 8 questions, and prints recall at 5, mean reciprocal rank, and the rank of the first correct chunk for each question. The endpoint form of the same measurement is a POST to /evaluate, which accepts an optional top k value.</p>

```
.venv/bin/python scripts/evaluate.py
curl -X POST http://localhost:8000/evaluate -H "Content-Type: application/json" -d '{"top_k": 5}'
```

## Running with Docker

<p align="justify">The Docker image installs the pinned requirements and starts uvicorn on port 8000 with the data directory mounted as a volume. Docker Compose adds an optional ChromaDB service on port 8001; the application service does not use it unless CHROMA URL is set in the compose file, so the stack runs fully with the defaults and no external service. To use ChromaDB, uncomment the CHROMA URL line in docker compose and restart the application service.</p>

```
docker compose up --build
docker build -t rag-pipeline-hybrid-search .
docker run -p 8000:8000 -v rag_data:/app/data rag-pipeline-hybrid-search
```

## Deploying on Render

<p align="justify">The render.yaml file in the repository root defines a Python web service that installs the requirements and starts uvicorn on the port Render provides. The deployment needs no external service: with no keys set, the service runs on hash embeddings, the memory vector store, the local language model, and the local reranker, and the demo page works immediately. Optional keys can be added as environment variables in the Render dashboard to enable OpenAI or Anthropic generation.</p>

```
services:
  - type: web
    name: rag-pipeline-hybrid-search
    env: python
    buildCommand: pip install -r requirements.txt
    startCommand: uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

## Demo page

<p align="justify">The demo page at the root route is a single plain HTML page served by the FastAPI application with no build step, no external assets, and no content delivery network links. It offers three actions: ingest a pasted document, ask a question, and load the sample corpus. Answers appear with their cited chunks, and each chunk shows its dense score, BM25 score, fusion score, and rerank score, so a visitor can see exactly how retrieval ranked the passages behind an answer. The page calls the same /documents and /query endpoints as any other client.</p>

## Testing

<p align="justify">The test suite contains 22 tests and all 22 pass. It covers chunking behaviour including overlap and edge cases, BM25 ranking, deterministic hash embeddings, reciprocal rank fusion, reranking order, document ingestion with listing, retrieval, and deletion, custom chunk sizes, the health endpoint backend report, Prometheus metrics, the query endpoint from ingestion to cited answer, query history recording, the empty corpus case, the evaluation endpoint with a real retrieval run, seed idempotency, and the demo page returning HTML that calls the documents and query endpoints. Tests run against a temporary data directory, so they never touch a real corpus.</p>

```
.venv/bin/python -m pytest -q
```

## Project layout

<p align="justify">The layout keeps the application code, the evaluation scripts, and the tests separate, with deployment files at the repository root.</p>

```
app/main.py             FastAPI application, endpoints, metrics, demo page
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

<p align="justify">The first decision was that the default path must work with no key and no network. A retrieval system that cannot run without a paid API key is hard to try, hard to test, and hard to deploy, so the hash embedding, the local reranker, and the local answer builder are first class implementations rather than placeholders. The hosted providers are layered on top of the same interfaces, which keeps the code honest: the default path is exercised by every test and by the demo, so it cannot quietly rot.</p>

<p align="justify">The second decision was to keep the corpus in SQLite and rebuild the memory vector store from it on each retrieval. That trades a small amount of repeated work for a simple guarantee, namely that the vector store always matches the persisted corpus, including after a restart, with no separate index file to keep in sync. For a corpus of this size the cost is negligible, and the ChromaDB backend exists for deployments where a dedicated vector store is wanted.</p>

<p align="justify">The third decision was to expose every retrieval score in the query response. A RAG answer is only trustworthy when its evidence can be inspected, so each returned chunk carries its dense score, its BM25 score, its fusion score, and its rerank score. The demo page displays all four, which turns the service into a teaching tool for hybrid search as well as a working one.</p>

<p align="justify">The fourth decision was to disable the native telemetry bundled with FastAPI 0.165.1. That telemetry crashes against the OpenTelemetry 1.46.0 API that FastAPI pulls in as a dependency, so the application passes telemetry off in the FastAPI constructor and serves Prometheus metrics separately on the metrics endpoint instead. No OpenTelemetry package appears in the requirements file.</p>

## Limitations and future work

<p align="justify">The hash embedding is a deliberate trade off: it is deterministic and free, but it measures token overlap rather than meaning, so it will not match paraphrases the way a trained embedding model does. Setting an OpenAI key replaces it with a trained model and no other code changes. The memory vector store rebuilds from SQLite on each retrieval, which is simple and correct at this scale but would need a persistent index for a corpus of millions of chunks. The local answer builder quotes the best matching sentences rather than composing new prose, which is precise and fully grounded, while the hosted language models compose fluent answers from the same retrieved passages. The cross encoder reranker is available behind an environment flag and requires the sentence transformers package, which is intentionally left out of the requirements to keep the default install light. Natural next steps are streaming answers, richer metadata filtering, and a larger evaluation set with paraphrased questions.</p>
