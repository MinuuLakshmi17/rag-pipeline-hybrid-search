"""Seeded sample corpus and evaluation set.

Eight short documents cover the core ideas of this project. The eval set
asks one question per document and names the document that holds the
answer, so recall and MRR can be measured by running retrieval for real.
"""

SEED_DOCUMENTS = [
    {
        "title": "What retrieval augmented generation is",
        "content": (
            "Retrieval augmented generation, known as RAG, combines a retriever "
            "with a language model. The retriever searches a corpus for passages "
            "relevant to a question, and the language model writes an answer "
            "grounded in those passages. Grounding the answer in retrieved text "
            "reduces hallucination because the model can quote evidence instead "
            "of inventing facts. A RAG system therefore needs three parts: a way "
            "to store documents, a way to retrieve the right passages, and a "
            "way to generate an answer that cites them."
        ),
        "metadata": {"topic": "rag"},
    },
    {
        "title": "Dense retrieval and embeddings",
        "content": (
            "Dense retrieval represents text as a vector, called an embedding, "
            "in a high dimensional space. Texts with similar meaning land close "
            "together in that space, so a query embedding can be compared with "
            "document embeddings using cosine similarity. Embeddings capture "
            "meaning rather than exact words, which lets dense retrieval find a "
            "passage about automobiles when the query asks about cars. The "
            "quality of dense retrieval depends on the embedding model and on "
            "how documents are chunked before they are embedded."
        ),
        "metadata": {"topic": "embeddings"},
    },
    {
        "title": "BM25 sparse retrieval",
        "content": (
            "BM25 is a sparse retrieval method based on exact term matching. It "
            "scores a document by how often the query terms appear in it, "
            "adjusted for document length and for how rare each term is across "
            "the corpus. A term that appears in almost every document carries "
            "little weight, while a rare term carries a lot. BM25 is fast, needs "
            "no training, and is strong on queries that contain distinctive "
            "keywords, product codes, or proper names. Its weakness is that it "
            "cannot match synonyms, so a query about cars will not match a "
            "passage that only says automobiles."
        ),
        "metadata": {"topic": "bm25"},
    },
    {
        "title": "Hybrid search",
        "content": (
            "Hybrid search runs dense retrieval and sparse retrieval together "
            "and merges their rankings. Dense retrieval catches meaning and "
            "synonyms, while BM25 catches exact keywords and rare terms, so the "
            "combination is stronger than either method alone. The two rankings "
            "are commonly merged with reciprocal rank fusion, which rewards a "
            "passage that ranks highly in both lists. Hybrid search is the "
            "standard retrieval design for production RAG systems because it "
            "balances semantic recall with keyword precision."
        ),
        "metadata": {"topic": "hybrid search"},
    },
    {
        "title": "Vector databases",
        "content": (
            "A vector database stores embeddings alongside the text they came "
            "from and answers nearest neighbour queries over them. It uses an "
            "approximate nearest neighbour index, such as HNSW, so that finding "
            "the closest vectors stays fast even when the corpus holds millions "
            "of passages. ChromaDB is a popular open source vector database that "
            "can run embedded in a process or as a standalone server. Vector "
            "databases also store metadata, which lets retrieval filter by "
            "source, date, or any other field before ranking."
        ),
        "metadata": {"topic": "vector databases"},
    },
    {
        "title": "Chunking documents for RAG",
        "content": (
            "Chunking splits long documents into smaller passages before they "
            "are embedded and indexed. A chunk should be large enough to carry "
            "a complete idea and small enough that the embedding represents one "
            "topic rather than a mixture. Overlapping consecutive chunks by a "
            "small amount keeps sentences that straddle a boundary retrievable "
            "from either side. Good chunking improves retrieval precision "
            "because the retriever returns focused passages instead of whole "
            "documents."
        ),
        "metadata": {"topic": "chunking"},
    },
    {
        "title": "Reranking retrieved passages",
        "content": (
            "Reranking is a second ranking pass applied to the top candidates "
            "from retrieval. A reranker scores each candidate against the query "
            "directly, often with a cross encoder model that reads the query "
            "and the passage together, and it is usually more accurate than the "
            "first pass retriever. Because reranking is slower than retrieval, "
            "it runs only on a small candidate set, typically the top twenty "
            "passages, and the final answer is generated from the top five. A "
            "simple local reranker can combine embedding similarity with term "
            "overlap and still improve the order noticeably."
        ),
        "metadata": {"topic": "reranking"},
    },
    {
        "title": "Evaluating a RAG system",
        "content": (
            "Evaluating a RAG system means measuring retrieval quality and "
            "answer quality separately. Retrieval quality is measured with "
            "recall at k, the share of questions whose answer appears in the "
            "top k retrieved passages, and with mean reciprocal rank, the "
            "average of one over the rank of the first correct passage. Answer "
            "quality is measured by checking whether the generated answer is "
            "supported by the cited passages. Running the same evaluation set "
            "after every change shows whether a new chunk size, embedding model, "
            "or fusion setting actually helped."
        ),
        "metadata": {"topic": "evaluation"},
    },
]

EVAL_SET = [
    {
        "question": "What is retrieval augmented generation and why does it reduce hallucination?",
        "expected_doc_title": "What retrieval augmented generation is",
        "expected_answer": "RAG combines a retriever with a language model and grounds answers in retrieved passages, which reduces hallucination.",
    },
    {
        "question": "How does dense retrieval use embeddings and cosine similarity?",
        "expected_doc_title": "Dense retrieval and embeddings",
        "expected_answer": "Dense retrieval compares a query embedding with document embeddings using cosine similarity, matching meaning rather than exact words.",
    },
    {
        "question": "How does BM25 score documents and what is its weakness?",
        "expected_doc_title": "BM25 sparse retrieval",
        "expected_answer": "BM25 scores documents by term frequency adjusted for length and rarity, and it cannot match synonyms.",
    },
    {
        "question": "Why combine dense and sparse retrieval in hybrid search?",
        "expected_doc_title": "Hybrid search",
        "expected_answer": "Hybrid search merges dense and sparse rankings, often with reciprocal rank fusion, balancing semantic recall with keyword precision.",
    },
    {
        "question": "What does a vector database do and what index does it use?",
        "expected_doc_title": "Vector databases",
        "expected_answer": "A vector database stores embeddings and answers nearest neighbour queries using an index such as HNSW, and ChromaDB is a popular example.",
    },
    {
        "question": "Why split documents into chunks with overlap for RAG?",
        "expected_doc_title": "Chunking documents for RAG",
        "expected_answer": "Chunking splits documents into focused passages and overlap keeps sentences at a boundary retrievable from either side.",
    },
    {
        "question": "What is reranking and why does it run only on the top candidates?",
        "expected_doc_title": "Reranking retrieved passages",
        "expected_answer": "Reranking scores the top candidates directly against the query and is slower than retrieval, so it runs on a small candidate set.",
    },
    {
        "question": "How do you measure retrieval quality with recall at k and mean reciprocal rank?",
        "expected_doc_title": "Evaluating a RAG system",
        "expected_answer": "Retrieval quality is measured with recall at k and mean reciprocal rank, the average of one over the rank of the first correct passage.",
    },
]


def seed_corpus() -> list[dict]:
    """Ingest the seed documents, skipping titles already present.

    Returns the documents that were newly ingested.
    """
    from .chunking import chunk_text
    from .embeddings import embed_texts
    from .store import get_store

    store = get_store()
    existing = {d["title"] for d in store.list_documents()}
    ingested: list[dict] = []
    for seed in SEED_DOCUMENTS:
        if seed["title"] in existing:
            continue
        doc = store.create_document(seed["title"], seed["content"], seed["metadata"])
        chunks = chunk_text(seed["content"])
        embeddings = embed_texts(chunks)
        for index, (text, emb) in enumerate(zip(chunks, embeddings)):
            store.add_chunk(doc["id"], index, text, emb, seed["metadata"])
        ingested.append(doc)
    return ingested


def run_evaluation(top_k: int = 5) -> dict:
    """Run retrieval for every eval question and measure recall and MRR.

    A question counts as recalled when a chunk from the expected document
    appears in the top k, and its reciprocal rank is one over the rank of
    the first such chunk. Nothing here is hardcoded: every number comes
    from running the real retrieval pipeline.
    """
    from .retrieval import retrieve
    from .store import get_store

    store = get_store()
    title_to_id = {d["title"]: d["id"] for d in store.list_documents()}
    results: list[dict] = []
    recalled = 0
    reciprocal_sum = 0.0
    for item in EVAL_SET:
        expected_id = title_to_id.get(item["expected_doc_title"])
        chunks, _latency = retrieve(item["question"], top_k=top_k)
        rank = None
        for position, chunk in enumerate(chunks, start=1):
            if chunk["doc_id"] == expected_id:
                rank = position
                break
        if rank is not None:
            recalled += 1
            reciprocal_sum += 1.0 / rank
        results.append(
            {
                "question": item["question"],
                "expected_doc_title": item["expected_doc_title"],
                "rank": rank,
                "recalled": rank is not None,
                "retrieved_chunk_ids": [c["id"] for c in chunks],
            }
        )
    total = len(EVAL_SET)
    return {
        "n_questions": total,
        "top_k": top_k,
        "corpus_documents": len(store.list_documents()),
        "corpus_chunks": len(store.list_chunks()),
        "recall_at_k": recalled / total if total else 0.0,
        "mrr": reciprocal_sum / total if total else 0.0,
        "results": results,
    }
