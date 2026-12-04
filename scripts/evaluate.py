"""Run the built in evaluation: seed the corpus, run retrieval, print recall and MRR."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.seed_data import run_evaluation, seed_corpus  # noqa: E402


def main() -> dict:
    ingested = seed_corpus()
    print(f"Seeded {len(ingested)} new document(s).")
    result = run_evaluation(top_k=5)
    print(f"Corpus: {result['corpus_documents']} documents, {result['corpus_chunks']} chunks")
    print(f"Questions: {result['n_questions']}, top_k: {result['top_k']}")
    print(f"Recall@5: {result['recall_at_k']:.3f}")
    print(f"MRR: {result['mrr']:.3f}")
    for item in result["results"]:
        print(f"  rank={item['rank']} recalled={item['recalled']} :: {item['question'][:70]}")
    return result


if __name__ == "__main__":
    main()
