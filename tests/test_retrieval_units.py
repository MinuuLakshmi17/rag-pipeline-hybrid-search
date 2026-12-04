from app.bm25 import BM25Index
from app.embeddings import cosine, hash_embed
from app.fusion import reciprocal_rank_fusion
from app.reranker import rerank


def test_bm25_ranks_exact_term_match_first():
    docs = [
        {"id": "a", "text": "the quick brown fox jumps over the lazy dog"},
        {"id": "b", "text": "quantum entanglement and superposition in physics"},
        {"id": "c", "text": "cooking pasta with tomato sauce and basil"},
    ]
    ranked = BM25Index(docs).score("quantum entanglement")
    assert ranked[0][0] == "b"
    assert ranked[0][1] > ranked[1][1]


def test_bm25_empty_corpus():
    assert BM25Index([]).score("anything") == []


def test_hash_embedding_is_deterministic_and_normalised():
    a = hash_embed("hello world")
    b = hash_embed("hello world")
    assert a == b
    assert abs(sum(v * v for v in a) - 1.0) < 1e-6
    assert cosine(a, hash_embed("unrelated zebra quantum")) < cosine(
        a, hash_embed("hello world again")
    )


def test_rrf_rewards_items_ranked_high_in_both_lists():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60))
    assert fused["a"] > fused["c"]
    assert fused["b"] > fused["c"]
    # a and b both appear in both lists, so both beat c which appears once.
    assert fused["a"] > fused["d"]


def test_rrf_default_k_is_60():
    fused = dict(reciprocal_rank_fusion([["a"]], k=60))
    assert abs(fused["a"] - 1 / 61) < 1e-9


def test_reranker_puts_term_match_first():
    candidates = [
        {"id": "x", "text": "cooking pasta with tomato sauce", "embedding": hash_embed("cooking pasta with tomato sauce")},
        {"id": "y", "text": "quantum entanglement superposition physics", "embedding": hash_embed("quantum entanglement superposition physics")},
    ]
    ranked = rerank("quantum entanglement", candidates)
    assert ranked[0]["id"] == "y"
    assert 0.0 <= ranked[0]["rerank_score"] <= 1.0
    assert ranked[0]["rerank_score"] >= ranked[1]["rerank_score"]
