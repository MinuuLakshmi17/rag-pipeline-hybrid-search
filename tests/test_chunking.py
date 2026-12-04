from app.chunking import chunk_text


def test_chunking_splits_long_text():
    text = "word " * 500
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=10)
    assert len(chunks) > 1
    assert all(len(c) <= 110 for c in chunks)


def test_chunking_overlap_shares_context():
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    chunks = chunk_text(text, chunk_size=30, chunk_overlap=10)
    assert len(chunks) > 1
    # The overlap means some word appears in two consecutive chunks.
    shared = any(
        set(a.split()) & set(b.split()) for a, b in zip(chunks, chunks[1:])
    )
    assert shared


def test_chunking_empty_text():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_chunking_short_text_is_one_chunk():
    assert chunk_text("hello world", chunk_size=800) == ["hello world"]
