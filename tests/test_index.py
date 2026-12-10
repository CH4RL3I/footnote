import json
from contextlib import closing

import numpy as np
import pytest

from conftest import FakeEmbedder, make_chunk
from filingqa import index
from filingqa.embeddings import CachedEmbedder


def test_index_roundtrip_preserves_vector_rows_and_citations(tmp_path, monkeypatch):
    chunks = [make_chunk("c1", "risk factors"), make_chunk("c2", "net income")]
    chunks[1].page_label = "42"
    chunks[1].starts_at_line_boundary = False
    chunks[1].chunking_strategy = "fixed"
    monkeypatch.setattr(index.config, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(index, "build_chunks", lambda strategy: chunks)

    embedder = FakeEmbedder()
    cache = CachedEmbedder(embedder, tmp_path / "vectors.sqlite")
    with closing(cache.db):
        index.build_index("fixed", with_vectors=True, embedder=cache)

    restored = index.load_index("fixed")

    assert restored.chunks == chunks
    np.testing.assert_array_equal(restored.vectors, [[0, 0, 1, 0, 0], [0, 1, 0, 0, 0]])
    assert restored.retriever("dense", embedder).search("income", 1) == [("c2", 1.0)]
    assert restored.by_id["c2"].citation == "AAPL 10-K FY2024, Item 8, p.42"


def test_rebuilding_bm25_index_removes_vectors_from_old_chunks(tmp_path, monkeypatch):
    original = [make_chunk("old", "income")]
    monkeypatch.setattr(index.config, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(index, "build_chunks", lambda strategy: original)
    cache = CachedEmbedder(FakeEmbedder(), tmp_path / "vectors.sqlite")
    with closing(cache.db):
        index.build_index("section", with_vectors=True, embedder=cache)
    assert (tmp_path / "section" / "vectors.npy").is_file()

    replacement = [make_chunk("new", "risk factors")]
    monkeypatch.setattr(index, "build_chunks", lambda strategy: replacement)
    index.build_index("section", with_vectors=False)
    restored = index.load_index("section")

    assert restored.chunks == replacement
    assert restored.vectors is None
    with pytest.raises(SystemExit, match="has no vectors"):
        restored.retriever("dense", FakeEmbedder())


@pytest.mark.parametrize(
    ("strategy", "text", "is_whole_line"),
    [
        ("section", "revenue\nincome", True),
        ("section", "revenue", None),
        ("fixed", "revenue\nincome", None),
    ],
)
def test_load_legacy_index_recovers_only_known_line_boundaries(
    tmp_path, monkeypatch, strategy, text, is_whole_line
):
    stored = make_chunk("sample", text).to_dict()
    for field in ("starts_at_line_boundary", "ends_at_line_boundary", "chunking_strategy"):
        del stored[field]
    monkeypatch.setattr(index.config, "INDEX_DIR", tmp_path)
    index_path = tmp_path / strategy
    index_path.mkdir()
    (index_path / "chunks.jsonl").write_text(json.dumps(stored), encoding="utf-8")

    restored = index.load_index(strategy)

    chunk = restored.by_id["sample"]
    assert restored.chunking == chunk.chunking_strategy == strategy
    assert chunk.starts_at_line_boundary is is_whole_line
    assert chunk.ends_at_line_boundary is is_whole_line
    assert restored.vectors is None
