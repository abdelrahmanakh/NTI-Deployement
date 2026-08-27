# ============================================================
# Gemini EduRAG - Retriever Tests
# ============================================================
#
# Uses a fake embedder (deterministic, no API calls) plus a
# real local ChromaDB instance, so the full retrieve() path
# is exercised without needing GEMINI_API_KEY.
# ============================================================

import pytest

from src.chunking import DocumentChunk
from src.retriever import Retriever
from src.vector_store import ChromaVectorStore


class FakeEmbedder:
    """
    Deterministic stand-in for GeminiEmbedder.

    Maps text to a fixed-size vector based on its content so
    that identical/similar texts produce identical/similar
    vectors, without any network call.
    """

    def __init__(self, dimension: int = 4):
        self.dimension = dimension

    def embed(self, text: str) -> list[float]:

        if not text or not text.strip():
            raise ValueError("Embedding text cannot be empty.")

        # Simple deterministic hash-based embedding.
        seed = sum(ord(c) for c in text) or 1
        return [
            ((seed * (i + 1)) % 97) / 97
            for i in range(self.dimension)
        ]


@pytest.fixture
def populated_store(tmp_path):
    store = ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma"),
        collection_name="retriever_test",
    )

    embedder = FakeEmbedder()

    chunks = [
        DocumentChunk(
            text="Photosynthesis converts light into energy.",
            source="biology.pdf",
            page=1,
            chunk_id="bio_1_0",
        ),
        DocumentChunk(
            text="Mitochondria are the powerhouse of the cell.",
            source="biology.pdf",
            page=2,
            chunk_id="bio_2_0",
        ),
    ]

    embeddings = [embedder.embed(c.text) for c in chunks]

    store.add_documents(chunks=chunks, embeddings=embeddings)

    return store, embedder


# ============================================================
# BASIC RETRIEVAL
# ============================================================

def test_retrieve_returns_normalized_documents(populated_store):
    store, embedder = populated_store
    retriever = Retriever(vector_store=store, embedder=embedder, top_k=2)

    results = retriever.retrieve("Photosynthesis converts light into energy.")

    assert len(results) > 0

    for doc in results:
        assert set(doc.keys()) == {
            "text",
            "source",
            "page",
            "chunk_id",
            "distance",
            "timestamp_start",
            "timestamp_end",
            "video_id",
            "url",
        }
        assert doc["text"]
        assert doc["source"] == "biology.pdf"
        # Non-YouTube source: these fields must be present but None,
        # never silently dropped.
        assert doc["timestamp_start"] is None
        assert doc["timestamp_end"] is None


def test_retrieve_respects_top_k_override(populated_store):
    store, embedder = populated_store
    retriever = Retriever(vector_store=store, embedder=embedder, top_k=1)

    results = retriever.retrieve("cell energy", top_k=2)

    assert len(results) <= 2


def test_retrieve_empty_store_returns_empty_list(tmp_path):
    store = ChromaVectorStore(
        persist_directory=str(tmp_path / "empty_chroma"),
        collection_name="empty",
    )
    embedder = FakeEmbedder()
    retriever = Retriever(vector_store=store, embedder=embedder)

    results = retriever.retrieve("anything")

    assert results == []


# ============================================================
# VALIDATION
# ============================================================

def test_retrieve_rejects_empty_query(populated_store):
    store, embedder = populated_store
    retriever = Retriever(vector_store=store, embedder=embedder)

    with pytest.raises(ValueError):
        retriever.retrieve("   ")


def test_retrieve_rejects_none_query(populated_store):
    store, embedder = populated_store
    retriever = Retriever(vector_store=store, embedder=embedder)

    with pytest.raises(ValueError):
        retriever.retrieve(None)


def test_search_is_alias_for_retrieve(populated_store):
    store, embedder = populated_store
    retriever = Retriever(vector_store=store, embedder=embedder)

    retrieve_result = retriever.retrieve("mitochondria")
    search_result = retriever.search("mitochondria")

    assert [d["text"] for d in retrieve_result] == [
        d["text"] for d in search_result
    ]


# ============================================================
# DOCUMENT/METADATA ALIGNMENT
# (regression guard against the suspected zip()-style bug —
#  documents, metadatas, and distances must correspond to the
#  SAME index for the SAME chunk, never mismatched)
# ============================================================

def test_retrieve_aligns_documents_with_their_own_metadata(tmp_path):
    store = ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma_align"),
        collection_name="align_test",
    )
    embedder = FakeEmbedder()

    chunks = [
        DocumentChunk(
            text="UNIQUE_TEXT_ALPHA",
            source="alpha.pdf",
            page=1,
            chunk_id="alpha_1_0",
        ),
        DocumentChunk(
            text="UNIQUE_TEXT_BETA",
            source="beta.pdf",
            page=2,
            chunk_id="beta_2_0",
        ),
        DocumentChunk(
            text="UNIQUE_TEXT_GAMMA",
            source="gamma.pdf",
            page=3,
            chunk_id="gamma_3_0",
        ),
    ]
    embeddings = [embedder.embed(c.text) for c in chunks]
    store.add_documents(chunks=chunks, embeddings=embeddings)

    retriever = Retriever(vector_store=store, embedder=embedder, top_k=3)

    results = retriever.retrieve("UNIQUE_TEXT_BETA")

    # Every returned document's source must match its own
    # chunk's source, never another chunk's source.
    text_to_source = {
        "UNIQUE_TEXT_ALPHA": "alpha.pdf",
        "UNIQUE_TEXT_BETA": "beta.pdf",
        "UNIQUE_TEXT_GAMMA": "gamma.pdf",
    }

    for doc in results:
        expected_source = text_to_source[doc["text"]]
        assert doc["source"] == expected_source, (
            f"Document {doc['text']!r} has source "
            f"{doc['source']!r}, expected {expected_source!r}. "
            "This indicates documents/metadata were misaligned."
        )