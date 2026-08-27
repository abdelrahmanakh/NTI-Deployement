from __future__ import annotations

from typing import Any

from src.embeddings import GeminiEmbedder
from src.vector_store import ChromaVectorStore


class Retriever:
    """
    Retrieve relevant document chunks using dense vector search.

    Pipeline:

        Query
          ↓
        Gemini Embedding
          ↓
        ChromaDB
          ↓
        Top-K Relevant Chunks
    """

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embedder: GeminiEmbedder,
        top_k: int = 3,
    ):
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k

    # ============================================================
    # RETRIEVE
    # ============================================================

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the most relevant chunks for a query.
        """

        # --------------------------------------------------------
        # Validate query
        # --------------------------------------------------------

        if query is None:
            raise ValueError(
                "Query cannot be None."
            )

        query = str(query).strip()

        if not query:
            raise ValueError(
                "Query cannot be empty."
            )

        # --------------------------------------------------------
        # Determine K
        # --------------------------------------------------------

        k = (
            top_k
            if top_k is not None
            else self.top_k
        )

        k = max(1, int(k))

        # --------------------------------------------------------
        # Generate query embedding
        # --------------------------------------------------------

        query_embedding = self.embedder.embed(
            query
        )

        if not query_embedding:
            raise ValueError(
                "Query embedding generation returned empty result."
            )

        # --------------------------------------------------------
        # Vector search
        # --------------------------------------------------------

        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=k,
        )

        # --------------------------------------------------------
        # Safely extract results
        # --------------------------------------------------------

        documents = (
            results.get("documents", [[]])[0]
            if results
            else []
        )

        metadatas = (
            results.get("metadatas", [[]])[0]
            if results
            else []
        )

        distances = (
            results.get("distances", [[]])[0]
            if results
            else []
        )

        # --------------------------------------------------------
        # No results
        # --------------------------------------------------------

        if not documents:
            return []

        # --------------------------------------------------------
        # Build normalized retrieval objects
        # --------------------------------------------------------

        retrieved_documents = []

        for index, document in enumerate(
            documents
        ):

            metadata = (
                metadatas[index]
                if index < len(metadatas)
                and metadatas[index] is not None
                else {}
            )

            distance = (
                distances[index]
                if index < len(distances)
                else None
            )

            retrieved_documents.append(
                {
                    "text": document or "",

                    "source": metadata.get(
                        "source",
                        "unknown",
                    ),

                    "page": metadata.get(
                        "page",
                        "unknown",
                    ),

                    "chunk_id": metadata.get(
                        "chunk_id",
                        f"chunk_{index}",
                    ),

                    "distance": distance,

                    # YouTube-specific metadata. None on
                    # non-YouTube sources (e.g. PDF), where
                    # these keys simply won't be present.
                    #
                    # NOTE: the key names here (timestamp_start /
                    # timestamp_end) intentionally match what
                    # generator.py, podcast.py, and main.py already
                    # read. youtube_processor.py's chunk dicts use
                    # start_timestamp / end_timestamp internally —
                    # that mismatch is exactly why timestamps were
                    # showing up as "N/A" everywhere downstream.
                    "timestamp_start": metadata.get(
                        "start_timestamp"
                    ),

                    "timestamp_end": metadata.get(
                        "end_timestamp"
                    ),

                    "video_id": metadata.get(
                        "video_id"
                    ),

                    "url": metadata.get(
                        "url"
                    ),
                }
            )

        return retrieved_documents

    # ============================================================
    # SEARCH
    # ============================================================

    def search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Alias for retrieve().
        """

        return self.retrieve(
            query=query,
            top_k=top_k,
        )