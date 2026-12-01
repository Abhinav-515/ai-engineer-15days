"""Production FastAPI application using the Day 7 Qdrant collection."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from llmkit.api import create_app
from llmkit.client import make_client
from llmkit.config import Settings, get_settings
from llmkit.conversation import ConversationalRAG
from llmkit.embeddings import OllamaEmbedder
from llmkit.hybrid import HybridRetriever
from llmkit.memory import ConversationMemory
from llmkit.rag import RAGService
from llmkit.rewriter import QueryRewriter
from llmkit.vector_store import QdrantVectorStore


def create_production_app(
    *,
    settings: Settings | None = None,
    db_path: str | Path | None = None,
    qdrant_path: str | Path | None = None,
    collection_name: str | None = None,
    max_turns: int | None = None,
    top_k: int | None = None,
) -> FastAPI:
    """Build the Ollama/Qdrant-backed API with managed resource cleanup."""
    config = settings or get_settings()

    resolved_db = db_path or config.day13_sqlite_path
    resolved_qdrant = qdrant_path or config.day13_qdrant_path
    resolved_collection = collection_name or config.day13_collection
    resolved_max_turns = max_turns if max_turns is not None else config.day13_max_turns
    resolved_top_k = top_k if top_k is not None else config.day13_top_k

    if resolved_max_turns <= 0:
        raise ValueError("max_turns must be positive")
    if resolved_top_k <= 0:
        raise ValueError("top_k must be positive")

    app_ref: dict[str, FastAPI] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        vector_store: QdrantVectorStore | None = None
        embedder: OllamaEmbedder | None = None
        client: Any = None

        try:
            vector_store = QdrantVectorStore(
                resolved_qdrant,
                collection_name=resolved_collection,
                vector_size=768,
            )

            if not vector_store.scroll_all():
                raise RuntimeError(
                    f"Qdrant collection {resolved_collection!r} is empty. "
                    "Run the Day 7 ingestion before starting the API."
                )

            embedder = OllamaEmbedder(settings=config)
            client = make_client("ollama", config)

            retriever = HybridRetriever(vector_store, embedder)
            app.state.rag = RAGService(retriever, client, top_k=resolved_top_k)
            app.state.rewriter = QueryRewriter(client)

            yield
        finally:
            try:
                if embedder is not None:
                    await embedder.aclose()
            finally:
                try:
                    if client is not None:
                        await client.aclose()
                finally:
                    if vector_store is not None:
                        vector_store.close()

    def conversation_factory(memory: ConversationMemory) -> ConversationalRAG:
        production_app = app_ref["app"]
        return ConversationalRAG(
            production_app.state.rag,
            production_app.state.rewriter,
            memory,
        )

    production_app = create_app(
        conversation_factory=conversation_factory,
        db_path=resolved_db,
        max_turns=resolved_max_turns,
        lifespan=lifespan,
    )
    app_ref["app"] = production_app
    return production_app


app = create_production_app()
