"""Tests for the production API resource lifecycle."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from llmkit import api_app
from llmkit.config import Settings


class FakeVectorStore:
    instances: list[FakeVectorStore] = []
    documents = [{"text": "A stored document"}]

    def __init__(
        self,
        path: str | Path,
        *,
        collection_name: str,
        vector_size: int,
    ) -> None:
        self.path = path
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.closed = False
        self.instances.append(self)

    def scroll_all(self) -> list[dict]:
        return self.documents

    def close(self) -> None:
        self.closed = True


class FakeEmbedder:
    instances: list[FakeEmbedder] = []

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        self.closed = False
        self.instances.append(self)

    async def aclose(self) -> None:
        self.closed = True


class FakeClient:
    instances: list[FakeClient] = []

    def __init__(self) -> None:
        self.closed = False
        self.instances.append(self)

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def reset_fakes() -> None:
    FakeVectorStore.instances.clear()
    FakeEmbedder.instances.clear()
    FakeClient.instances.clear()
    FakeVectorStore.documents = [{"text": "A stored document"}]


@pytest.fixture
def production_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_app, "QdrantVectorStore", FakeVectorStore)
    monkeypatch.setattr(api_app, "OllamaEmbedder", FakeEmbedder)
    monkeypatch.setattr(api_app, "make_client", lambda *_args: FakeClient())
    monkeypatch.setattr(
        api_app,
        "HybridRetriever",
        lambda store, embedder: SimpleNamespace(store=store, embedder=embedder),
    )
    monkeypatch.setattr(
        api_app,
        "RAGService",
        lambda retriever, llm_client, *, top_k: SimpleNamespace(
            retriever=retriever,
            client=llm_client,
            top_k=top_k,
        ),
    )
    monkeypatch.setattr(
        api_app,
        "QueryRewriter",
        lambda llm_client: SimpleNamespace(client=llm_client),
    )


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        day13_sqlite_path=tmp_path / "conversations.db",
        day13_qdrant_path=tmp_path / "qdrant",
        day13_collection="test_collection",
        day13_max_turns=4,
        day13_top_k=3,
    )


@pytest.mark.asyncio
async def test_production_resources_are_created_on_startup_and_closed_on_shutdown(
    tmp_path: Path,
    production_dependencies: None,
) -> None:
    app = api_app.create_production_app(settings=make_settings(tmp_path))

    # Importing/building the app must not open external resources.
    assert FakeVectorStore.instances == []
    assert FakeEmbedder.instances == []
    assert FakeClient.instances == []

    async with app.router.lifespan_context(app):
        assert len(FakeVectorStore.instances) == 1
        assert len(FakeEmbedder.instances) == 1
        assert app.state.rag.top_k == 3
        client = FakeClient.instances[0]
        assert app.state.rewriter.client is client

        vector_store = FakeVectorStore.instances[0]
        embedder = FakeEmbedder.instances[0]

        assert vector_store.path == tmp_path / "qdrant"
        assert vector_store.collection_name == "test_collection"
        assert vector_store.vector_size == 768
        assert not vector_store.closed
        assert not embedder.closed
        assert not client.closed

    assert FakeVectorStore.instances[0].closed
    assert FakeEmbedder.instances[0].closed
    assert FakeClient.instances[0].closed


@pytest.mark.asyncio
async def test_empty_collection_fails_startup_and_closes_qdrant(
    tmp_path: Path,
    production_dependencies: None,
) -> None:
    FakeVectorStore.documents = []

    app = api_app.create_production_app(settings=make_settings(tmp_path))

    with pytest.raises(RuntimeError, match="collection .* is empty"):
        async with app.router.lifespan_context(app):
            pytest.fail("Startup should reject an empty collection.")

    assert len(FakeVectorStore.instances) == 1
    assert FakeVectorStore.instances[0].closed
    assert FakeEmbedder.instances == []
    assert FakeClient.instances == []


def test_production_app_rejects_invalid_limits(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)

    with pytest.raises(ValueError, match="max_turns must be positive"):
        api_app.create_production_app(settings=settings, max_turns=0)

    with pytest.raises(ValueError, match="top_k must be positive"):
        api_app.create_production_app(settings=settings, top_k=0)
