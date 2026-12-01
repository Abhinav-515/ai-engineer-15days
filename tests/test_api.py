"""Tests for the persistent FastAPI conversational RAG layer."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from types import SimpleNamespace

from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from llmkit.api import ChatRequest, create_app
from llmkit.conversation_store import ConversationStore
from llmkit.memory import ConversationMemory
from llmkit.rag import RAGResponse, RAGStreamEvent
from llmkit.rewriter import RewriteResult


class FakeConversation:
    """Small deterministic stand-in for ConversationalRAG."""

    def __init__(self, memory: ConversationMemory) -> None:
        self.memory = memory

    async def ask(self, question: str):
        clean_answer = f"Answer to: {question}"
        self.memory.add_turn(question, clean_answer)

        return SimpleNamespace(
            response=RAGResponse(
                answer=f"{clean_answer} [S1].",
                citations=[],
                abstained=False,
                retrieved_count=1,
                provider="fake",
                latency_s=0.01,
                cost_usd=0.0,
            ),
            rewrite=RewriteResult(
                original=question,
                query=question,
                rewritten=False,
            ),
        )

    async def stream_ask(self, question: str) -> AsyncGenerator[RAGStreamEvent, None]:
        answer = f"Answer to: {question}"
        yield RAGStreamEvent("rewrite", text=question)
        yield RAGStreamEvent("token", text=answer)

        # Match ConversationalRAG: memory is updated before the final event.
        self.memory.add_turn(question, answer)

        yield RAGStreamEvent(
            "final",
            response=RAGResponse(
                answer=f"{answer} [S1].",
                citations=[],
                abstained=False,
                retrieved_count=1,
                provider="fake",
                latency_s=0.01,
                cost_usd=0.0,
            ),
        )


def make_app(db_path, *, max_turns=5, created=None):
    def factory(memory):
        conversation = FakeConversation(memory)
        if created is not None:
            created.append(conversation)
        return conversation

    return create_app(
        conversation_factory=factory,
        db_path=db_path,
        max_turns=max_turns,
    )


def test_health_and_create_conversation(tmp_path):
    app = make_app(tmp_path / "api.db")

    with TestClient(app) as client:
        health = client.get("/health")
        created = client.post("/conversations")

    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert created.status_code == 201
    assert created.json()["conversation_id"]


def test_json_chat_persists_history(tmp_path):
    app = make_app(tmp_path / "api.db")

    with TestClient(app) as client:
        conversation_id = client.post("/conversations").json()["conversation_id"]

        response = client.post(
            f"/conversations/{conversation_id}/chat",
            json={"question": "What is the service price?"},
        )

        history = client.get(f"/conversations/{conversation_id}/history")

    assert response.status_code == 200
    assert response.json()["answer"] == "Answer to: What is the service price? [S1]."
    assert response.json()["provider"] == "fake"
    assert response.json()["rewritten"] is False

    assert history.status_code == 200
    assert history.json()["turns"] == [
        {
            "question": "What is the service price?",
            "answer": "Answer to: What is the service price?",
        }
    ]


def test_stream_persists_turn_when_memory_window_is_full(tmp_path):
    db_path = tmp_path / "api.db"
    store = ConversationStore(db_path)
    conversation_id = store.create_conversation()
    store.save_turn(conversation_id, "Previous question", "Previous answer")

    app = make_app(db_path, max_turns=1)

    with TestClient(app) as client:
        response = client.post(
            f"/conversations/{conversation_id}/stream",
            json={"question": "New streamed question"},
        )

        history = client.get(f"/conversations/{conversation_id}/history")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: rewrite\n" in response.text
    assert "event: token\n" in response.text
    assert "event: final\n" in response.text
    assert response.text.rstrip().endswith("data: {}")

    assert history.status_code == 200
    assert history.json()["turns"] == [
        {"question": "Previous question", "answer": "Previous answer"},
        {
            "question": "New streamed question",
            "answer": "Answer to: New streamed question",
        },
    ]


def test_conversation_memory_restored_after_app_restart(tmp_path):
    db_path = tmp_path / "api.db"

    first_app = make_app(db_path)
    with TestClient(first_app) as first_client:
        conversation_id = first_client.post("/conversations").json()["conversation_id"]
        first_response = first_client.post(
            f"/conversations/{conversation_id}/chat",
            json={"question": "First question"},
        )

    restored_conversations = []
    second_app = make_app(db_path, created=restored_conversations)

    with TestClient(second_app) as second_client:
        second_response = second_client.post(
            f"/conversations/{conversation_id}/chat",
            json={"question": "Second question"},
        )

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert len(restored_conversations) == 1

    restored_memory = restored_conversations[0].memory
    assert [turn.question for turn in restored_memory.turns] == [
        "First question",
        "Second question",
    ]


def test_unknown_conversation_returns_404(tmp_path):
    app = make_app(tmp_path / "api.db")

    with TestClient(app) as client:
        response = client.post(
            "/conversations/missing/chat",
            json={"question": "Hello"},
        )

    assert response.status_code == 404


def test_blank_question_returns_422(tmp_path):
    app = make_app(tmp_path / "api.db")

    with TestClient(app) as client:
        conversation_id = client.post("/conversations").json()["conversation_id"]

        response = client.post(
            f"/conversations/{conversation_id}/chat",
            json={"question": "   "},
        )

    assert response.status_code == 422


def test_delete_conversation_removes_history(tmp_path):
    app = make_app(tmp_path / "api.db")

    with TestClient(app) as client:
        conversation_id = client.post("/conversations").json()["conversation_id"]

        client.post(
            f"/conversations/{conversation_id}/chat",
            json={"question": "Question"},
        )

        deleted = client.delete(f"/conversations/{conversation_id}")
        history = client.get(f"/conversations/{conversation_id}/history")

    assert deleted.status_code == 204
    assert history.status_code == 404


async def test_delete_waits_for_inflight_chat(tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingConversation(FakeConversation):
        async def ask(self, question: str):
            started.set()
            await release.wait()
            return await super().ask(question)

    def factory(memory):
        return BlockingConversation(memory)

    app = create_app(
        conversation_factory=factory,
        db_path=tmp_path / "concurrent.db",
    )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        created = await client.post("/conversations")
        conversation_id = created.json()["conversation_id"]

        chat_task = asyncio.create_task(
            client.post(
                f"/conversations/{conversation_id}/chat",
                json={"question": "Hold this request"},
            )
        )

        await asyncio.wait_for(started.wait(), timeout=2)

        delete_task = asyncio.create_task(client.delete(f"/conversations/{conversation_id}"))

        # Give the delete request an opportunity to reach the session lock.
        try:
            await asyncio.wait_for(asyncio.shield(delete_task), timeout=0.05)
        except TimeoutError:
            pass
        else:
            raise AssertionError("Delete completed while chat was still running")

        assert app.state.store.conversation_exists(conversation_id)

        release.set()

        chat_response, delete_response = await asyncio.gather(
            chat_task,
            delete_task,
        )

        assert chat_response.status_code == 200
        assert delete_response.status_code == 204
        assert not app.state.store.conversation_exists(conversation_id)
        assert conversation_id not in app.state.sessions


async def test_stream_releases_lock_if_cancelled_before_generator_starts(tmp_path):
    app = make_app(tmp_path / "cancel.db")
    conversation_id = app.state.store.create_conversation()

    stream_route = next(
        route
        for route in app.routes
        if getattr(route, "path", None) == "/conversations/{conversation_id}/stream"
    )

    response = await stream_route.endpoint(
        conversation_id,
        ChatRequest(question="Cancel before streaming"),
    )

    session = app.state.sessions[conversation_id]
    assert session.lock.locked()

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            raise asyncio.CancelledError

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
    }

    try:
        await response(scope, receive, send)
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError("Expected response cancellation")

    assert not session.lock.locked()


async def test_busy_conversation_does_not_block_other_conversations(tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()

    class HoldingConversation(FakeConversation):
        async def ask(self, question: str):
            if question == "hold":
                started.set()
                await release.wait()
            return await super().ask(question)

    app = create_app(
        conversation_factory=HoldingConversation,
        db_path=tmp_path / "isolation.db",
    )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        a_id = (await client.post("/conversations")).json()["conversation_id"]
        b_id = (await client.post("/conversations")).json()["conversation_id"]

        hold_task = asyncio.create_task(
            client.post(f"/conversations/{a_id}/chat", json={"question": "hold"})
        )
        await asyncio.wait_for(started.wait(), timeout=2)

        queued_task = asyncio.create_task(
            client.post(f"/conversations/{a_id}/chat", json={"question": "queued"})
        )
        await asyncio.sleep(0.05)

        try:
            other = await asyncio.wait_for(
                client.post(f"/conversations/{b_id}/chat", json={"question": "free"}),
                timeout=1,
            )
        finally:
            release.set()
            results = await asyncio.gather(hold_task, queued_task, return_exceptions=True)

        assert other.status_code == 200
        assert [r.status_code for r in results] == [200, 200]


def test_stream_emits_error_event_when_conversation_fails(tmp_path):
    class FailingStreamConversation(FakeConversation):
        async def stream_ask(self, question: str) -> AsyncGenerator[RAGStreamEvent, None]:
            yield RAGStreamEvent("rewrite", text=question)
            raise RuntimeError("sensitive internal detail")

    app = create_app(
        conversation_factory=FailingStreamConversation,
        db_path=tmp_path / "stream-error.db",
    )

    with TestClient(app) as client:
        conversation_id = client.post("/conversations").json()["conversation_id"]

        response = client.post(
            f"/conversations/{conversation_id}/stream",
            json={"question": "Trigger stream failure"},
        )

        history = client.get(f"/conversations/{conversation_id}/history")

    assert response.status_code == 200
    assert "event: rewrite\n" in response.text
    assert "event: error\n" in response.text
    assert '"message": "internal error: RuntimeError"' in response.text
    assert "sensitive internal detail" not in response.text
    assert response.text.rstrip().endswith("data: {}")
    assert history.status_code == 200
    assert history.json()["turns"] == []


def test_chat_releases_lock_when_persistence_fails(tmp_path):
    app = make_app(tmp_path / "persistence-error.db")

    def fail_save_turn(*args, **kwargs):
        raise RuntimeError("simulated database failure")

    with TestClient(app, raise_server_exceptions=False) as client:
        conversation_id = client.post("/conversations").json()["conversation_id"]
        app.state.store.save_turn = fail_save_turn

        response = client.post(
            f"/conversations/{conversation_id}/chat",
            json={"question": "Successful answer, failed persistence"},
        )

        history = client.get(f"/conversations/{conversation_id}/history")

    assert response.status_code == 500
    assert history.status_code == 200
    assert history.json()["turns"] == []
    assert not app.state.sessions[conversation_id].lock.locked()
