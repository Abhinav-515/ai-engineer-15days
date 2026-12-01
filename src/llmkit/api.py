"""FastAPI endpoints for persistent conversational RAG."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from llmkit.conversation import ConversationalRAG
from llmkit.conversation_store import ConversationStore
from llmkit.memory import ConversationMemory
from llmkit.rag import RAGResponse
from llmkit.sse import SSE_HEADERS, sse_stream


class ChatRequest(BaseModel):
    """Incoming chat message."""

    question: str = Field(min_length=1, max_length=10_000)


class ConversationCreated(BaseModel):
    """New conversation identifier."""

    conversation_id: str


class ChatResponse(BaseModel):
    """Validated conversational RAG response."""

    conversation_id: str
    answer: str
    citations: list[dict[str, Any]]
    abstained: bool
    retrieved_count: int
    provider: str
    latency_s: float
    cost_usd: float
    rewritten_query: str
    rewritten: bool


class ConversationSession:
    """A conversation and its API-level persistence lock."""

    def __init__(self, conversation: ConversationalRAG) -> None:
        self.conversation = conversation
        self.lock = asyncio.Lock()


class LockReleasingStreamingResponse(StreamingResponse):
    """Release a reserved session lock on every response exit path."""

    def __init__(
        self,
        *args: Any,
        release: Callable[[], None],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._release = release
        self._released = False

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Any,
        send: Any,
    ) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            if not self._released:
                self._released = True
                self._release()


ConversationFactory = Callable[[ConversationMemory], ConversationalRAG]


def create_app(
    *,
    conversation_factory: ConversationFactory,
    db_path: str | Path = "output/day13/conversations.db",
    max_turns: int = 5,
    lifespan: Any = None,
) -> FastAPI:
    """Create an API app with injectable conversation dependencies."""
    if max_turns <= 0:
        raise ValueError("max_turns must be positive")

    store = ConversationStore(db_path)
    sessions: dict[str, ConversationSession] = {}
    sessions_lock = asyncio.Lock()

    app = FastAPI(
        title="Grounded Conversational RAG API",
        version="1.0.0",
        description="Multi-turn RAG with SQLite persistence and SSE streaming.",
        lifespan=lifespan,
    )

    app.state.store = store
    app.state.sessions = sessions

    async def get_locked_session(conversation_id: str) -> ConversationSession:
        """Get a session without blocking the global registry lock."""
        while True:
            async with sessions_lock:
                session = sessions.get(conversation_id)

                if session is None:
                    if not store.conversation_exists(conversation_id):
                        raise HTTPException(
                            status_code=404,
                            detail="Conversation not found",
                        )

                    memory = ConversationMemory(max_turns=max_turns)
                    for question, answer in store.load_turns(
                        conversation_id,
                        max_turns=max_turns,
                    ):
                        memory.add_turn(question, answer)

                    session = ConversationSession(conversation_factory(memory))
                    sessions[conversation_id] = session

            await session.lock.acquire()

            async with sessions_lock:
                if sessions.get(conversation_id) is session:
                    return session

            session.lock.release()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/conversations", response_model=ConversationCreated, status_code=201)
    async def create_conversation() -> ConversationCreated:
        conversation_id = store.create_conversation()
        return ConversationCreated(conversation_id=conversation_id)

    @app.post(
        "/conversations/{conversation_id}/chat",
        response_model=ChatResponse,
    )
    async def chat(
        conversation_id: str,
        request: ChatRequest,
    ) -> ChatResponse:
        if not request.question.strip():
            raise HTTPException(status_code=422, detail="Question must not be empty")

        session = await get_locked_session(conversation_id)
        try:
            try:
                result = await session.conversation.ask(request.question)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            response: RAGResponse = result.response
            latest_turn = session.conversation.memory.turns[-1]

            store.save_turn(
                conversation_id,
                latest_turn.question,
                latest_turn.answer,
            )

            return ChatResponse(
                conversation_id=conversation_id,
                answer=response.answer,
                citations=[asdict(citation) for citation in response.citations],
                abstained=response.abstained,
                retrieved_count=response.retrieved_count,
                provider=response.provider,
                latency_s=response.latency_s,
                cost_usd=response.cost_usd,
                rewritten_query=result.rewrite.query,
                rewritten=result.rewrite.rewritten,
            )
        finally:
            session.lock.release()

    @app.post("/conversations/{conversation_id}/stream")
    async def stream_chat(
        conversation_id: str,
        request: ChatRequest,
    ) -> StreamingResponse:
        if not request.question.strip():
            raise HTTPException(status_code=422, detail="Question must not be empty")

        session = await get_locked_session(conversation_id)

        async def generate() -> AsyncGenerator[str, None]:
            turns_before = session.conversation.memory.turns
            previous_latest = turns_before[-1] if turns_before else None

            async with aclosing(
                sse_stream(session.conversation.stream_ask(request.question))
            ) as frames:
                async for frame in frames:
                    if frame.startswith("event: final"):
                        turns_after = session.conversation.memory.turns
                        if turns_after and turns_after[-1] is not previous_latest:
                            latest = turns_after[-1]
                            store.save_turn(
                                conversation_id,
                                latest.question,
                                latest.answer,
                            )
                    yield frame

        try:
            return LockReleasingStreamingResponse(
                generate(),
                media_type="text/event-stream",
                headers=SSE_HEADERS,
                release=session.lock.release,
            )
        except BaseException:
            session.lock.release()
            raise

    @app.get("/conversations/{conversation_id}/history")
    async def get_history(conversation_id: str) -> dict[str, Any]:
        try:
            conversation = store.get_conversation(conversation_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Conversation not found") from exc

        return {
            "conversation_id": conversation.conversation_id,
            "created_at": conversation.created_at,
            "updated_at": conversation.updated_at,
            "turns": [
                {"question": question, "answer": answer} for question, answer in conversation.turns
            ],
        }

    @app.delete("/conversations/{conversation_id}", status_code=204)
    async def delete_conversation(conversation_id: str) -> None:
        async with sessions_lock:
            session = sessions.get(conversation_id)

            if session is None:
                if not store.delete_conversation(conversation_id):
                    raise HTTPException(
                        status_code=404,
                        detail="Conversation not found",
                    )
                return

        await session.lock.acquire()
        try:
            if not store.delete_conversation(conversation_id):
                raise HTTPException(
                    status_code=404,
                    detail="Conversation not found",
                )

            async with sessions_lock:
                if sessions.get(conversation_id) is session:
                    sessions.pop(conversation_id)

        finally:
            session.lock.release()

    return app
