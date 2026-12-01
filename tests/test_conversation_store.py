"""Tests for SQLite-backed conversation persistence."""

from __future__ import annotations

import sqlite3

import pytest

from llmkit.conversation_store import ConversationStore


def test_create_conversation_returns_unique_id(tmp_path) -> None:
    store = ConversationStore(tmp_path / "conversations.db")

    first = store.create_conversation()
    second = store.create_conversation()

    assert first != second
    assert store.conversation_exists(first)
    assert store.conversation_exists(second)


def test_save_and_load_turns_in_order(tmp_path) -> None:
    store = ConversationStore(tmp_path / "conversations.db")
    conversation_id = store.create_conversation()

    store.save_turn(conversation_id, " First question ", " First answer ")
    store.save_turn(conversation_id, "Second question", "Second answer")

    assert store.load_turns(conversation_id) == [
        ("First question", "First answer"),
        ("Second question", "Second answer"),
    ]


def test_history_restored_after_store_recreation(tmp_path) -> None:
    db_path = tmp_path / "conversations.db"
    first_store = ConversationStore(db_path)
    conversation_id = first_store.create_conversation()
    first_store.save_turn(conversation_id, "Question", "Answer")

    restarted_store = ConversationStore(db_path)

    assert restarted_store.load_turns(conversation_id) == [("Question", "Answer")]


def test_load_turns_applies_latest_history_window(tmp_path) -> None:
    store = ConversationStore(tmp_path / "conversations.db")
    conversation_id = store.create_conversation()

    for index in range(5):
        store.save_turn(conversation_id, f"Question {index}", f"Answer {index}")

    assert store.load_turns(conversation_id, max_turns=2) == [
        ("Question 3", "Answer 3"),
        ("Question 4", "Answer 4"),
    ]


def test_unknown_conversation_is_rejected(tmp_path) -> None:
    store = ConversationStore(tmp_path / "conversations.db")

    with pytest.raises(KeyError, match="conversation not found"):
        store.load_turns("missing")


def test_save_turn_rejects_empty_question_or_answer(tmp_path) -> None:
    store = ConversationStore(tmp_path / "conversations.db")
    conversation_id = store.create_conversation()

    with pytest.raises(ValueError, match="question"):
        store.save_turn(conversation_id, " ", "Answer")

    with pytest.raises(ValueError, match="answer"):
        store.save_turn(conversation_id, "Question", " ")


def test_delete_conversation_also_deletes_turns(tmp_path) -> None:
    store = ConversationStore(tmp_path / "conversations.db")
    conversation_id = store.create_conversation()
    store.save_turn(conversation_id, "Question", "Answer")

    assert store.delete_conversation(conversation_id)
    assert not store.delete_conversation(conversation_id)
    assert not store.conversation_exists(conversation_id)


def test_invalid_history_window_is_rejected(tmp_path) -> None:
    store = ConversationStore(tmp_path / "conversations.db")
    conversation_id = store.create_conversation()

    with pytest.raises(ValueError, match="max_turns"):
        store.load_turns(conversation_id, max_turns=0)


def test_connection_is_closed_after_operation(tmp_path, monkeypatch) -> None:
    store = ConversationStore(tmp_path / "conversations.db")
    connection = store._connect()

    monkeypatch.setattr(store, "_connect", lambda: connection)

    store.conversation_exists("missing")

    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connection.execute("SELECT 1")


def test_in_memory_database_is_rejected() -> None:
    with pytest.raises(ValueError, match="file-backed database"):
        ConversationStore(":memory:")
