import uuid
from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from sqlalchemy import Engine, delete
from sqlalchemy.orm import Session, sessionmaker

from alphalens_core.chat import SqlChatStore, StoredMessage, make_title, pair_turns
from alphalens_core.db.models import Conversation

NOW = datetime(2026, 11, 28, tzinfo=UTC)


def _msg(i: int, role: str, **content: str) -> StoredMessage:
    return StoredMessage(id=i, role=role, content=content, created_at=NOW)


def test_titles_are_single_line_and_short() -> None:
    assert make_title("  What is\n Apple's  margin? ") == "What is Apple's margin?"
    long = make_title("word " * 50)
    assert len(long) == 80 and long.endswith("…")


def test_pair_turns_skips_unanswered_questions_and_keeps_the_last_n() -> None:
    messages = [
        _msg(1, "user", text="q1"),
        _msg(2, "assistant", answer="a1"),
        _msg(3, "user", text="q2 (failed, no answer)"),
        _msg(4, "user", text="q3"),
        _msg(5, "assistant", answer="a3"),
        _msg(6, "user", text="q4"),
        _msg(7, "assistant", answer="a4"),
    ]
    assert pair_turns(messages, 10) == [("q1", "a1"), ("q3", "a3"), ("q4", "a4")]
    assert pair_turns(messages, 2) == [("q3", "a3"), ("q4", "a4")]
    assert pair_turns(messages, 0) == []


# ---- against a real Postgres (CI) ----


@pytest.fixture
def store(pg_engine: Engine) -> Iterator[SqlChatStore]:
    sessions = sessionmaker(pg_engine)
    yield SqlChatStore(sessions)
    with Session(pg_engine) as s:  # messages go with them (ON DELETE CASCADE)
        s.execute(delete(Conversation).where(Conversation.title.like("test-chat %")))
        s.commit()


def test_store_round_trip(store: SqlChatStore) -> None:
    c = store.create("test-chat round trip")
    assert store.get(c.id) == c
    assert store.get(uuid.uuid4()) is None

    store.add_message(c.id, "user", {"text": "q1"})
    store.add_message(c.id, "assistant", {"answer": "a1", "parts": [{"text": "a1"}]})
    messages = store.messages(c.id)
    assert [(m.role, m.content) for m in messages] == [
        ("user", {"text": "q1"}),
        ("assistant", {"answer": "a1", "parts": [{"text": "a1"}]}),
    ]
    updated = store.get(c.id)
    assert updated is not None and updated.updated_at >= c.updated_at


def test_recent_lists_latest_activity_first(store: SqlChatStore) -> None:
    older = store.create("test-chat older")
    newer = store.create("test-chat newer")
    store.add_message(older.id, "user", {"text": "bump"})  # older now has the latest activity
    ids = [c.id for c in store.recent() if c.title.startswith("test-chat")]
    assert ids.index(older.id) < ids.index(newer.id)
