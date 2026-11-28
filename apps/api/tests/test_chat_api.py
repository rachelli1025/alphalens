"""Chat endpoints with an in-memory store and a scripted agent (no DB, no network)."""

import uuid
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient

from alphalens_core.agent.loop import AgentResult, Done, TextDelta
from alphalens_core.answer import AnswerPart
from alphalens_core.chat import ConversationInfo, StoredMessage
from app.main import app
from app.routers.agent import get_agent_runner
from app.routers.chat import get_chat_store


class MemoryStore:
    def __init__(self) -> None:
        self.conversations: dict[uuid.UUID, ConversationInfo] = {}
        self.stored: dict[uuid.UUID, list[StoredMessage]] = {}

    def create(self, title: str) -> ConversationInfo:
        now = datetime.now(UTC)
        c = ConversationInfo(uuid.uuid4(), title, now, now)
        self.conversations[c.id] = c
        self.stored[c.id] = []
        return c

    def recent(self, limit: int = 50) -> list[ConversationInfo]:
        return sorted(self.conversations.values(), key=lambda c: c.updated_at, reverse=True)

    def get(self, conversation_id: uuid.UUID) -> ConversationInfo | None:
        return self.conversations.get(conversation_id)

    def messages(self, conversation_id: uuid.UUID) -> list[StoredMessage]:
        return list(self.stored[conversation_id])

    def add_message(self, conversation_id: uuid.UUID, role: str, content: dict[str, Any]) -> None:
        msgs = self.stored[conversation_id]
        msgs.append(StoredMessage(len(msgs) + 1, role, content, datetime.now(UTC)))


@pytest.fixture
def store() -> MemoryStore:
    return MemoryStore()


@pytest.fixture
def seen() -> list[Any]:
    return []


@pytest.fixture
def client(store: MemoryStore, seen: list[Any]) -> Iterator[TestClient]:
    def scripted(question: str, history: Sequence[tuple[str, str]]) -> Iterator[Any]:
        seen.append(list(history))
        answer = f"Answer to {question}"
        yield TextDelta(answer)
        yield Done(
            AgentResult(parts=[AnswerPart(answer)], tool_calls=[], sql_queries=[], model="m")
        )

    app.dependency_overrides[get_chat_store] = lambda: store
    app.dependency_overrides[get_agent_runner] = lambda: scripted
    yield TestClient(app)
    app.dependency_overrides.clear()


def _ask(client: TestClient, cid: str, question: str) -> str:
    resp = client.post(f"/api/chat/conversations/{cid}/messages", json={"question": question})
    assert resp.status_code == 200
    return resp.text


def test_follow_up_questions_get_the_earlier_turns(client: TestClient, seen: list[Any]) -> None:
    created = client.post("/api/chat/conversations", json={"title": "Apple   net\nmargin?"})
    assert created.status_code == 201
    cid = created.json()["id"]
    assert created.json()["title"] == "Apple net margin?"

    _ask(client, cid, "Apple net margin?")
    body = _ask(client, cid, "And Microsoft?")
    assert "event: done" in body

    assert seen == [[], [("Apple net margin?", "Answer to Apple net margin?")]]

    detail = client.get(f"/api/chat/conversations/{cid}").json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant", "user", "assistant"]
    assert detail["messages"][0]["content"] == {"text": "Apple net margin?"}
    assert detail["messages"][3]["content"]["answer"] == "Answer to And Microsoft?"
    assert [c["id"] for c in client.get("/api/chat/conversations").json()] == [cid]


def test_failed_runs_keep_the_question_but_not_an_answer(
    client: TestClient, store: MemoryStore
) -> None:
    def failing(question: str, history: Any) -> Iterator[Any]:
        yield TextDelta("partial")
        raise RuntimeError("boom")

    app.dependency_overrides[get_agent_runner] = lambda: failing
    cid = client.post("/api/chat/conversations").json()["id"]
    assert "event: error" in _ask(client, cid, "Apple net margin?")
    assert [m.role for m in store.stored[uuid.UUID(cid)]] == ["user"]


def test_unknown_conversations_are_404(client: TestClient) -> None:
    missing = uuid.uuid4()
    assert client.get(f"/api/chat/conversations/{missing}").status_code == 404
    resp = client.post(f"/api/chat/conversations/{missing}/messages", json={"question": "hello"})
    assert resp.status_code == 404
    assert client.get("/api/chat/conversations/not-a-uuid").status_code == 422
