"""Conversation storage for the research chat (DESIGN.md §10).

Messages keep everything the UI needs to redraw a turn (answer parts, sources, tool
calls). The model gets less: earlier turns go back as plain question / answer text
(history()), not their tool calls and search results. That keeps follow-ups like
"and Microsoft?" understandable while each turn costs about the same; the agent runs
the tools again when it needs data.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, sessionmaker

from alphalens_core.db.models import Conversation, Message

MAX_HISTORY_TURNS = 10  # earlier question/answer pairs sent to the model
TITLE_LENGTH = 80


@dataclass(frozen=True)
class ConversationInfo:
    id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class StoredMessage:
    id: int
    role: str  # user | assistant
    content: dict[str, Any]
    created_at: datetime


def make_title(question: str) -> str:
    q = " ".join(question.split())
    return q if len(q) <= TITLE_LENGTH else q[: TITLE_LENGTH - 1].rstrip() + "…"


def pair_turns(messages: list[StoredMessage], max_turns: int) -> list[tuple[str, str]]:
    """(question, answer) pairs, oldest first. A question without an answer (the run
    failed or was stopped) is left out: the model would see two user turns in a row."""
    pairs = []
    question: str | None = None
    for m in messages:
        if m.role == "user":
            question = m.content.get("text")
        elif m.role == "assistant" and question is not None:
            answer = m.content.get("answer")
            if answer:
                pairs.append((question, answer))
            question = None
    return pairs[-max_turns:] if max_turns > 0 else []


class ChatStore(Protocol):
    def create(self, title: str) -> ConversationInfo: ...
    def recent(self, limit: int = 50) -> list[ConversationInfo]: ...
    def get(self, conversation_id: uuid.UUID) -> ConversationInfo | None: ...
    def messages(self, conversation_id: uuid.UUID) -> list[StoredMessage]: ...
    def add_message(
        self, conversation_id: uuid.UUID, role: str, content: dict[str, Any]
    ) -> None: ...


def _info(c: Conversation) -> ConversationInfo:
    return ConversationInfo(c.id, c.title, c.created_at, c.updated_at)


class SqlChatStore:
    """Each call is its own short transaction, so a write is saved even if the agent
    run that follows it fails."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self.sessions = sessions

    def create(self, title: str) -> ConversationInfo:
        with self.sessions() as s:
            c = Conversation(id=uuid.uuid4(), title=title)
            s.add(c)
            s.commit()
            s.refresh(c)
            return _info(c)

    def recent(self, limit: int = 50) -> list[ConversationInfo]:
        with self.sessions() as s:
            rows = s.scalars(
                select(Conversation).order_by(Conversation.updated_at.desc()).limit(limit)
            )
            return [_info(c) for c in rows]

    def get(self, conversation_id: uuid.UUID) -> ConversationInfo | None:
        with self.sessions() as s:
            c = s.get(Conversation, conversation_id)
            return _info(c) if c else None

    def messages(self, conversation_id: uuid.UUID) -> list[StoredMessage]:
        with self.sessions() as s:
            rows = s.scalars(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.id)
            )
            return [StoredMessage(m.id, m.role, m.content, m.created_at) for m in rows]

    def add_message(self, conversation_id: uuid.UUID, role: str, content: dict[str, Any]) -> None:
        with self.sessions() as s:
            s.add(Message(conversation_id=conversation_id, role=role, content=content))
            s.execute(
                update(Conversation)
                .where(Conversation.id == conversation_id)
                .values(updated_at=func.now())
            )
            s.commit()
