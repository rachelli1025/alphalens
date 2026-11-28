"""Research chat with history (DESIGN.md §11).

POST /api/chat/conversations                  create (title from the first question)
GET  /api/chat/conversations                  recent conversations
GET  /api/chat/conversations/{id}             one conversation with its messages
POST /api/chat/conversations/{id}/messages    ask; streams the /api/agent SSE events

No user accounts yet: everyone with the access key shares one conversation list.
"""

import uuid
from collections.abc import Iterator
from datetime import datetime
from functools import lru_cache
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from alphalens_core.agent.loop import AgentEvent, Done
from alphalens_core.chat import (
    MAX_HISTORY_TURNS,
    ChatStore,
    ConversationInfo,
    SqlChatStore,
    make_title,
    pair_turns,
)
from alphalens_core.db.session import get_sync_sessionmaker
from app.routers.agent import AgentRunner, done_payload, get_agent_runner, sse_response
from app.routers.ask import require_access_key

router = APIRouter(prefix="/api/chat", tags=["chat"], dependencies=[Depends(require_access_key)])


@lru_cache
def get_chat_store() -> ChatStore:
    return SqlChatStore(get_sync_sessionmaker())


Store = Annotated[ChatStore, Depends(get_chat_store)]


class CreateConversation(BaseModel):
    title: str = Field(default="New conversation", min_length=1, max_length=1000)


class ConversationOut(BaseModel):
    id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime


class MessageOut(BaseModel):
    id: int
    role: str
    content: dict[str, Any]  # user: {text}; assistant: the `done` event payload
    created_at: datetime


class ConversationDetail(ConversationOut):
    messages: list[MessageOut]


class MessageRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


def _out(c: ConversationInfo) -> ConversationOut:
    return ConversationOut(id=c.id, title=c.title, created_at=c.created_at, updated_at=c.updated_at)


@router.post("/conversations", status_code=201, response_model=ConversationOut)
def create_conversation(store: Store, body: CreateConversation | None = None) -> ConversationOut:
    return _out(store.create(make_title((body or CreateConversation()).title)))


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(store: Store) -> list[ConversationOut]:
    return [_out(c) for c in store.recent()]


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: uuid.UUID, store: Store) -> ConversationDetail:
    c = store.get(conversation_id)
    if c is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    messages = [MessageOut(**vars(m)) for m in store.messages(conversation_id)]
    return ConversationDetail(**_out(c).model_dump(), messages=messages)


@router.post("/conversations/{conversation_id}/messages")
def post_message(
    conversation_id: uuid.UUID,
    req: MessageRequest,
    store: Store,
    run: Annotated[AgentRunner, Depends(get_agent_runner)],
) -> StreamingResponse:
    if store.get(conversation_id) is None:  # checked before the 200 and the stream start
        raise HTTPException(status_code=404, detail="conversation not found")

    def events() -> Iterator[AgentEvent]:
        # History is read before this question is saved, so it holds earlier turns only.
        history = pair_turns(store.messages(conversation_id), MAX_HISTORY_TURNS)
        store.add_message(conversation_id, "user", {"text": req.question})
        for event in run(req.question, history):
            if isinstance(event, Done):
                # Saved before `done` is sent: a client that sees done can reload and find it.
                payload = done_payload(event).model_dump(mode="json")
                store.add_message(conversation_id, "assistant", payload)
            yield event

    return sse_response(events())
