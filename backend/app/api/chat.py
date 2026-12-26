"""Chat endpoint. Questions are not kept: one waiting for the model on another computer is in the
database until it is answered (app/chat/remote.py)."""

from __future__ import annotations

from typing import cast

from fastapi import APIRouter, Request

from app.chat.service import ChatService
from app.schemas.chat import ChatFact, ChatReply, ChatRequest

router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("", response_model=ChatReply)
async def ask(body: ChatRequest, request: Request) -> ChatReply:
    return await cast(ChatService, request.app.state.chat).answer(body)


@router.post("/facts", response_model=list[ChatFact])
async def facts(body: ChatRequest, request: Request) -> list[ChatFact]:
    """The saved facts a question is about, without wording. The model behind the chat calls this."""
    found = await cast(ChatService, request.app.state.chat).look_up(body)
    return [ChatFact(title=f.title, source=f.source, lines=f.lines, note=f.note) for f in found]
