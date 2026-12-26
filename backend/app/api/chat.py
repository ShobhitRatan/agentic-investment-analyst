"""Chat endpoint. Questions are not stored."""

from __future__ import annotations

from typing import cast

from fastapi import APIRouter, Request

from app.chat.service import ChatService
from app.schemas.chat import ChatReply, ChatRequest

router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("", response_model=ChatReply)
async def ask(body: ChatRequest, request: Request) -> ChatReply:
    return await cast(ChatService, request.app.state.chat).answer(body)
