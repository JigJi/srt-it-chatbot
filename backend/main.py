"""
FastAPI backend for SRT Chatbot
"""

import json
import os
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from auth import authenticate_user, create_token, get_current_user
from chat_db import (
    add_feedback,
    add_message,
    create_conversation,
    delete_conversation,
    get_conversation,
    get_message_owner,
    get_stats,
    list_conversations,
    list_feedbacks,
    update_conversation_title,
    update_feedback,
)
from rag import ask, ask_stream, invalidate_bm25_cache

app = FastAPI(title="SRT Chatbot API")

# Serve extension files as web UI
EXTENSION_DIR = os.path.join(os.path.dirname(__file__), "..", "extension")
app.mount("/static", StaticFiles(directory=EXTENSION_DIR), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HistoryItem(BaseModel):
    role: str  # "user" or "bot"
    content: str


class LoginRequest(BaseModel):
    username: str
    password: str


class ChatRequest(BaseModel):
    message: str
    history: list[HistoryItem] = []
    conversation_id: Optional[str] = None


class TitleUpdate(BaseModel):
    title: str


class FeedbackRequest(BaseModel):
    feedback: str  # "up" or "down"


class FeedbackSubmit(BaseModel):
    category: str
    message: str


class SourceInfo(BaseModel):
    source: str
    pages: list[int]


class ChatResponse(BaseModel):
    reply: str
    sources: list[SourceInfo]


@app.get("/")
def web_ui():
    """Redirect to chatbot UI."""
    return RedirectResponse("/static/sidepanel.html")


@app.post("/api/login")
def login(req: LoginRequest):
    if not authenticate_user(req.username, req.password):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = create_token(req.username)
    return {"token": token}


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/reindex")
def reindex(_user: str = Depends(get_current_user)):
    """Invalidate BM25 cache after re-ingesting documents."""
    invalidate_bm25_cache()
    return {"status": "ok", "message": "BM25 cache invalidated"}


@app.post("/api/reindex-v2")
def reindex_v2(_user: str = Depends(get_current_user)):
    """Run v2 ingestion from structured JSON and invalidate BM25 cache."""
    from ingest_v2 import ingest_v2 as run_ingest_v2
    try:
        run_ingest_v2()
        invalidate_bm25_cache()
        return {"status": "ok", "message": "V2 ingestion complete, BM25 cache invalidated"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest, _user: str = Depends(get_current_user)):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        history = [{"role": h.role, "content": h.content} for h in req.history[-3:]]
        result = ask(req.message, history=history)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest, _user: str = Depends(get_current_user)):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    # Create or reuse conversation
    conv_id = req.conversation_id
    if not conv_id:
        conv = create_conversation(_user, req.message)
        conv_id = conv["id"]
        conv_title = conv["title"]
    else:
        conv_title = None

    # Save user message
    add_message(conv_id, "user", req.message)

    history = [{"role": h.role, "content": h.content} for h in req.history[-3:]]

    def stream_with_save():
        full_answer = []
        sources = None
        done_event_str = None
        for event_str in ask_stream(req.message, history=history):
            # Parse to capture the done event
            if event_str.startswith("data: "):
                try:
                    evt = json.loads(event_str[6:].strip())
                    if evt.get("type") == "token":
                        full_answer.append(evt["content"])
                    elif evt.get("type") == "done":
                        sources = evt.get("sources")
                        # Save bot message NOW so we get message_id
                        bot_text = "".join(full_answer)
                        msg_id = add_message(conv_id, "bot", bot_text, sources)
                        # Inject conversation_id, title, and message_id into done event
                        evt["conversation_id"] = conv_id
                        evt["message_id"] = msg_id
                        if conv_title:
                            evt["conversation_title"] = conv_title
                        done_event_str = f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
                        continue  # yield done event after saving
                except (json.JSONDecodeError, KeyError):
                    pass
            yield event_str

        # Yield the done event last (after message is saved)
        if done_event_str:
            yield done_event_str
        elif full_answer:
            # Fallback: save if done event was missed
            add_message(conv_id, "bot", "".join(full_answer), sources)

    return StreamingResponse(
        stream_with_save(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# --- Conversation management endpoints ---


@app.get("/api/conversations")
def api_list_conversations(user: str = Depends(get_current_user)):
    return list_conversations(user)


@app.post("/api/conversations")
def api_create_conversation(user: str = Depends(get_current_user)):
    conv = create_conversation(user)
    return conv


@app.get("/api/conversations/{conv_id}")
def api_get_conversation(conv_id: str, user: str = Depends(get_current_user)):
    conv = get_conversation(conv_id, user)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@app.delete("/api/conversations/{conv_id}")
def api_delete_conversation(conv_id: str, user: str = Depends(get_current_user)):
    if not delete_conversation(conv_id, user):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"status": "ok"}


@app.put("/api/conversations/{conv_id}/title")
def api_update_title(conv_id: str, body: TitleUpdate, user: str = Depends(get_current_user)):
    if not update_conversation_title(conv_id, user, body.title):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"status": "ok"}


# --- Feedback ---


@app.post("/api/messages/{message_id}/feedback")
def api_feedback(message_id: int, body: FeedbackRequest, user: str = Depends(get_current_user)):
    if body.feedback not in ("up", "down", ""):
        raise HTTPException(status_code=400, detail="feedback must be 'up', 'down', or ''")
    owner = get_message_owner(message_id)
    if owner is None:
        raise HTTPException(status_code=404, detail="Message not found")
    if owner != user:
        raise HTTPException(status_code=403, detail="Not your message")
    update_feedback(message_id, body.feedback if body.feedback else None)
    return {"status": "ok"}


# --- User feedback (ข้อเสนอแนะ/แจ้งปัญหา) ---


@app.post("/api/feedback")
def api_submit_feedback(body: FeedbackSubmit, user: str = Depends(get_current_user)):
    if not body.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    if body.category not in ("suggestion", "bug", "other"):
        raise HTTPException(status_code=400, detail="Invalid category")
    fb_id = add_feedback(user, body.category, body.message.strip())
    return {"status": "ok", "id": fb_id}


@app.get("/api/feedback")
def api_list_feedback(_user: str = Depends(get_current_user)):
    return list_feedbacks(limit=50)


# --- Admin dashboard ---


@app.get("/api/stats")
def api_stats(_user: str = Depends(get_current_user)):
    return get_stats()


@app.get("/admin")
def admin_page():
    admin_path = os.path.join(os.path.dirname(__file__), "admin.html")
    return FileResponse(admin_path, media_type="text/html")
