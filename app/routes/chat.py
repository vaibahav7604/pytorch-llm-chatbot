# app/routes/chat.py
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from sse_starlette.sse import EventSourceResponse
from app.schemas.chat import ChatRequest, ChatResponse, HealthResponse
from app.limiter import limiter
from model.engine import engine
import logging
import json
from fastapi.responses import FileResponse
logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="ok",
        model_loaded=engine.model is not None,
        device=str(engine.device)
    )


@router.post("/chat", response_model=ChatResponse)
@limiter.limit("10/minute")
async def chat(request: Request, body: ChatRequest):
    try:
        logger.info(f"Incoming message | session: {body.session_id}")
        response = engine.generate(body.session_id, body.message)
        return ChatResponse(
            response=response,
            session_id=body.session_id
        )
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/stream")
@limiter.limit("10/minute")
async def chat_stream(request: Request, body: ChatRequest):
    """
    Streams response tokens as Server-Sent Events.
    Each event contains one token chunk.
    Final event contains full metadata.
    """
    logger.info(f"Stream request | session: {body.session_id}")

    async def token_generator():
        try:
            for token in engine.generate_stream(body.session_id, body.message):
                # Send each token as SSE event
                yield {
                    "event": "token",
                    "data": json.dumps({"token": token})
                }
            # Send final done event
            yield {
                "event": "done",
                "data": json.dumps({"session_id": body.session_id, "status": "success"})
            }
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            yield {
                "event": "error",
                "data": json.dumps({"detail": str(e)})
            }

    return EventSourceResponse(token_generator())


@router.post("/reset")
@limiter.limit("5/minute")
async def reset_conversation(request: Request, session_id: str = "default"):
    engine.reset(session_id)
    return {"status": "ok", "message": f"History cleared for session: {session_id}"}


@router.post("/cleanup")
async def cleanup_sessions():
    engine.cleanup()
    return {"status": "ok", "message": "Stale sessions cleaned up"}


@router.get("/sessions")
async def list_sessions():
    sessions = engine.store.sessions
    return {
        "active_sessions": len(sessions),
        "sessions": {
            sid: {
                "turns": len(data["history"]),
                "last_active": data["last_active"]
            }
            for sid, data in sessions.items()
        }
    }

@router.get("/")
async def serve_frontend():
    return FileResponse("app/static/index.html")