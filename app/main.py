"""One local web server: static interface + a small JSON/streaming API."""

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from queue import Empty
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.model_harness import BusyError, ModelHarness, ModelUnavailableError
from app.chat_store import ChatConflict, ChatNotFound, ChatStore
from app.schemas import CancelRequest, ChatRequest, SaveChatRequest
from app.settings import Settings, configure_offline_environment


def create_app(harness=None, store=None):
    configure_offline_environment()
    harness = harness or ModelHarness(Settings.load())
    store = store or ChatStore(harness.settings.history_path)

    @asynccontextmanager
    async def lifespan(app):
        yield
        await asyncio.to_thread(harness.shutdown)

    app = FastAPI(title="ChatEMT local API", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.harness = harness
    app.state.chat_store = store
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.middleware("http")
    async def local_requests(request: Request, call_next):
        # No CORS wildcard: only our own local page can issue browser API writes.
        if request.url.path.startswith("/api/") and request.method in ("POST", "PUT", "DELETE"):
            origin = request.headers.get("origin")
            if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
                return JSONResponse({"detail": "Use ChatEMT from this local application's own page."}, status_code=403)
            if request.method != "DELETE" and not request.headers.get("content-type", "").startswith("application/json"):
                return JSONResponse({"detail": "Send application/json."}, status_code=415)
            try:
                limit = 2000000 if request.url.path.startswith("/api/chats/") else 512000
                too_large = int(request.headers.get("content-length", "0")) > limit
            except ValueError:
                too_large = True
            if too_large:
                return JSONResponse({"detail": "Request is too large. Start a new chat."}, status_code=413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = "default-src 'self'; connect-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(ChatNotFound)
    async def missing_chat(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(ChatConflict)
    async def changed_chat(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.get("/api/chats")
    def list_chats():
        return {"chats": store.list()}

    @app.get("/api/chats/{chat_id}")
    def read_chat(chat_id: UUID):
        return store.get(chat_id)

    @app.put("/api/chats/{chat_id}")
    def save_chat(chat_id: UUID, body: SaveChatRequest):
        return store.save(chat_id, body)

    @app.delete("/api/chats/{chat_id}")
    def delete_chat(chat_id: UUID, revision: int = Query(ge=1)):
        store.delete(chat_id, revision)
        return {"deleted": True}

    @app.delete("/api/chats/{chat_id}/messages/{message_id}")
    def delete_message(chat_id: UUID, message_id: UUID, revision: int = Query(ge=1)):
        return store.delete_message(chat_id, message_id, revision)

    @app.get("/api/models")
    def models():
        # One server runs one model; the model folder's manifest says which.
        installed = harness.available()
        active = getattr(harness, "model_id", "baseline")
        missing = "Run setup.ps1 to install the local model."
        return {"models": [
            {"id": "baseline", "label": "Qwen 3.5 Baseline", "available": installed and active == "baseline",
             "reason": None if installed and active == "baseline" else
             ("This window runs the fine-tuned model. Use Start ChatEMT.cmd for the baseline." if installed else missing)},
            {"id": "fine-tuned", "label": "Qwen 3.5 Fine-tuned", "available": installed and active == "fine-tuned",
             "reason": None if installed and active == "fine-tuned" else
             ("Use Start ChatEMT Fine-tuned.cmd for the fine-tuned model." if installed else missing)},
        ]}

    @app.get("/api/status")
    def status():
        return harness.status()

    @app.post("/api/cancel")
    def cancel(body: CancelRequest):
        return {"cancelled": harness.cancel(str(body.request_id))}

    @app.post("/api/chat")
    async def chat(body: ChatRequest, request: Request):
        if any(len(message.content) > harness.settings.max_message_chars for message in body.messages):
            raise HTTPException(status_code=422, detail=f"Messages are limited to {harness.settings.max_message_chars} characters.")
        active = getattr(harness, "model_id", "baseline")
        if body.model_id != active:
            raise HTTPException(status_code=409, detail=f"This window runs the {active} model. Reload the page.")
        try:
            generation = harness.start(str(body.request_id), [m.model_dump() for m in body.messages])
        except BusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        async def events():
            completed = False
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.to_thread(generation.events.get, True, 0.25)
                    except Empty:
                        continue
                    yield json.dumps(event, ensure_ascii=False) + "\n"
                    if event["type"] in ("complete", "error"):
                        completed = True
                        break
            finally:
                if not completed:
                    harness.cancel(generation.request_id)

        return StreamingResponse(events(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"})

    static = Path(__file__).parent / "static"
    static.mkdir(exist_ok=True)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(static / "index.html")

    app.mount("/static", StaticFiles(directory=static), name="static")
    return app


app = create_app()
