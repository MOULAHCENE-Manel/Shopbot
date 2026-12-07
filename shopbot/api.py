"""API web :  uvicorn shopbot.api:app --reload

GET  /                  interface de chat
POST /chat              réponse complète (JSON)
POST /chat/stream       réponse mot à mot (Server-Sent Events)
POST /chat/confirmer    réponse du client à une demande de confirmation (SSE)
GET  /panier/{id}       contenu du panier de la conversation
DELETE /chat/{id}       efface une conversation
GET  /health            vérification de santé (Docker, cloud)
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from shopbot import __version__
from shopbot.agent import ShopBot
from shopbot.config import settings, tracage_actif
from shopbot.db import init_db
from shopbot.tools import _index

logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("shopbot.api")
STATIC = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    thread_id: str | None = Field(None, max_length=64)


class ConfirmationRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, max_length=64)
    accepte: bool


class EtapeOut(BaseModel):
    outil: str
    arguments: dict


class ChatResponse(BaseModel):
    thread_id: str
    reponse: str
    etapes: list[EtapeOut]
    produits: list[dict] = []
    confirmation: list[dict] | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    _index()  # charge le modèle d'embeddings au démarrage plutôt qu'au premier message
    if tracage_actif():
        log.info("Traces envoyées à LangSmith, projet « %s »", os.getenv("LANGSMITH_PROJECT", "default"))
    yield


app = FastAPI(title="ShopBot", version=__version__, lifespan=lifespan)
app.state.bot = None


def get_bot() -> ShopBot:
    """Création à la première requête : l'API démarre même sans clé API."""
    if app.state.bot is None:
        try:
            app.state.bot = ShopBot()
        except Exception as exc:
            log.error("Impossible de créer le LLM %s : %s", settings.llm_model, exc)
            raise HTTPException(
                503, f"LLM « {settings.llm_model} » indisponible. Clé API manquante dans .env ? ({exc})"
            ) from exc
    return app.state.bot


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "model": settings.llm_model}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    bot = get_bot()
    thread_id = req.thread_id or uuid.uuid4().hex
    try:
        rep = bot.repondre(req.message, thread_id)
    except Exception as exc:
        log.exception("Erreur pendant la réponse")
        raise HTTPException(502, f"Le modèle de langage ne répond pas : {exc}") from exc
    return ChatResponse(
        thread_id=thread_id,
        reponse=rep.texte,
        etapes=[EtapeOut(outil=e.outil, arguments=e.arguments) for e in rep.etapes],
        produits=rep.produits,
        confirmation=rep.confirmation,
    )


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _flux(evenements, thread_id: str, request: Request) -> StreamingResponse:
    async def generer():
        yield _sse({"type": "debut", "thread_id": thread_id})
        try:
            async for evt in evenements:
                if await request.is_disconnected():
                    break
                yield _sse(evt)
        except Exception as exc:
            log.exception("Erreur pendant le streaming")
            yield _sse({"type": "erreur", "message": f"Le modèle de langage ne répond pas : {exc}"})
        yield _sse({"type": "fin"})

    return StreamingResponse(generer(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
    bot = get_bot()
    thread_id = req.thread_id or uuid.uuid4().hex
    return _flux(bot.astream(req.message, thread_id), thread_id, request)


@app.post("/chat/confirmer")
async def chat_confirmer(req: ConfirmationRequest, request: Request) -> StreamingResponse:
    """Reprend le graphe en pause avec la réponse du client."""
    bot = get_bot()
    if not bot.en_attente(req.thread_id):
        raise HTTPException(409, "Aucune confirmation en attente pour cette conversation.")
    return _flux(bot.astream_confirmation(req.thread_id, req.accepte), req.thread_id, request)


@app.get("/panier/{thread_id}")
def panier(thread_id: str) -> dict:
    return ShopBot.panier(thread_id)


@app.delete("/chat/{thread_id}", status_code=204)
def oublier(thread_id: str) -> None:
    get_bot().oublier(thread_id)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
