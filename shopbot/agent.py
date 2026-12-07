"""Une façade simple autour du graphe, utilisée par la CLI, l'API et l'évaluation."""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from shopbot.config import settings
from shopbot.graph import construire_graphe

log = logging.getLogger(__name__)


def nettoyer(texte: str) -> str:
    """Enlève le gras markdown (« **Stan Classic** ») que certains modèles ajoutent malgré le prompt."""
    return re.sub(r"\*\*|__", "", texte)


@dataclass
class Etape:
    """Un appel d'outil, gardé pour l'observabilité."""

    outil: str
    arguments: dict[str, Any]
    resultat: str = ""


@dataclass
class Reponse:
    texte: str
    etapes: list[Etape] = field(default_factory=list)


class ShopBot:
    def __init__(self, llm=None, checkpointer=None):
        self.graphe = construire_graphe(llm=llm, checkpointer=checkpointer)

    def _config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": settings.recursion_limit}

    @staticmethod
    def _entree(message: str) -> dict:
        return {"messages": [HumanMessage(message)]}

    # ------------------------------------------------------------------ #
    # Réponse complète                                                    #
    # ------------------------------------------------------------------ #
    def repondre(self, message: str, thread_id: str = "defaut") -> Reponse:
        etat = self.graphe.invoke(self._entree(message), self._config(thread_id))
        messages = etat["messages"]

        # Les messages produits pour CETTE question sont ceux après le dernier message humain.
        debut = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        nouveaux = messages[debut + 1 :]
        resultats = {m.tool_call_id: m.content for m in nouveaux if isinstance(m, ToolMessage)}
        etapes = [
            Etape(tc["name"], tc["args"], str(resultats.get(tc["id"], "")))
            for m in nouveaux if isinstance(m, AIMessage)
            for tc in m.tool_calls
        ]
        for e in etapes:
            log.info("thread=%s outil=%s args=%s", thread_id, e.outil, e.arguments)
        return Reponse(texte=nettoyer(messages[-1].text).strip(), etapes=etapes)

    # ------------------------------------------------------------------ #
    # Streaming : la réponse s'affiche mot à mot, comme quelqu'un qui tape #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _evenements(mode: str, data: Any) -> Iterator[dict]:
        if mode == "messages":  # morceaux de texte (AIMessageChunk), ou message entier si le modèle ne streame pas
            chunk, meta = data
            if meta.get("langgraph_node") == "agent" and isinstance(chunk, AIMessage) and chunk.text:
                if texte := nettoyer(chunk.text):
                    yield {"type": "texte", "contenu": texte}
        elif mode == "updates" and "agent" in data:
            for m in data["agent"]["messages"]:
                for tc in getattr(m, "tool_calls", []):
                    yield {"type": "outil", "nom": tc["name"], "arguments": tc["args"]}

    def stream(self, message: str, thread_id: str = "defaut") -> Iterator[dict]:
        for mode, data in self.graphe.stream(
            self._entree(message), self._config(thread_id), stream_mode=["messages", "updates"]
        ):
            yield from self._evenements(mode, data)

    async def astream(self, message: str, thread_id: str = "defaut") -> AsyncIterator[dict]:
        async for mode, data in self.graphe.astream(
            self._entree(message), self._config(thread_id), stream_mode=["messages", "updates"]
        ):
            for evt in self._evenements(mode, data):
                yield evt

    def oublier(self, thread_id: str) -> None:
        """Efface la conversation d'un client."""
        self.graphe.checkpointer.delete_thread(thread_id)
