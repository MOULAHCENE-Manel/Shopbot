"""Une façade simple autour du graphe, utilisée par la CLI, l'API et l'évaluation.

    bot = ShopBot()
    rep = bot.repondre("Je prends la Stan Classic en 38", thread_id="client-42")
    if rep.confirmation:                       # le graphe est en pause (interrupt)
        rep = bot.confirmer("client-42", True)  # le client a cliqué sur « Oui »
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from shopbot.config import settings
from shopbot.db import get_connection
from shopbot.graph import construire_graphe
from shopbot.tools import contenu_panier

log = logging.getLogger(__name__)

MESSAGE_SECOURS = (
    "Je n'ai pas trouvé exactement ce que vous cherchez. Vous pouvez assouplir un critère, "
    "par exemple la pointure, la couleur ou le budget ?"
)
MAX_FICHES = 4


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
    produits: list[dict] = field(default_factory=list)       # fiches produits à afficher
    confirmation: list[dict] | None = None                   # articles à confirmer, si le graphe est en pause


class ShopBot:
    def __init__(self, llm=None, checkpointer=None):
        self.graphe = construire_graphe(llm=llm, checkpointer=checkpointer)

    def _config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": settings.recursion_limit}

    def _messages(self, thread_id: str) -> list:
        return self.graphe.get_state(self._config(thread_id)).values.get("messages", [])

    # ------------------------------------------------------------------ #
    # Confirmation en attente (human-in-the-loop)                         #
    # ------------------------------------------------------------------ #
    def en_attente(self, thread_id: str) -> list[dict] | None:
        """Les articles que le client doit confirmer, si le graphe est en pause."""
        interruptions = self.graphe.get_state(self._config(thread_id)).interrupts
        if not interruptions:
            return None
        return [article for i in interruptions for article in i.value.get("articles", [])]

    def _cloturer(self, thread_id: str, resultat_outil: str, message: str | None, as_node: str) -> None:
        """Donne un résultat à chaque appel d'outil resté sans réponse.

        Sinon l'historique finirait par un appel d'outil orphelin, et le fournisseur du LLM
        refuserait tous les messages suivants de cette conversation.
        """
        messages = self._messages(thread_id)
        correctif: list = []
        if messages and isinstance(messages[-1], AIMessage) and messages[-1].tool_calls:
            correctif += [ToolMessage(resultat_outil, tool_call_id=tc["id"]) for tc in messages[-1].tool_calls]
        if message:
            correctif.append(AIMessage(message))
        if correctif:
            self.graphe.update_state(self._config(thread_id), {"messages": correctif, "confirmation": None},
                                     as_node=as_node)

    def _entree(self, message: str, thread_id: str) -> dict:
        # Le client écrit au lieu de cliquer sur Oui / Non : on considère que c'est non.
        if self.en_attente(thread_id):
            log.info("thread=%s nouveau message pendant une confirmation : ajout annulé", thread_id)
            self._cloturer(thread_id, "Le client n'a pas confirmé l'ajout au panier et a écrit un autre message.",
                           None, as_node="tools")
        return {"messages": [HumanMessage(message)]}

    # ------------------------------------------------------------------ #
    # Bilan d'un tour : texte, étapes, fiches produits, confirmation       #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _debut_du_tour(messages: list) -> int:
        return max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1) + 1

    @staticmethod
    def _produits_cites(messages: list, texte: str) -> list[dict]:
        """Les produits trouvés par les outils pendant ce tour ET cités par Léa dans sa réponse."""
        trouves: dict[int, dict] = {}
        for m in messages:
            if not isinstance(m, ToolMessage):
                continue
            try:
                data = json.loads(m.content)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            candidats = data.get("produits", []) + data.get("ce_qui_existe", {}).get("exemples", [])
            for p in candidats:
                if isinstance(p, dict) and p.get("lien"):
                    trouves[p["id"]] = p
        bas = texte.lower()
        return [p for p in trouves.values() if p["nom"].lower() in bas][:MAX_FICHES]

    def _bilan(self, thread_id: str, depuis: int) -> Reponse:
        messages = self._messages(thread_id)
        tour = messages[self._debut_du_tour(messages):]
        nouveaux = messages[depuis:]
        resultats = {m.tool_call_id: m.content for m in nouveaux if isinstance(m, ToolMessage)}
        etapes = [
            Etape(tc["name"], tc["args"], str(resultats.get(tc["id"], "")))
            for m in nouveaux if isinstance(m, AIMessage)
            for tc in m.tool_calls
        ]
        for e in etapes:
            log.info("thread=%s outil=%s args=%s", thread_id, e.outil, e.arguments)

        derniers_textes = [m.text for m in nouveaux if isinstance(m, AIMessage) and m.text.strip()]
        texte = nettoyer(derniers_textes[-1]).strip() if derniers_textes else ""
        confirmation = self.en_attente(thread_id)
        produits = [] if confirmation else self._produits_cites(tour, texte)
        return Reponse(texte=texte, etapes=etapes, produits=produits, confirmation=confirmation)

    # ------------------------------------------------------------------ #
    # Réponse complète                                                    #
    # ------------------------------------------------------------------ #
    def _executer(self, entree: Any, thread_id: str) -> Reponse:
        depuis = len(self._messages(thread_id))
        try:
            self.graphe.invoke(entree, self._config(thread_id))
        except GraphRecursionError:
            log.warning("thread=%s limite d'étapes atteinte", thread_id)
            self._cloturer(thread_id, "Recherche interrompue.", MESSAGE_SECOURS, as_node="agent")
        return self._bilan(thread_id, depuis)

    def repondre(self, message: str, thread_id: str = "defaut") -> Reponse:
        return self._executer(self._entree(message, thread_id), thread_id)

    def confirmer(self, thread_id: str, accepte: bool) -> Reponse:
        """Reprend le graphe en pause avec la réponse du client (« Oui » ou « Non »)."""
        if not self.en_attente(thread_id):
            return Reponse(texte="")
        return self._executer(Command(resume=bool(accepte)), thread_id)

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

    def _fin(self, thread_id: str, depuis: int) -> Iterator[dict]:
        bilan = self._bilan(thread_id, depuis)
        if bilan.confirmation:
            yield {"type": "confirmation", "articles": bilan.confirmation}
        elif bilan.produits:
            yield {"type": "produits", "produits": bilan.produits}

    def _stream(self, entree: Any, thread_id: str) -> Iterator[dict]:
        depuis = len(self._messages(thread_id))
        try:
            for mode, data in self.graphe.stream(entree, self._config(thread_id), stream_mode=["messages", "updates"]):
                yield from self._evenements(mode, data)
        except GraphRecursionError:
            self._cloturer(thread_id, "Recherche interrompue.", MESSAGE_SECOURS, as_node="agent")
            yield {"type": "texte", "contenu": MESSAGE_SECOURS}
        yield from self._fin(thread_id, depuis)

    async def _astream(self, entree: Any, thread_id: str) -> AsyncIterator[dict]:
        depuis = len(self._messages(thread_id))
        try:
            async for mode, data in self.graphe.astream(
                entree, self._config(thread_id), stream_mode=["messages", "updates"]
            ):
                for evt in self._evenements(mode, data):
                    yield evt
        except GraphRecursionError:
            self._cloturer(thread_id, "Recherche interrompue.", MESSAGE_SECOURS, as_node="agent")
            yield {"type": "texte", "contenu": MESSAGE_SECOURS}
        for evt in self._fin(thread_id, depuis):
            yield evt

    def stream(self, message: str, thread_id: str = "defaut") -> Iterator[dict]:
        return self._stream(self._entree(message, thread_id), thread_id)

    def stream_confirmation(self, thread_id: str, accepte: bool) -> Iterator[dict]:
        return self._stream(Command(resume=bool(accepte)), thread_id)

    def astream(self, message: str, thread_id: str = "defaut") -> AsyncIterator[dict]:
        return self._astream(self._entree(message, thread_id), thread_id)

    def astream_confirmation(self, thread_id: str, accepte: bool) -> AsyncIterator[dict]:
        return self._astream(Command(resume=bool(accepte)), thread_id)

    # ------------------------------------------------------------------ #
    # Divers                                                              #
    # ------------------------------------------------------------------ #
    @staticmethod
    def panier(thread_id: str) -> dict:
        return contenu_panier(thread_id)

    def oublier(self, thread_id: str) -> None:
        """Efface la conversation d'un client et son panier."""
        self.graphe.checkpointer.delete_thread(thread_id)
        with get_connection() as conn:
            conn.execute("DELETE FROM paniers WHERE panier_id = ?", (thread_id,))
