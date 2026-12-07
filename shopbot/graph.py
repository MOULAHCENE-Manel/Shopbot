"""Graphe LangGraph de l'agent.

agent -> tools -> agent, avec un nœud `confirmation` (interrupt) avant tout ajout au panier.
L'historique est persisté par un checkpointer, avec un thread par conversation.
"""

from __future__ import annotations

import logging

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, trim_messages
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from shopbot.config import settings
from shopbot.prompts import SYSTEM_PROMPT
from shopbot.tools import TOOLS, decrire_article

log = logging.getLogger(__name__)
NOMS_OUTILS = ", ".join(t.name for t in TOOLS)
MAX_TENTATIVES = 3


def _outil_invalide(exc: Exception) -> bool:
    """Erreur du fournisseur sur un appel d'outil invalide (nom inconnu, JSON malformé)."""
    texte = str(exc).lower()
    return "tool call validation failed" in texte or "tool_use_failed" in texte


class EtatShopBot(MessagesState):
    # Réponse du client à la dernière demande de confirmation.
    confirmation: bool | None


def _appels_depuis_la_question(messages: list) -> int:
    """Nombre de séries d'appels d'outils depuis le dernier message du client."""
    n = 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, AIMessage) and m.tool_calls:
            n += 1
    return n


def creer_llm() -> BaseChatModel:
    """Instancie le modèle défini par LLM_MODEL (format « fournisseur:modèle »)."""
    return init_chat_model(settings.llm_model, temperature=settings.llm_temperature, max_retries=2)


def construire_graphe(
    llm: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    llm = llm or creer_llm()
    llm_avec_outils = llm.bind_tools(TOOLS)
    # tool_choice="none" : force une réponse sans nouvel appel d'outil.
    llm_doit_repondre = llm.bind_tools(TOOLS, tool_choice="none")

    def agent(state: EtatShopBot) -> dict:
        historique = trim_messages(
            state["messages"],
            strategy="last",
            token_counter=len,
            max_tokens=settings.max_history,
            start_on="human",
        )
        messages = [SystemMessage(SYSTEM_PROMPT), *historique]
        modele = llm_avec_outils

        # Budget d'outils atteint : le modèle doit répondre.
        if _appels_depuis_la_question(state["messages"]) >= settings.max_appels_outils:
            log.warning("Budget d'outils atteint : l'agent doit répondre")
            modele = llm_doit_repondre
            messages.append(SystemMessage(
                "Tu as assez cherché. Réponds maintenant au client avec ce que tu as trouvé, "
                "sans appeler d'outil : dis honnêtement ce qui manque et propose l'option la plus proche."
            ))

        # Un nom d'outil inconnu fait rejeter la requête : on rappelle les noms valides et on réessaie.
        for tentative in range(1, MAX_TENTATIVES + 1):
            try:
                return {"messages": [modele.invoke(messages)], "confirmation": None}
            except Exception as exc:
                if not _outil_invalide(exc) or tentative == MAX_TENTATIVES:
                    raise
                log.warning("Appel d'outil invalide (tentative %d) : %s", tentative, exc)
                messages = [*messages, SystemMessage(
                    f"Ton appel d'outil précédent était invalide. Les seuls outils qui existent sont : "
                    f"{NOMS_OUTILS}. Utilise exactement l'un de ces noms, ou réponds directement."
                )]

    def router(state: EtatShopBot) -> str:
        appels = getattr(state["messages"][-1], "tool_calls", None) or []
        if not appels:
            return END
        if any(a["name"] == "ajouter_au_panier" for a in appels):
            return "confirmation"
        return "tools"

    def confirmation(state: EtatShopBot) -> dict:
        """Met le graphe en pause avant l'écriture dans le panier.

        À la reprise (Command(resume=...)), le nœud est rejoué et interrupt() renvoie la décision.
        """
        appels = [a for a in state["messages"][-1].tool_calls if a["name"] == "ajouter_au_panier"]
        articles = []
        for a in appels:
            article = decrire_article(a["args"].get("produit_id", -1), a["args"].get("quantite", 1))
            if "erreur" not in article:
                articles.append(article)
        if not articles:   # l'outil renverra l'erreur au modèle
            return {"confirmation": True}
        reponse = interrupt({"type": "confirmation_panier", "articles": articles})
        return {"confirmation": bool(reponse)}

    graphe = StateGraph(EtatShopBot)
    graphe.add_node("agent", agent)
    graphe.add_node("confirmation", confirmation)
    # Les erreurs d'arguments sont renvoyées au modèle au lieu de lever une exception.
    graphe.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    graphe.add_edge(START, "agent")
    graphe.add_conditional_edges("agent", router, ["tools", "confirmation", END])
    graphe.add_edge("confirmation", "tools")
    graphe.add_edge("tools", "agent")
    return graphe.compile(checkpointer=checkpointer or InMemorySaver())
