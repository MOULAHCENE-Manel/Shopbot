"""Le graphe LangGraph de l'agent.

            ┌─────────┐
  START ──▶ │  agent  │ ──(pas d'appel d'outil)──────────────────────▶ END
            └─────────┘
              │     ▲  │
              │     │  └─(ajouter_au_panier)─▶ ┌──────────────┐
  autre outil │     │                          │ confirmation │  ⏸ interrupt() : le graphe
              ▼     │      ┌───────────────────└──────────────┘    attend le « Oui / Non » du client
            ┌─────────┐    │
            │  tools  │ ◀──┘   (ToolNode : exécute les outils demandés par le LLM)
            └─────────┘

- La mémoire de conversation est gérée par un *checkpointer* : chaque client a son
  `thread_id`, et LangGraph recharge son historique à chaque message.
- Avant chaque appel au LLM, l'historique est raccourci (trim_messages) pour
  maîtriser le coût et rester dans les limites du palier gratuit.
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
    """Le fournisseur a refusé un appel d'outil mal formé (nom inventé, JSON cassé…)."""
    texte = str(exc).lower()
    return "tool call validation failed" in texte or "tool_use_failed" in texte


class EtatShopBot(MessagesState):
    # Réponse du client à la dernière demande de confirmation (True = « Oui, ajouter »).
    confirmation: bool | None


def _appels_depuis_la_question(messages: list) -> int:
    """Nombre de séries d'appels d'outils faites depuis le dernier message du client."""
    n = 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, AIMessage) and m.tool_calls:
            n += 1
    return n


def creer_llm() -> BaseChatModel:
    """Le LLM vient de la config : « groq:… », « google_genai:… » ou « ollama:… »."""
    return init_chat_model(settings.llm_model, temperature=settings.llm_temperature, max_retries=2)


def construire_graphe(
    llm: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    llm = llm or creer_llm()
    llm_avec_outils = llm.bind_tools(TOOLS)
    # Mêmes outils déclarés, mais interdiction de les appeler : le modèle doit répondre.
    llm_doit_repondre = llm.bind_tools(TOOLS, tool_choice="none")

    def agent(state: EtatShopBot) -> dict:
        historique = trim_messages(
            state["messages"],
            strategy="last",
            token_counter=len,             # on compte en messages, simple et prévisible
            max_tokens=settings.max_history,
            start_on="human",              # ne jamais commencer par un résultat d'outil orphelin
        )
        messages = [SystemMessage(SYSTEM_PROMPT), *historique]
        modele = llm_avec_outils

        # Budget d'outils : sans lui, un modèle qui ne trouve rien peut chercher en boucle.
        if _appels_depuis_la_question(state["messages"]) >= settings.max_appels_outils:
            log.warning("Budget d'outils atteint : l'agent doit répondre")
            modele = llm_doit_repondre
            messages.append(SystemMessage(
                "Tu as assez cherché. Réponds maintenant au client avec ce que tu as trouvé, "
                "sans appeler d'outil : dis honnêtement ce qui manque et propose l'option la plus proche."
            ))

        # Les modèles se trompent parfois de nom d'outil (« research_semantique »…).
        # Le fournisseur refuse alors la requête : on rappelle les noms exacts et on réessaie.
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
        """Human-in-the-loop : rien n'est écrit dans le panier sans le « Oui » du client.

        interrupt() met le graphe en pause et sauvegarde son état (checkpointer). Quand le client
        répond, on relance avec Command(resume=True/False) : ce nœud est rejoué depuis le début
        et interrupt() renvoie alors la réponse du client.
        """
        appels = [a for a in state["messages"][-1].tool_calls if a["name"] == "ajouter_au_panier"]
        articles = []
        for a in appels:
            article = decrire_article(a["args"].get("produit_id", -1), a["args"].get("quantite", 1))
            if "erreur" not in article:
                articles.append(article)
        if not articles:   # rien de valide : l'outil renverra l'erreur au LLM, inutile de déranger le client
            return {"confirmation": True}
        reponse = interrupt({"type": "confirmation_panier", "articles": articles})
        return {"confirmation": bool(reponse)}

    graphe = StateGraph(EtatShopBot)
    graphe.add_node("agent", agent)
    graphe.add_node("confirmation", confirmation)
    # handle_tool_errors : si le LLM envoie de mauvais arguments, l'erreur lui est renvoyée
    # comme résultat d'outil et il peut se corriger, au lieu de faire planter l'agent.
    graphe.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    graphe.add_edge(START, "agent")
    graphe.add_conditional_edges("agent", router, ["tools", "confirmation", END])
    graphe.add_edge("confirmation", "tools")
    graphe.add_edge("tools", "agent")
    return graphe.compile(checkpointer=checkpointer or InMemorySaver())
