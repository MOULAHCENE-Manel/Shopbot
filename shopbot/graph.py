"""Le graphe LangGraph de l'agent.

            ┌─────────┐
  START ──▶ │  agent  │ ──(pas d'appel d'outil)──▶ END
            └─────────┘
              │     ▲
  appel d'outil│     │résultat
              ▼     │
            ┌─────────┐
            │  tools  │   (ToolNode : exécute les outils demandés par le LLM)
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
from langchain_core.messages import SystemMessage, trim_messages
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from shopbot.config import settings
from shopbot.prompts import SYSTEM_PROMPT
from shopbot.tools import TOOLS

log = logging.getLogger(__name__)
NOMS_OUTILS = ", ".join(t.name for t in TOOLS)
MAX_TENTATIVES = 3


def _outil_invalide(exc: Exception) -> bool:
    """Le fournisseur a refusé un appel d'outil mal formé (nom inventé, JSON cassé…)."""
    texte = str(exc).lower()
    return "tool call validation failed" in texte or "tool_use_failed" in texte


def creer_llm() -> BaseChatModel:
    """Le LLM vient de la config : « groq:… », « google_genai:… » ou « ollama:… »."""
    return init_chat_model(settings.llm_model, temperature=settings.llm_temperature, max_retries=2)


def construire_graphe(
    llm: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    llm_avec_outils = (llm or creer_llm()).bind_tools(TOOLS)

    def agent(state: MessagesState) -> dict:
        historique = trim_messages(
            state["messages"],
            strategy="last",
            token_counter=len,             # on compte en messages, simple et prévisible
            max_tokens=settings.max_history,
            start_on="human",              # ne jamais commencer par un résultat d'outil orphelin
        )
        messages = [SystemMessage(SYSTEM_PROMPT), *historique]

        # Les modèles se trompent parfois de nom d'outil (« research_semantique »…).
        # Le fournisseur refuse alors la requête : on rappelle les noms exacts et on réessaie.
        for tentative in range(1, MAX_TENTATIVES + 1):
            try:
                return {"messages": [llm_avec_outils.invoke(messages)]}
            except Exception as exc:
                if not _outil_invalide(exc) or tentative == MAX_TENTATIVES:
                    raise
                log.warning("Appel d'outil invalide (tentative %d) : %s", tentative, exc)
                messages = [*messages, SystemMessage(
                    f"Ton appel d'outil précédent était invalide. Les seuls outils qui existent sont : "
                    f"{NOMS_OUTILS}. Utilise exactement l'un de ces noms, ou réponds directement."
                )]

    graphe = StateGraph(MessagesState)
    graphe.add_node("agent", agent)
    # handle_tool_errors : si le LLM envoie de mauvais arguments, l'erreur lui est renvoyée
    # comme résultat d'outil et il peut se corriger, au lieu de faire planter l'agent.
    graphe.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    graphe.add_edge(START, "agent")
    graphe.add_conditional_edges("agent", tools_condition)  # -> "tools" ou END
    graphe.add_edge("tools", "agent")
    return graphe.compile(checkpointer=checkpointer or InMemorySaver())
