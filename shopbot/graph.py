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
        reponse = llm_avec_outils.invoke([SystemMessage(SYSTEM_PROMPT), *historique])
        return {"messages": [reponse]}

    graphe = StateGraph(MessagesState)
    graphe.add_node("agent", agent)
    # handle_tool_errors : si le LLM envoie de mauvais arguments, l'erreur lui est renvoyée
    # comme résultat d'outil et il peut se corriger, au lieu de faire planter l'agent.
    graphe.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    graphe.add_edge(START, "agent")
    graphe.add_conditional_edges("agent", tools_condition)  # -> "tools" ou END
    graphe.add_edge("tools", "agent")
    return graphe.compile(checkpointer=checkpointer or InMemorySaver())
