"""Configuration par variables d'environnement (aucun secret dans le code)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: str = ".env") -> None:
    """Charge un fichier .env minimal sans dépendance (KEY=valeur par ligne)."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    # Format « fournisseur:modèle », compris par langchain.chat_models.init_chat_model :
    #   groq:openai/gpt-oss-120b            (gratuit, clé sur console.groq.com)
    #   google_genai:gemini-2.5-flash       (gratuit, clé sur aistudio.google.com)
    #   ollama:qwen2.5:7b                   (gratuit, en local)
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "groq:openai/gpt-oss-120b"))
    llm_temperature: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0.3")))
    db_path: str = field(default_factory=lambda: _env("SHOPBOT_DB", "data/shopbot.db"))
    # Nombre de messages gardés dans la fenêtre de contexte (coût et limites du palier gratuit).
    max_history: int = field(default_factory=lambda: int(_env("MAX_HISTORY_MESSAGES", "20")))
    # Budget d'outils : au-delà de ce nombre de séries d'appels pour une question,
    # l'agent doit répondre avec ce qu'il a trouvé.
    max_appels_outils: int = field(default_factory=lambda: int(_env("MAX_APPELS_OUTILS", "4")))
    # Dernier garde-fou LangGraph : nombre maximal d'étapes par question.
    recursion_limit: int = field(default_factory=lambda: int(_env("RECURSION_LIMIT", "12")))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))


settings = Settings()
