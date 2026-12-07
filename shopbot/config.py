"""Configuration lue depuis les variables d'environnement et le fichier .env."""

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
    # Format « fournisseur:modèle » (init_chat_model) :
    #   groq:openai/gpt-oss-120b            (gratuit, clé sur console.groq.com)
    #   google_genai:gemini-2.5-flash       (gratuit, clé sur aistudio.google.com)
    #   ollama:qwen2.5:7b                   (gratuit, en local)
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "groq:openai/gpt-oss-120b"))
    llm_temperature: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0.3")))
    db_path: str = field(default_factory=lambda: _env("SHOPBOT_DB", "data/shopbot.db"))
    # Nombre de messages envoyés au modèle.
    max_history: int = field(default_factory=lambda: int(_env("MAX_HISTORY_MESSAGES", "20")))
    # Nombre maximal de séries d'appels d'outils par question.
    max_appels_outils: int = field(default_factory=lambda: int(_env("MAX_APPELS_OUTILS", "4")))
    # Nombre maximal d'étapes du graphe par question.
    recursion_limit: int = field(default_factory=lambda: int(_env("RECURSION_LIMIT", "12")))
    # Modèle d'embeddings de chercher_par_besoin (« fournisseur:modèle »), ou « tfidf ».
    embeddings_model: str = field(default_factory=lambda: _env(
        "EMBEDDINGS_MODEL", "huggingface:sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))


settings = Settings()


def tracage_actif() -> bool:
    """Vrai si les traces sont envoyées à LangSmith (LANGSMITH_TRACING=true dans .env)."""
    return os.getenv("LANGSMITH_TRACING", "").lower() == "true" and bool(os.getenv("LANGSMITH_API_KEY"))
