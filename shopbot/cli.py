"""Discuter avec Léa dans le terminal :  python -m shopbot.cli"""

from __future__ import annotations

import argparse
import json
import logging
import uuid

from shopbot.agent import ShopBot
from shopbot.config import settings
from shopbot.db import init_db

GRIS, RESET = "\033[90m", "\033[0m"


def main() -> None:
    parser = argparse.ArgumentParser(description="ShopBot dans le terminal")
    parser.add_argument("--debug", action="store_true", help="affiche les outils appelés par l'agent")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    init_db()
    try:
        bot = ShopBot()
    except Exception as exc:
        print(f"⚠️  Impossible de créer le LLM « {settings.llm_model} » : {exc}")
        print("   As-tu mis ta clé dans le fichier .env ? (voir .env.example)")
        return

    thread = uuid.uuid4().hex
    print(f"👟 La Foulée · Léa ({settings.llm_model})")
    print(f"{GRIS}   'reset' pour recommencer, 'quit' pour sortir{RESET}\n")

    while True:
        try:
            question = input("Vous > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            break
        if question.lower() == "reset":
            thread = uuid.uuid4().hex
            print(f"{GRIS}(nouvelle conversation){RESET}\n")
            continue

        print("Léa  > ", end="", flush=True)
        try:
            for evt in bot.stream(question, thread):
                if evt["type"] == "texte":
                    print(evt["contenu"], end="", flush=True)
                elif evt["type"] == "outil" and args.debug:
                    print(f"{GRIS}[🔧 {evt['nom']} {json.dumps(evt['arguments'], ensure_ascii=False)}]{RESET} ",
                          end="", flush=True)
        except Exception as exc:
            print(f"\n⚠️  Erreur du LLM : {exc}")
        print("\n")


if __name__ == "__main__":
    main()
