"""Client en ligne de commande : python -m shopbot.cli"""

from __future__ import annotations

import argparse
import json
import logging
import uuid

from shopbot.agent import ShopBot
from shopbot.config import settings, tracage_actif
from shopbot.db import init_db

GRIS, GRAS, RESET = "\033[90m", "\033[1m", "\033[0m"


def euros(x: float) -> str:
    return f"{x:,.2f} €".replace(",", " ").replace(".", ",")


def article(a: dict) -> str:
    return f"{a['nom']} ({a['marque']}) · {a['couleur']} · pointure {a['pointure']} · {euros(a['prix'])}"


def afficher(evenements, debug: bool) -> list | None:
    """Affiche un tour de réponse. Renvoie les articles à confirmer si le graphe est en pause."""
    print("Léa  > ", end="", flush=True)
    a_confirmer = None
    for evt in evenements:
        if evt["type"] == "texte":
            print(evt["contenu"], end="", flush=True)
        elif evt["type"] == "outil" and debug:
            print(f"{GRIS}[🔧 {evt['nom']} {json.dumps(evt['arguments'], ensure_ascii=False)}]{RESET} ",
                  end="", flush=True)
        elif evt["type"] == "produits":
            print()
            for p in evt["produits"]:
                print(f"       🏷  {article(p)}  {GRIS}{p['lien']}{RESET}", end="\n")
        elif evt["type"] == "confirmation":
            a_confirmer = evt["articles"]
    print("\n")
    return a_confirmer


def demander_confirmation(articles: list) -> bool:
    print(f"{GRAS}🛒 Ajouter au panier ?{RESET}")
    for a in articles:
        print(f"   • {article(a)} × {a['quantite']}")
    try:
        return input("   (o/n) > ").strip().lower() in {"o", "oui", "y", "yes"}
    except (EOFError, KeyboardInterrupt):
        return False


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
        print("   Vérifier la clé API dans le fichier .env (voir .env.example).")
        return

    thread = uuid.uuid4().hex
    print(f"👟 La Foulée · Léa ({settings.llm_model})")
    if tracage_actif():
        print(f"{GRIS}   traces envoyées à LangSmith (smith.langchain.com){RESET}")
    print(f"{GRIS}   'panier' pour voir le panier, 'reset' pour recommencer, 'quit' pour sortir{RESET}\n")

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

        if question.lower() == "panier":
            panier = bot.panier(thread)
            if not panier["articles"]:
                print(f"{GRIS}(panier vide){RESET}\n")
            for a in panier["articles"]:
                print(f"   • {article(a)} × {a['quantite']}")
            if panier["articles"]:
                print(f"   {GRAS}Total : {euros(panier['total'])}{RESET}\n")
            continue

        try:
            a_confirmer = afficher(bot.stream(question, thread), args.debug)
            # Tant que le graphe est en pause, on demande la confirmation.
            while a_confirmer:
                accepte = demander_confirmation(a_confirmer)
                a_confirmer = afficher(bot.stream_confirmation(thread, accepte), args.debug)
        except Exception as exc:
            print(f"\n⚠️  Erreur du LLM : {exc}\n")

if __name__ == "__main__":
    main()
