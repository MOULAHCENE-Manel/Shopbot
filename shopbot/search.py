"""Recherche sémantique sur le catalogue.

Deux index avec la même interface, search(question, k) -> [(id, score)] :
  EmbeddingIndex  compare le sens des phrases (modèle d'embeddings)
  TfidfIndex      compare les mots, sans dépendance (solution de repli)
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections import Counter

from langchain_core.embeddings import Embeddings

log = logging.getLogger(__name__)

STOPWORDS = set(
    "a au aux avec ce ces dans de des du elle en et eux il je la le les leur lui ma mais me "
    "mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes "
    "toi ton tu un une vos votre vous c d j l m n s t y est sont tres plus pour bien des "
    "chaussure chaussures paire veux voudrais cherche besoin quelque chose".split()
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def _stem(word: str) -> str:
    # Racinisation minimale (pluriels, féminins).
    for suffix in ("ables", "able", "ees", "es", "s", "e"):
        if len(word) > 4 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", normalize(text))
    return [_stem(w) for w in words if w not in STOPWORDS and len(w) > 1]


class TfidfIndex:
    def __init__(self, documents: dict[int, str]):
        self.ids = list(documents)
        tokenized = {i: tokenize(t) for i, t in documents.items()}
        n = len(documents)
        df = Counter(tok for toks in tokenized.values() for tok in set(toks))
        self.idf = {tok: math.log((1 + n) / (1 + c)) + 1 for tok, c in df.items()}
        self.vectors = {i: self._vectorize(toks) for i, toks in tokenized.items()}

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        vec = {t: c * self.idf.get(t, 0.0) for t, c in tf.items() if t in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        q = self._vectorize(tokenize(query))
        scores = [
            (doc_id, sum(w * self.vectors[doc_id].get(t, 0.0) for t, w in q.items()))
            for doc_id in self.ids
        ]
        scores = [s for s in scores if s[1] > 0]
        return sorted(scores, key=lambda s: s[1], reverse=True)[:k]


class EmbeddingIndex:
    """Recherche par le sens : chaque texte devient un vecteur, on compare les vecteurs.

    Fonctionne avec n'importe quel modèle d'embeddings LangChain (HuggingFace, Ollama...).
    Les vecteurs des produits sont calculés une seule fois, à la création de l'index.
    """

    def __init__(self, documents: dict[int, str], embeddings: Embeddings, seuil: float = 0.2):
        self.embeddings = embeddings
        self.seuil = seuil
        self.ids = list(documents)
        vecteurs = embeddings.embed_documents([documents[i] for i in self.ids])
        self.vectors = dict(zip(self.ids, (_unitaire(v) for v in vecteurs), strict=True))

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        q = _unitaire(self.embeddings.embed_query(query))
        scores = [(i, sum(a * b for a, b in zip(q, v, strict=True))) for i, v in self.vectors.items()]
        scores = [s for s in scores if s[1] >= self.seuil]
        return sorted(scores, key=lambda s: s[1], reverse=True)[:k]


def _unitaire(v: list[float]) -> list[float]:
    norme = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norme for x in v]


def creer_index(documents: dict[int, str], modele: str) -> TfidfIndex | EmbeddingIndex:
    """Index d'embeddings si le modèle est disponible, TF-IDF sinon.

    modele : « fournisseur:modèle » pour init_embeddings, ou « tfidf ».
    """
    if not modele or modele.lower() == "tfidf":
        return TfidfIndex(documents)
    try:
        from langchain.embeddings import init_embeddings

        options = {}
        if modele.startswith("huggingface:"):
            # Le processeur suffit pour quelques dizaines de textes. Le GPU des Mac (MPS)
            # fait planter PyTorch sur certaines versions de macOS.
            options["model_kwargs"] = {"device": "cpu"}
        index = EmbeddingIndex(documents, init_embeddings(modele, **options))
        log.info("Recherche sémantique : embeddings %s", modele)
        return index
    except ImportError:
        log.warning('Embeddings non installés : pip install -e ".[embeddings]". Recherche par mots (TF-IDF).')
    except Exception as exc:
        log.warning("Embeddings %s indisponibles (%s). Recherche par mots (TF-IDF).", modele, exc)
    return TfidfIndex(documents)


def comparer(question: str) -> None:
    """Affiche côte à côte les résultats TF-IDF et embeddings pour une question."""
    from shopbot.config import settings
    from shopbot.db import get_connection, init_db

    init_db()
    with get_connection() as conn:
        rows = {r["id"]: r for r in conn.execute("SELECT * FROM produits")}
    docs = {i: f"{r['nom']}, {r['type']} {r['couleur']}. {r['description']}" for i, r in rows.items()}
    for titre, index in (("Mots (TF-IDF)", TfidfIndex(docs)),
                         (f"Sens ({settings.embeddings_model})", creer_index(docs, settings.embeddings_model))):
        print(f"\n{titre}")
        vus = set()
        for i, score in index.search(question, k=len(docs)):
            if rows[i]["nom"] not in vus and len(vus) < 3:
                vus.add(rows[i]["nom"])
                print(f"  {score:.2f}  {rows[i]['nom']} ({rows[i]['type']})")
        if not vus:
            print("  aucun résultat")


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.WARNING)
    comparer(" ".join(sys.argv[1:]) or "courir sous la pluie")