"""Recherche « par ressemblance » (le R de RAG), sans aucune dépendance.

On transforme chaque description produit en vecteur TF-IDF, puis on compare
avec le vecteur de la question du client grâce à la similarité cosinus.

C'est le même principe qu'une base vectorielle avec des embeddings ;
on pourra remplacer ce module par des embeddings (Ollama, OpenAI…) sans
toucher au reste de l'agent : c'est juste un outil de plus.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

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
    # Racinisation très simple : « confortables » et « confortable » -> même mot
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
