"""Recherche par le sens (embeddings) et repli sur TF-IDF."""

import pytest
from langchain_core.embeddings import Embeddings

from shopbot import tools
from shopbot.db import get_connection
from shopbot.search import EmbeddingIndex, TfidfIndex, creer_index, normalize

# Faux modèle : une dimension par idée, quels que soient les mots employés.
IDEES = [
    {"pluie", "impermeable", "neige", "mouille"},
    {"courir", "running", "trail", "jogging", "marathon"},
    {"soiree", "mariage", "fete", "gala"},
    {"plage", "vacances", "ete"},
]


class FauxEmbeddings(Embeddings):
    def _vecteur(self, texte: str) -> list[float]:
        mots = set(normalize(texte).replace(",", " ").replace(".", " ").split())
        return [float(len(mots & idee)) for idee in IDEES]

    def embed_documents(self, texts):
        return [self._vecteur(t) for t in texts]

    def embed_query(self, text):
        return self._vecteur(text)


@pytest.fixture
def catalogue():
    with get_connection() as conn:
        rows = {r["id"]: r for r in conn.execute("SELECT * FROM produits")}
    docs = {i: f"{r['nom']}, {r['type']} {r['couleur']}. {r['description']}" for i, r in rows.items()}
    return docs, rows


def test_les_embeddings_trouvent_le_sens_sans_les_memes_mots(catalogue):
    docs, rows = catalogue
    question = "courir sous la pluie"
    assert TfidfIndex(docs).search(question) == []

    meilleur, _ = EmbeddingIndex(docs, FauxEmbeddings()).search(question, k=1)[0]
    assert rows[meilleur]["nom"] == "Trail Runner X"


def test_seuil_de_pertinence(catalogue):
    docs, _ = catalogue
    assert EmbeddingIndex(docs, FauxEmbeddings(), seuil=0.5).search("une pizza") == []


def test_creer_index():
    docs = {1: "basket blanche"}
    assert isinstance(creer_index(docs, "tfidf"), TfidfIndex)
    assert isinstance(creer_index(docs, ""), TfidfIndex)


def test_repli_sur_tfidf_si_le_modele_est_indisponible(caplog):
    index = creer_index({1: "basket blanche"}, "fournisseur_inconnu:modele")
    assert isinstance(index, TfidfIndex)
    assert "TF-IDF" in caplog.text


def test_outil_avec_embeddings(catalogue, monkeypatch):
    docs, rows = catalogue
    monkeypatch.setattr(tools, "_index", lambda: (EmbeddingIndex(docs, FauxEmbeddings()), rows))
    res = tools.chercher_par_besoin.invoke({"description": "une tenue pour un mariage", "prix_max": 200})
    assert res["produits"][0]["nom"] == "Gala"
    assert all(p["prix"] <= 200 for p in res["produits"])
