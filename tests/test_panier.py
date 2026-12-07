"""Le panier et la confirmation du client (human-in-the-loop avec interrupt)."""

import json
import uuid

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from shopbot.agent import ShopBot
from shopbot.tools import contenu_panier, decrire_article, voir_panier

STAN_38 = 1  # Stan Classic, blanc, 38 (stock 12)
STAN_39 = 2  # Stan Classic, blanc, 39 (rupture)


@pytest.fixture
def thread():
    return uuid.uuid4().hex


def appels_sans_resultat(bot, thread):
    messages = bot.graphe.get_state(bot._config(thread)).values["messages"]
    appels = {tc["id"] for m in messages if isinstance(m, AIMessage) for tc in m.tool_calls}
    resultats = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    return appels - resultats


# --------------------------------------------------------------------------- #
# Fonctions du panier                                                          #
# --------------------------------------------------------------------------- #
def test_decrire_article():
    assert decrire_article(STAN_38)["nom"] == "Stan Classic"
    assert "erreur" in decrire_article(9999)
    assert "Stock insuffisant" in decrire_article(STAN_39)["erreur"]
    assert "Stock insuffisant" in decrire_article(STAN_38, quantite=50)["erreur"]
    assert "erreur" in decrire_article(STAN_38, quantite=0)


def test_panier_vide(thread):
    assert contenu_panier(thread) == {"articles": [], "nombre_articles": 0, "total": 0}
    assert voir_panier.invoke({}, config={"configurable": {"thread_id": thread}})["nombre_articles"] == 0


def test_le_llm_ne_voit_pas_le_panier_ni_l_etat():
    from shopbot.tools import ajouter_au_panier

    # Seuls produit_id et quantite sont visibles : le LLM ne peut pas viser le panier d'un autre client.
    assert set(ajouter_au_panier.tool_call_schema.model_json_schema()["properties"]) == {"produit_id", "quantite"}
    assert voir_panier.tool_call_schema.model_json_schema().get("properties", {}) == {}


# --------------------------------------------------------------------------- #
# Confirmation par le client                                                   #
# --------------------------------------------------------------------------- #
def test_le_graphe_se_met_en_pause_avant_d_ajouter(fake_llm, thread):
    llm = fake_llm([("ajouter_au_panier", {"produit_id": STAN_38})], "C'est dans votre panier !")
    bot = ShopBot(llm=llm)

    rep = bot.repondre("Je prends la Stan Classic en 38", thread)
    assert rep.confirmation and rep.confirmation[0]["nom"] == "Stan Classic"
    assert rep.confirmation[0]["pointure"] == 38
    assert contenu_panier(thread)["nombre_articles"] == 0      # rien n'est écrit avant le « Oui »
    assert bot.en_attente(thread)


def test_oui_ajoute_au_panier(fake_llm, thread):
    llm = fake_llm([("ajouter_au_panier", {"produit_id": STAN_38, "quantite": 2})], "C'est dans votre panier !")
    bot = ShopBot(llm=llm)
    bot.repondre("Je prends 2 Stan Classic en 38", thread)

    rep = bot.confirmer(thread, True)
    assert rep.texte == "C'est dans votre panier !"
    assert rep.confirmation is None and not bot.en_attente(thread)
    resultat = [m for m in llm.recus[-1] if isinstance(m, ToolMessage)][-1]
    assert json.loads(resultat.content)["ajoute"] is True
    panier = contenu_panier(thread)
    assert panier["nombre_articles"] == 2 and panier["total"] == pytest.approx(139.80)


def test_non_n_ajoute_rien(fake_llm, thread):
    llm = fake_llm([("ajouter_au_panier", {"produit_id": STAN_38})], "Pas de souci !")
    bot = ShopBot(llm=llm)
    bot.repondre("Je prends la Stan Classic", thread)

    rep = bot.confirmer(thread, False)
    assert rep.texte == "Pas de souci !"
    assert contenu_panier(thread)["nombre_articles"] == 0
    resultat = [m for m in llm.recus[-1] if isinstance(m, ToolMessage)][-1]
    assert "refusé" in resultat.content


def test_ajouter_deux_fois_cumule_les_quantites(fake_llm, thread):
    ajout = [("ajouter_au_panier", {"produit_id": STAN_38})]
    bot = ShopBot(llm=fake_llm(ajout, "Ajouté.", ajout, "Ajouté encore."))
    bot.repondre("une", thread)
    bot.confirmer(thread, True)
    bot.repondre("une autre", thread)
    bot.confirmer(thread, True)
    assert contenu_panier(thread)["articles"][0]["quantite"] == 2


def test_produit_invalide_pas_de_confirmation(fake_llm, thread):
    # Produit en rupture : inutile de déranger le client, l'outil renvoie l'erreur au LLM.
    llm = fake_llm([("ajouter_au_panier", {"produit_id": STAN_39})], "Désolée, la 39 est en rupture.")
    bot = ShopBot(llm=llm)
    rep = bot.repondre("Je prends la Stan Classic en 39", thread)
    assert rep.confirmation is None
    assert rep.texte == "Désolée, la 39 est en rupture."
    assert "Stock insuffisant" in rep.etapes[0].resultat
    assert contenu_panier(thread)["nombre_articles"] == 0


def test_nouveau_message_pendant_la_confirmation(fake_llm, thread):
    """Le client écrit au lieu de cliquer : l'ajout est annulé et la conversation reste valide."""
    llm = fake_llm([("ajouter_au_panier", {"produit_id": STAN_38})], "Bien sûr, en noir j'ai la Retro 90.")
    bot = ShopBot(llm=llm)
    bot.repondre("Je prends la Stan Classic", thread)

    rep = bot.repondre("Finalement, vous l'avez en noir ?", thread)
    assert rep.texte == "Bien sûr, en noir j'ai la Retro 90."
    assert not bot.en_attente(thread)
    assert contenu_panier(thread)["nombre_articles"] == 0
    assert appels_sans_resultat(bot, thread) == set()


def test_confirmer_sans_attente_ne_fait_rien(fake_llm, thread):
    bot = ShopBot(llm=fake_llm("Bonjour"))
    assert bot.confirmer(thread, True).texte == ""


def test_confirmation_en_streaming(fake_llm, thread):
    llm = fake_llm([("ajouter_au_panier", {"produit_id": STAN_38})], "C'est ajouté !")
    bot = ShopBot(llm=llm)

    evts = list(bot.stream("Je prends la Stan Classic", thread))
    assert evts[0]["type"] == "outil"
    assert evts[-1]["type"] == "confirmation" and evts[-1]["articles"][0]["id"] == STAN_38

    evts = list(bot.stream_confirmation(thread, True))
    assert "".join(e["contenu"] for e in evts if e["type"] == "texte") == "C'est ajouté !"
    assert contenu_panier(thread)["nombre_articles"] == 1


def test_oublier_vide_le_panier(fake_llm, thread):
    bot = ShopBot(llm=fake_llm([("ajouter_au_panier", {"produit_id": STAN_38})], "Ajouté."))
    bot.repondre("Je prends la Stan Classic", thread)
    bot.confirmer(thread, True)
    bot.oublier(thread)
    assert contenu_panier(thread)["nombre_articles"] == 0


# --------------------------------------------------------------------------- #
# Fiches produits                                                              #
# --------------------------------------------------------------------------- #
def test_fiches_des_produits_cites(fake_llm, thread):
    llm = fake_llm(
        [("chercher_produits", {"type": "baskets", "couleur": "blanc", "taille": 38, "prix_max": 80})],
        "Je vous conseille la Stan Classic, un classique.",
    )
    rep = ShopBot(llm=llm).repondre("baskets blanches en 38 à moins de 80 €", thread)
    # La Cloud Walk a aussi été trouvée, mais Léa ne l'a pas citée : pas de fiche.
    assert [(p["nom"], p["pointure"]) for p in rep.produits] == [("Stan Classic", 38)]
    assert rep.produits[0]["lien"].startswith("https://lafoulee.example/produit/")


def test_pas_de_fiche_sans_recherche(fake_llm, thread):
    assert ShopBot(llm=fake_llm("La Stan Classic est super.")).repondre("salut", thread).produits == []


# --------------------------------------------------------------------------- #
# API                                                                          #
# --------------------------------------------------------------------------- #
def test_api_confirmation_et_panier(fake_llm, thread):
    from shopbot.api import app

    with TestClient(app) as client:
        app.state.bot = ShopBot(llm=fake_llm([("ajouter_au_panier", {"produit_id": STAN_38})], "C'est ajouté !"))

        r = client.post("/chat", json={"message": "Je prends la Stan Classic", "thread_id": thread}).json()
        assert r["confirmation"][0]["nom"] == "Stan Classic"

        with client.stream("POST", "/chat/confirmer", json={"thread_id": thread, "accepte": True}) as s:
            evts = [json.loads(line[6:]) for line in s.iter_lines() if line.startswith("data: ")]
        assert [e["type"] for e in evts] == ["debut", "texte", "fin"]

        panier = client.get(f"/panier/{thread}").json()
        assert panier["nombre_articles"] == 1 and panier["total"] == 69.9

        # Plus rien à confirmer.
        assert client.post("/chat/confirmer", json={"thread_id": thread, "accepte": True}).status_code == 409
    app.state.bot = None
