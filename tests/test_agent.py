from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from shopbot.agent import ShopBot
from shopbot.prompts import SYSTEM_PROMPT


def test_appel_outil_puis_reponse(fake_llm):
    llm = fake_llm(
        [("chercher_produits", {"type": "baskets", "taille": 38, "prix_max": 80, "couleur": "blanc"})],
        "On a la Stan Classic à 69,90 € !",
    )
    rep = ShopBot(llm=llm).repondre("baskets blanches en 38 à moins de 80 € ?")

    assert rep.texte == "On a la Stan Classic à 69,90 € !"
    assert [e.outil for e in rep.etapes] == ["chercher_produits"]
    assert "Stan Classic" in rep.etapes[0].resultat
    # Au 2e appel, le LLM a reçu : prompt système, question, appel d'outil, résultat.
    second = llm.recus[1]
    assert isinstance(second[0], SystemMessage) and second[0].content == SYSTEM_PROMPT
    assert isinstance(second[-1], ToolMessage) and "Stan Classic" in second[-1].content


def test_memoire_par_client(fake_llm):
    llm = fake_llm("Quelle pointure ?", "Noté, en 38.", "Bonjour !")
    bot = ShopBot(llm=llm)
    bot.repondre("Je cherche des baskets", thread_id="sarah")
    bot.repondre("38", thread_id="sarah")
    bot.repondre("Salut", thread_id="lucas")

    vus_par_sarah = [m.content for m in llm.recus[1] if isinstance(m, HumanMessage)]
    vus_par_lucas = [m.content for m in llm.recus[2] if isinstance(m, HumanMessage)]
    assert vus_par_sarah == ["Je cherche des baskets", "38"]
    assert vus_par_lucas == ["Salut"]  # les conversations ne se mélangent pas


def test_oublier(fake_llm):
    llm = fake_llm("A", "B")
    bot = ShopBot(llm=llm)
    bot.repondre("un", thread_id="t")
    bot.oublier("t")
    bot.repondre("deux", thread_id="t")
    assert [m.content for m in llm.recus[1] if isinstance(m, HumanMessage)] == ["deux"]


def test_historique_raccourci(fake_llm, monkeypatch):
    import shopbot.graph as g

    monkeypatch.setattr(g, "settings", g.settings.__class__(max_history=4))
    llm = fake_llm(*[f"r{i}" for i in range(6)])
    bot = ShopBot(llm=llm)
    for i in range(6):
        bot.repondre(f"q{i}", thread_id="long")
    dernier = llm.recus[-1]
    assert len(dernier) <= 1 + 4  # prompt système + 4 messages maximum
    assert isinstance(dernier[1], HumanMessage)


def test_mauvais_arguments_ne_plantent_pas(fake_llm):
    llm = fake_llm(
        [("statut_commande", {"numero_commande": "pas un nombre"})],
        "Pouvez-vous me redonner votre numéro et votre email ?",
    )
    rep = ShopBot(llm=llm).repondre("ma commande ?")
    assert "erreur" in rep.etapes[0].resultat.lower() or "error" in rep.etapes[0].resultat.lower()
    assert rep.texte.startswith("Pouvez-vous")


def test_plusieurs_outils_en_parallele(fake_llm):
    llm = fake_llm(
        [("disponibilites", {"nom_modele": "Stan Classic"}),
         ("statut_commande", {"numero_commande": 1042, "email": "sarah@example.com"})],
        "Voilà !",
    )
    rep = ShopBot(llm=llm).repondre("...")
    assert [e.outil for e in rep.etapes] == ["disponibilites", "statut_commande"]
    assert "expédiée" in rep.etapes[1].resultat


def test_streaming(fake_llm):
    llm = fake_llm([("recherche_semantique", {"description": "mariage"})], "Je vous conseille la Gala.")
    evenements = list(ShopBot(llm=llm).stream("chaussures pour un mariage"))
    assert evenements[0] == {"type": "outil", "nom": "recherche_semantique", "arguments": {"description": "mariage"}}
    texte = "".join(e["contenu"] for e in evenements if e["type"] == "texte")
    assert texte == "Je vous conseille la Gala."
