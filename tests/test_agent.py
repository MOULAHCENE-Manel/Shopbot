from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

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
    llm = fake_llm([("chercher_par_besoin", {"description": "mariage"})], "Je vous conseille la Gala.")
    evenements = list(ShopBot(llm=llm).stream("chaussures pour un mariage"))
    assert evenements[0] == {"type": "outil", "nom": "chercher_par_besoin", "arguments": {"description": "mariage"}}
    texte = "".join(e["contenu"] for e in evenements if e["type"] == "texte")
    assert texte == "Je vous conseille la Gala."


def test_nom_d_outil_invente_on_reessaie(fake_llm):
    """Cas réel avec gpt-oss : le modèle a appelé « research_semantique », Groq a refusé la requête."""
    llm = fake_llm("Voici la Stan Classic en 36 !")
    appels = {"n": 0}
    original = llm._generate

    def capricieux(messages, **kwargs):
        appels["n"] += 1
        if appels["n"] == 1:
            raise ValueError("Tool call validation failed: attempted to call tool 'research_semantique' "
                             "which was not in request.tools")
        return original(messages, **kwargs)

    object.__setattr__(llm, "_generate", capricieux)
    rep = ShopBot(llm=llm).repondre("une paire blanche en 36")
    assert rep.texte == "Voici la Stan Classic en 36 !"
    rappel = llm.recus[-1][-1]
    assert isinstance(rappel, SystemMessage) and "chercher_par_besoin" in rappel.content


def test_autre_erreur_pas_de_nouvelle_tentative(fake_llm):
    import pytest

    llm = fake_llm("jamais")
    object.__setattr__(llm, "_generate", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("réseau")))
    with pytest.raises(ConnectionError):
        ShopBot(llm=llm).repondre("salut")


def test_gras_markdown_enleve(fake_llm):
    llm = fake_llm("On a la **Canvas Low** à 39,90 € et la __Stan Classic__.")
    rep = ShopBot(llm=llm).repondre("baskets ?")
    assert rep.texte == "On a la Canvas Low à 39,90 € et la Stan Classic."


def test_gras_markdown_enleve_en_streaming(fake_llm):
    llm = fake_llm("La **Gala** est parfaite.")
    texte = "".join(e["contenu"] for e in ShopBot(llm=llm).stream("mariage") if e["type"] == "texte")
    assert texte == "La Gala est parfaite."


def test_prompt_interdit_les_fausses_commandes():
    from shopbot.prompts import SYSTEM_PROMPT

    assert "ne peux PAS" in SYSTEM_PROMPT and "adresse" in SYSTEM_PROMPT and "panier" in SYSTEM_PROMPT


def test_budget_d_outils_force_une_reponse(fake_llm, monkeypatch):
    """Cas réel : le modèle relançait la même recherche en boucle jusqu'à la limite d'étapes."""
    import shopbot.graph as g

    monkeypatch.setattr(g, "settings", g.settings.__class__(max_appels_outils=2))
    recherche = [("chercher_produits", {"type": "running", "taille": 36})]
    llm = fake_llm(recherche, recherche, "On n'a pas de running en 36, le plus petit est le 38.")
    rep = ShopBot(llm=llm).repondre("running blanc en 36")

    assert len(rep.etapes) == 2
    assert rep.texte.startswith("On n'a pas de running en 36")
    consigne = llm.recus[-1][-1]
    assert isinstance(consigne, SystemMessage) and "assez cherché" in consigne.content


def test_limite_d_etapes_reponse_polie_et_conversation_reparee(fake_llm, monkeypatch):
    import shopbot.agent as a
    import shopbot.graph as g

    monkeypatch.setattr(g, "settings", g.settings.__class__(max_appels_outils=99))
    monkeypatch.setattr(a, "settings", a.settings.__class__(recursion_limit=3))
    boucle = [("chercher_produits", {"taille": 36})]
    llm = fake_llm(boucle, boucle, boucle, "Re-bonjour !")
    bot = ShopBot(llm=llm)

    rep = bot.repondre("running en 36", thread_id="t")
    assert rep.texte == a.MESSAGE_SECOURS

    # La conversation n'est pas cassée : chaque appel d'outil a son résultat.
    messages = bot.graphe.get_state(bot._config("t")).values["messages"]
    ids_appels = {tc["id"] for m in messages if isinstance(m, AIMessage) for tc in m.tool_calls}
    ids_resultats = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    assert ids_appels == ids_resultats

    monkeypatch.setattr(a, "settings", a.settings.__class__(recursion_limit=12))
    assert bot.repondre("bonjour", thread_id="t").texte == "Re-bonjour !"


def test_limite_d_etapes_en_streaming(fake_llm, monkeypatch):
    import shopbot.agent as a
    import shopbot.graph as g

    monkeypatch.setattr(g, "settings", g.settings.__class__(max_appels_outils=99))
    monkeypatch.setattr(a, "settings", a.settings.__class__(recursion_limit=3))
    boucle = [("chercher_produits", {"taille": 36})]
    evts = list(ShopBot(llm=fake_llm(boucle, boucle, boucle)).stream("running en 36"))
    assert evts[-1] == {"type": "texte", "contenu": a.MESSAGE_SECOURS}
