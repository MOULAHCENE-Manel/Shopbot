import json

from shopbot.tools import TOOLS, chercher_par_besoin, chercher_produits, disponibilites, statut_commande


def noms(resultat):
    return {p["nom"] for p in resultat["produits"]}


class TestChercherProduits:
    def test_question_du_brief(self):
        r = chercher_produits.invoke({"type": "baskets", "taille": 38, "prix_max": 80, "couleur": "blanc"})
        assert noms(r) == {"Stan Classic", "Cloud Walk"}
        assert all(p["prix"] <= 80 and p["pointure"] == 38 for p in r["produits"])

    def test_prix_max_respecte(self):
        # Urban Pro coûte 95 € : c'est pour ça qu'on filtre en SQL et pas par similarité.
        assert "Urban Pro" not in noms(chercher_produits.invoke({"couleur": "blanc", "prix_max": 80}))

    def test_synonymes_et_accords(self):
        a = chercher_produits.invoke({"type": "sneakers", "couleur": "Blanches", "taille": 38})
        b = chercher_produits.invoke({"type": "baskets", "couleur": "blanc", "taille": 38})
        assert a == b and a["nombre_resultats"] > 0

    def test_rupture_de_stock_exclue(self):
        assert chercher_produits.invoke({"type": "bottines", "couleur": "beige"})["nombre_resultats"] == 0
        assert chercher_produits.invoke({"type": "baskets", "taille": 39})["nombre_resultats"] == 0

    def test_tri_par_prix(self):
        prix = [p["prix"] for p in chercher_produits.invoke({"taille": 38})["produits"]]
        assert prix == sorted(prix)

    def test_marque(self):
        r = chercher_produits.invoke({"marque": "adelis", "couleur": "blanc", "taille": 36})
        assert noms(r) == {"Stan Classic"}

    def test_marque_non_vendue(self):
        # Le cas réel : « une paire blanche en 36, moins de 80 €, Nike ».
        r = chercher_produits.invoke({"marque": "Nike", "couleur": "blanche", "taille": 36, "prix_max": 80})
        assert r["nombre_resultats"] == 0
        assert "Nike" in r["remarque"] and "Adelis" in r["remarque"]

    def test_marque_mise_dans_type(self):
        # Le LLM a mis la marque dans « type » : on la remet à sa place.
        r = chercher_produits.invoke({"type": "Plume", "couleur": "blanc", "taille": 36})
        assert noms(r) == {"Canvas Low"}

    def test_type_inconnu_ignore_avec_remarque(self):
        r = chercher_produits.invoke({"type": "Nike", "couleur": "blanc", "taille": 36, "prix_max": 80})
        assert noms(r) == {"Stan Classic", "Canvas Low"}  # Cloud Walk 36 est en rupture
        assert "Nike" in r["remarque"]

    def test_aucun_resultat_dit_ce_qui_existe(self):
        # Le cas réel : running blanc en 36, budget 200 €. Le catalogue n'a pas de running en 36.
        r = chercher_produits.invoke({"type": "running", "couleur": "blanc", "taille": 36, "prix_max": 200})
        assert r["nombre_resultats"] == 0
        existe = r["ce_qui_existe"]
        assert existe["pointures"] == [38, 40, 41]
        assert existe["couleurs"] == ["gris", "rouge"]
        assert existe["prix_min"] == 119.0
        assert all(e["type"] == "running" and e["en_stock"] for e in existe["exemples"])
        assert "Ne relance PAS" in r["remarque"]

    def test_injection_sql_sans_effet(self):
        assert chercher_produits.invoke({"couleur": "blanc' OR '1'='1"})["nombre_resultats"] == 0


class TestRechercheSemantique:
    def test_confort(self):
        r = chercher_par_besoin.invoke({"description": "des chaussures confortables pour marcher toute la journée"})
        assert r["produits"][0]["nom"] == "Cloud Walk"

    def test_mariage(self):
        assert chercher_par_besoin.invoke({"description": "pour un mariage"})["produits"][0]["nom"] == "Gala"

    def test_filtres_exacts(self):
        r = chercher_par_besoin.invoke({"description": "chaussure pour l'été", "prix_max": 40})
        assert r["produits"] and all(p["prix"] <= 40 for p in r["produits"])

    def test_pas_de_rupture(self):
        assert "Snow Warm" not in noms(chercher_par_besoin.invoke({"description": "bottine pour la neige"}))


class TestDisponibilites:
    def test_declinaisons(self):
        r = disponibilites.invoke({"nom_modele": "stan classic"})
        tailles = {d["pointure"]: d["en_stock"] for d in r["declinaisons"]}
        assert tailles == {36: True, 38: True, 39: False}

    def test_stock_faible(self):
        r = disponibilites.invoke({"nom_modele": "Marathon"})
        assert any(d["stock_faible"] for d in r["declinaisons"])

    def test_inconnu(self):
        assert "erreur" in disponibilites.invoke({"nom_modele": "Air Licorne"})


class TestStatutCommande:
    def test_bon_email(self):
        r = statut_commande.invoke({"numero_commande": 1042, "email": "  Sarah@Example.com "})
        assert r["statut"] == "expédiée" and r["suivi"] == "6A12345678901"
        assert r["prenom_client"] == "Sarah"
        assert "email" not in r

    def test_mauvais_email_ne_fuite_rien(self):
        assert set(statut_commande.invoke({"numero_commande": 1042, "email": "pirate@x.com"})) == {"erreur"}

    def test_commande_inexistante_meme_message(self):
        # On ne révèle pas si une commande existe.
        assert statut_commande.invoke({"numero_commande": 9999, "email": "sarah@example.com"}) == \
            statut_commande.invoke({"numero_commande": 1042, "email": "x@y.z"})


def test_schemas_lisibles_par_le_llm():
    """Chaque outil a une description et un schéma JSON : c'est tout ce que le LLM voit."""
    for t in TOOLS:
        assert len(t.description) > 40, t.name
        json.dumps(t.args)  # sérialisable
    assert set(statut_commande.args) == {"numero_commande", "email"}


def test_chaque_produit_a_un_lien_vers_la_boutique():
    # Léa ne peut pas passer commande : elle donne le lien pour ajouter au panier.
    p = chercher_produits.invoke({"couleur": "blanc", "taille": 36})["produits"][0]
    assert p["lien"] == f"https://lafoulee.example/produit/{p['id']}"
