"""Les outils de l'agent, au format LangChain (`@tool`).

Le LLM ne touche jamais à la base de données. Il lit le nom, la description
et le schéma de chaque outil, puis décide lequel appeler avec quels arguments.
LangGraph exécute l'outil (ToolNode) et renvoie le résultat au LLM.

| Outil                 | Recherche          | Exemple                                  |
|-----------------------|--------------------|------------------------------------------|
| chercher_produits     | SQL (filtre exact) | baskets blanches, 38, moins de 80 €      |
| chercher_par_besoin  | vectorielle (RAG)  | des chaussures confortables pour l'été   |
| disponibilites        | SQL                | la Stan Classic existe en 39 ?           |
| statut_commande       | SQL sécurisé       | où en est ma commande 1042 ?             |
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from shopbot.db import get_connection
from shopbot.search import TfidfIndex, normalize

BOUTIQUE_URL = "https://lafoulee.example"

# Le client écrit « blanches », « sneakers »… la base contient « blanc », « baskets ».
COULEURS = {
    "blanche": "blanc", "blanches": "blanc", "blancs": "blanc",
    "noire": "noir", "noires": "noir", "noirs": "noir",
    "grise": "gris", "grises": "gris",
    "bleue": "bleu", "bleues": "bleu", "bleus": "bleu",
    "rouges": "rouge", "beiges": "beige", "marrons": "marron",
}
TYPES = {
    "basket": "baskets", "sneaker": "baskets", "sneakers": "baskets", "tennis": "baskets",
    "bottine": "bottines", "boots": "bottines", "botte": "bottines", "bottes": "bottines",
    "sandale": "sandales", "nu-pieds": "sandales",
    "escarpin": "escarpins", "talons": "escarpins",
    "course": "running", "jogging": "running", "trail": "running",
}


def _canon(value: str | None, mapping: dict[str, str]) -> str | None:
    if not value:
        return None
    v = normalize(value.strip())
    return mapping.get(v, v)


def _produit(row) -> dict[str, Any]:
    return {
        "id": row["id"], "nom": row["nom"], "marque": row["marque"], "type": row["type"],
        "couleur": row["couleur"], "pointure": row["taille"], "prix": row["prix"],
        "en_stock": row["stock"] > 0,
        "lien": f"{BOUTIQUE_URL}/produit/{row['id']}",   # là où le client ajoute au panier
    }


# --------------------------------------------------------------------------- #
# 1. Recherche par critères précis (SQL)                                      #
# --------------------------------------------------------------------------- #
class CriteresProduits(BaseModel):
    type: str | None = Field(None, description="Type de chaussure : baskets, running, bottines, sandales ou escarpins")
    marque: str | None = Field(None, description="Marque demandée par le client, ex. Adelis")
    taille: int | None = Field(None, description="Pointure européenne, ex. 38")
    prix_max: float | None = Field(None, description="Prix maximum en euros")
    couleur: str | None = Field(None, description="Couleur, ex. blanc, noir, beige")


def _valeurs(colonne: str) -> list[str]:
    with get_connection() as conn:
        return [r[0] for r in conn.execute(f"SELECT DISTINCT {colonne} FROM produits ORDER BY 1")]


@tool(args_schema=CriteresProduits)
def chercher_produits(
    type: str | None = None,
    marque: str | None = None,
    taille: int | None = None,
    prix_max: float | None = None,
    couleur: str | None = None,
) -> dict[str, Any]:
    """Cherche des chaussures en stock avec des critères PRÉCIS (type, marque, pointure, prix max, couleur).
    À utiliser dès que le client donne un prix, une pointure, une couleur ou une marque."""
    remarques = []
    types, marques = _valeurs("type"), _valeurs("marque")
    marques_min = {m.lower(): m for m in marques}

    t = _canon(type, TYPES)
    if t and t not in types:
        if t in marques_min and not marque:   # le LLM a mis la marque dans « type »
            marque, t = t, None
        else:
            remarques.append(f"Type « {type} » inconnu, ignoré. Types vendus : {', '.join(types)}.")
            t = None
    m = marques_min.get(marque.strip().lower()) if marque else None
    if marque and m is None:
        return {
            "nombre_resultats": 0, "produits": [],
            "remarque": f"La boutique ne vend pas la marque « {marque} ». Marques vendues : {', '.join(marques)}. "
                        "Propose au client une alternative avec les autres critères.",
        }

    # Le filtre « stock > 0 » est dans le SQL, pas seulement dans le prompt :
    # on ne peut pas recommander ce qu'on ne peut pas vendre.
    clauses, params = ["stock > 0"], []
    if t:
        clauses.append("type = ?"); params.append(t)
    if m:
        clauses.append("marque = ?"); params.append(m)
    proches_sql, proches_params = " AND ".join(clauses), list(params)   # même type et même marque
    if c := _canon(couleur, COULEURS):
        clauses.append("couleur = ?"); params.append(c)
    if taille is not None:
        clauses.append("taille = ?"); params.append(int(taille))
    if prix_max is not None:
        clauses.append("prix <= ?"); params.append(float(prix_max))

    # Requête paramétrée (les « ? ») : le texte du client n'est jamais collé dans le SQL.
    sql = f"SELECT * FROM produits WHERE {' AND '.join(clauses)} ORDER BY prix LIMIT 10"
    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    resultat: dict[str, Any] = {"nombre_resultats": len(rows), "produits": [_produit(r) for r in rows]}
    if not rows:
        # Plutôt que de laisser le LLM chercher à l'aveugle (et tourner en boucle),
        # on lui dit directement ce qui existe : il peut répondre en une seule étape.
        with get_connection() as conn:
            proches = conn.execute(
                f"SELECT * FROM produits WHERE {proches_sql} ORDER BY prix", proches_params
            ).fetchall()
        resultat["ce_qui_existe"] = {
            "pointures": sorted({r["taille"] for r in proches}),
            "couleurs": sorted({r["couleur"] for r in proches}),
            "prix_min": min((r["prix"] for r in proches), default=None),
            "exemples": [_produit(r) for r in proches[:3]],
        }
        remarques.append(
            "Aucun produit ne correspond exactement. « ce_qui_existe » montre ce qu'on a pour ce type "
            "(et cette marque). Ne relance PAS de recherche : explique au client ce qui manque "
            "et propose l'option la plus proche parmi ces exemples."
        )
    if remarques:
        resultat["remarque"] = " ".join(remarques)
    return resultat


# --------------------------------------------------------------------------- #
# 2. Recherche par besoin (RAG)                                               #
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _index() -> tuple[TfidfIndex, dict[int, Any]]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM produits").fetchall()
    docs = {r["id"]: f"{r['nom']} {r['type']} {r['couleur']} {r['description']}" for r in rows}
    return TfidfIndex(docs), {r["id"]: r for r in rows}


@tool
def chercher_par_besoin(description: str, taille: int | None = None, prix_max: float | None = None) -> dict[str, Any]:
    """Trouve des chaussures à partir d'un besoin ou d'un usage décrit avec des mots
    (« confortables pour marcher toute la journée », « pour un mariage », « pour la neige »).

    Args:
        description: le besoin du client en quelques mots
        taille: pointure européenne, si le client l'a donnée
        prix_max: budget maximum en euros, si le client l'a donné
    """
    index, rows = _index()
    resultats, vus = [], set()
    for doc_id, score in index.search(description, k=len(rows)):
        r = rows[doc_id]
        # La similarité classe ; les chiffres restent filtrés exactement.
        if r["stock"] <= 0 or (taille is not None and r["taille"] != int(taille)):
            continue
        if prix_max is not None and r["prix"] > float(prix_max):
            continue
        if (r["nom"], r["couleur"]) in vus:
            continue
        vus.add((r["nom"], r["couleur"]))
        resultats.append({**_produit(r), "description": r["description"], "pertinence": round(score, 3)})
        if len(resultats) == 4:
            break
    return {"nombre_resultats": len(resultats), "produits": resultats}


# --------------------------------------------------------------------------- #
# 3. Disponibilités d'un modèle                                               #
# --------------------------------------------------------------------------- #
@tool
def disponibilites(nom_modele: str) -> dict[str, Any]:
    """Liste les pointures et couleurs disponibles pour un modèle précis
    (ex. « la Stan Classic existe en 39 ? », « elle existe en noir ? »).

    Args:
        nom_modele: le nom du modèle, ex. Stan Classic
    """
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM produits WHERE lower(nom) LIKE ? ORDER BY couleur, taille",
            (f"%{nom_modele.strip().lower()}%",),
        ).fetchall()
    if not rows:
        return {"erreur": f"Aucun modèle ne s'appelle « {nom_modele} »."}
    return {
        "modele": rows[0]["nom"], "marque": rows[0]["marque"], "prix": rows[0]["prix"],
        "declinaisons": [
            {"couleur": r["couleur"], "pointure": r["taille"], "en_stock": r["stock"] > 0,
             "stock_faible": 0 < r["stock"] <= 3}
            for r in rows
        ],
    }


# --------------------------------------------------------------------------- #
# 4. Suivi de commande (sécurisé)                                             #
# --------------------------------------------------------------------------- #
@tool
def statut_commande(numero_commande: int, email: str) -> dict[str, Any]:
    """Donne le statut et le suivi d'une commande. Il faut le numéro ET l'email du client :
    si l'un des deux manque, demande-le au client avant d'appeler cet outil.

    Args:
        numero_commande: numéro de commande, ex. 1042
        email: email utilisé lors de la commande
    """
    with get_connection() as conn:
        row = conn.execute(
            """SELECT c.numero, c.statut, c.date_commande, c.transporteur, c.suivi,
                      c.livraison_prevue, p.nom AS produit, p.couleur, p.taille AS pointure,
                      cl.email, cl.nom AS client
               FROM commandes c
               JOIN clients cl ON cl.id = c.client_id
               JOIN produits p ON p.id = c.produit_id
               WHERE c.numero = ?""",
            (int(numero_commande),),
        ).fetchone()

    # Même réponse que la commande n'existe pas ou que l'email soit faux :
    # on ne laisse pas deviner quels numéros existent.
    if row is None or row["email"].lower() != (email or "").strip().lower():
        return {"erreur": "Aucune commande ne correspond à ce numéro et cet email."}

    data = dict(row)
    data.pop("email")
    data["prenom_client"] = data.pop("client").split()[0]
    return data


TOOLS = [chercher_produits, chercher_par_besoin, disponibilites, statut_commande]
