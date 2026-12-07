"""Base de données SQLite de la boutique : schéma + données de démonstration.

Tables :
  - produits  : le catalogue (ce que cherchent les outils de recherche)
  - clients, commandes : ce que lit l'outil `statut_commande`
  - paniers   : ce qu'écrit l'outil `ajouter_au_panier` (après confirmation du client)
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from shopbot.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS produits (
    id          INTEGER PRIMARY KEY,
    nom         TEXT    NOT NULL,
    type        TEXT    NOT NULL,          -- baskets, bottines, sandales, running, escarpins
    marque      TEXT    NOT NULL,
    couleur     TEXT    NOT NULL,
    taille      INTEGER NOT NULL,          -- pointure EU
    prix        REAL    NOT NULL CHECK (prix >= 0),
    stock       INTEGER NOT NULL DEFAULT 0 CHECK (stock >= 0),
    description TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS clients (
    id    INTEGER PRIMARY KEY,
    nom   TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS commandes (
    numero          INTEGER PRIMARY KEY,
    client_id       INTEGER NOT NULL REFERENCES clients(id),
    produit_id      INTEGER NOT NULL REFERENCES produits(id),
    statut          TEXT    NOT NULL CHECK (statut IN
                     ('en préparation', 'expédiée', 'livrée', 'annulée')),
    date_commande   TEXT    NOT NULL,
    transporteur    TEXT,
    suivi           TEXT,
    livraison_prevue TEXT
);

-- Un panier par conversation (panier_id = thread_id LangGraph).
CREATE TABLE IF NOT EXISTS paniers (
    panier_id  TEXT    NOT NULL,
    produit_id INTEGER NOT NULL REFERENCES produits(id),
    quantite   INTEGER NOT NULL CHECK (quantite > 0),
    ajoute_le  TEXT    NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (panier_id, produit_id)
);

CREATE INDEX IF NOT EXISTS idx_produits_filtres
    ON produits (type, couleur, taille, prix);
"""

# (nom, type, marque, couleur, taille, prix, stock, description)
PRODUITS = [
    ("Stan Classic", "baskets", "Adelis", "blanc", 38, 69.90, 12,
     "Basket en cuir blanc minimaliste, semelle plate, idéale au quotidien et facile à assortir."),
    ("Stan Classic", "baskets", "Adelis", "blanc", 39, 69.90, 0,
     "Basket en cuir blanc minimaliste, semelle plate, idéale au quotidien et facile à assortir."),
    ("Cloud Walk", "baskets", "Nuvia", "blanc", 38, 79.00, 4,
     "Basket ultra légère avec semelle à mémoire de forme, très confortable pour marcher toute la journée."),
    ("Urban Pro", "baskets", "Kesto", "blanc", 38, 95.00, 7,
     "Basket premium en cuir pleine fleur, coutures apparentes, look urbain chic."),
    ("Retro 90", "baskets", "Kesto", "noir", 38, 59.00, 9,
     "Basket rétro années 90 en daim noir, semelle gomme, style streetwear."),
    ("Retro 90", "baskets", "Kesto", "noir", 42, 59.00, 3,
     "Basket rétro années 90 en daim noir, semelle gomme, style streetwear."),
    ("Canvas Low", "baskets", "Plume", "blanc", 37, 39.90, 20,
     "Basket basse en toile respirante, parfaite pour l'été, lavable en machine."),
    ("Canvas Low", "baskets", "Plume", "bleu", 38, 39.90, 15,
     "Basket basse en toile respirante, parfaite pour l'été, lavable en machine."),
    ("Trail Runner X", "running", "Nuvia", "gris", 40, 119.00, 5,
     "Chaussure de trail imperméable, crampons accrocheurs pour la boue et les sentiers de montagne."),
    ("Marathon Air", "running", "Adelis", "rouge", 38, 129.00, 6,
     "Chaussure de running amortie pour route, idéale pour préparer un semi-marathon ou un marathon."),
    ("Marathon Air", "running", "Adelis", "rouge", 41, 129.00, 2,
     "Chaussure de running amortie pour route, idéale pour préparer un semi-marathon ou un marathon."),
    ("Chelsea Smooth", "bottines", "Bottero", "marron", 38, 110.00, 8,
     "Bottine Chelsea en cuir marron, élastiques latéraux, chaude et élégante pour l'hiver."),
    ("Chelsea Smooth", "bottines", "Bottero", "noir", 39, 110.00, 5,
     "Bottine Chelsea en cuir noir, élastiques latéraux, chaude et élégante pour l'hiver."),
    ("Snow Warm", "bottines", "Plume", "beige", 38, 89.00, 0,
     "Bottine fourrée imperméable pour la neige et le froid, doublure en laine."),
    ("Riviera", "sandales", "Solea", "beige", 38, 45.00, 10,
     "Sandale plate en cuir tressé, légère et fraîche pour la plage et les vacances d'été."),
    ("Riviera", "sandales", "Solea", "noir", 40, 45.00, 6,
     "Sandale plate en cuir tressé, légère et fraîche pour la plage et les vacances d'été."),
    ("Gala", "escarpins", "Bottero", "noir", 38, 99.00, 4,
     "Escarpin à talon 8 cm en cuir verni, pour les soirées, mariages et occasions habillées."),
    ("Office Soft", "escarpins", "Solea", "rouge", 37, 85.00, 3,
     "Escarpin à petit talon confortable, idéal pour le bureau et les longues journées debout."),
    # Ajoutés à la fin pour ne pas décaler les identifiants utilisés par les commandes.
    ("Stan Classic", "baskets", "Adelis", "blanc", 36, 69.90, 6,
     "Basket en cuir blanc minimaliste, semelle plate, idéale au quotidien et facile à assortir."),
    ("Canvas Low", "baskets", "Plume", "blanc", 36, 39.90, 2,
     "Basket basse en toile respirante, parfaite pour l'été, lavable en machine."),
    ("Cloud Walk", "baskets", "Nuvia", "blanc", 36, 79.00, 0,
     "Basket ultra légère avec semelle à mémoire de forme, très confortable pour marcher toute la journée."),
    ("Riviera", "sandales", "Solea", "beige", 36, 45.00, 4,
     "Sandale plate en cuir tressé, légère et fraîche pour la plage et les vacances d'été."),
]

CLIENTS = [
    (1, "Sarah Benali", "sarah@example.com"),
    (2, "Lucas Martin", "lucas@example.com"),
    (3, "Inès Haddad", "ines@example.com"),
]

# (numero, client_id, produit_id, statut, date, transporteur, suivi, livraison_prevue)
COMMANDES = [
    (1042, 1, 1, "expédiée", "2026-12-01", "Colissimo", "6A12345678901", "2026-12-08"),
    (1043, 2, 9, "en préparation", "2026-12-05", None, None, "2026-12-10"),
    (1044, 1, 15, "livrée", "2026-11-20", "Chronopost", "XY987654321FR", "2026-11-23"),
    (1045, 3, 17, "annulée", "2026-11-28", None, None, None),
]


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Ouvre une connexion SQLite qui renvoie des lignes accessibles par nom de colonne."""
    conn = sqlite3.connect(db_path or settings.db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: str | Path | None = None, reset: bool = False) -> Path:
    """Crée le schéma et insère les données de démo (idempotent)."""
    path = Path(db_path or settings.db_path)
    if reset and path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)

    with get_connection(path) as conn:
        conn.executescript(SCHEMA)
        if conn.execute("SELECT COUNT(*) FROM produits").fetchone()[0] == 0:
            conn.executemany(
                "INSERT INTO produits (nom, type, marque, couleur, taille, prix, stock, description)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                PRODUITS,
            )
            conn.executemany("INSERT INTO clients VALUES (?, ?, ?)", CLIENTS)
            conn.executemany("INSERT INTO commandes VALUES (?, ?, ?, ?, ?, ?, ?, ?)", COMMANDES)
    return path


if __name__ == "__main__":
    print(f"Base créée : {init_db(reset=True)}")
