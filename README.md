# ShopBot : une conseillère de vente IA avec LangChain et LangGraph

![CI](https://github.com/MOULAHCENE-Manel/shopbot/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-1.x-1c3c3c)
![LLM](https://img.shields.io/badge/LLM-Groq%20·%20Gemini%20·%20Ollama%20(gratuits)-green)

**Léa** est la conseillère en ligne de *La Foulée*, une boutique de chaussures fictive.
Elle discute comme une vraie vendeuse : elle se souvient de ce que vous avez dit, pose une
question quand il lui manque une info, et conseille 2 ou 3 modèles en expliquant pourquoi.
Derrière, c'est un **agent LangGraph** qui interroge la vraie base de données de la boutique.
Il n'invente aucun produit, aucun prix, aucun statut de commande.

<p align="center"><img src="docs/demo.png" width="520" alt="Interface de chat de ShopBot : fiches produits, confirmation d'ajout au panier et panier"></p>
<p align="center"><sub>L'interface web (scénario d'exemple) : fiches des produits cités par Léa, confirmation avant l'ajout au panier, panier.</sub></p>

## Exemple de conversation

```
Vous > Vous avez des baskets blanches en 38 à moins de 80 € ?
       [🔧 chercher_produits {"type": "baskets", "couleur": "blanc", "taille": 38, "prix_max": 80}]
Léa  > Oui ! La Stan Classic d'Adelis à 69,90 €, un classique en cuir qui va avec tout,
       ou la Cloud Walk à 79 €, très légère si vous marchez beaucoup.

Vous > Et en noir ?
       [🔧 chercher_produits {"type": "baskets", "couleur": "noir", "taille": 38, "prix_max": 80}]
Léa  > En noir, j'ai la Retro 90 de Kesto à 59 €, en daim avec un look rétro.

Vous > Je prends la Retro 90.
       [🔧 ajouter_au_panier {"produit_id": 5}]
       🛒 Ajouter au panier ? Retro 90 (Kesto) · noir · pointure 38 · 59,00 €   (o/n) > o
Léa  > C'est fait, la Retro 90 est dans votre panier ! Pour finaliser, cliquez sur « Commander ».

Vous > Où en est ma commande 1042 ?
Léa  > Je regarde ça tout de suite. Vous pouvez me donner l'email utilisé pour la commande ?
```

Le client dit « Et en noir ? » : l'agent garde la pointure et le budget déjà donnés. C'est la
mémoire de conversation de LangGraph. Et rien n'entre dans le panier sans le « oui » du client :
le graphe se met en **pause** (`interrupt`) et attend sa réponse.

## Architecture

> **Un agent, c'est un LLM qui raisonne en boucle et choisit parmi des outils.
> Le RAG n'est qu'un de ces outils.**

```mermaid
flowchart LR
    U[👤 Client] -->|message| API[FastAPI<br/>/chat/stream]
    API --> G

    subgraph G[Graphe LangGraph]
        direction LR
        S((START)) --> A[agent<br/>LLM + bind_tools]
        A -->|appel d'outil| T[tools<br/>ToolNode]
        A -->|ajouter_au_panier| C[confirmation<br/>⏸ interrupt]
        C -->|Oui / Non du client| T
        T -->|résultat| A
        A -->|réponse| E((END))
    end

    A <-.-> LLM[(LLM gratuit<br/>Groq · Gemini · Ollama)]
    G <-.->|historique par thread_id| M[(Checkpointer<br/>mémoire)]
    T --> T1[chercher_produits] & T2[chercher_par_besoin] & T3[disponibilites] & T4[statut_commande] & T5[ajouter_au_panier<br/>voir_panier]
    T1 & T3 & T4 & T5 -->|SQL paramétré| DB[(SQLite)]
    T2 -->|embeddings + cosinus| DB
```

| Outil LangChain (`@tool`) | Recherche | Exemple |
|---|---|---|
| `chercher_produits(type, marque, taille, prix_max, couleur)` | **SQL**, filtre exact | « baskets blanches, 38, moins de 80 € » |
| `chercher_par_besoin(description, taille?, prix_max?)` | **par le sens** (embeddings) | « confortables pour marcher toute la journée » |
| `disponibilites(nom_modele)` | SQL | « la Stan Classic existe en 39 ? » |
| `statut_commande(numero_commande, email)` | SQL **sécurisé** | « où en est ma commande 1042 ? » |
| `ajouter_au_panier(produit_id, quantite)` | écriture SQL, **après confirmation** | « je prends la Stan Classic en 38 » |
| `voir_panier()` | SQL | « qu'est-ce que j'ai dans mon panier ? » |

**Pourquoi pas tout en RAG ?** Une recherche par ressemblance ne garantit pas qu'une paire à
95 € ne sortira pas pour « moins de 80 € ». Les chiffres (prix, pointure, numéro) se filtrent en
SQL. Les besoins flous (« pour un mariage ») se cherchent en vectoriel.

## Points forts

**LangChain et LangGraph**
- Graphe explicite `StateGraph` (agent ⇄ tools), plutôt qu'un agent préconstruit.
- Outils `@tool` avec schémas Pydantic : c'est ce que le LLM lit pour choisir.
- Mémoire par client grâce à un checkpointer : chaque `thread_id` a sa conversation, sans mélange.
- **Human-in-the-loop** : avant d'écrire dans le panier, un nœud `confirmation` appelle `interrupt()`. Le graphe se met en pause, l'état est sauvegardé, et il reprend avec `Command(resume=True/False)` quand le client clique.
- Injection de dépendances dans les outils (`InjectedState`, `RunnableConfig`) : le panier est celui de la conversation, le LLM ne peut pas viser celui d'un autre client.
- `trim_messages` raccourcit l'historique avant chaque appel : le coût est maîtrisé et on reste dans les limites du palier gratuit.
- Streaming mot à mot (`stream_mode=["messages", "updates"]`) dans le terminal et le navigateur.
- `init_chat_model` et `init_embeddings` : on change de fournisseur de LLM ou d'embeddings avec **une seule variable**.

**Recherche par le sens**
- `chercher_par_besoin` compare des embeddings (modèle multilingue gratuit, exécuté en local) : « courir sous la pluie » trouve les chaussures de running et de trail *imperméables*, sans aucun mot en commun.
- Si le modèle n'est pas installé, la recherche passe automatiquement sur TF-IDF : l'agent fonctionne toujours.

**Observabilité**
- Traçage LangSmith : chaque conversation est regroupée par `thread_id`, avec les appels d'outils, leurs arguments, la durée et les tokens de chaque étape.

**Une conversation naturelle**
- Une persona et des règles de style dans `prompts.py` : phrases courtes, pas de jargon technique, une question à la fois.
- L'évaluation automatique **mesure** le naturel : longueur, pas de markdown, aucune mention d'« outil » ou de « base de données ».

**Sécurité et fiabilité**
- Requêtes SQL paramétrées contre l'injection SQL (testé).
- Suivi de commande seulement avec le numéro **et** l'email. Le message d'erreur est le même que la commande existe ou non.
- Résistance à l'injection de prompt, vérifiée par l'évaluation.
- Le filtre `stock > 0` est dans le SQL : un produit en rupture n'est jamais proposé.
- `handle_tool_errors` : si le LLM envoie de mauvais arguments, l'erreur lui est renvoyée et il se corrige.
- Budget d'outils (4 séries de recherches par question, puis l'agent doit répondre) et `recursion_limit` en dernier recours : pas de boucle infinie, donc pas de facture infinie.

**Qualité**
- 65 tests avec un faux modèle LangChain : pas de réseau, pas de clé, moins d'une seconde.
- Une évaluation du comportement en 14 scénarios avec le vrai LLM.
- Ruff, CI GitHub Actions, Docker.

## Démarrage

### 1. Une clé LLM gratuite

| Fournisseur | Gratuit ? | Où |
|---|---|---|
| **Groq** (par défaut) | oui, sans carte bancaire, très rapide | https://console.groq.com/keys |
| Google Gemini | oui | https://aistudio.google.com/apikey |
| Ollama | oui, en local, sans clé | https://ollama.com |

### 2. Installer

```bash
git clone https://github.com/MOULAHCENE-Manel/shopbot.git && cd shopbot
```

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install -e ".[dev,embeddings]"
```

L'extra `embeddings` installe le modèle de recherche par le sens (téléchargé une fois, environ 470 Mo).
Sans lui, la recherche compare les mots.

```bash
cp .env.example .env
```

Renseigner ensuite la clé dans `GROQ_API_KEY=` du fichier `.env`.

### 3. Discuter avec Léa

Dans le terminal (`--debug` montre les outils appelés) :

```bash
python -m shopbot.cli --debug
```

Dans le navigateur, sur http://localhost:8000 (ou depuis un téléphone sur le même réseau, avec `--host 0.0.0.0`) :

```bash
uvicorn shopbot.api:app --reload
```

Avec Docker :

```bash
docker compose up --build
```

### 4. Comparer la recherche par mots et par le sens

```bash
python -m shopbot.search "courir sous la pluie"
```

La recherche par mots ne trouve rien (aucun produit ne contient « courir » ni « pluie »).
La recherche par le sens propose les chaussures de running et de trail imperméables.

### 5. Voir ce que fait l'agent avec LangSmith

1. Créer un compte gratuit sur https://smith.langchain.com, puis une clé dans Settings → API Keys.
2. Dans `.env` :
   ```
   LANGSMITH_TRACING=true
   LANGSMITH_API_KEY=la_clé
   LANGSMITH_PROJECT=shopbot
   ```
3. Discuter avec Léa, puis ouvrir le projet `shopbot` sur LangSmith. Chaque message y apparaît sous forme d'arbre : appel au LLM, outil choisi, arguments, résultat, durée et tokens. L'onglet Threads regroupe les messages d'une même conversation.

Aucune ligne de code à changer : LangGraph envoie les traces dès que ces variables existent.

## Tests et évaluation

Les tests unitaires n'ont besoin ni de réseau ni de clé :

```bash
pytest -v
```

L'évaluation joue 14 scénarios avec le vrai LLM : bon outil, mémoire, sécurité, injection de prompt, ton naturel.

```bash
python -m shopbot.evaluate -v
```

Pour comparer deux modèles :

```bash
LLM_MODEL=groq:openai/gpt-oss-20b python -m shopbot.evaluate
```

Les **tests** vérifient que *notre code* fait ce qu'on attend. L'**évaluation** vérifie que
*le LLM* se comporte bien. Elle donne un score, à relancer à chaque changement de prompt ou de
modèle.

## API

| Méthode | Route | Rôle |
|---|---|---|
| `POST` | `/chat` | réponse complète en JSON |
| `POST` | `/chat/stream` | réponse mot à mot (Server-Sent Events) |
| `POST` | `/chat/confirmer` | réponse du client à une demande de confirmation (SSE) |
| `GET` | `/panier/{thread_id}` | contenu du panier |
| `DELETE` | `/chat/{thread_id}` | efface une conversation et son panier |
| `GET` | `/health` | vérification de santé |

```bash
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"message": "Des chaussures pour un mariage en 38 ?", "thread_id": "client-42"}'
```

Documentation interactive : http://localhost:8000/docs

## Structure

```
shopbot/
├── shopbot/
│   ├── graph.py        # le graphe LangGraph (agent ⇄ tools, confirmation, mémoire)
│   ├── tools.py        # les 6 outils LangChain (recherche, commandes, panier)
│   ├── prompts.py      # la persona de Léa et ses règles
│   ├── agent.py        # façade : repondre(), confirmer(), stream()…
│   ├── search.py       # recherche par embeddings, repli TF-IDF (le « R » de RAG)
│   ├── db.py           # schéma SQLite + catalogue de démo
│   ├── api.py          # FastAPI + streaming SSE
│   ├── cli.py          # chat dans le terminal
│   ├── evaluate.py     # évaluation avec le vrai LLM
│   ├── config.py       # configuration par variables d'environnement
│   └── static/index.html
├── tests/              # 59 tests, avec un faux modèle LangChain
├── docs/
│   ├── ARCHITECTURE.md # architecture et choix techniques
│   └── demo.png
└── Dockerfile · docker-compose.yml · Makefile · .github/workflows/ci.yml
```

## Feuille de route

- [x] Agent LangGraph avec outils, mémoire et streaming
- [x] Docker et CI
- [x] Évaluation automatique (comportement, sécurité, naturel)
- [ ] Déploiement cloud (Render, Cloud Run) pour tester depuis un téléphone
- [ ] PostgreSQL et checkpointer persistant (`langgraph-checkpoint-postgres`)
- [x] Recherche par embeddings (modèle multilingue local)
- [ ] Base vectorielle (pgvector) pour un grand catalogue
- [x] Traçage LangSmith : outils, durée et tokens par conversation
- [x] Panier avec confirmation du client (human-in-the-loop, `interrupt`)
- [x] Fiches produits cliquables dans l'interface
- [ ] Paiement et création de commande

## Licence

MIT
