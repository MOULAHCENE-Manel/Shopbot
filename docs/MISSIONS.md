# 🎮 Le parcours ShopBot : apprendre en construisant

Tu es AI engineer junior dans une boutique en ligne. À chaque mission, un problème réel tombe.
Pas de théorie avant : tu construis, ça casse, et c'est le problème qui te donne envie de
chercher.

**Règles** : 3 indices par mission. Quand ça marche, explique avec tes mots ce que tu as
compris : c'est ça qui valide le niveau.

---

## ✅ Mission 1 : l'agent

> « Il me faut un assistant qui répond à : *"Tu as des baskets blanches en 38 à moins de 80 € ?"*
> et *"Où en est ma commande n°1042 ?"* »

**Questions à te poser**
1. Le LLM connaît-il nos produits ? Si non, comment peut-il répondre ?
2. Un RAG peut-il garantir « moins de 80 € » ? Quelle autre façon de chercher sait filtrer exactement ?
3. De quelles fonctions (outils) l'agent a-t-il besoin ? Avec quels paramètres ?
4. Avec `statut_commande(numero)`, n'importe qui peut voir la commande d'un autre. Comment l'éviter ?

**Dans le code** : `tools.py`, `graph.py`, `tests/test_tools.py`

**Ce que tu dois savoir expliquer** : function calling, la différence SQL / vectoriel, les nœuds et
les arêtes du graphe LangGraph, le rôle du checkpointer, pourquoi le LLM ne touche jamais la base.

**Défi** : ajoute un outil `produits_similaires(produit_id)` avec `@tool`. Ajoute-le à la liste `TOOLS`, et écris un test.

---

## ✅ Mission 2 : Docker

> « Ton collègue n'arrive pas à le lancer sur son PC : il a Python 3.9, pas les mêmes librairies… »

**Questions**
1. Quelle est la différence entre une *image* et un *conteneur* ?
2. Pourquoi copie-t-on `pyproject.toml` et installe-t-on les dépendances **avant** de copier le code ? (indice : le cache)
3. Pourquoi `--host 0.0.0.0` et pas `127.0.0.1` dans un conteneur ?
4. À quoi sert le `HEALTHCHECK` ?

**Dans le code** : `Dockerfile`, `docker-compose.yml`, `.dockerignore`

**Défi** : fais passer l'image sous 200 Mo (`docker images` pour mesurer).

---

## ⬜ Mission 3 : déploiement cloud

> « Le client veut le tester ce soir depuis son téléphone. »

**Questions**
1. Où tourne le LLM une fois dans le cloud ? Pourquoi une API comme Groq est-elle plus simple qu'Ollama sur un serveur sans GPU ?
2. Comment donner la clé `GROQ_API_KEY` au serveur sans la mettre dans le code ? (indice : les variables d'environnement de la plateforme)
3. Le conteneur redémarre : que deviennent la base SQLite et la mémoire des conversations (`InMemorySaver`) ?

**Pistes** : Google Cloud Run, Render, Fly.io, Railway. Tous acceptent un Dockerfile.

**Défi** : obtiens une URL publique et ouvre-la sur ton téléphone.

---

## 🟡 Mission 4 : secrets

> « Alerte : ta clé API a fuité sur GitHub ! Des bots l'utilisent déjà. »

**Questions**
1. Supprimer le fichier dans un nouveau commit suffit-il ? (indice : `git log -p`)
2. Quelle est la *première* chose à faire quand une clé a fuité ?
3. Pourquoi `config.py` lit-il des variables d'environnement ?
4. Qu'est-ce que le « principe du moindre privilège » ?

**Dans le code** : `.gitignore`, `.env.example`, `config.py`

**Défi** : stocke la clé dans le gestionnaire de secrets de ton cloud plutôt que dans un `.env`.

---

## ⬜ Mission 5 : réseau et base de données

> « La base clients ne doit pas être visible depuis Internet. »

**Questions**
1. Pourquoi SQLite ne suffit plus quand on a plusieurs serveurs ?
2. Qu'est-ce qu'un VPC ? Un sous-réseau privé ?
3. Comment l'API parle-t-elle à une base qui n'a pas d'IP publique ?

**Défi** : migre `db.py` vers PostgreSQL (les requêtes changent à peine : `?` devient `%s`).

---

## ⬜ Mission 6 : Black Friday

> « 2 000 clients en même temps. Le site rame, des conversations se mélangent. »

**Questions**
1. La mémoire des conversations est dans un `InMemorySaver`. Que se passe-t-il avec 3 conteneurs derrière un load balancer ?
2. Qu'est-ce qu'un load balancer ? L'autoscaling ?
3. Qui est le vrai goulot d'étranglement : l'API ou le LLM ?

**Défi** : remplace `InMemorySaver` par `PostgresSaver` (paquet `langgraph-checkpoint-postgres`).

---

## ⬜ Mission 7 : la facture

> « La facture du mois est de 300 € ! »

**Questions**
1. Qu'est-ce qu'un token ? Pourquoi l'historique de conversation coûte-t-il de plus en plus cher ?
2. Où mesurer les tokens consommés ? (indice : `usage_metadata` sur les `AIMessage`)
3. Quels leviers : modèle plus petit, `MAX_HISTORY_MESSAGES`, cache, `RECURSION_LIMIT`… ?

**Défi** : journalise les tokens de chaque conversation, ou branche LangSmith (variables `LANGSMITH_*`) et regarde les traces.

---

## 🟡 Mission 8 : la confiance

> « L'agent a recommandé un produit en rupture de stock. Un client est furieux. »

**Questions**
1. Pourquoi le filtre `stock > 0` est-il dans le SQL et pas seulement dans le prompt ?
2. Quelle différence entre un *test* et une *évaluation* ?
3. Comment savoir si `llama-3.3-70b` est meilleur que `llama-3.1-8b-instant` pour ton agent ?

**Dans le code** : `evaluate.py`, la liste `etapes` renvoyée par l'API

**Défi** : ajoute 5 cas d'évaluation dans `evaluate.py` et compare deux modèles.
