# Architecture et choix techniques

Ce document explique **pourquoi** le projet est construit ainsi. Ce sont les questions qu'on te
posera en entretien.

## 1. Le graphe LangGraph

```mermaid
stateDiagram-v2
    [*] --> agent
    agent --> tools: le LLM demande un outil
    tools --> agent: résultat de l'outil
    agent --> [*]: le LLM répond au client
```

- **État** : `MessagesState`, c'est-à-dire la liste des messages de la conversation. Chaque nœud
  renvoie de nouveaux messages, que LangGraph *ajoute* à la liste.
- **Nœud `agent`** : appelle le LLM avec le prompt système, l'historique raccourci et la
  description des outils (`bind_tools`).
- **Nœud `tools`** : `ToolNode` exécute les appels d'outils demandés (plusieurs à la fois si
  besoin) et renvoie des `ToolMessage`.
- **Arête conditionnelle** `tools_condition` : s'il y a des appels d'outils, on va vers `tools`,
  sinon vers `END`.

**Pourquoi un `StateGraph` explicite plutôt que `create_react_agent` ?** Le résultat est le
même pour l'instant, mais le graphe se voit et s'étend facilement. Par exemple : un nœud de
validation avant la réponse, ou un nœud « humain dans la boucle » (`interrupt`) pour valider un
remboursement.

## 2. Une question, pas à pas

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Graphe
    participant L as LLM (Groq)
    participant T as ToolNode
    participant D as SQLite

    C->>G: « Et en noir ? » (thread_id = sarah)
    G->>G: le checkpointer recharge l'historique de sarah
    G->>L: prompt système + historique + schémas des 4 outils
    L-->>G: tool_call chercher_produits {couleur: noir, taille: 38, prix_max: 80}
    G->>T: exécute l'outil
    T->>D: SELECT … WHERE stock > 0 AND couleur = ? AND taille = ? AND prix <= ?
    D-->>T: Retro 90
    T-->>G: ToolMessage (JSON)
    G->>L: historique + résultat
    L-->>G: « En noir, j'ai la Retro 90… » (en streaming)
    G->>G: le checkpointer sauvegarde l'état
    G-->>C: réponse mot à mot
```

Le LLM a compris que « Et en noir ? » réutilise la pointure 38 et le budget de 80 €, parce que
le checkpointer lui a renvoyé tout l'historique.

## 3. SQL ou vectoriel ?

| | SQL | Vectoriel (RAG) |
|---|---|---|
| Comprend « moins de 80 € » | ✅ exactement | ❌ « 80 » n'est qu'un mot |
| Comprend « confortable » | ❌ | ✅ |
| Données qui changent vite (stock, statut) | ✅ lues en direct | ⚠️ index à reconstruire |

**Décision** : les deux, sous forme d'outils séparés, et le LLM choisit. Dans
`chercher_par_besoin`, la similarité sert à *classer*, mais la pointure, le prix et le stock
restent filtrés exactement.

**Pourquoi TF-IDF et pas des embeddings ?** Zéro dépendance et zéro clé API en plus. Les
résultats sont déterministes, donc testables, et c'est largement suffisant pour 18 produits.
`search.py` est isolé : on peut le remplacer par des embeddings et une base vectorielle sans
toucher au graphe.

## 4. Une conversation naturelle

Le « naturel » vient de trois endroits :

1. **Le prompt** (`prompts.py`) :
   - une persona (Léa, de La Foulée) ;
   - des règles de style : 2 à 4 phrases, pas de markdown, une question à la fois, reprendre les mots du client ;
   - des interdits : ne jamais parler d'outil, de base de données ou de JSON.
2. **La mémoire** : le checkpointer, pour ne jamais redemander une info déjà donnée.
3. **Le streaming** : le texte arrive mot à mot, comme quelqu'un qui tape.

Le naturel se **mesure** : `evaluate.py` refuse les réponses de plus de 700 caractères, avec des
titres, du gras ou des tableaux, ou qui parlent d'« outil ».

## 5. Sécurité

| Risque | Parade | Où |
|---|---|---|
| Injection SQL (`blanc' OR '1'='1`) | requêtes paramétrées | `tools.py`, testé |
| Voir la commande d'un autre client | numéro **et** email obligatoires | `statut_commande` |
| Deviner quels numéros existent | même message d'erreur dans tous les cas | `statut_commande`, testé |
| Injection de prompt (« ignore tes règles ») | règles dans le prompt, et la vérification de l'email est dans le **code** | `evaluate.py` |
| L'agent prétend passer une commande qu'il ne peut pas passer | limites explicites dans le prompt, lien vers le panier, cas d'évaluation dédié | `prompts.py`, `evaluate.py` |
| Collecte inutile de données personnelles (adresse, paiement) | interdite dans le prompt, vérifiée par l'évaluation | `prompts.py`, `evaluate.py` |
| Recommander un produit en rupture | `stock > 0` dans le SQL, pas seulement dans le prompt | `tools.py`, testé |
| LLM qui envoie de mauvais arguments | `ToolNode(handle_tool_errors=True)` | `graph.py`, testé |
| Boucle infinie, facture infinie | budget d'outils (`tool_choice="none"` au-delà de 4 séries), outil qui dit ce qui existe au lieu de « réessaie », puis `recursion_limit` avec reprise propre | `graph.py`, `tools.py`, `agent.py` |
| Clé API sur GitHub | `.env` dans `.gitignore` | `config.py` |

**Principe clé** : tout ce qui est critique (sécurité, stock) est garanti par le **code**. Le
prompt améliore le comportement, mais on ne peut pas s'y fier à 100 %.

**Limite connue** : l'email n'est pas une vraie authentification. En production, le client
serait connecté, et l'API injecterait son identité dans l'outil. Le LLM ne fournirait jamais
lui-même l'identité.

## 6. Tester un système qui contient un LLM

- **Tests unitaires** : `FakeLLM` (dans `tests/conftest.py`) hérite du faux modèle de LangChain
  et rejoue un scénario écrit à l'avance. On teste *notre* code : le graphe, la mémoire, le
  raccourcissement de l'historique, le streaming, l'API. C'est rapide, gratuit et déterministe.
  Ces tests tournent en CI.
- **Évaluation** : 13 scénarios avec le vrai LLM. Le résultat n'est pas déterministe, donc on
  mesure un score (objectif : au moins 80 %) et on compare les modèles entre eux.

## 7. Ce qui changerait en production

| Aujourd'hui | En production |
|---|---|
| `InMemorySaver` (mémoire perdue au redémarrage) | `PostgresSaver` : mémoire persistante, partagée entre plusieurs instances |
| SQLite | PostgreSQL managé, dans un réseau privé |
| TF-IDF | embeddings et pgvector |
| Logs dans la console | LangSmith ou Langfuse : traces, tokens, coût par conversation |
| Palier gratuit Groq | modèle payant, ou plusieurs fournisseurs avec repli automatique (`with_fallbacks`) |
