# Architecture et choix techniques

Ce document décrit l'architecture du projet et les raisons des principaux choix techniques.

## 1. Le graphe LangGraph

```mermaid
stateDiagram-v2
    [*] --> agent
    agent --> tools: le LLM demande un outil
    agent --> confirmation: le LLM veut ajouter au panier
    confirmation --> tools: ⏸ interrupt, puis Oui / Non du client
    tools --> agent: résultat de l'outil
    agent --> [*]: le LLM répond au client
```

- **État** : `EtatShopBot`, qui étend `MessagesState` (la liste des messages de la conversation)
  avec un champ `confirmation`. Chaque nœud renvoie de nouveaux messages, que LangGraph *ajoute*
  à la liste.
- **Nœud `agent`** : appelle le LLM avec le prompt système, l'historique raccourci et la
  description des outils (`bind_tools`). Il applique aussi le budget d'outils.
- **Nœud `confirmation`** : met le graphe en pause avant toute écriture dans le panier (voir plus bas).
- **Nœud `tools`** : `ToolNode` exécute les appels d'outils demandés (plusieurs à la fois si
  besoin) et renvoie des `ToolMessage`.
- **Arête conditionnelle** `router` : pas d'appel d'outil → `END` ; un `ajouter_au_panier` →
  `confirmation` ; sinon → `tools`.

**Pourquoi un `StateGraph` explicite plutôt que `create_react_agent` ?** Parce qu'on a besoin
d'étendre le graphe : le nœud `confirmation` n'aurait pas sa place dans un agent tout fait.

## 2. Human-in-the-loop : rien dans le panier sans le « oui » du client

```mermaid
sequenceDiagram
    participant C as Client (navigateur)
    participant A as API
    participant G as Graphe
    participant D as SQLite

    C->>A: « Je prends la Stan Classic en 38 »
    A->>G: invoke
    G->>G: agent → tool_call ajouter_au_panier {produit_id: 1}
    G->>G: confirmation → interrupt({articles}) ⏸
    Note over G: état sauvegardé par le checkpointer
    G-->>C: carte « Ajouter au panier ? » [Oui] [Non]
    C->>A: POST /chat/confirmer {accepte: true}
    A->>G: invoke(Command(resume=True))
    G->>G: confirmation rejouée : interrupt() renvoie True
    G->>D: INSERT INTO paniers …
    G-->>C: « C'est dans votre panier ! »
```

Points clés :

- **`interrupt()`** lève une exception spéciale qui arrête le graphe. Le checkpointer sauvegarde
  l'état, donc le graphe peut attendre le clic du client aussi longtemps qu'il faut.
- **La reprise** se fait avec `Command(resume=valeur)`. Le nœud est **rejoué depuis le début**,
  et cette fois `interrupt()` renvoie la valeur. Tout ce qui précède `interrupt()` doit donc
  pouvoir être exécuté deux fois sans effet de bord (ici, on ne fait que lire le produit).
- **La décision vient du client, pas du LLM** : elle est stockée dans l'état (`confirmation`) et
  l'outil la lit grâce à `InjectedState`. Le LLM ne peut pas « confirmer à la place du client ».
- **Le panier est celui de la conversation** : l'outil lit le `thread_id` via `RunnableConfig`.
  Le LLM ne voit que `produit_id` et `quantite`.
- **Vérifier avant de demander** : un produit inexistant ou en rupture ne déclenche pas de
  confirmation. L'erreur est renvoyée au LLM, qui l'explique au client.
- **Le client écrit au lieu de cliquer** : on considère que c'est non. Chaque appel d'outil en
  attente reçoit un résultat, pour que l'historique reste valide pour le fournisseur du LLM.

## 3. Les fiches produits

Léa ne recopie plus de liens. Après chaque réponse, la façade (`agent.py`) relit les résultats
des outils de ce tour et garde les produits **cités dans le texte de Léa**. L'API les envoie
dans un événement `produits`, que l'interface affiche en fiches cliquables (« Voir »,
« Je la veux »). Si un produit a été trouvé mais pas cité, il n'a pas de fiche : l'interface
reste cohérente avec ce que dit Léa.

## 4. Une question, pas à pas

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Graphe
    participant L as LLM (Groq)
    participant T as ToolNode
    participant D as SQLite

    C->>G: « Et en noir ? » (thread_id = sarah)
    G->>G: le checkpointer recharge l'historique de sarah
    G->>L: prompt système + historique + schémas des 6 outils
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

## 5. SQL ou vectoriel ?

| | SQL | Vectoriel (RAG) |
|---|---|---|
| Comprend « moins de 80 € » | ✅ exactement | ❌ « 80 » n'est qu'un mot |
| Comprend « confortable » | ❌ | ✅ |
| Données qui changent vite (stock, statut) | ✅ lues en direct | ⚠️ index à reconstruire |

**Décision** : les deux, sous forme d'outils séparés, et le LLM choisit. Dans
`chercher_par_besoin`, la similarité sert à *classer*, mais la pointure, le prix et le stock
restent filtrés exactement.

**Embeddings.** Un modèle transforme chaque texte en vecteur qui représente son sens. Deux
phrases qui disent la même chose avec des mots différents donnent des vecteurs proches.
« courir sous la pluie » trouve donc les chaussures de running, dont le Trail Runner X décrit
comme « imperméable », alors que TF-IDF, qui compare les mots, ne trouve rien.

- Modèle : `paraphrase-multilingual-MiniLM-L12-v2`, gratuit, multilingue (le catalogue et les
  clients parlent français), exécuté en local. Pas de clé API, pas de coût par requête.
- Chargé avec `init_embeddings("huggingface:...")`, comme `init_chat_model` pour le LLM : on
  passe à Ollama ou à un modèle payant en changeant `EMBEDDINGS_MODEL`.
- Les vecteurs des produits sont calculés une fois, au démarrage. À chaque question, seul le
  vecteur de la question est calculé, puis comparé par cosinus. Un seuil écarte les produits
  sans rapport.
- Pas de base vectorielle : pour une vingtaine de produits, une comparaison en mémoire suffit.
  Au-delà de quelques milliers, on passerait à pgvector.

**Repli sur TF-IDF.** Si le paquet n'est pas installé ou si le modèle ne se télécharge pas,
`creer_index` journalise un avertissement et revient à TF-IDF. Les deux index ont la même
méthode `search`, l'outil ne voit pas la différence. Les tests utilisent TF-IDF (déterministe)
et un faux modèle d'embeddings qui vérifie la logique sans rien télécharger.

## 6. Une conversation naturelle

Le « naturel » vient de trois endroits :

1. **Le prompt** (`prompts.py`) :
   - une persona (Léa, de La Foulée) ;
   - des règles de style : 2 à 4 phrases, pas de markdown, une question à la fois, reprendre les mots du client ;
   - des interdits : ne jamais parler d'outil, de base de données ou de JSON.
2. **La mémoire** : le checkpointer, pour ne jamais redemander une info déjà donnée.
3. **Le streaming** : le texte arrive mot à mot, comme quelqu'un qui tape.

Le naturel se **mesure** : `evaluate.py` refuse les réponses de plus de 700 caractères, avec des
titres, du gras ou des tableaux, ou qui parlent d'« outil ».

## 7. Sécurité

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
| Ajouter au panier sans l'accord du client | nœud `confirmation` avec `interrupt`, décision lue dans l'état (`InjectedState`) et non fournie par le LLM | `graph.py`, `tools.py`, testé |
| Écrire dans le panier d'un autre client | le panier vient du `thread_id` (`RunnableConfig`), invisible pour le LLM | `tools.py`, testé |
| Clé API sur GitHub | `.env` dans `.gitignore` | `config.py` |

**Principe clé** : tout ce qui est critique (sécurité, stock) est garanti par le **code**. Le
prompt améliore le comportement, mais on ne peut pas s'y fier à 100 %.

**Limite connue** : l'email n'est pas une vraie authentification. En production, le client
serait connecté, et l'API injecterait son identité dans l'outil. Le LLM ne fournirait jamais
lui-même l'identité.

## 8. Tester un système qui contient un LLM

- **Tests unitaires** : `FakeLLM` (dans `tests/conftest.py`) hérite du faux modèle de LangChain
  et rejoue un scénario écrit à l'avance. On teste *notre* code : le graphe, la mémoire, le
  raccourcissement de l'historique, le streaming, l'API. C'est rapide, gratuit et déterministe.
  Ces tests tournent en CI.
- **Évaluation** : 14 scénarios avec le vrai LLM. Le résultat n'est pas déterministe, donc on
  mesure un score (objectif : au moins 80 %) et on compare les modèles entre eux.
- **Traçage** : avec LangSmith, chaque réponse devient un arbre consultable (appel au LLM,
  outil choisi, arguments, résultat, durée, tokens). `ShopBot._config` ajoute le `thread_id`
  dans les métadonnées : LangSmith regroupe ainsi les messages d'une même conversation. C'est
  là qu'on comprend *pourquoi* Léa a mal répondu, avant de corriger le prompt ou un outil.

## 9. Ce qui changerait en production

| Aujourd'hui | En production |
|---|---|
| `InMemorySaver` (mémoire perdue au redémarrage) | `PostgresSaver` : mémoire persistante, partagée entre plusieurs instances |
| SQLite | PostgreSQL managé, dans un réseau privé |
| Vecteurs en mémoire | pgvector, mis à jour quand le catalogue change |
| LangSmith en palier gratuit | alertes sur les erreurs et la latence, jeux de données d'évaluation dans LangSmith |
| Palier gratuit Groq | modèle payant, ou plusieurs fournisseurs avec repli automatique (`with_fallbacks`) |
