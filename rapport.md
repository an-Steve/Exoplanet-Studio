# Rapport — Analyste de données augmenté

**Nom :** ANTON NELCON Steve · **Domaine :** Astronomie — Catalogue des exoplanètes confirmées (*NASA Exoplanet Archive*) · **Dépôt Git :** *(à compléter avant dépôt Moodle)*

---

## Partie DataViz (1,5 page)

### 1. Le pipeline de visualisation

Le pipeline de visualisation est implémenté dans `src/viz_pipeline.py` comme un module **autonome**, appelable directement hors du graphe LangGraph via `figures, journal = pipeline(df, demande)`. Il s'appuie sur le catalogue `pscomppars` du *NASA Exoplanet Archive* (**6 473 exoplanètes confirmées**, **17 colonnes numériques**, **7 colonnes catégorielles**, licence ouverte NASA) et s'articule en cinq étapes bornées :

1. **Résumé adapté à la fenêtre de contexte (`resumer(df, max_lignes=5)`)** : le fichier CSV complet (1,46 Mo, soit > 300 000 tokens) dépasserait largement la fenêtre de contexte d'un LLM local (4 096 tokens par défaut sur Ollama) et saturerait inutilement l'inférence. La fonction produit un résumé compact d'environ **3 100 caractères (~850 tokens)** contenant : dimensions exactes, liste exhaustive des noms de colonnes, type et taux de valeurs manquantes, statistiques descriptives (`min`, médiane, moyenne, `max`) des colonnes numériques, top 4 des modalités catégorielles et un échantillon aléatoire reproductible (`random_state=42`) de 5 lignes. Un échantillon aléatoire fixe a été préféré à `df.head()` afin d'éviter un biais d'ordre de tri dans la table `pscomppars`, tout en restant 100 % reproductible.
2. **Recommandation JSON avec raisonnement *chain-of-thought* (`recommander`)** : une sortie structurée Pydantic (`Recommandation`) est forcée via `src/sortie.py` (`structurer()` avec repli JSON et jusqu'à 3 essais). Le champ `raisonnement` est volontairement placé **avant** la liste `graphiques` (`type`, `x`, `y`, `couleur`, `titre`, `justification`). En génération autorégressive, ce positionnement contraint le modèle à analyser la question, vérifier les types de colonnes et anticiper les échelles logarithmiques (périodes orbitales et rayons s'étendant sur plusieurs ordres de grandeur) avant de fixer les paramètres des figures. La recommandation JSON est directement réinjectée dans le prompt de `generer_code` (`reco.model_dump_json(indent=2)`).
3. **Génération et extraction du code Plotly (`generer_code`, `extraire_code`)** : le prompt reçoit exclusivement le résumé, la recommandation JSON, la demande (et le cas échéant la remarque humaine ou l'erreur précédente), jamais les données brutes. Le code doit produire une liste `figures = [...]` avec `template='plotly_white'`, gestion explicite des `NaN`, échelles log filtrées (`> 0`) et titres/unités physiques ($R_\oplus$, $M_\oplus$, jours, K, pc). `extraire_code` nettoie d'éventuelles balises de raisonnement et extrait le bloc ```` ```python ... ``` ```` avec un repli heuristique si les balises sont absentes.
4. **Exécution isolée (`executer_isole`)** : avant toute exécution, une double vérification (motifs interdits + analyse syntaxique `ast.parse`) rejette les imports système (`os`, `sys`, `subprocess`, `socket`, `requests`, `pathlib`…), les appels dangereux (`open`, `eval`, `exec`, `__import__`, `getattr`) et tout accès aux attributs *dunder* (`__subclasses__`, `__globals__`). Les imports inoffensifs (`pandas`, `plotly`, `numpy`) sont retirés car `df.copy()`, `pd`, `px`, `go`, `np` et `make_subplots` sont injectés directement dans un espace de noms restreint avec une liste blanche de `__builtins__`. L'exécution vérifie également que chaque figure produite est une `go.Figure` non vide. Cette isolation pédagogique protège contre les hallucinations destructrices et les injections simples, sans se substituer à un conteneur/sous-processus à timeout strict pour un déploiement multi-utilisateurs.
5. **Boucle de réparation bornée et export HTML multi-figures (`pipeline`, `exporter_dashboard`)** : si `executer_isole` renvoie une erreur, le code fautif et le message d'exception exact sont réinjectés au LLM jusqu'à **3 essais au maximum**, chaque tentative étant consignée dans `journal`. Les figures validées sont regroupées dans un **seul fichier HTML autonome** responsive (grille CSS + Plotly JS embarqué une seule fois pour rester consultable hors ligne) et affichées dans l'interface Streamlit (`src/app.py`).

### 2. Approche classique ou générée par LLM

| Critère | Dashboard classique (écrit à la main) | Pipeline généré par LLM |
| --- | --- | --- |
| **Usage optimal** | Tableaux de bord récurrents de production, KPI réglementaires, suivi quotidien à forte exigence de reproductibilité | Exploration ad hoc en langage naturel, prototypage rapide sur questions imprévues d'un analyste ou d'un chercheur |
| **Fiabilité & reproductibilité** | Déterministe (100 % reproductible, tests unitaires simples) | Non déterministe ; nécessite validation JSON, exécution isolée, boucle de réparation et validation humaine |
| **Coût & latence** | Coût initial de développement élevé, latence d'exécution quasi nulle (< 1 s) | Latence d'inférence élevée (en local sur CPU : 30–120 s par dashboard) ou coût API par token |
| **Risques visuels** | Contrôle complet des échelles, palettes et agrégations | Risque de graphique trompeur (axe linéaire écrasant les petites planètes, mélange `Mass` et `M-R relationship` sans filtre `pl_bmassprov`) |

Notre pipeline est donc pertinent pour **l'exploration interactive** d'un catalogue scientifique riche comme le *NASA Exoplanet Archive*, mais doit céder la place à un code versionné écrit à la main dès qu'un indicateur devient critique, récurrent ou soumis à audit.

### 3. Une limite observée et sa correction (DataViz)

**Limite observée :** deux défaillances concrètes sont apparues lors des tests sur le catalogue d'exoplanètes avec `qwen3:8b` local :
1. Sur un nuage de points utilisant `size='pl_bmasse'`, le LLM omet parfois de filtrer les valeurs manquantes (`NaN`), ce qui déclenche une erreur d'exécution Plotly (`ValueError` sur la colonne `size`) ou génère un graphique tronqué ; de plus, un résumé initial trop verbeux (5 844 caractères) saturait la fenêtre par défaut de 4 096 tokens d'Ollama.
2. En mode réflexion par défaut, `qwen3:8b` consommait le budget `max_tokens` dans un bloc interne invisible (`reasoning`) et renvoyait parfois un `content` vide.

**Corrections apportées :** (i) la boucle de réparation (scénario S4) réinjecte le code et l'erreur exacte au LLM qui ajoute `.dropna(subset=[...])` et des filtres `> 0` avant les axes logarithmiques ; (ii) `resumer()` a été compacté à ~3 100 caractères pour préserver la marge de contexte ; (iii) `src/llm.py` passe `extra_body={"reasoning_effort": "none"}` pour `qwen3` sous Ollama (divisant la latence par 4 tout en garantissant des réponses JSON/code complètes).

---

## Partie Agentic AI (1,5 page)

### 1. Schéma du graphe (`StateGraph`)

```mermaid
flowchart TD
    START([START]) --> MEM[resumer_historique<br/>résumé si > 8 messages]
    MEM --> R{routeur<br/>Pydantic : raisonnement + destination}
    R -->|documentation| DOC[documentation<br/>Agent RAG + MCP]
    R -->|analyse| ANA[analyse<br/>Agent ReAct + MCP]
    R -->|visualisation| VIZ[visualisation<br/>MCP resumer + pipeline Plotly]
    DOC --> END([END])
    ANA --> END
    VIZ -->|figures valides| VAL{valider<br/>interrupt humain}
    VIZ -->|échec après 3 essais| END
    VAL -->|ok| EXP[export<br/>Dashboard HTML]
    VAL -->|remarque| VIZ
    EXP --> END
```

L'état partagé `EtatAssistant` repose sur `messages: Annotated[list, add_messages]`, `resume_conversation`, `destination`, `raisonnement_routeur`, `recommandation`, `figures` (sérialisées en JSON pur pour une compatibilité totale avec `InMemorySaver`), `code`, `journal`, `remarque_humaine`, `dashboard` et `trace_outils`. Le graphe est compilé avec un checkpointer `InMemorySaver`, ce qui rend possibles à la fois la **mémoire court terme par `thread_id`**, la **compression de contexte long** (résumé automatique + `RemoveMessage` au-delà de 8 messages, en conservant les 4 plus récents) et la **reprise après `interrupt`** via `Command(resume=...)`.

### 2. Workflow ou agent, branche par branche

| Branche | Workflow ou agent | Justification |
| --- | --- | --- |
| **Documentation** | **Agent RAG** (`create_agent`, `recursion_limit=8`) | L'agent peut reformuler sa requête ou lancer plusieurs appels à `chercher_documentation` sur une question composite (ex. définition de `pl_bmassprov` + *Radius Valley*), puis synthétiser en citant `(fichier, page)` ou reconnaître honnêtement l'absence d'information dans le corpus. |
| **Analyse** | **Agent ReAct multi-outils** (`create_agent`, `recursion_limit=10`) | Les questions chiffrées combinent librement découverte du schéma (`resumer_dataset`), agrégations (`statistiques`) et filtrages conditionnels (`filtrer_et_compter`). Une boucle ReAct encadrée par un *system prompt* strict (« aucun chiffre sans calcul ») est indispensable car la séquence d'appels n'est pas connue à l'avance. |
| **Visualisation** | **Workflow déterministe** (avec boucle de réparation bornée + *human-in-the-loop*) | L'enchaînement `résumé MCP → recommandation JSON → génération de code → exécution isolée → réparation (≤ 3) → validation humaine (interrupt) → export` suit un ordre fixe et contrôlé. La boucle de réparation n'est pas un agent autonome mais un **workflow à boucle de rétroaction bornée** : elle ne choisit ni ses outils ni son critère d'arrêt. |

### 3. Intérêt d'exposer les outils par MCP

Tous les outils (`resumer_dataset`, `statistiques`, `filtrer_et_compter`, `chercher_documentation`) résident dans un serveur unique `src/mcp_server.py` (FastMCP, `mcp==1.30.0`), lancé en transport `stdio` par `MultiServerMCPClient` (`langchain-mcp-adapters==0.3.2`) — **aucun outil n'est défini dans le code de l'agent**. Cette séparation apporte trois bénéfices concrets :
1. **Découplage et réutilisabilité** : le même serveur d'accès au catalogue NASA et au corpus RAG peut être consommé par LangGraph, Claude Desktop, un IDE ou un autre client MCP sans dupliquer la logique métier.
2. **Contrats robustes et sûrs** : chaque outil possède une docstring détaillée (qui sert de prompt de sélection au LLM), des arguments bornés (`max_lignes ∈ [1, 15]`, `top_n ∈ [1, 30]`, `k ∈ [1, 6]`, listes fermées d'opérations et d'opérateurs) et renvoie des messages d'erreur lisibles plutôt que de lever des exceptions non gérées.
3. **Isolation des responsabilités** : le serveur MCP gère le chargement unique du dataset et l'accès à ChromaDB, tandis que le graphe se concentre sur l'orchestration, le routage et le contrôle humain.

### 4. Stratégie de découpage du corpus (RAG)

Le corpus totalise **68 pages** (un dictionnaire bilingue FR/EN des 24 colonnes issu de la documentation officielle NASA + trois publications scientifiques arXiv : Akeson et al. 2013, Fulton et al. 2017, Christiansen et al. 2025), indexées en **324 morceaux** dans ChromaDB (`chroma_db/`).
- **Taille et recouvrement (`TAILLE = 900`, `RECOUVREMENT = 180` caractères, soit 20 %)** : 900 caractères (~140 mots) englobent un paragraphe scientifique ou une définition complète de colonne avec son unité physique, sans diluer le vecteur d'embedding ; 180 caractères de recouvrement et une coupe préférentielle sur les fins de paragraphe/phrase évitent de scinder une définition ou une formule entre deux morceaux.
- **Métadonnées conservées** : `source` (nom exact du fichier), `page` (numéro de page réel extrait de `pypdf` ou des marqueurs `=== PAGE N ===`) et `chunk_index`, garantissant des citations traçables `(fichier, page)`.
- **Embeddings et recherche hybride** : embeddings locaux `ONNXMiniLM_L6_V2` (similarité cosinus) enrichis d'un glossaire bilingue astronomie FR→EN et d'un bonus/rappel lexical pour les identifiants techniques à underscore (`pl_bmassprov`, `pl_eqt`, `pscomppars`).

### 5. Une limite observée et sa correction (Agentic AI)

**Limite observée :** lors des tests d'intégration du serveur MCP `stdio` sous Windows, deux problèmes majeurs sont apparus : (1) l'import de PyTorch (`sentence-transformers`) à l'intérieur d'un appel d'outil `FastMCP` provoquait un blocage (*deadlock*) du sous-processus `stdio`, tandis que le démarrage du serveur était ralenti par un import Plotly inutile ; (2) la recherche purement vectorielle sous-pondérait les noms de colonnes techniques en *snake_case* (`pl_bmassprov`), renvoyant des pages d'articles généraux avant la définition exacte du dictionnaire.

**Corrections apportées :** (1) remplacement de l'inférence PyTorch dans `src/rag.py` par le backend local `ONNXMiniLM_L6_V2` (ONNX Runtime, sans import PyTorch, avec redirection `stdout → stderr` pour ne jamais corrompre le canal JSON-RPC de MCP `stdio`), suppression de l'import Plotly au démarrage de `src/mcp_server.py` et transmission explicite de l'environnement (`env`) dans `CLIENT_MCP` : le temps d'exécution MCP de `chercher_documentation` est tombé à **~1–5 secondes** ; (2) ajout d'un rappel hybride (cosinus + bonus lexical sur les identifiants techniques), faisant remonter la définition exacte de `pl_bmassprov` (`01_dictionnaire_nasa_exoplanets.txt`, page 3) en première position avec un score de `1.0`.
