# Rapport de projet — Analyste de données augmenté (*Exoplanet Studio*)

**Étudiant :** ANTON NELCON Steve · **Formation :** Master 2 I2A (Université Paris 8)  
**Domaine :** Astronomie — Catalogue des exoplanètes confirmées (*NASA Exoplanet Archive*, table `pscomppars`)  
**Dépôt GitHub :** [github.com/an-Steve/Exoplanet-Studio](https://github.com/an-Steve/Exoplanet-Studio)  
**Sources :** [Table `PSCompPars` (NASA)](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=PSCompPars) · [`data/exoplanets.csv`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/data/exoplanets.csv) · [Fiche de choix des données](fiche_choix_donnees.md)

---

## Vue d'ensemble de la plateforme

**Exoplanet Studio** associe un assistant conversationnel agentique (LangGraph + serveur MCP `stdio` + RAG ChromaDB), un pipeline de datavisualisation autonome (Plotly en exécution isolée avec boucle de réparation) et un explorateur visuel interactif WebGL sur les **6 473 exoplanètes confirmées** du catalogue NASA `pscomppars`.

![Accueil Exoplanet Studio](docs/images/home-overview.png)

---

## Partie Agentic DataViz

### 1. Le pipeline de visualisation ([`src/viz_pipeline.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/viz_pipeline.py))

Le pipeline de visualisation est implémenté comme un module **autonome**, appelable directement hors du graphe LangGraph via `figures, journal = pipeline(df, demande)`. Il s'appuie sur le catalogue `pscomppars` du *NASA Exoplanet Archive* (**6 473 lignes**, **17 colonnes numériques**, **7 colonnes catégorielles**, licence ouverte NASA) et s'articule en cinq étapes bornées :

1. **Résumé adapté à la fenêtre de contexte (`resumer(df, max_lignes=5)`)** : le fichier CSV complet (1,46 Mo, soit > 300 000 tokens) dépasserait la fenêtre de contexte d'un LLM local (4 096 tokens par défaut sur Ollama). La fonction produit un résumé compact d'environ **3 128 caractères (~850 tokens)** contenant : dimensions exactes, liste exhaustive des noms de colonnes, type et taux de valeurs manquantes, statistiques descriptives (`min`, médiane, moyenne, `max`), top 4 des modalités catégorielles et un échantillon aléatoire reproductible (`random_state=42`) de 5 lignes.
2. **Recommandation JSON avec raisonnement *chain-of-thought* (`recommander`)** : une sortie structurée Pydantic (`Recommandation`) est forcée via [`src/sortie.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/sortie.py) (`structurer()` avec repli JSON et jusqu'à 3 essais). Le champ `raisonnement` est placé **avant** la liste `graphiques` (`type`, `x`, `y`, `couleur`, `titre`, `justification`). En génération autorégressive, ce positionnement contraint le modèle à analyser la question, vérifier les types de colonnes et anticiper les échelles logarithmiques avant de fixer les paramètres des figures.
3. **Génération et extraction du code Plotly (`generer_code`, `extraire_code`)** : le prompt reçoit exclusivement le résumé, la recommandation JSON, la demande (et le cas échéant la remarque humaine ou l'erreur précédente), jamais les données brutes. Le code doit produire une liste `figures = [...]` avec `template='plotly_white'`, gestion explicite des `NaN`, échelles log filtrées (`> 0`) et titres/unités physiques ($R_\oplus$, $M_\oplus$, jours, K, pc). `extraire_code` nettoie d'éventuelles balises de raisonnement et extrait le bloc ```` ```python ... ``` ```` avec un repli heuristique.
4. **Exécution isolée (`executer_isole`)** : avant toute exécution, une double vérification (motifs `INTERDITS` + analyse syntaxique `ast.parse`) rejette les imports système (`os`, `sys`, `subprocess`, `socket`, `requests`, `pathlib`…), les appels dangereux (`open`, `eval`, `exec`, `__import__`, `getattr`) et tout accès aux attributs *dunder* (`__subclasses__`, `__globals__`). Les objets `df.copy()`, `pd`, `px`, `go`, `np` et `make_subplots` sont injectés dans un espace de noms restreint avec une liste blanche de `__builtins__`.
5. **Boucle de réparation bornée et export HTML multi-figures (`pipeline`, `exporter_dashboard`)** : si `executer_isole` renvoie une erreur, le code fautif et le message d'exception exact sont réinjectés au LLM jusqu'à **3 essais au maximum**, chaque tentative étant consignée dans `journal`. Les figures validées sont regroupées dans un **seul fichier HTML autonome** responsive et affichées dans l'interface Streamlit ([`src/app.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/app.py)).

![Dashboard IA généré dans l'Explorateur visuel](docs/images/explorer-dashboard-ai.png)

![Diagrammes physiques WebGL](docs/images/explorer-physics.png)

### 2. Approche classique ou générée par LLM

| Critère | Dashboard classique (écrit à la main) | Pipeline généré par LLM |
| --- | --- | --- |
| **Usage optimal** | Tableaux de bord récurrents de production, KPI réglementaires, suivi quotidien à forte exigence de reproductibilité | Exploration ad hoc en langage naturel, prototypage rapide sur questions imprévues d'un analyste |
| **Fiabilité & reproductibilité** | Déterministe (100 % reproductible, tests unitaires simples) | Non déterministe ; nécessite validation JSON, exécution isolée, boucle de réparation et validation humaine |
| **Coût & latence** | Coût initial de développement élevé, latence d'exécution quasi nulle (< 1 s) | Latence d'inférence élevée (en local sur CPU : 30–120 s par dashboard) ou coût API par token |
| **Risques visuels** | Contrôle complet des échelles, palettes et agrégations | Risque de graphique trompeur (axe linéaire écrasant les petites planètes, mélange `Mass` et `M-R relationship` sans filtre `pl_bmassprov`) |

Notre pipeline est donc pertinent pour **l'exploration interactive** d'un catalogue scientifique riche comme le *NASA Exoplanet Archive*, mais doit céder la place à un code versionné écrit à la main dès qu'un indicateur devient critique, récurrent ou soumis à audit.

### 3. Une limite observée et sa correction (DataViz)

**Limite observée :** deux défaillances concrètes sont apparues lors des tests sur le catalogue d'exoplanètes avec `qwen3:8b` local :
1. Sur un nuage de points utilisant `size='pl_bmasse'`, le LLM omet parfois de filtrer les valeurs manquantes (`NaN`), ce qui déclenche une erreur d'exécution Plotly (`ValueError` sur `size`) ou génère un graphique tronqué ; de plus, un résumé initial trop verbeux (5 844 caractères) saturait la fenêtre par défaut de 4 096 tokens d'Ollama.
2. En mode réflexion par défaut, `qwen3:8b` consommait le budget `max_tokens` dans un bloc interne invisible (`reasoning`) et renvoyait parfois un `content` vide.

**Corrections apportées :** (i) la boucle de réparation (scénario S4) réinjecte le code et l'erreur exacte au LLM qui ajoute `.dropna(subset=[...])` et des filtres `> 0` avant les axes logarithmiques ; (ii) `resumer()` a été compacté à ~3 128 caractères pour préserver la marge de contexte ; (iii) [`src/llm.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/llm.py) passe `extra_body={"reasoning_effort": "none"}` pour `qwen3` sous Ollama (divisant la latence par 4 tout en garantissant des réponses JSON/code complètes) ; (iv) un sélecteur multi-modèles dans la barre latérale ([`src/app.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/app.py)) utilise `llama3.2:latest` par défaut pour des réponses rapides et permet de basculer à chaud vers `qwen3:8b`, `qwen2.5:1.5b`, `llama3.2:1b` ou `gemma4:e2b`.

---

## Partie Agentic AI

### 1. Schéma du graphe (`StateGraph` — [`src/graph.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/graph.py))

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

L'état partagé `EtatAssistant` repose sur `messages: Annotated[list, add_messages]`, `resume_conversation`, `destination`, `raisonnement_routeur`, `recommandation`, `figures` (sérialisées en JSON pur pour une compatibilité totale avec `InMemorySaver`), `code`, `journal`, `remarque_humaine`, `dashboard` et `trace_outils`. Le graphe est compilé avec un checkpointer `InMemorySaver`, rendant possibles la **mémoire court terme par `thread_id`**, la **compression de contexte long** (résumé automatique + `RemoveMessage` au-delà de 8 messages, en conservant les 4 plus récents) et la **reprise après `interrupt`** via `Command(resume=...)` dans [`src/ui_assistant.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/ui_assistant.py).

![Conversation complète de l'Assistant IA](docs/images/assistant-chat.png)

### 2. Workflow ou agent, branche par branche

| Branche | Workflow ou agent | Justification |
| --- | --- | --- |
| **Documentation** | **Agent RAG** (`create_agent`, `recursion_limit=8`) | L'agent peut reformuler sa requête ou lancer plusieurs appels à `chercher_documentation` sur une question composite (ex. définition de `pl_bmassprov` + *Radius Valley*), puis synthétiser en citant `(fichier, page)` ou reconnaître honnêtement l'absence d'information dans le corpus. |
| **Analyse** | **Agent ReAct multi-outils** (`create_agent`, `recursion_limit=10`) | Les questions chiffrées combinent librement découverte du schéma (`resumer_dataset`), agrégations (`statistiques`) et filtrages conditionnels (`filtrer_et_compter`). Une boucle ReAct encadrée par un *system prompt* strict (« aucun chiffre sans calcul ») est indispensable car la séquence d'appels n'est pas connue à l'avance. |
| **Visualisation** | **Workflow déterministe** (avec boucle de réparation bornée + *human-in-the-loop*) | L'enchaînement `résumé MCP → recommandation JSON → génération de code → exécution isolée → réparation (≤ 3) → validation humaine (interrupt) → export` suit un ordre fixe et contrôlé. La boucle de réparation n'est pas un agent autonome mais un **workflow à boucle de rétroaction bornée**. |

### 3. Intérêt d'exposer les outils par MCP ([`src/mcp_server.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/mcp_server.py))

Tous les outils (`resumer_dataset`, `statistiques`, `filtrer_et_compter`, `chercher_documentation`) résident dans un serveur unique `src/mcp_server.py` (`FastMCP`), lancé en transport `stdio` par `MultiServerMCPClient` — **aucun outil n'est défini dans le code de l'agent**. Cette séparation apporte trois bénéfices :
1. **Découplage et réutilisabilité** : le même serveur d'accès au catalogue NASA et au corpus RAG peut être consommé par LangGraph, Claude Desktop ou un IDE sans dupliquer la logique métier.
2. **Contrats robustes et sûrs** : chaque outil possède une docstring détaillée (prompt de sélection), des arguments bornés (`max_lignes ∈ [1, 15]`, `top_n ∈ [1, 30]`, `k ∈ [1, 6]`, listes fermées d'opérations et d'opérateurs) et renvoie des messages d'erreur lisibles plutôt que des exceptions.
3. **Isolation des responsabilités** : le serveur MCP gère le chargement unique du dataset et l'accès à ChromaDB, tandis que le graphe se concentre sur l'orchestration, le routage et le contrôle humain.

### 4. Stratégie de découpage du corpus (RAG — [`src/rag.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/rag.py))

Le corpus totalise **68 pages** (dictionnaire des 24 colonnes NASA + 3 publications scientifiques arXiv : Akeson et al. 2013, Fulton et al. 2017, Christiansen et al. 2025), indexées en **324 morceaux** dans ChromaDB (`chroma_db/`).
- **Taille et recouvrement (`TAILLE = 900`, `RECOUVREMENT = 180` caractères, soit 20 %)** : 900 caractères (~140 mots) englobent un paragraphe scientifique ou une définition complète de colonne avec son unité physique, sans diluer le vecteur d'embedding ; 180 caractères de recouvrement et une coupe préférentielle sur les fins de paragraphe/phrase évitent de scinder une définition entre deux morceaux.
- **Métadonnées conservées** : `source` (nom exact du fichier), `page` (numéro de page réel extrait de `pypdf` ou des marqueurs `=== PAGE N ===`) et `chunk_index`, garantissant des citations traçables `(fichier, page)`.
- **Embeddings et recherche hybride** : embeddings locaux `ONNXMiniLM_L6_V2` (similarité cosinus) enrichis d'un glossaire bilingue astronomie FR→EN et d'un rappel lexical pour les identifiants techniques en *snake_case* (`pl_bmassprov`, `pl_eqt`, `pscomppars`).

### 5. Une limite observée et sa correction (Agentic AI)

**Limite observée :** lors des tests d'intégration du serveur MCP `stdio` sous Windows, deux problèmes majeurs sont apparus : (1) l'import de PyTorch (`sentence-transformers`) à l'intérieur d'un appel d'outil `FastMCP` provoquait un blocage (*deadlock*) du sous-processus `stdio`, tandis que le démarrage était ralenti par un import Plotly inutile ; (2) la recherche purement vectorielle sous-pondérait les noms de colonnes techniques en *snake_case* (`pl_bmassprov`), renvoyant des pages d'articles généraux avant la définition exacte du dictionnaire.

**Corrections apportées :** (1) remplacement de l'inférence PyTorch dans `src/rag.py` par `ONNXMiniLM_L6_V2` (ONNX Runtime, avec redirection `stdout → stderr` pour préserver le canal JSON-RPC de MCP `stdio`), suppression de l'import Plotly au démarrage de `src/mcp_server.py` et transmission explicite de l'environnement (`env`) dans `CLIENT_MCP` ; (2) ajout d'un rappel hybride (cosinus + bonus lexical sur les identifiants techniques), faisant remonter la définition exacte de `pl_bmassprov` (`01_dictionnaire_nasa_exoplanets.txt`, page 3) en première position.

---

## Interface & Vérification ([`src/ui_about.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/ui_about.py) · [`tests/test_projet.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/tests/test_projet.py))

La page **Informations sur le dataset** intègre dynamiquement la vérification de conformité technique (`Données & Corpus — Conforme ✓`), des liens directs vers la table NASA `PSCompPars`, le CSV sur GitHub et le téléchargement local, ainsi qu'une suite de **18 tests unitaires déterministes** (`python tests/test_projet.py`, tous passés).

![Informations sur le dataset et conformité](docs/images/about-dataset.png)
