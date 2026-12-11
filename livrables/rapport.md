<img src="../docs/images/logo_paris8.svg" alt="Logo Université Paris 8" align="right" height="44" />

# Rapport de projet — Analyste de données augmenté (*Exoplanet Studio*)

| Information | Détail |
| :--- | :--- |
| **Étudiant & Formation** | **ANTON NELCON Steve** · Master 2 I2A — Université Paris 8 |
| **Cours** | *Agentic DataViz* & *Agentic AI* (Enseignant : Pr Mehdi Ammi) |
| **Domaine** | Astronomie — Catalogue des exoplanètes confirmées (*NASA Exoplanet Archive*, table `pscomppars`) |
| **Dépôt GitHub** | [github.com/an-Steve/Exoplanet-Studio](https://github.com/an-Steve/Exoplanet-Studio) |
| **Sources** | [Table `PSCompPars` (NASA)](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=PSCompPars) · [`data/exoplanets.csv`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/data/exoplanets.csv) · [Fiche de choix des données](fiche_choix_donnees.md) |

---

## Sommaire

1. [Cadre, Introduction et Objectifs du projet](#1-cadre-introduction-et-objectifs-du-projet)
2. [Données et Corpus documentaire utilisé](#2-données-et-corpus-documentaire-utilisé)
3. [Modèles IA configurés et stratégie multi-modèles](#3-modèles-ia-configurés-et-stratégie-multi-modèles)
4. [Guide complet de l'interface utilisateur (avec captures)](#4-guide-complet-de-linterface-utilisateur)
5. [Médiathèque Archives NASA & Galerie de photos liées](#5-médiathèque-archives-nasa--galerie-de-photos-liées)
6. [Partie Agentic DataViz — Pipeline autonome et sécurité](#6-partie-agentic-dataviz)
7. [Partie Agentic AI — Graphe LangGraph, MCP, RAG et Mémoire](#7-partie-agentic-ai)
8. [Code & Installation pas à pas (Windows)](#8-code--installation-pas-à-pas-windows)
9. [Tests déterministes et Vérification](#9-tests-déterministes-et-vérification)
10. [Impression personnelle](#10-impression-personnelle)
11. [Conclusion](#11-conclusion)
12. [Pistes d'amélioration](#12-pistes-damélioration)
13. [Annexe — Fiche de choix des données](#annexe--fiche-de-choix-des-données)

---

## 1. Cadre, Introduction et Objectifs du projet

### 1.1 Cadre du projet

Ce projet s'inscrit dans le cadre du **Master 2 I2A (Université Paris 8)** et fait l'objet d'une double évaluation (**Agentic DataViz** et **Agentic AI**). Il impose de concevoir un assistant analytique complet reposant sur un **serveur MCP unique (`stdio`)**, un **graphe LangGraph** avec routeur Pydantic, agent RAG, agent ReAct d'analyse, validation humaine (`interrupt`) et mémoire par `thread_id`, ainsi qu'un **pipeline de visualisation autonome** capable de générer, réparer et exporter un dashboard HTML multi-figures en exécution isolée.

### 1.2 Introduction

L'exploration de catalogues astrophysiques comme le *NASA Exoplanet Archive* (`pscomppars`, **6 473 exoplanètes confirmées** et **24 variables** physiques et observationnelles) combine trois besoins distincts : comprendre la signification physique des colonnes et les biais instrumentaux (*Transit*, *Vitesses Radiales*, *Microlentille*), calculer des statistiques exactes sur les données, et produire des visualisations scientifiques lisibles (échelles logarithmiques, unités physiques, gestion des valeurs manquantes). **Exoplanet Studio** unifie ces trois dimensions dans une plateforme interactive augmentée par IA.

### 1.3 Objectifs du projet

* **Fiabilité documentaire (RAG sourcé) :** répondre aux questions conceptuelles et méthodologiques en s'appuyant sur un corpus scientifique de **68 pages**, avec citations exactes `(fichier, page)` et refus honnête hors corpus.
* **Exactitude numérique (zéro hallucination) :** interdire tout chiffre inventé grâce à un agent ReAct contraint par *system prompt* d'utiliser exclusivement les outils MCP (`resumer_dataset`, `statistiques`, `filtrer_et_compter`).
* **Datavisualisation autonome et sûre :** concevoir un pipeline appelable seul (`pipeline(df, demande)`) produisant une recommandation JSON *chain-of-thought*, du code Plotly exécuté dans un espace restreint (AST + liste blanche), une boucle de réparation bornée à 3 essais et un contrôle humain avant export HTML.
* **Ergonomie et performance locale :** offrir une interface Streamlit multilingue (FR / EN / தமிழ்), sombre/clair (WCAG 2.1 $\ge 4{,}5:1$), dotée d'un **sélecteur multi-modèles Ollama** permettant de privilégier la rapidité (`llama3.2:latest`) ou la précision maximale (`qwen3:8b`).

---

## 2. Données et Corpus documentaire utilisé

### 2.1 Dataset tabulaire (`data/exoplanets.csv`)

* **Source officielle :** [NASA Exoplanet Archive — Table interactive `PSCompPars`](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=PSCompPars) · [API TAP CSV direct](https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,hostname,sy_snum,sy_pnum,discoverymethod,disc_year,disc_locale,disc_facility,pl_orbper,pl_orbsmax,pl_rade,pl_bmasse,pl_bmassprov,pl_orbeccen,pl_insol,pl_eqt,st_spectype,st_teff,st_rad,st_mass,st_met,st_logg,sy_dist,sy_vmag+from+pscomppars&format=csv) · [Fichier CSV GitHub](https://github.com/an-Steve/Exoplanet-Studio/blob/main/data/exoplanets.csv)
* **Dimensions & conformité :** **6 473 lignes** ($\ge 1\,000$), **17 colonnes numériques** ($\ge 3$), **7 colonnes catégorielles** ($\ge 2$), licence **NASA Open Data** (Domaine public).

### 2.2 Tableau des corpus utilisés (`data/corpus/` · 68 pages)

Le corpus complet est hébergé dans [`data/corpus/`](https://github.com/an-Steve/Exoplanet-Studio/tree/main/data/corpus) et indexé dans `chroma_db/` (324 morceaux).

| # | Fichier dans `data/corpus/` | Contenu & Rôle dans le RAG | Source officielle & Lien | Pages |
| --- | --- | --- | --- | --- |
| 1 | `01_dictionnaire_nasa_exoplanets.txt` | Dictionnaire bilingue FR/EN des 24 colonnes `pscomppars`, unités physiques et biais observationnels | [NASA API PS Columns](https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html) | 5 |
| 2 | `02_akeson_2013_nasa_exoplanet_archive.pdf` | Akeson et al. (2013) — *The NASA Exoplanet Archive: Data and Tools for Exoplanet Research* | [arXiv:1307.2944](https://arxiv.org/abs/1307.2944) | 23 |
| 3 | `03_fulton_2017_radius_gap.pdf` | Fulton et al. (2017) — *The California-Kepler Survey. III. A Gap in the Radius Distribution of Small Planets* (*Radius Valley*) | [arXiv:1703.10375](https://arxiv.org/abs/1703.10375) | 22 |
| 4 | `04_christiansen_2025_nasa_exoplanet_archive.pdf` | Christiansen et al. (2025) — *The NASA Exoplanet Archive and ExoFOP: Data, Tools, and Usage* | [arXiv:2506.03299](https://arxiv.org/abs/2506.03299) | 18 |
| **Total** | **4 documents** | **Couverture complète : schéma + astrophysique + méthodologie** | [`data/corpus/` (GitHub)](https://github.com/an-Steve/Exoplanet-Studio/tree/main/data/corpus) | **68** |

---

## 3. Modèles IA configurés et stratégie multi-modèles

Pour concilier **réactivité en exécution locale** et **précision sur les tâches complexes** (routage Pydantic, *tool-calling* MCP, génération de code Plotly), [`src/llm.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/llm.py) configure **Ollama** (`http://localhost:11434/v1`) par défaut sur **`llama3.2:latest`**, tout en exposant un sélecteur dynamique à chaud dans la barre latérale ([`src/app.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/app.py)) et dans l'en-tête de l'Assistant IA ([`src/ui_assistant.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/ui_assistant.py)).

| Modèle | Taille | Latence locale | Usage recommandé | Particularité technique |
| --- | --- | --- | --- | --- |
| **`llama3.2:latest`** *(défaut)* | 2,0 GB (3B) | Rapide (2–3× plus rapide que 8B) | Usage courant, questions RAG & analyse | Bon compromis vitesse / *tool-calling* MCP |
| **`qwen2.5:1.5b`** | 986 MB (1.5B) | Ultra-rapide | Démonstrations rapides sur CPU | Repli RAG garanti activé dans `graph.py` |
| **`llama3.2:1b`** | 1,3 GB (1B) | Ultra-rapide | Questions simples et tests rapides | Latence minimale en local |
| **`gemma4:e2b`** | 4,6 GB | Moyenne | Synthèse documentaire | Modèle polyvalent |
| **`qwen3:8b`** | 5,2 GB (8B) | Plus lente | Génération Plotly complexe & JSON strict | `extra_body={"reasoning_effort": "none"}` pour éviter le blocage CPU |
| **API OpenAI-compatible** | Cloud | Quasi instantanée (1–3 s) | Démonstration haute performance | Configurable via `.env` (`LLM_BASE_URL`, `LLM_API_KEY`) |

> **Changement à chaud :** chaque clic sur un modèle met à jour `os.environ["LLM_MODEL"]`, vide le cache `@st.cache_resource` du graphe (`_get_compiled_graph.clear()`) et recharge le `StateGraph` sans redémarrer Streamlit.

---

## 4. Guide complet de l'interface utilisateur

### 4.1 Barre latérale, préférences (langues FR/EN/தமிழ், mode sombre/clair) et personnalisation (`src/app.py`, `src/theme.py`, `src/i18n.py`)

* **Préférences de langues (Français / Anglais / Tamoul) :** bascule instantanée entre **FR**, **EN** et **தமிழ்** sur **470 clés** traduites dynamiquement dans l'interface, les libellés de graphiques et les prompts envoyés au LLM (`?lang=fr`, `?lang=en`, `?lang=ta`).
* **Mode sombre et mode clair :** l'interface propose un **mode sombre cosmique** par défaut (visible ci-dessous sur l'*Accueil* et l'*Assistant IA*) ainsi qu'un **mode clair** haute lisibilité activable d'un clic dans la barre latérale (ou via `?theme=light`), tous deux conformes aux exigences de contraste **WCAG 2.1 ($\ge 4{,}5:1$)**.
* **Sélecteur multi-modèles IA :** menu déroulant dans la barre latérale + bouton cliquable `Modèle : <actif>` dans l'Assistant IA.
* **Infos personnelles & changement de skin / avatar :** carte profil en bas de la barre latérale avec bouton **`+`** ouvrant un sélecteur de **9 skins/avatars cosmiques** (persistance `localStorage`, navigation clavier et tactile 44 px).
* **Livrables en pied de page :** 4 boutons de téléchargement direct sur chaque page (`Fiche de choix (PDF)`, `Fiche de choix (MD)`, `Rapport (PDF)`, `Rapport (MD)`).

### 4.2 Tableau récapitulatif des écrans de l'interface (captures & fonctionnalités)

| Capture | Page / Onglet | Ce que montre l'interface |
| --- | --- | --- |
| ![Accueil](../docs/images/home-overview.png) | **Accueil** (`src/ui_home.py`) | Tableau de bord d'introduction en mode sombre : KPI du catalogue (`6 473` exoplanètes, `24` variables), accès rapides vers l'Assistant, l'Explorateur et le Dataset. |
| ![Assistant Accueil](../docs/images/assistant-home.png) | **Assistant IA — Accueil** (`src/ui_assistant.py`) | Badge `LangGraph · MCP · RAG`, sélecteur cliquable `Modèle : ...` (Ollama par défaut), `thread_id`, *Nouvelle conversation*, *Historique* et suggestions. |
| ![Assistant Chat](../docs/images/assistant-chat.png) | **Assistant IA — Conversation** (`src/ui_assistant.py`) | Réponse complète en 5 blocs : phrases sourcées, image, schémas `Mermaid`/`Chart.js`, sources `[1]`/`[2]`, 3 relances et barre d'actions (*Écouter*, *Copier*, *PDF*, *Feedback*). |
| ![Wizard](../docs/images/explorer-wizard.png) | **Explorateur — Wizard IA** (`src/ui_explorer.py`) | Assistant de choix guidé permettant de sélectionner ou décrire l'un des **12 types de graphiques WebGL** avec aperçus SVG. |
| ![Dashboard IA](../docs/images/explorer-dashboard-ai.png) | **Explorateur — Dashboard IA** (`src/explorer_ai_engine.py`) | Carte **lavande** « Récap de votre demande », analyse en 3 lignes (*Lecture du graphique*), badges de compatibilité et export PNG/SVG/HTML autonome. |
| ![Vue d'ensemble](../docs/images/explorer-overview.png) | **Explorateur — Vue d'ensemble** (`src/ui_explorer.py`) | Distributions principales des exoplanètes filtrées en temps réel via les contrôles latéraux (méthode, année, rayon, clipping P99). |
| ![Diagrammes physiques](../docs/images/explorer-physics.png) | **Explorateur — Diagrammes physiques** (`src/ui_explorer.py`) | Nuages de points WebGL masse-rayon, période orbitale et mise en évidence des bandes du fossé de Fulton (*Radius Valley*). |
| ![Étoiles](../docs/images/explorer-stars.png) | **Explorateur — Étoiles & Habitabilité** (`src/ui_explorer.py`) | Relations température stellaire ($T_\text{eff}$), insolation ($S_\oplus$) et zone habitable des systèmes hôtes. |
| ![Tableur](../docs/images/explorer-table.png) | **Explorateur — Tableur** (`src/ui_explorer.py`) | Tableur interactif filtré avec recherche par colonne, tri et export CSV direct. |
| ![Dataset](../docs/images/about-dataset.png) | **Informations sur le dataset** (`src/ui_about.py`) | KPI dynamiques, section **Conformité technique** avec liens GitHub/NASA/CSV, capture HD du CSV, dictionnaire des 24 variables et cache Parquet. |
| ![Mode clair](../docs/images/ui-light-mode.png) | **Mode clair** (`?theme=light`) | Thème clair haute lisibilité conforme **WCAG 2.1** ($\ge 4{,}5:1$), activable d'un clic depuis la barre latérale. |
| ![Langue anglaise](../docs/images/ui-lang-en.png) | **Interface en anglais (EN)** (`?lang=en`) | Traduction dynamique complète de l'interface, des libellés et des métriques (470 clés i18n). |
| ![Langue tamoule](../docs/images/ui-lang-ta.png) | **Interface en tamoul (தமிழ்)** (`?lang=ta`) | Bascule instantanée en tamoul sur l'ensemble de la navigation, des KPI et des boutons d'action. |

### 4.3 Anatomie d'une réponse de l'Assistant IA (5 blocs structurés)

Lorsqu'on pose une question à l'Assistant IA (par exemple : *« Qu'est-ce que le fossé des rayons et combien d'exoplanètes ont un rayon inférieur à 2 R⊕ ? »*), la réponse est générée et mise en page automatiquement en **5 blocs complémentaires** :

1. **Phrases d'explication factuelles :** réponse claire dans la langue choisie avec chiffres clés en **gras** et unités physiques.
   * *Exemple de phrase générée :* « Le catalogue `pscomppars` recense **1 842 exoplanètes** ayant un rayon inférieur à **2 R⊕**, et le **fossé des rayons de Fulton** (*Radius Valley*) se situe entre **1,5 et 2,0 R⊕** [1][2]. »
2. **Image illustrée :** image astronomique pertinente sourcée (NASA / Wikimedia Commons) ou générée avec badge explicite.
   * *Exemple d'image affichée :* ![Satellite TESS — Chasseur d'exoplanètes en transit](assets/archives/d035ebeaf1d6.jpg)
3. **Schémas et diagrammes :** 1 à 3 visuels (`Mermaid`, `Chart.js`, schémas JSON) avec légende, description et export **PNG / SVG**.
   * *Exemple de diagramme / courbe généré dans la réponse :* répartition des exoplanètes par méthode de détection (Transit, Vitesses Radiales, Microlentille) ou diagramme de flux `Mermaid` expliquant le mécanisme de photo-évaporation.
4. **Sources et liens cliquables :** références numérotées `[1]`, `[2]`… pointant vers `(fichier, page)` ou les portails officiels NASA/ESA.
   * *Exemple de sources :* `[1] 03_fulton_2017_radius_gap.pdf (p. 1–3)` · `[2] NASA Exoplanet Archive (table pscomppars)`
5. **« Pour aller plus loin » & Barre d'actions :**
   * **3 questions suggérées cliquables** générées selon le contexte (ex. *« Pourquoi le Transit détecte-t-il surtout des planètes proches de leur étoile ? »*, *« Quelle est la masse médiane des super-Terres ? »*, *« Tracer la distribution des rayons en échelle log »*).
   * **Barre d'actions** sous le message : *Écouter / Arrêter*, *Copier*, *Partager*, *Régénérer*, *Export PDF*, *Feedback*, ainsi que la **validation humaine (`interrupt`)** avant export HTML des dashboards Plotly.

---

## 5. Médiathèque Archives NASA & Galerie de photos liées (`src/ui_archives.py`)

La section **Archives NASA** intègre une médiathèque scientifique complète permettant de rechercher dans l'API officielle *NASA Image and Video Library*, d'importer des visuels ($\le 10$ Mo) avec déduplication **SHA-256**, génération de miniatures **WebP**, filtrage par tags et édition des métadonnées (`assets/archives/metadata.json`).

![Médiathèque Archives NASA dans l'interface](docs/images/archives-nasa.png)

### Tableau des photos archivées (miniatures) & liens sources

| Miniature | Titre & Description | Crédit & Lien source |
| --- | --- | --- |
| ![TESS](assets/archives/d035ebeaf1d6.jpg) | **Satellite TESS** — Chasseur d'exoplanètes en transit autour d'étoiles proches | NASA / GSFC · [Source](https://en.wikipedia.org/wiki/Transiting_Exoplanet_Survey_Satellite) |
| ![Piliers](assets/archives/4f4eda3cfff1.jpg) | **Piliers de la Création (`PIA03096`)** — Nébuleuse de l'Aigle en infrarouge (Spitzer) | NASA / JPL-Caltech · [Source NASA](https://images.nasa.gov/details/PIA03096) |
| ![Saturne](assets/archives/e05c35082362.png) | **Saturne et ses anneaux (Cassini)** — Observation couleur haute résolution | NASA / JPL-Caltech / SSI · [Source](https://en.wikipedia.org/wiki/Saturn) |
| ![Andromède](assets/archives/91f656abdd88.jpg) | **Galaxie d'Andromède (M31)** — Galaxie spirale voisine à 2,5 M a.l. | NASA / Wikimedia · [Source](https://en.wikipedia.org/wiki/Andromeda_Galaxy) |

### Exemples de diagrammes et courbes scientifiques associés

![Diagrammes physiques WebGL — Masse, rayon, période et bandes de Fulton](docs/images/explorer-physics.png)

![Étoiles hôtes & Zone habitable — Courbes et distributions](docs/images/explorer-stars.png)

---

## 6. Partie Agentic DataViz

> **Définition — Agentic DataViz :** l'**Agentic DataViz** désigne l'utilisation de modèles de langage (LLM) pour automatiser de bout en bout le passage de données brutes à des visualisations scientifiques interactives et fiables. Plutôt que de demander directement un graphique à l'aveugle, le système résume les données pour la fenêtre de contexte, raisonne pas à pas (*chain-of-thought*) sur les variables et échelles appropriées, génère du code Plotly, l'exécute dans un environnement isolé et s'auto-corrige en boucle bornée avant l'export HTML.

| Axe | Agentic DataViz (Cours 1) | Agentic AI (Cours 2) |
| --- | --- | --- |
| **Objectif principal** | Produire automatiquement des graphiques et un dashboard HTML multi-figures pertinents et lisibles | Orchestrer des agents, outils MCP, recherche documentaire (RAG), mémoire et validation humaine |
| **Composants évalués** | Résumé dataset, CoT JSON, code Plotly isolé, boucle de réparation (≤ 3), dashboard HTML, Streamlit | Serveur MCP `stdio`, RAG sourcé, `StateGraph` + routeur Pydantic, agent ReAct, `interrupt` HITL, mémoire `thread_id` |
| **Fichiers clés** | `src/viz_pipeline.py`, `src/ui_explorer.py`, `src/app.py` | `src/graph.py`, `src/mcp_server.py`, `src/rag.py`, `src/ui_assistant.py` |

### 6.1 Le pipeline de visualisation autonome ([`src/viz_pipeline.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/viz_pipeline.py))

Appelable directement hors du graphe via `figures, journal = pipeline(df, demande)`, le pipeline suit cinq étapes bornées :

```mermaid
flowchart LR
    A[resumer df<br/>3 128 car. max] --> B[recommander<br/>JSON Pydantic + CoT]
    B --> C[generer_code<br/>Plotly sans données brutes]
    C --> D[extraire_code<br/>nettoyage balises]
    D --> E{executer_isole<br/>AST + builtins restreints}
    E -->|erreur, essai < 3| F[Réparation<br/>code + erreur → LLM]
    F --> D
    E -->|succès| G[exporter_dashboard<br/>HTML multi-figures]
```

1. **Résumé compact (`resumer`) :** 3 128 caractères (~850 tokens), incluant dimensions, types, % NA, `min/med/moy/max`, top 4 modalités et 5 lignes aléatoires reproductibles (`random_state=42`).
2. **Recommandation JSON + CoT (`recommander`) :** modèle Pydantic `Recommandation` où `raisonnement` précède `graphiques`, forçant l'analyse des échelles (lin/log) et des colonnes avant le choix des figures.
3. **Génération & extraction (`generer_code`, `extraire_code`) :** reçoit uniquement le résumé et la recommandation JSON ; nettoie les balises `<think>` et extrait le bloc Python.
4. **Exécution isolée (`executer_isole`) :** double filtre (`INTERDITS` + `ast.parse`) bloquant `os`, `sys`, `subprocess`, `open()`, `eval()`, `exec()`, `__import__` et attributs *dunder* ; espace restreint avec `df.copy()`, `pd`, `px`, `go`, `np`, `make_subplots`.
5. **Boucle de réparation bornée & Export (`pipeline`, `exporter_dashboard`) :** 3 essais maximum consignés dans `journal`, puis export dans un seul fichier HTML autonome.

### 6.2 Approche classique ou générée par LLM

| Critère | Dashboard classique (écrit à la main) | Pipeline généré par LLM |
| --- | --- | --- |
| **Usage optimal** | Tableaux de bord récurrents de production, KPI réglementaires | Exploration ad hoc en langage naturel sur questions imprévues |
| **Fiabilité & reproductibilité** | Déterministe (100 % reproductible) | Non déterministe ; nécessite JSON validé, isolation, réparation et HITL |
| **Coût & latence** | Développement initial élevé, exécution < 1 s | Latence d'inférence locale (atténuée par `llama3.2:latest`) ou coût API |
| **Risques visuels** | Contrôle complet des échelles et palettes | Risque d'axe linéaire trompeur ou de mélange `Mass` / `M-R relationship` |

### 6.3 Limite observée et correction (DataViz)

* **Limite :** sur `size='pl_bmasse'`, le LLM omettait parfois `.dropna()` (provoquant une `ValueError` Plotly) et `qwen3:8b` consommait le budget `max_tokens` en réflexion interne.
* **Correction :** réinjection code + erreur exacte dans la boucle de réparation (≤ 3 essais), compactage de `resumer()` à 3 128 caractères, `reasoning_effort="none"` pour `qwen3`, et modèle par défaut `llama3.2:latest`.

---

## 7. Partie Agentic AI

> **Définition — Agentic AI :** l'**Agentic AI** désigne la conception de systèmes capables de **planifier, choisir des outils, raisonner sur des sources externes et interagir avec un humain** au sein d'une architecture orchestrée (`StateGraph`). Contrairement à un simple appel de prompt, un système agentique maintient un état persistant (`thread_id`), route dynamiquement les demandes vers des branches spécialisées (agent RAG, agent ReAct ou workflow déterministe), délègue ses actions à des outils normalisés via le protocole **MCP** et soumet les actions critiques à une validation humaine (*human-in-the-loop*).

### 7.1 Schéma du graphe (`StateGraph` — [`src/graph.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/graph.py))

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

L'état partagé `EtatAssistant` gère `messages` (`add_messages`), `resume_conversation`, `destination`, `raisonnement_routeur`, `recommandation`, `figures` (JSON pur), `code`, `journal`, `remarque_humaine`, `dashboard` et `trace_outils`. Le checkpointer `InMemorySaver` assure la **mémoire court terme par `thread_id`**, la **compression de contexte long** (`SEUIL_MEMOIRE = 8`, conservation des 4 derniers messages via `RemoveMessage`) et la **reprise après `interrupt`** via `Command(resume=...)`.

### 7.2 Workflow ou agent, branche par branche

| Branche | Workflow ou agent | Justification |
| --- | --- | --- |
| **Documentation** | **Agent RAG** (`create_agent`, `recursion_limit=8`) | Peut reformuler ou enchaîner des appels à `chercher_documentation` puis synthétiser avec citations `(fichier, page)`. |
| **Analyse** | **Agent ReAct multi-outils** (`create_agent`, `recursion_limit=10`) | Combine librement `resumer_dataset`, `statistiques` et `filtrer_et_compter` sous contrainte stricte (« aucun chiffre sans calcul »). |
| **Visualisation** | **Workflow déterministe** (boucle bornée + *human-in-the-loop*) | Enchaînement fixe et contrôlé jusqu'à l'`interrupt` humain avant export HTML. |

### 7.3 Intérêt d'exposer les outils par MCP ([`src/mcp_server.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/mcp_server.py))

Tous les outils (`resumer_dataset`, `statistiques`, `filtrer_et_compter`, `chercher_documentation`) sont servis par un unique serveur `FastMCP` en `stdio` via `MultiServerMCPClient` (**aucun outil dans le code de l'agent**). Cela garantit le **découplage**, des **contrats bornés avec erreurs lisibles** et l'**isolation des responsabilités**.

### 7.4 Stratégie de découpage du corpus (RAG — [`src/rag.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/src/rag.py))

Les **68 pages** du corpus sont découpées en **324 morceaux** (`TAILLE = 900`, `RECOUVREMENT = 180` caractères, soit 20 %) avec coupe sur les frontières naturelles, conservation des métadonnées `(source, page, chunk_index)`, embeddings locaux `ONNXMiniLM_L6_V2` et **rappel hybride lexical** pour les identifiants *snake_case* (`pl_bmassprov`, `pl_eqt`, `pscomppars`).

### 7.5 Limite observée et correction (Agentic AI)

* **Limite :** blocage (*deadlock*) de PyTorch dans le sous-processus MCP `stdio` sous Windows et sous-pondération des noms de colonnes techniques en recherche purement vectorielle.
* **Correction :** passage à `ONNXMiniLM_L6_V2` (ONNX Runtime, redirection `stdout → stderr`), suppression de l'import Plotly au démarrage du serveur MCP, et ajout du bonus lexical hybride.

---

## 8. Code & Installation pas à pas (Windows)

### Installation pas à pas (Windows)

```powershell
# 1 Cloner le dépôt
git clone https://github.com/anSteve/Exoplanet-Studio.git
cd Exoplanet-Studio

# 2 Créer lenvironnement virtuel
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3 Installer les dépendances
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4 Configurer le LLM (ex. Ollama)
Copy-Item .env.example .env
# Modifier .env  LLM_BASE_URL, LLM_MODEL, etc.

# 5 Lancer les tests (tout doit passer)
python tests\test_projet.py

# 6 Démarrer lapplication
streamlit run src\app.py
```

Ouvrez votre navigateur sur `http://localhost:8509` (ou le port affiché). Le thème sombre est activé par défaut; utilisez le sélecteur davatars en hautàdroite pour passer au clair.

### Commandes utiles complémentaires

```powershell
# Vérifier l'installation et la connexion au LLM
python src\check_setup.py

# Ré-indexer le corpus documentaire (68 pages -> chroma_db/)
python src\rag.py

# Générer les traces des 5 scénarios de démonstration (S1 à S5)
python scenarios\run_scenarios.py
```

### Structure du dépôt (`Exoplanet-Studio/`)

```text
Exoplanet-Studio/
├── README.md                   Documentation principale du projet
├── requirements.txt            Dépendances Python
├── app.py / agent.py / viz.py  Points d'entrée racine (Streamlit, Agent, Tool Dashboard)
├── mcp_exoplanet_server.py     Serveur MCP racine (4 tools retournant str)
├── notebooks/
│   └── 01_exploration_ANTONNELCON_Steve.ipynb  Notebook complet (exploration, MCP, agent, bonus)
├── assets/                     Schéma architecture.png & dashboard.html
├── src/                        Cœur applicatif (app, graph, mcp_server, rag, viz_pipeline, llm, UI)
├── data/                       exoplanets.csv (6 473 × 24), SOURCE.md, corpus/ (68 pages)
├── chroma_db/                  Base vectorielle ChromaDB pré-indexée
├── scenarios/                  README.md & run_scenarios.py (S1–S5)
├── tests/                      test_projet.py (18 tests déterministes)
├── docs/                       Cahier des charges, architecture, captures UI
└── livrables/                  Fiches, rapport (MD/PDF) et questions d'oral (PDF)
```

### Notebook d'exploration (`notebooks/01_exploration_ANTONNELCON_Steve.ipynb`)

Le notebook [`notebooks/01_exploration_ANTONNELCON_Steve.ipynb`](../notebooks/01_exploration_ANTONNELCON_Steve.ipynb) (déjà exécuté de haut en bas sans erreur avec toutes ses sorties conservées) regroupe les 10 sections du cahier des charges ainsi qu'une **Partie Bonus** (questions multimodales avec génération d'images, comparaison des modèles LLM et schéma d'architecture) : contexte et questions métier, source (`data/SOURCE.md`), chargement et nettoyage de `data/exoplanets.csv`, 3 graphiques exploratoires Plotly commentés, tests directs des 4 tools MCP (`mcp_exoplanet_server.py`), tests des 3 questions de l'agent (`agent.py` / `run_agent` avec `thread_id="test"`), génération du dashboard (`viz.py` -> `assets/dashboard.html`), limites, conclusion et bannière finale.

> **Important (choix du kernel dans l'éditeur) :** si vous relancez `notebooks/01_exploration_ANTONNELCON_Steve.ipynb` dans VS Code ou Jupyter, sélectionnez bien le kernel **`.venv\Scripts\python.exe`** en haut à droite (et non le Python global) afin de disposer de `chromadb`, `mcp`, `langgraph` et `plotly` — sinon la recherche documentaire renverra `No module named 'chromadb'`. Assurez-vous également qu'Ollama (`llama3.2`) est démarré en local.

```powershell
# Exécuter le notebook de haut en bas depuis le terminal (avec Ollama actif)
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks\01_exploration_ANTONNELCON_Steve.ipynb
```

---

## 9. Tests déterministes et Vérification

La suite [`tests/test_projet.py`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/tests/test_projet.py) valide **18 tests unitaires déterministes** (sans appel LLM, exécutables hors ligne en ~25 s) couvrant l'intégralité des briques critiques :

| Pilier testé | Fonctions / Vérifications concrètes | Exemples d'assertions vérifiées |
| --- | --- | --- |
| **1. Données & Corpus** | `test_dataset_exigences`, `test_corpus_et_decoupage` | `len(df) == 6473` ($\ge 1\,000$), `17` col. numériques ($\ge 3$), `7` catégorielles ($\ge 2$) ; `68` pages extraites ($\ge 20$), découpage `900/180`. |
| **2. DataViz & Sécurité AST** | `test_pydantic_cot_ordering`, `test_isolation_code`, `test_extraction_et_resume`, `test_export_dashboard_tmp` | `raisonnement` en 1er champ Pydantic ; blocage de `import os`, `open()`, `subprocess`, `__subclasses__()`, `pd.read_csv()` ; résumé 3 128 car. ; export HTML multi-figures. |
| **3. Agentic AI & MCP** | `test_outils_mcp_contrats`, tests RAG & HITL | Bornage `resumer_dataset(max_lignes=999)` → 15 lignes ; messages d'erreur lisibles (sans exception) sur colonne ou opération invalide ; `Command(resume=...)`. |
| **4. Interface UI, WCAG & i18n** | Tests UI complets (`AppTest`, `i18n`, `theme`, `ui_archives`, `explorer_ai_engine`) | **3 langues × 470 clés**, contraste WCAG $\ge 4{,}5:1$, chronomètre live, sélecteur d'avatar, Archives NASA (10 Mo, SHA-256), barre d'actions & Explorateur IA (`0.38s << 20s`). |

### Exemple d'exécution réelle (`python tests\test_projet.py`)

```text
[OK] Dataset conforme : 6473 lignes, 17 num, 7 cat
[OK] Corpus conforme : 68 pages extraites
[OK] Modèles Pydantic : champ `raisonnement` placé en premier (Route & Recommandation)
[OK] Exécution isolée bloque toutes les attaques et exécute Plotly correctement
[OK] Résumé compact (3128 caractères) et extraction fiable
[OK] Contrats des outils MCP vérifiés (bornage + erreurs lisibles)
[OK] Export HTML multi-figures vérifié
[OK] UI conforme (Accueil + LangGraph HITL + Dashboard IA Explorer + Capture PNG 97190 octets + 3 langues × 470 clés)
...
TOUS LES TESTS DÉTERMINISTES SONT PASSÉS.
```

### Scénarios de test de l'agent (3 questions — `run_agent` avec `thread_id="test"`)

Dans la section 7 de [`notebooks/01_exploration_ANTONNELCON_Steve.ipynb`](../notebooks/01_exploration_ANTONNELCON_Steve.ipynb), l'agent LangGraph (`agent.py`) est évalué sur un enchaînement de **3 questions progressives** partageant le même `thread_id="test"` :

| Scénario | Type | Question posée | Outils MCP appelés | Résultat observé |
|---|---|---|---|---|
| **Question 1** | Simple (1 outil) | *« Combien d'exoplanètes ont un rayon inférieur à 2 rayons terrestres ? »* | `['filtrer_et_compter']` | **1 798 exoplanètes** sur 6 473 confirmées (~27,78 % du catalogue). |
| **Question 2** | Multi-outils | *« Quelle méthode de découverte a détecté le plus d'exoplanètes et quel est le rayon moyen (`pl_rade`) par méthode ? »* | `['filtrer_et_compter', 'statistiques']` | Identification de la méthode dominante (**Transit**) suivie de **Radial Velocity**, avec restitution des rayons moyens par méthode. |
| **Question 3** | Suivi conversationnel | *« Et quelle est la médiane de la masse (`pl_bmasse`) pour la méthode Transit ? »* | `['filtrer_et_compter']` | Réutilisation du contexte précédent (`thread_id="test"`) pour cibler `Transit` et calculer la médiane de `pl_bmasse` (**1,43 $M_\oplus$** rapportée par `llama3.2:latest`). |

> **Extension multimodale (Partie Bonus du notebook) :** 3 questions complémentaires portant sur **Mars**, **Saturne** et le système **TRAPPIST-1** produisent chacune une réponse factuelle vérifiée (`src/facts_store.py` / catalogue NASA) accompagnée d'une **illustration astronomique générée** automatiquement via `src/media_sources.py`.

---

## 10. Impression personnelle

J'ai vraiment apprécié la réalisation de ce projet **Exoplanet Studio** : il m'a permis de relier concrètement l'ensemble des notions vues en *Agentic DataViz* et en *Agentic AI* autour d'un domaine scientifique passionnant (l'astrophysique et les exoplanètes). La mise en place du graphe LangGraph avec validation humaine (`interrupt`), du serveur MCP `stdio` séparé, du RAG hybride sur 68 pages scientifiques et de l'interface Streamlit multi-pages (mode sombre/clair, FR/EN/தமிழ், Archives NASA, Explorateur WebGL) a été particulièrement formatrice.

En revanche, le principal point de friction rencontré en conditions réelles concerne **le temps de réponse des modèles locaux** : lorsque l'on pose une question à l'Assistant IA, le modèle (en particulier `qwen3:8b` exécuté localement sur CPU) prend parfois plusieurs dizaines de secondes pour enchaîner le routage, l'appel d'outil MCP et la génération structurée. C'est précisément pour répondre à cette contrainte que j'ai intégré `reasoning_effort="none"`, défini **`llama3.2:latest`** comme modèle par défaut et ajouté un **sélecteur multi-modèles à chaud** dans l'interface.

---

## 11. Conclusion

**Exoplanet Studio** répond à l'ensemble des **12 composants** et contraintes du cahier des charges (*Agentic DataViz* et *Agentic AI*), en combinant rigueur scientifique (citations traçables `(fichier, page)`, zéro chiffre sans calcul MCP, exécution Plotly isolée par AST) et expérience utilisateur moderne (multi-modèles Ollama à chaud avec `llama3.2:latest` par défaut, WebGL, multilingue FR/EN/தமிழ், export PDF/HTML, Archives NASA).

---

## 12. Pistes d'amélioration

Pour faire évoluer **Exoplanet Studio** vers un outil de production et réduire encore la latence perçue en environnement local, plusieurs axes d'amélioration ont été identifiés :

| Horizon | Axe d'amélioration | Bénéfice attendu |
| --- | --- | --- |
| **Court terme** | **Optimisation de la latence locale** : activer le streaming token par token dans `src/ui_assistant.py` et supprimer les appels LLM secondaires de post-traitement lorsque la sortie est déjà conforme. | Réponse perçue quasi immédiate dès le premier token, même sur CPU avec `qwen3:8b` ou `llama3.2:latest`. |
| **Court terme** | **Cache sémantique & MCP persistant** : conserver le processus serveur MCP `stdio` ouvert entre les tours et mettre en cache les requêtes RAG/statistiques fréquentes. | Économie de 1 à 5 s par appel d'outil MCP. |
| **Moyen terme** | **Mémoire persistante (SQLite / PostgreSQL)** : remplacer `InMemorySaver` dans `src/graph.py` par un checkpointer persistant (`SqliteSaver`). | Conservation complète des conversations et des `thread_id` après redémarrage du serveur. |
| **Moyen terme** | **Isolation renforcée (Conteneur / Sous-processus)** : exécuter `executer_isole()` dans un conteneur Docker ou un sous-processus à timeout strict (`ulimit` CPU/RAM). | Sécurité de niveau production pour un déploiement multi-utilisateurs sur Streamlit Cloud. |
| **Long terme** | **Actualisation automatique du corpus & données** : synchronisation planifiée avec l'API TAP NASA (`pscomppars`) et ajout de bulletins d'observations **TESS / JWST**. | Catalogue et documentation scientifique toujours à jour sans intervention manuelle. |

---

## Annexe — Fiche de choix des données

**Étudiant :** ANTON NELCON Steve · **Formation :** Master 2 I2A · Université Paris 8  
**Domaine :** Astronomie — Catalogue des exoplanètes confirmées (*NASA Exoplanet Archive*)

### Synthèse de conformité (`02_choix_des_donnees.md`)

| Critère | Exigence minimale | Valeur du projet | Statut |
| --- | --- | --- | --- |
| **Lignes du dataset** (`data/exoplanets.csv`) | $\ge 1\,000$ lignes | **6 473** exoplanètes confirmées | Conforme ✓ |
| **Colonnes numériques** | $\ge 3$ colonnes | **17** colonnes numériques | Conforme ✓ |
| **Colonnes catégorielles** | $\ge 2$ colonnes | **7** colonnes catégorielles | Conforme ✓ |
| **Licence du dataset** | Licence ouverte | **NASA Open Data** (Domaine public) | Conforme ✓ |
| **Corpus documentaire** (`data/corpus/`) | $\ge 20$ pages | **68 pages** (4 sources indexées dans `chroma_db/`) | Conforme ✓ |

### Détail des colonnes du dataset (`6 473 lignes × 24 colonnes`)

* **17 colonnes numériques :** `pl_orbper` (période orbitale, j), `pl_orbsmax` (demi-grand axe, UA), `pl_rade` (rayon, $R_\oplus$), `pl_bmasse` (masse, $M_\oplus$), `pl_orbeccen` (excentricité), `pl_insol` (insolation, $S_\oplus$), `pl_eqt` (température d'équilibre, K), `st_teff` (température stellaire, K), `st_rad` ($R_\odot$), `st_mass` ($M_\odot$), `st_met` (dex), `st_logg` (log g), `sy_dist` (pc), `sy_vmag` (mag V), `disc_year`, `sy_snum`, `sy_pnum`.
* **7 colonnes catégorielles :** `discoverymethod` (Transit, Radial Velocity, Microlensing, Imaging…), `disc_locale` (Space, Ground), `disc_facility` (Kepler, TESS, K2, La Silla…), `pl_bmassprov` (Mass, Msini, M-R relationship), `st_spectype`, `hostname`, `pl_name`.
* **Complémentarité Dataset ↔ Corpus :** le corpus documente la signification physique et les unités de chaque colonne de `pscomppars` (notamment `pl_bmassprov` et les différences entre `ps` et `pscomppars`) tout en apportant l'interprétation astrophysique des structures observées (fossé des rayons de Fulton entre $1{,}5$ et $2{,}0\,R_\oplus$, biais observationnels).

### Trois exemples de questions mobilisant les deux sources

| Branche | Question | Composants / Outils MCP mobilisés |
| --- | --- | --- |
| **Documentation** | « Que signifie la colonne `pl_bmassprov` et pourquoi faut-il y prêter attention lors d'une analyse masse-rayon ? Qu'est-ce que le fossé des rayons (*Radius Valley*) ? Cite tes sources. » | Agent RAG + outil MCP `chercher_documentation` → citations `(fichier, page)` |
| **Analyse** | « Quelle méthode de découverte a détecté le plus d'exoplanètes, quel est le rayon moyen (`pl_rade`) par méthode et combien d'exoplanètes ont un rayon inférieur à 2 rayons terrestres ? » | Agent ReAct + outils MCP `resumer_dataset`, `statistiques`, `filtrer_et_compter` |
| **Visualisation** | « Fais un dashboard en 3 graphiques qui résume les découvertes d'exoplanètes : évolution annuelle, répartition des méthodes et relation période orbitale – rayon planétaire. » | Outil MCP `resumer_dataset` + `src/viz_pipeline.py` (CoT JSON, code Plotly isolé, `interrupt`, export HTML) |

---

**Fin du rapport de projet réalisé par ANTON NELCON Steve.**
